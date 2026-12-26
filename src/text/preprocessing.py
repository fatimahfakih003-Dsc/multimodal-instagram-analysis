"""Clean Zeinab's Instagram comment exports without exposing owner names."""
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
MENTION_RE = re.compile(r"@[\w.]+")
DIACRITICS_RE = re.compile(r"[\u064B-\u065F\u0670]")


def normalize_arabic(text: str) -> str:
    text = text.replace("\u0640", "")
    text = DIACRITICS_RE.sub("", text)
    text = re.sub(r"[إأآا]", "ا", text)
    text = re.sub(r"[ىئ]", "ي", text)
    text = re.sub(r"ؤ", "و", text)
    text = re.sub(r"ة", "ه", text)
    return re.sub(r"\s+", " ", text).strip()


def first_value(item: dict, *fields: str) -> str:
    """Choose a field per record and preserve large IDs and zero likes."""
    for field in fields:
        value = item.get(field)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def prepare_comments(raw_file: Path, output: Path) -> pd.DataFrame:
    """Convert one raw JSON export into the team's anonymized comments CSV."""
    items = json.loads(raw_file.read_text(encoding="utf-8-sig"))
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise ValueError("Expected a JSON list of comment records.")

    users = {}
    rows = []
    dropped = Counter()
    seen_ids, seen_text = set(), set()
    for item in items:
        text = first_value(item, "text", "comment", "body")
        if not text:
            dropped["empty"] += 1
            continue
        text = URL_RE.sub(" ", text).strip()
        if not text:
            dropped["URL only"] += 1
            continue
        text = MENTION_RE.sub("@user", text)
        text = " ".join(text.split())
        normalized = normalize_arabic(text)
        if not any(c.isalnum() for c in normalized.replace("@user", "")):
            dropped["no words"] += 1
            continue
        comment_id = first_value(item, "id", "commentId", "cid")
        if not comment_id:
            dropped["missing ID"] += 1
            continue
        if comment_id in seen_ids or normalized in seen_text:
            dropped["duplicate"] += 1
            continue
        seen_ids.add(comment_id)
        seen_text.add(normalized)
        owner = first_value(item, "ownerUsername", "username", "author") or "unknown"
        user_id = users.setdefault(owner, f"user_{len(users) + 1:03d}")
        rows.append({
            "comment_id": comment_id,
            "post_id": first_value(item, "postId", "shortCode", "postUrl", "inputUrl").split("?")[0],
            "user_id": user_id,
            "date": first_value(item, "timestamp", "createdAt", "date"),
            "likes": first_value(item, "likesCount", "likes"),
            "text_normalized": normalized,
            "text_clean": text,
        })

    print(f"Raw {len(items)}, kept {len(rows)}, dropped {dict(dropped)}")
    if not rows:
        raise ValueError("No usable comments with IDs. Check the raw export.")
    frame = pd.DataFrame(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Saved {len(frame)} comments from {frame.post_id[frame.post_id != ""].nunique()} posts to {output}")
    if len(frame) < 500:
        print("Project 1 requires at least 500 usable comments.")
    return frame


def read_comments(path: Path) -> pd.DataFrame:
    """Validate model inputs before loading weights or writing predictions."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Restore Zeinab's cleaned CSV or run "
            "--task prepare-comments --raw data/raw/scrape_test_4.json."
        )
    df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if not {"comment_id", "text_clean"}.issubset(df.columns):
        raise ValueError("Expected comment_id and text_clean in comments.csv.")
    df["comment_id"] = df.comment_id.str.strip()
    df["text_clean"] = df.text_clean.str.strip()
    df = df[df.text_clean != ""].reset_index(drop=True)
    if df.empty:
        raise ValueError("No non-empty comments to analyze.")
    if (df.comment_id == "").any() or df.comment_id.duplicated().any():
        raise ValueError("Comment IDs must be present and unique.")
    return df
