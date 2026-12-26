"""Read-only Project 1 checks. No model downloads or inference."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd
from jiwer import cer, wer
from PIL import Image

from src.speech import TRACKS, get_duration
from src.text.preprocessing import read_comments
from .speech_evaluator import normalize_arabic


def check(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def audit(root: Path) -> None:
    """Compare stored outputs with their inputs and recompute corpus error rates."""
    data, out = root / "data", root / "outputs"
    comments = read_comments(data / "comments.csv")
    results = pd.read_csv(out / "text_results.csv", dtype=str, keep_default_na=False)
    check(list(results) == ["comment_id", "text", "sentiment", "sentiment_score", "entities"],
          "Unexpected text schema")
    check(len(results) >= 500 and comments.comment_id.tolist() == results.comment_id.tolist()
          and comments.text_clean.tolist() == results.text.tolist(), "Text alignment failed")
    check(results.sentiment.isin(["Positive", "Neutral", "Negative"]).all()
          and results.sentiment_score.astype(float).between(0, 1).all(), "Invalid sentiment results")
    counts = {label: Counter() for label in ("PER", "LOC", "ORG")}
    for row in results.entities:
        entities = json.loads(row)
        check(isinstance(entities, list), "Invalid entity list")
        for entity in entities:
            if entity["entity"] in counts and entity["word"].strip():
                counts[entity["entity"]][entity["word"].strip()] += 1
    top = json.loads((out / "top_10_entities.json").read_text(encoding="utf-8"))
    for label, counter in counts.items():
        check(top[label] == [list(pair) for pair in counter.most_common(10)], f"Stale {label} ranking")
    print("Text", len(results), results.sentiment.value_counts().to_dict())

    photos = json.loads((out / "image_objects.json").read_text(encoding="utf-8"))
    check(len(photos) >= 10, "Fewer than 10 successful images")
    for name, items in photos.items():
        check(len(items) == len({obj["label"] for obj in items}) == 3, name)
        with Image.open(data / "images" / name) as photo:
            width, height = photo.size
        with Image.open(out / "annotated" / name) as annotation:
            annotation.verify()
        for obj in items:
            x1, y1, x2, y2 = obj["bbox"]
            check(0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height
                  and 0 <= obj["confidence"] <= 1 and obj["color"]
                  and obj["position"] in ("left", "center", "right")
                  and obj["size"] in ("small", "medium", "large"), name)
    print("Vision", len(photos), "images with three labels each")

    metadata = pd.read_csv(out / "transcripts/transcripts.csv").set_index("track_id")
    scores = pd.read_csv(out / "tables/evaluation_metrics.csv").set_index("track_id")
    overall = pd.read_csv(out / "tables/whisper_overall.csv").iloc[0]
    refs, preds = [], []
    for track in TRACKS:
        check(get_duration(data / "audio" / f"{track}.wav") == metadata.loc[track, "duration_s"], track)
        for folder, values in [(data / "gold/transcripts", refs), (out / "transcripts", preds)]:
            values.append(normalize_arabic((folder / f"{track}.txt").read_text(encoding="utf-8")))
            check(bool(values[-1]), f"Empty transcript for {track}")
        for metric, column in [(wer, "WER_pct"), (cer, "CER_pct")]:
            check(abs(100 * metric(refs[-1], preds[-1]) - scores.loc[track, column]) < 0.005,
                  f"Stale {column} for {track}")
    check(refs != preds, "All predictions match the references. Verify file provenance.")
    check(round(100 * wer(refs, preds), 2) == overall.WER_pct
          and round(100 * cer(refs, preds), 2) == overall.CER_pct
          and round(metadata.processing_time_s.sum(), 2) == overall.processing_time_s,
          "Stale overall speech results")
    print(f"Speech {len(refs)} tracks, WER {overall.WER_pct}%, CER {overall.CER_pct}%")
