"""Validate and summarize saved predictions without reloading the models."""
import json
from collections import Counter
from pathlib import Path

import pandas as pd


def summarize(path: Path, *, show_samples: bool = False) -> None:
    """Save the sentiment chart and the ten most frequent entities per type."""
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing {path}. Run python run_pipeline.py --task text first. "
            "The report reads saved predictions."
        )
    from matplotlib.figure import Figure

    results = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    required = ["comment_id", "text", "sentiment", "sentiment_score", "entities"]
    if list(results.columns) != required or results.empty:
        raise ValueError(f"Expected non-empty results with columns {required}")
    if results.comment_id.duplicated().any() or (results.comment_id.str.strip() == "").any():
        raise ValueError("Missing or duplicate comment IDs in text results.")

    labels = ["Positive", "Negative", "Neutral"]
    if not results.sentiment.isin(labels).all():
        raise ValueError("Unknown sentiment label in text results.")
    counts = results.sentiment.value_counts().reindex(labels, fill_value=0)
    print("Sentiment counts", counts.to_dict())

    counters = {"PER": Counter(), "LOC": Counter(), "ORG": Counter(), "MISC": Counter()}
    for raw in results.entities:
        try:
            entities = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Expected a JSON list of entity objects.") from exc
        if not isinstance(entities, list) or not all(isinstance(e, dict) for e in entities):
            raise ValueError("Expected a JSON list of entity objects.")
        for entity in entities:
            label = str(entity.get("entity", "")).strip().upper()
            if label in {"PERSON", "PERS"}:
                label = "PER"

            word = str(entity.get("word", "")).strip()
            if label and word:
                counters.setdefault(label, Counter())[word] += 1

    top = {label: counter.most_common(10) for label, counter in counters.items()}
    ranking = path.parent / "top_10_entities.json"
    ranking.write_text(json.dumps(top, ensure_ascii=False, indent=2), encoding="utf-8")

    chart = path.parent / "figures/sentiment_distribution.png"
    chart.parent.mkdir(parents=True, exist_ok=True)
    figure = Figure(figsize=(6, 4), layout="constrained")
    ax = figure.subplots()
    bars = ax.bar(labels, counts.values, color=["#187b68", "#bc493a", "#58677c"])
    ax.bar_label(bars, padding=3)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set(title="Sentiment Distribution", ylabel="Number of comments")
    figure.savefig(chart, dpi=200)
    print(f"Saved {chart} and {ranking}")
    if show_samples:
        sample = results.sample(n=min(15, len(results)), random_state=42)
        print(sample.to_string(index=False))
