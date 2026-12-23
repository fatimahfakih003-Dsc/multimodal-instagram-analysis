
import re
import unicodedata
import pandas as pd

from pathlib import Path
from jiwer import wer, cer
from speech_evaluator import SpeechEvaluator


def normalize_arabic(text: str) -> str:
    """Normalize Arabic text before evaluation."""

    text = unicodedata.normalize("NFC", text)
    text = text.replace("\ufeff", "")
    text = text.replace("ـ", "")
    text = re.sub(r"[\u064B-\u0652\u0670]", "", text)
    text = re.sub(r"[أإآٱ]", "ا", text)

    text = "".join(
        " " if unicodedata.category(c).startswith("P") else c
        for c in text
    )

    return " ".join(text.split())


def main() -> None:
    """Evaluate all five speech recordings."""

    root = Path(__file__).resolve().parents[2]

    gold_dir = root / "data" / "gold_transcripts"
    pred_dir = root / "outputs" / "batch_test" / "transcripts"
    output_dir = root / "outputs" / "batch_test" / "tables"

    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = SpeechEvaluator()

    results = []
    references = []
    predictions = []

    for track_id in ["R001", "R002", "R003", "R004", "R005"]:

        ref = (gold_dir / f"{track_id}.txt").read_text(
            encoding="utf-8"
        )

        pred = (pred_dir / f"{track_id}.txt").read_text(
            encoding="utf-8"
        )

        ref = normalize_arabic(ref)
        pred = normalize_arabic(pred)

        if not ref:
            raise ValueError(f"Empty reference: {track_id}")

        references.append(ref)
        predictions.append(pred)

        scores = evaluator.evaluate(ref, pred)

        results.append({
            "track_id": track_id,
            **scores
        })

    df = pd.DataFrame(results)

    df.to_csv(
        output_dir / "evaluation_metrics.csv",
        index=False
    )

    print(df.round(2))

    print("Overall WER:",
          round(wer(references, predictions) * 100, 2), "%")

    print("Overall CER:",
          round(cer(references, predictions) * 100, 2), "%")


if __name__ == "__main__":
    main()
