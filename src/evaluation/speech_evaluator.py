import re
import unicodedata
import pandas as pd

from pathlib import Path
from jiwer import wer, cer, process_words


class SpeechEvaluator:
    """Evaluate normalized speech transcriptions."""

    def evaluate(
        self,
        reference: str,
        prediction: str
    ) -> dict:
        """Calculate WER and CER as percentages."""

        return {
            "WER_pct": wer(reference, prediction) * 100,
            "CER_pct": cer(reference, prediction) * 100
        }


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


def evaluate_speech(root: Path = Path(__file__).resolve().parents[2]) -> pd.DataFrame:
    """Evaluate all five speech recordings."""



    gold_dir = root / "data" / "gold" / "transcripts"
    pred_dir = root / "outputs" / "transcripts"
    output_dir = root / "outputs" / "tables"

    tracks = ["R001", "R002", "R003", "R004", "R005"]
    missing = [f"{track}.txt" for track in tracks if not (gold_dir / f"{track}.txt").is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing manual references in {gold_dir}: {', '.join(missing)}. "
            "Restore them from Drive's PLDS_Instagram_Project/data/gold_transcripts. "
            "Keep Whisper predictions separate."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    evaluator = SpeechEvaluator()

    errors = []
    results = []
    references = []
    predictions = []

    for track_id in tracks:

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

        alignment = process_words(ref, pred)
        for edit in alignment.alignments[0]:
            if edit.type != "equal":
                errors.append({
                    "track_id": track_id,
                    "error_type": edit.type,
                    "reference": " ".join(alignment.references[0][edit.ref_start_idx:edit.ref_end_idx]),
                    "prediction": " ".join(alignment.hypotheses[0][edit.hyp_start_idx:edit.hyp_end_idx]),
                })
        scores = evaluator.evaluate(ref, pred)

        results.append({
            "track_id": track_id,
            **scores
        })

    df = pd.DataFrame(results)

    metadata = pred_dir / "transcripts.csv"
    if metadata.exists():
        timing = pd.read_csv(metadata)[["track_id", "processing_time_s"]]
        df = df.merge(timing, on="track_id", how="left", validate="one_to_one")

    df.to_csv(
        output_dir / "evaluation_metrics.csv",
        index=False
    )

    pd.DataFrame(errors, columns=["track_id", "error_type", "reference", "prediction"]).to_csv(
        output_dir / "error_analysis.csv", index=False, encoding="utf-8-sig"
    )
    print(df.round(2))

    summary = {
        "model": "openai/whisper-large-v3",
        "tracks": len(df),
        "WER_pct": round(wer(references, predictions) * 100, 2),
        "CER_pct": round(cer(references, predictions) * 100, 2),
        "processing_time_s": None,
    }
    if "processing_time_s" in df and df.processing_time_s.notna().all():
        summary["processing_time_s"] = round(df.processing_time_s.sum(), 2)
    pd.DataFrame([summary]).to_csv(output_dir / "whisper_overall.csv", index=False)
    print("Overall WER:", summary["WER_pct"], "%")
    print("Overall CER:", summary["CER_pct"], "%")
    return df


def evaluate_predictions(prediction_path, gold_path):

    df_pred = pd.read_json(prediction_path)
    df_gold = pd.read_json(gold_path)

    if set(df_pred["sample_id"]) != set(df_gold["sample_id"]):
        raise ValueError("Prediction and reference IDs do not match")

    df = df_pred.merge(
        df_gold,
        on=["sample_id", "task"],
        validate="one_to_one"
    )

    if len(df) != len(df_gold):
        raise ValueError("Incomplete dataset alignment")

    evaluator = SpeechEvaluator()

    results = []
    references = []
    predictions = []

    for _, row in df.iterrows():

        ref = normalize_arabic(
            row["reference"]["transcription"]
        )

        if not ref:
            raise ValueError("Empty gold reference")

        # Failed predictions count as empty transcriptions
        if row["status"] == "success":
            pred = normalize_arabic(
                row["prediction"]["transcription"]
            )
        else:
            pred = ""

        references.append(ref)
        predictions.append(pred)

        edits = process_words(ref, pred)
        results.append({
            "sample_id": row["sample_id"],
            "reference_words": len(ref.split()),
            "substitutions": edits.substitutions,
            "deletions": edits.deletions,
            "insertions": edits.insertions,
            **evaluator.evaluate(ref, pred),
            "processing_time_s": row["processing_time_s"],
            "status": row["status"]
        })

    summary = {
        "WER_pct": wer(references, predictions) * 100,
        "CER_pct": cer(references, predictions) * 100,
        "total_processing_time_s": df["processing_time_s"].sum(),
        "failure_rate_pct": (df["status"] != "success").mean() * 100
    }

    return pd.DataFrame(results), summary
