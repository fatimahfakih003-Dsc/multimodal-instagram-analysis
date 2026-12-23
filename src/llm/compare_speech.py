
import pandas as pd
from jiwer import wer, cer
from run_evaluation import normalize_arabic
from speech_evaluator import SpeechEvaluator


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

        results.append({
            "sample_id": row["sample_id"],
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
