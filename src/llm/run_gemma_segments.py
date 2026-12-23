
import json
import time
import pandas as pd
import torch

from pathlib import Path
from pydantic import ValidationError
from gemma_client import GemmaClient
from gemma_audio import GemmaSpeechRecognizer


def main():

    root = Path(__file__).resolve().parents[2]

    segments_dir = root / "data/audio_segments"
    manifest = pd.read_csv(segments_dir / "manifest.csv")

    output_dir = root / "outputs/gemma"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "segment_predictions.jsonl"

    completed = set()

    if output_file.exists():
        with open(output_file, encoding="utf-8") as file:
            for line in file:
                completed.add(json.loads(line)["segment_id"])

    client = GemmaClient()

    recognizer = GemmaSpeechRecognizer(
        client,
        root / "prompts/audio_prompt_v2.txt"
    )

    for row in manifest.itertuples(index=False):

        if row.segment_id in completed:
            print("Already processed:", row.segment_id)
            continue

        print("Processing:", row.segment_id)
        start = time.perf_counter()

        record = {
            "track_id": row.track_id,
            "segment_id": row.segment_id,
            "model": client.model_id
        }

        try:
            result = recognizer.transcribe_audio(
                segments_dir / f"{row.segment_id}.wav"
            )

            record.update(result)
            record["status"] = "success"

        except torch.cuda.OutOfMemoryError:
            raise

        except Exception as error:

            record.update({
                "status": (
                    "invalid_output"
                    if isinstance(error, (ValidationError, json.JSONDecodeError))
                    else "error"
                ),
                "prediction": None,
                "error": type(error).__name__,
                "processing_time_s": time.perf_counter() - start
            })

        with open(output_file, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        print("Saved:", row.segment_id, record["status"])


if __name__ == "__main__":
    main()
