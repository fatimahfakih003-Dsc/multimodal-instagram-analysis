
import logging
import random
import wave
import torch
import pandas as pd

from pathlib import Path
from transformers import pipeline
from whisper_recognizer import WhisperSpeechRecognizer


def get_duration(audio_path: Path) -> float:
    """Calculate audio duration in seconds."""

    with wave.open(str(audio_path), "rb") as audio:
        return round(
            audio.getnframes() / audio.getframerate(), 2
        )


def main() -> None:
    """Transcribe the five selected audio recordings."""

    root = Path(__file__).resolve().parents[2]

    audio_dir = root / "data" / "audio"
    output_dir = root / "outputs" / "batch_test" / "transcripts"
    log_dir = root / "logs"

    output_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(exist_ok=True)

    logging.basicConfig(
        filename=log_dir / "pipeline.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        encoding="utf-8"
    )

    random.seed(42)
    torch.manual_seed(42)

    device = 0 if torch.cuda.is_available() else -1

    model_id = "openai/whisper-large-v3"

    logging.info("Starting batch transcription")
    logging.info("Model: %s, seed: 42", model_id)

    asr_pipeline = pipeline(
        "automatic-speech-recognition",
        model=model_id,
        device=device,
        dtype=torch.float16 if device == 0 else torch.float32
    )

    recognizer = WhisperSpeechRecognizer(asr_pipeline)

    results = []

    for track_id in ["R001", "R002", "R003", "R004", "R005"]:

        audio_path = audio_dir / f"{track_id}.wav"

        try:
            print("Processing:", track_id)

            duration = get_duration(audio_path)

            result = recognizer.transcribe_audio(
                str(audio_path)
            )

            transcript_path = output_dir / f"{track_id}.txt"

            transcript_path.write_text(
                result["transcription"],
                encoding="utf-8"
            )

            results.append({
                "track_id": track_id,
                "duration_s": duration,
                "detected_language": "ar",
                "model_size": "large-v3",
                "processing_time_s": result["processing_time_s"]
            })

            logging.info("%s completed successfully", track_id)

        except Exception:
            logging.exception("Failed processing %s", track_id)
            print("Failed:", track_id)

    df = pd.DataFrame(results)

    df.to_csv(output_dir / "transcripts.csv", index=False)

    print(df)
    print("Successfully processed:", len(results), "/ 5")

    if len(results) != 5:
        raise RuntimeError("Some recordings failed. Check logs.")


if __name__ == "__main__":
    main()
