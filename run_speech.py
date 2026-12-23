
import argparse
import logging
import random
from pathlib import Path
import torch
from transformers import pipeline
from whisper_recognizer import WhisperSpeechRecognizer


def main() -> None:
    """Run Arabic speech recognition with Whisper."""

    parser = argparse.ArgumentParser(
        description="Arabic speech recognition using Whisper"
    )

    parser.add_argument(
        "audio_path",
        type=str,
        help="Path to the audio file"
    )

    args = parser.parse_args()

    # Configure logging
    project_root = Path(__file__).resolve().parents[2]
    log_folder = project_root / "logs"
    log_folder.mkdir(exist_ok=True)

    logging.basicConfig(
        filename=log_folder / "pipeline.log",
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        encoding="utf-8"
    )

    # Configure reproducibility
    seed = 42
    random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    logging.info("Random seed: %s", seed)

    try:
        device = 0 if torch.cuda.is_available() else -1

        logging.info("Selected device: %s", device)

        model_id = "openai/whisper-large-v3"

        logging.info("Loading model: %s", model_id)

        asr_pipeline = pipeline(
            "automatic-speech-recognition",
            model=model_id,
            device=device,
            dtype=torch.float16 if device == 0 else torch.float32
        )

        recognizer = WhisperSpeechRecognizer(asr_pipeline)

        result = recognizer.transcribe_audio(args.audio_path)

        logging.info(
            "Transcription completed in %s seconds",
            result["processing_time_s"]
        )

        print("Transcription:", result["transcription"])
        print("Processing time:", result["processing_time_s"])

    except Exception:
        logging.exception("Speech recognition failed")
        raise


if __name__ == "__main__":
    main()
