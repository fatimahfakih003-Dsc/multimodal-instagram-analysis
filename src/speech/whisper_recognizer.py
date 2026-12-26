"""Prepare and transcribe the five selected recordings."""
import logging
import random
import subprocess
import time
import wave
from pathlib import Path

import pandas as pd
import soundfile as sf



class WhisperSpeechRecognizer:
    """Transcribe audio recordings using Whisper."""

    def __init__(self, asr_pipeline):
        self.pipeline = asr_pipeline

    def transcribe_audio(self, audio_path: str) -> dict:
        """Return transcription and processing time."""

        start = time.perf_counter()

        # Read prepared WAVs directly so Transformers doesn't need FFmpeg.
        samples, rate = sf.read(audio_path, dtype="float32")
        if rate != 16000 or samples.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono audio in {audio_path}")
        result = self.pipeline(
            samples,
            return_timestamps=True,
            generate_kwargs={
                "language": "arabic",
                "task": "transcribe"
            }
        )

        return {
            "transcription": result["text"],
            "processing_time_s": round(
                time.perf_counter() - start, 2
            )
        }


ROOT = Path(__file__).resolve().parents[2]
TRACKS = ["R001", "R002", "R003", "R004", "R005"]


class AudioProcessor:
    """Convert local reel videos into mono 16 kHz WAV files."""

    def prepare(self, data=ROOT / "data"):
        folder = data / "audio"
        folder.mkdir(parents=True, exist_ok=True)
        for track in TRACKS:
            path = folder / f"{track}.wav"
            if not path.exists():
                video = data / "videos" / f"{track}.mp4"
                if not video.exists():
                    raise FileNotFoundError(f"Supply {path} or {video}")
                subprocess.run(["ffmpeg", "-n", "-i", str(video), "-vn",
                                "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                                str(path)], check=True)
            get_duration(path)


def get_duration(audio_path: Path) -> float:
    """Calculate audio duration in seconds."""

    with wave.open(str(audio_path), "rb") as audio:
        if (audio.getframerate(), audio.getnchannels(), audio.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"Expected 16 kHz mono 16-bit WAV in {audio_path}")
        if not 30 <= audio.getnframes() / audio.getframerate() <= 300:
            raise ValueError(f"Expected 30 to 300 seconds in {audio_path}")
        return round(
            audio.getnframes() / audio.getframerate(), 2
        )


def run_batch(root=ROOT) -> pd.DataFrame:
    """Transcribe the five selected audio recordings."""

    AudioProcessor().prepare(root / "data")
    import torch
    from transformers import pipeline

    audio_dir = root / "data" / "audio"
    output_dir = root / "outputs" / "transcripts"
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
    transcripts = {}

    for track_id in TRACKS:

        audio_path = audio_dir / f"{track_id}.wav"

        try:
            print("Processing:", track_id)

            duration = get_duration(audio_path)

            result = recognizer.transcribe_audio(
                str(audio_path)
            )

            transcripts[track_id] = result["transcription"]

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

    if len(results) != len(TRACKS):
        raise RuntimeError("Incomplete batch. Existing transcripts kept. Check logs.")
    for track, text in transcripts.items():
        (output_dir / f"{track}.txt").write_text(text, encoding="utf-8")
    df = pd.DataFrame(results)
    df.to_csv(output_dir / "transcripts.csv", index=False)
    return df
