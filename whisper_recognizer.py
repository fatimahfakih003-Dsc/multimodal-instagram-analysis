
import time
from transformers import Pipeline


class WhisperSpeechRecognizer:
    """Transcribe audio recordings using Whisper."""

    def __init__(self, asr_pipeline: Pipeline):
        self.pipeline = asr_pipeline

    def transcribe_audio(self, audio_path: str) -> dict:
        """Return transcription and processing time."""

        start = time.perf_counter()

        result = self.pipeline(
            audio_path,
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
