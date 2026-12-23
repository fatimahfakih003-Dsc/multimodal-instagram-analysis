
from jiwer import wer, cer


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
