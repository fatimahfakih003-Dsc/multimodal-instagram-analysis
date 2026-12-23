
from pathlib import Path
from pydantic import BaseModel, ConfigDict


class AudioPrediction(BaseModel):

    model_config = ConfigDict(extra="forbid", strict=True)

    transcription: str


class GemmaSpeechRecognizer:

    def __init__(self, client, prompt_path):

        self.client = client

        self.prompt = Path(prompt_path).read_text(
            encoding="utf-8"
        )

        self.prompt += """

This audio is one segment of a longer recording.
Transcribe only the speech heard in this segment.
Preserve the Southern Lebanese Arabic dialect.
Do not invent missing words or continue incomplete sentences.
If there is no speech, return an empty transcription.

Return only JSON with this structure:
{"transcription": "..."}
"""

    def transcribe_audio(self, audio_path):

        content = [
            {"type": "text", "text": self.prompt},
            {"type": "audio", "audio": str(audio_path)}
        ]

        result = self.client.generate_json(content)

        validated = AudioPrediction.model_validate(
            result["prediction"]
        )

        result["prediction"] = validated.model_dump()

        return result
