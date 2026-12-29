"""Project 3 experiments. No model is loaded on import."""
import json
import re
import time
import wave
from pathlib import Path
from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from src.speech import TRACKS

MAX_RETRIES = 3


def parse_response(raw: str, *, audio: bool) -> tuple[dict, str]:
    """Keep format compliance separate from recoverable Arabic speech."""
    try:
        return json.loads(raw), "json"
    except json.JSONDecodeError:
        text = raw.strip()
        if text.startswith("```json") and text.endswith("```"):
            return json.loads(text[7:-3]), "fenced_json"
        if (audio and re.match(r"[ء-ي]", text)
                and not any(ch in text for ch in '{}[]`":\n')):
            return {"transcription": text}, "plain_arabic"
        raise


class GemmaClient:

    def __init__(self, model_id="google/gemma-4-E2B-it"):

        import torch
        from transformers import AutoProcessor, AutoModelForMultimodalLM

        if not torch.cuda.is_available():
            raise RuntimeError("GPU unavailable")

        self.model_id = model_id
        self.processor = AutoProcessor.from_pretrained(model_id)

        self.model = AutoModelForMultimodalLM.from_pretrained(
            model_id,
            dtype=torch.float16,
            device_map="auto"
        )

        self.model.eval()

    def generate_json(self, content):

        import torch

        start = time.perf_counter()

        inputs = self.processor.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
            add_generation_prompt=True,
            enable_thinking=False
        ).to(self.model.device, dtype=self.model.dtype)

        with torch.inference_mode():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False
            )

        input_length = inputs["input_ids"].shape[-1]
        generated = outputs[0][input_length:]

        raw = self.processor.decode(
            generated,
            skip_special_tokens=True
        )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start

        prediction, response_format = parse_response(
            raw, audio=any(item["type"] == "audio" for item in content)
        )

        return {
            "prediction": prediction,
            "raw_json_valid": response_format == "json",
            "response_format": response_format,
            "processing_time_s": elapsed,
            "input_tokens": input_length,
            "output_tokens": len(generated)
        }



class PredictionRecord(BaseModel):
    sample_id: str
    task: Literal[
        "speech_transcription",
        "sentiment",
        "ner",
        "image_analysis"
    ]
    model: str
    method: Literal["specialized", "llm"]
    prediction: Optional[dict] = None
    processing_time_s: float
    status: Literal["success", "error", "invalid_output"]
    error: Optional[str] = None
    raw_json_valid: Optional[bool] = None
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    estimated_cost_usd: Optional[float] = None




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


ROOT = Path(__file__).resolve().parents[2]


def make_segments(root=ROOT):
    """Split at 30 seconds and verify that the original samples are preserved."""
    audio_folder = root / "data/audio"
    segments_folder = root / "data/audio_segments"

    segments_folder.mkdir(parents=True, exist_ok=True)

    segment_records = []

    for track_id in TRACKS:
        audio_path = audio_folder / f"{track_id}.wav"

        with wave.open(str(audio_path), "rb") as source:

            sample_rate = source.getframerate()
            total_frames = source.getnframes()
            chunk_size = 30 * sample_rate

            for index, start in enumerate(
                range(0, total_frames, chunk_size), start=1
            ):

                frame_count = min(chunk_size, total_frames - start)
                frames = source.readframes(frame_count)

                segment_id = f"{track_id}_S{index:02d}"
                segment_path = segments_folder / f"{segment_id}.wav"

                with wave.open(str(segment_path), "wb") as target:
                    target.setnchannels(source.getnchannels())
                    target.setsampwidth(source.getsampwidth())
                    target.setframerate(sample_rate)
                    target.writeframes(frames)

                segment_records.append({
                    "track_id": track_id,
                    "segment_id": segment_id,
                    "start_s": start / sample_rate,
                    "end_s": (start + frame_count) / sample_rate,
                    "duration_s": frame_count / sample_rate
                })

    df_segments = pd.DataFrame(segment_records)

    df_segments.to_csv(
        segments_folder / "manifest.csv",
        index=False
    )





    for track_id, group in df_segments.groupby("track_id"):

        original_path = audio_folder / f"{track_id}.wav"

        with wave.open(str(original_path), "rb") as original:
            original_frames = original.readframes(original.getnframes())

        reconstructed_frames = bytearray()

        for _, row in group.sort_values("start_s").iterrows():

            segment_path = segments_folder / f"{row['segment_id']}.wav"

            with wave.open(str(segment_path), "rb") as segment:

                duration = segment.getnframes() / segment.getframerate()

                assert duration <= 30

                reconstructed_frames.extend(
                    segment.readframes(segment.getnframes())
                )

        assert original_frames == reconstructed_frames

        print(f"{track_id}: Integrity check successful")


    return df_segments


def run_segments(root: Path = ROOT, *, client: GemmaClient | None = None,
                 pilot: bool = False) -> None:
    """Run the first segment or resume the batch with the same loaded client."""

    import torch

    segments_dir = root / "data/audio_segments"
    manifest = pd.read_csv(segments_dir / "manifest.csv")

    output_dir = root / "outputs/gemma"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "segment_predictions.jsonl"

    completed = set()

    if output_file.exists():
        with open(output_file, encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                record = json.loads(line)

                if record.get("status") == "success":
                    completed.add(record["segment_id"])
    if pilot:
        manifest = manifest.head(1)
    if set(manifest.segment_id) <= completed:
        print("Requested segments already saved.")
        return
    if client is None:
        client = GemmaClient()

    model_info = {
        "model_id": client.model_id,
        "device": str(client.model.device),
        "dtype": str(client.model.dtype),
        "max_new_tokens": 512,
        "do_sample": False,
        "segment_duration_s": 30,
        "max_attempts": MAX_RETRIES
    }

    with open(
        output_dir / "model_info.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(model_info, file, indent=4)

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

        for attempt in range(1, MAX_RETRIES + 1):

            try:
                result = recognizer.transcribe_audio(
                    segments_dir / f"{row.segment_id}.wav"
                )

                record.update(result)
                record["status"] = "success"
                record["attempts"] = attempt
                break

            except torch.cuda.OutOfMemoryError:
                raise

            except Exception as error:
                if attempt == MAX_RETRIES:
                    record.update({
                        "status": (
                            "invalid_output"
                            if isinstance(
                                error,
                                (ValidationError, json.JSONDecodeError)
                            )
                            else "error"
                        ),
                        "prediction": None,
                        "error": type(error).__name__,
                        "attempts": attempt,
                        "processing_time_s": time.perf_counter() - start
                    })
                else:
                    print(
                        f"Attempt {attempt} failed: "
                        f"{type(error).__name__}. Retrying..."
                    )
                    time.sleep(2 ** (attempt - 1))

        with open(output_file, "a", encoding="utf-8") as file:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

        print("Saved:", row.segment_id, record["status"])
