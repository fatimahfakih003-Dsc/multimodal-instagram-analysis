
from pydantic import BaseModel
from typing import Literal, Optional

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
