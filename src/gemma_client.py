
import json
import time
import torch
from transformers import AutoProcessor, AutoModelForMultimodalLM


class GemmaClient:

    def __init__(self, model_id="google/gemma-4-E2B-it"):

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

        try:
            prediction = json.loads(raw)
            raw_json_valid = True

        except json.JSONDecodeError:
            cleaned = raw.strip()
            cleaned = cleaned.removeprefix("```json")
            cleaned = cleaned.removesuffix("```").strip()

            prediction = json.loads(cleaned)
            raw_json_valid = False

        return {
            "prediction": prediction,
            "raw_json_valid": raw_json_valid,
            "processing_time_s": elapsed,
            "input_tokens": input_length,
            "output_tokens": len(generated)
        }
