"""
Arabic comment sentiment and named-entity analysis.

Run from the repository root:
    python -m src.text.analyzer --input data/comments.csv --output outputs/text_results.csv
"""

import numpy as np
from importlib.metadata import version

import argparse
import json
import logging
import random
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pydantic import config
from ultralytics.utils import torch

if __package__:
    from .preprocessing import read_comments
    from .reporting import summarize
else:  # VS Code's Run Python File starts this file as a standalone script.
    from preprocessing import read_comments
    from reporting import summarize

ROOT = Path(__file__).resolve().parents[2]

logger = logging.getLogger(__name__)


@dataclass
class AnalyzerConfig:
    """The model names and settings used for one analysis run."""
    sentiment_model: str = "AbdelrahmanAkl/arabic-sentiment-compass-arabert"
    ner_model: str = "CAMeL-Lab/bert-base-arabic-camelbert-mix-ner"
    # HF conversion bot's PR #2. The main branch uses a legacy PyTorch pickle.
    ner_revision: str = "5e091f42b0ca49fd0342314324915ae410271222"
    batch_size: int = 32
    max_length: int = 128
    seed: int = 42


class ArabicTextAnalyzer:
    """Analyze Arabic comments for sentiment and named entities."""

    def __init__(self, config: AnalyzerConfig):
        """Set reproducibility options and load the two Hugging Face models."""
        if config.batch_size <= 0 or config.max_length < 3:
            raise ValueError("Use a positive batch size and at least 3 tokens.")
        import torch
        from transformers import pipeline

        self.config = config
        random.seed(config.seed)
        np.random.seed(config.seed)
        torch.manual_seed(config.seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed)

        # Use GPU when available; otherwise use CPU.
        self.device = 0 if torch.cuda.is_available() else -1

        logger.info("Loading sentiment model: %s", config.sentiment_model)
        self.sentiment_model = pipeline(
            "text-classification",
            model=config.sentiment_model,
            device=self.device
        )

        logger.info("Loading NER model: %s", config.ner_model)
        self.ner_model = pipeline(
            "token-classification",
            model=config.ner_model,
            revision=config.ner_revision,
            model_kwargs={"use_safetensors": True},
            aggregation_strategy="simple",
            device=self.device
        )

        # Token-classification pipelines truncate using the tokenizer's own limit.
        self.ner_model.tokenizer.model_max_length = min(
            config.max_length, self.ner_model.tokenizer.model_max_length
        )

    def analyze(self, data: pd.DataFrame) -> pd.DataFrame:
        """Predict sentiment and entities for each non-empty comment."""
        required_columns = ["comment_id", "text_clean"]
        for column in required_columns:
            if column not in data.columns:
                raise ValueError(f"Input CSV must contain a '{column}' column.")

        # Keep only the ID and cleaned comment text for analysis.
        comments = data[required_columns].copy()
        comments["text_clean"] = comments["text_clean"].fillna("").astype(str).str.strip()
        comments = comments[comments["text_clean"] != ""].reset_index(drop=True)
        texts = comments["text_clean"].tolist()

        logger.info("Analyzing %d comments in batches of %d.",
                    len(texts), self.config.batch_size)

        # Both models process batches and truncate comments longer than max_length.
        sentiments = self.sentiment_model(
            texts,
            batch_size=self.config.batch_size,
            truncation=True,
            max_length=self.config.max_length
        )
        named_entities = self.ner_model(texts, batch_size=self.config.batch_size)
        if len(sentiments) != len(texts) or len(named_entities) != len(texts):
            raise ValueError("Model output count does not match the input comments.")

        rows = []
        for i, text in enumerate(texts):
            # Convert model entities into simple dictionaries for JSON output.
            entities = []
            for item in named_entities[i]:
                label = item["entity_group"].upper()
                if label in ["PERS", "PERSON"]:
                    label = "PER"
                entities.append({
                    "entity": label,
                    "word": item["word"].strip(),
                    "score": round(float(item["score"]), 4)
                })

            sentiment = sentiments[i]["label"].capitalize()
            if sentiment not in {"Positive", "Negative", "Neutral"}:
                raise ValueError(f"Unexpected sentiment label {sentiment}. Check the model label map.")
            rows.append({
                "comment_id": comments.loc[i, "comment_id"],
                "text": text,
                "sentiment": sentiment,
                "sentiment_score": round(float(sentiments[i]["score"]), 4),
                "entities": json.dumps(entities, ensure_ascii=False)
            })

        return pd.DataFrame(rows, columns=[
            "comment_id", "text", "sentiment", "sentiment_score", "entities"
        ])

    def model_log(self) -> dict:
        """Record model settings and installed package versions."""

        return {
            "sentiment_model": self.config.sentiment_model,

            "sentiment_revision": getattr(
                self.sentiment_model.model.config,
                "_commit_hash",
                None
            ),

            "ner_model": self.config.ner_model,

           "ner_revision": (
           getattr(self.ner_model.model.config, "_commit_hash", None)
           or self.config.ner_revision
           ),

            "batch_size": self.config.batch_size,
            "max_length": self.config.max_length,
            "seed": self.config.seed,

            "device": (
                "GPU" if self.device == 0 else "CPU"
            ),

            "packages": {
                package: version(package)
                for package in [
                    "pandas",
                    "numpy",
                    "torch",
                    "transformers",
                    "safetensors"
                ]
            }
        }
def run_analysis(input_file: Path, output_file: Path, config: AnalyzerConfig) -> pd.DataFrame:
    """Use the same pipeline for the team runner and Zeinab's module CLI."""
    data = read_comments(input_file)
    analyzer = ArabicTextAnalyzer(config)
    results = analyzer.analyze(data)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_file, index=False, encoding="utf-8-sig")
    log_path = output_file.parent / "model_log.json"

    log_path.write_text(
        json.dumps(
            analyzer.model_log(),
            indent=2,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print("Model configuration saved to:", log_path)
    print(f"Saved {len(results)} analyzed comments to {output_file}")
    summarize(output_file)
    return results


def main():
    """Read the CSV, run the analyzer, and save the required results."""
    parser = argparse.ArgumentParser(description="Arabic comments sentiment + NER")
    parser.add_argument("--input", default=ROOT / "data/comments.csv")
    parser.add_argument("--output", default=ROOT / "outputs/text_results.csv")
    parser.add_argument("--batch-size", type=int, default=AnalyzerConfig.batch_size)
    parser.add_argument("--max-length", type=int, default=AnalyzerConfig.max_length)
    parser.add_argument("--seed", type=int, default=AnalyzerConfig.seed)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    config = AnalyzerConfig(batch_size=args.batch_size, max_length=args.max_length, seed=args.seed)
    run_analysis(Path(args.input), Path(args.output), config)


if __name__ == "__main__":
    main()
