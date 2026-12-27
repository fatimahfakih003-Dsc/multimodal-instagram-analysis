"""Reassemble complete Gemma recordings and score both models offline."""
import json
import wave
from pathlib import Path

import pandas as pd

from src.llm import PredictionRecord
from src.llm.gemma_audio import AudioPrediction
from src.speech import TRACKS
from .speech_evaluator import evaluate_predictions


def reconstruct(root: Path) -> list[PredictionRecord]:
    """Require complete coverage and use the last successful result per segment."""
    manifest = pd.read_csv(root / "data/audio_segments/manifest.csv")
    checkpoint = root / "outputs/gemma/segment_predictions.jsonl"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing {checkpoint}. Run --task gemma on the GPU first.")

    segments = manifest.set_index("segment_id", verify_integrity=True)["track_id"].to_dict()
    if set(segments.values()) != set(TRACKS):
        raise ValueError("Manifest must cover all five recordings. Rerun --task segment.")
    successes = {}
    for number, line in enumerate(checkpoint.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            key = row["segment_id"]
            if key not in segments or segments[key] != row["track_id"]:
                raise ValueError("Segment does not match manifest")
            if row["status"] == "success":
                text = AudioPrediction.model_validate(row["prediction"]).transcription
                elapsed = float(row["processing_time_s"])
                if not 0 <= elapsed < float("inf"):
                    raise ValueError("Invalid processing time")
                successes[key] = (text.strip(), elapsed, row["model"])
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid checkpoint line {number}: {exc}") from exc

    missing = sorted(segments.keys() - successes.keys())
    if missing:
        raise ValueError(f"Rerun --task gemma for missing or failed segments: {', '.join(missing)}")
    models = {value[2] for value in successes.values()}
    if len(models) != 1:
        raise ValueError("Checkpoint mixes multiple models.")
    model = models.pop()
    records = []
    for track, group in manifest.groupby("track_id"):
        with wave.open(str(root / f"data/audio/{track}.wav"), "rb") as audio:
            duration = audio.getnframes() / audio.getframerate()
        parts = []
        seconds = 0.0
        end = 0.0
        for index, segment in enumerate(group.sort_values("start_s").itertuples(), 1):
            if (segment.segment_id != f"{track}_S{index:02d}" or segment.start_s != end
                    or not end < segment.end_s <= end + 30):
                raise ValueError(f"Invalid segment order or timing for {track}")
            end = segment.end_s
            text, elapsed, _ = successes[segment.segment_id]
            if text:
                parts.append(text)
            seconds += elapsed
        if abs(end - duration) > 0.000001:
            raise ValueError(f"Manifest does not cover the full recording for {track}")
        records.append(PredictionRecord(
            sample_id=track, task="speech_transcription", method="llm", model=model,
            prediction={"transcription": " ".join(parts)}, status="success",
            processing_time_s=seconds,
        ))
    return records


def compare_speech(root: Path) -> pd.DataFrame:
    """Use identical references and normalization for Whisper and Gemma."""
    gemma = reconstruct(root)
    output = root / "outputs/gemma"
    whisper_dir = root / "outputs/transcripts"
    timing = pd.read_csv(whisper_dir / "transcripts.csv").set_index("track_id", verify_integrity=True)
    if set(timing.index) != set(TRACKS):
        raise ValueError("Whisper timing table does not match the recordings.")
    gold, whisper = [], []
    for track in TRACKS:
        reference = (root / f"data/gold/transcripts/{track}.txt").read_text(encoding="utf-8")
        text = (whisper_dir / f"{track}.txt").read_text(encoding="utf-8")
        gold.append({"sample_id": track, "task": "speech_transcription",
                     "reference": {"transcription": reference}})
        whisper.append(PredictionRecord(
            sample_id=track, task="speech_transcription", method="specialized",
            model=str(timing.at[track, "model_size"]), status="success",
            prediction={"transcription": text}, processing_time_s=timing.at[track, "processing_time_s"],
        ))

    # Keep the evaluator's JSON inputs together, separate from Project 1 files.
    gold_path = output / "speech_gold.json"
    gold_path.write_text(json.dumps(gold, ensure_ascii=False, indent=2), encoding="utf-8")
    summaries, details = [], []
    for name, records in [("whisper", whisper), ("gemma", gemma)]:
        path = output / f"speech_{name}.json"
        data = [record.model_dump(exclude_none=True) for record in records]
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        scores, summary = evaluate_predictions(path, gold_path)
        details.append(scores.assign(system=name))
        summaries.append({"system": name, **summary})

    folder = output / "transcripts"
    folder.mkdir(exist_ok=True)
    for record in gemma:
        (folder / f"{record.sample_id}.txt").write_text(
            record.prediction["transcription"], encoding="utf-8")
    overall = pd.DataFrame(summaries)
    tracks = pd.concat(details, ignore_index=True)
    tracks.to_csv(output / "per_track.csv", index=False)
    overall.to_csv(output / "comparison.csv", index=False)
    plot_scores(tracks, overall, root / "outputs/figures/speech_comparison.png")
    return overall


def plot_scores(tracks: pd.DataFrame, overall: pd.DataFrame, path: Path) -> None:
    """Show per-track and corpus error rates on zero-based scales."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10, 5.2), layout="constrained")
    axes = fig.subplots(1, 2)
    labels = [*TRACKS, "Corpus"]
    for ax, metric, title in zip(axes, ["WER_pct", "CER_pct"],
                                 ["Word error rate", "Character error rate"]):
        for system, color, offset in [("whisper", "#25496B", -0.18),
                                      ("gemma", "#007D70", 0.18)]:
            scores = tracks[tracks.system == system].set_index("sample_id")
            values = scores.loc[list(TRACKS), metric].tolist()
            values.append(overall.loc[overall.system == system, metric].item())
            bars = ax.barh([i + offset for i in range(len(labels))], values,
                           height=0.32, color=color, label=system.title())
            ax.bar_label(bars, fmt="%.2f", padding=4, fontsize=9)
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.set_xlim(0, ax.get_xlim()[1] * 1.16)
        ax.axhline(len(labels) - 1.5, color="#BBC7CF", lw=1)
        ax.set_title(title + " (%)", loc="left", weight="bold")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E7EDF0")
    fig.suptitle("Lebanese Arabic speech  /  Lower error rates are better", size=15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center",
               ncols=2, frameon=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
