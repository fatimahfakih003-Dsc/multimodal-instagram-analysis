"""Compare the two YOLO models on the same original photographs."""
from pathlib import Path
import subprocess
import pandas as pd
from matplotlib.figure import Figure
from .yolo_detector import YoloDetector


def compare_models(root: Path) -> pd.DataFrame:
    """Save coverage, inference latency and retained detection confidence."""
    images = root / "data/raw/images"
    out = root / "outputs"
    rows, details = [], []
    for name in ("yolo11n", "yolo11m"):
        detector = YoloDetector(name)
        predictions = detector.run(images, out / "experiments" / name)
        details.extend(detector.metrics)
        scores = [obj["confidence"] for group in predictions.values() for obj in group]
        count = len(detector.metrics)
        rows.append({
            "model": name, "images": count, "accepted": len(predictions),
            "coverage_pct": 100 * len(predictions) / count,
            "mean_inference_ms": sum(r["inference_ms"] for r in detector.metrics) / count,
            "mean_retained_confidence": sum(scores) / len(scores) if scores else None,
        })

    summary = pd.DataFrame(rows).round(4)
    tables = out / "tables"
    tables.mkdir(exist_ok=True)
    summary.to_csv(tables / "yolo_comparison.csv", index=False)
    pd.DataFrame(details).to_csv(tables / "yolo_per_image.csv", index=False)
    figure = Figure(figsize=(8, 4), layout="constrained")
    for ax, field, title in zip(figure.subplots(1, 2),
                                ["coverage_pct", "mean_inference_ms"],
                                ["Three distinct labels (%)", "CPU inference (ms/image)"]):
        bars = ax.bar(summary.model, summary[field], color=["#36648b", "#188365"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_ylim(0, max(1, summary[field].max()) * 1.2)
        ax.set_title(title)
    (out / "figures").mkdir(exist_ok=True)
    figure.savefig(out / "figures/yolo_comparison.png", dpi=180)
    print(summary.to_string(index=False))
    return summary

def restore_images(root: Path) -> None:
    """Restore Reem's published dataset from Git without calling Apify."""
    revision = '6418670d22014f38ec711e092f5ed4afa8fbf197'
    for group, location, count in [("all", "raw/images", 74), ("best", "images", 16)]:
        folder = root / "data" / location
        prefix = f"image_detection/collected_photos/{group}"
        files = subprocess.check_output(
            ["git", "ls-tree", "-r", "--name-only", revision, prefix], cwd=root, text=True
        ).splitlines()
        if len(files) != count:
            raise ValueError(f"Expected {count} files in {prefix}")
        names = {Path(file).name for file in files}
        if any(p.name not in names | {".gitkeep"} for p in folder.glob("*")):
            raise ValueError(f"Back up unrelated images in {folder} first.")
        folder.mkdir(parents=True, exist_ok=True)
        for file in files:
            target = folder / Path(file).name
            data = subprocess.check_output(["git", "show", f"{revision}:{file}"], cwd=root)
            if target.exists() and target.read_bytes() != data:
                raise FileExistsError(f"Different file already present: {target}")
            if not target.exists():
                target.write_bytes(data)
        print(f"Verified {count} images in {folder}")
