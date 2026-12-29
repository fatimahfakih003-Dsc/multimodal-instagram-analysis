"""Run Project 1 from the repository root. Validation never loads models."""
from decimal import Decimal
import argparse
import logging
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def validate(root: Path = ROOT) -> list[str]:
    """Report input issues before loading expensive models."""
    from src.speech import TRACKS, get_duration

    data = root / "data"
    problems = []
    if not (data / "comments.csv").is_file():
        problems.append("Missing data/comments.csv")
    else:
        from src.text.preprocessing import read_comments
        try:
            count = len(read_comments(data / "comments.csv"))
            if count < 500:
                problems.append(f"Found {count} of 500 required comments")
        except ValueError as error:
            problems.append(str(error))
    images = [p for p in (data / "images").glob("*")
              if p.suffix.lower() in {".jpg", ".jpeg", ".png"}]
    if len(images) < 10:
        problems.append(f"Found {len(images)} of 10 required images in data/images")
    for track in TRACKS:
        audio = data / "audio" / f"{track}.wav"
        if audio.exists():
            try:
                get_duration(audio)
            except Exception as error:
                problems.append(f"{track} failed WAV validation ({error})")
        elif not (data / "videos" / f"{track}.mp4").exists():
            problems.append(f"Missing data/audio/{track}.wav or data/videos/{track}.mp4")
    return problems


def run(task, page=None, raw=None, samples=False, model=None, max_charge_usd=None):
    if task == "audit":
        from src.evaluation.audit import audit
        audit(ROOT)
    if task == "collect-comments":
        from src.scraping import collect_comments
        path = collect_comments(ROOT / "data/raw", max_charge_usd=max_charge_usd)
        print(f'Next run with --task prepare-comments --raw "{path}"')
    if task == "prepare-comments":
        from src.text.preprocessing import prepare_comments
        if not raw:
            raise ValueError("Supply --raw with the path to one Apify JSON export.")
        prepare_comments(
          Path(raw),
          ROOT / "data/comments_from_raw.csv"
    )
    if task == "text-report":
        from src.text.reporting import summarize
        summarize(ROOT / "outputs/text_results.csv", show_samples=samples)
    if task == "collect-reels":
        from src.scraping import collect_reels
        print(collect_reels())
    if task == "collect-images":
        if not page:
            raise ValueError("Supply --page with a public Instagram page URL.")
        from src.scraping import collect_images
        print(collect_images(page), "images saved")
    if task == "segment":
        from src.llm import make_segments
        print(make_segments())
    if task == "gemma":
        from src.llm import run_segments
        run_segments()
    if task == "compare-speech":
        from src.evaluation.compare_speech import compare_speech
        print(compare_speech(ROOT).round(2).to_string(index=False))
    if task == "validate":
        issues = validate()
        for issue in issues:
            print(issue)
        if issues:
            raise SystemExit(1)
        print("Input files present. Check image contents separately.")
    if task in ("text", "all"):
        from src.text import TextAnalyzer
        TextAnalyzer().run(ROOT / "data/comments.csv", ROOT / "outputs/text_results.csv")
    if task == "restore-images":
        from src.vision.comparison import restore_images
        restore_images(ROOT)
    if task == "compare-vision":
        from src.vision.comparison import compare_models
        compare_models(ROOT)
    if task in ("vision", "all"):
        from src.vision import YoloDetector
        if model:
            YoloDetector(model).run(ROOT / "data/raw/images", ROOT / "outputs/experiments" / model)
        else:
            YoloDetector().run()
    if task in ("speech", "all"):
        from src.speech import run_batch
        print(run_batch())
    if task == "evaluate":
        from src.evaluation import evaluate_speech
        evaluate_speech()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Collection tasks contact Apify and may incur charges. Text analysis uses local comments.csv.",
    )
    parser.add_argument("--task", default="validate",
                        choices=["collect-comments", "prepare-comments", "text-report",
                                 "collect-reels", "collect-images", "segment", "gemma", "compare-speech",
                                 "validate", "audit", "text", "vision", "compare-vision", "restore-images", "speech", "all", "evaluate"])
    parser.add_argument("--page", help="Public Instagram URL for collect-images")
    parser.add_argument("--raw", type=Path, help="JSON export for prepare-comments")
    parser.add_argument("--samples", action="store_true", help="Show 15 examples with text-report")
    parser.add_argument("--model", choices=["yolo11n", "yolo11m"],
                        help="Run vision on the full collection in a separate experiment folder")
    parser.add_argument(
    "--max-charge-usd",
    type=Decimal,
    help="Maximum permitted Apify charge in USD"
)
    args = parser.parse_args()
    if args.model and args.task != "vision":
        parser.error("--model requires --task vision")
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(filename=ROOT / "logs/pipeline.log", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    logging.info("Starting task %s", args.task)
    try:
        run(args.task, args.page, args.raw, args.samples, args.model, args.max_charge_usd)
    except (FileNotFoundError, NotImplementedError, ImportError, ValueError, RuntimeError) as error:
        parser.exit(1, f"{error}\n")
