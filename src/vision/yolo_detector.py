import json
from pathlib import Path
from dataclasses import dataclass, asdict
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]

@dataclass
class DetectedObject:  # the "template" for one object
    label: str
    confidence: float
    bbox: tuple
    color: str
    size: str
    position: str
    def to_dict(self) -> dict:
        return asdict(self)

COLORS = {"black": (0, 0, 0), "white": (255, 255, 255), "gray": (128, 128, 128),
          "red": (200, 30, 30), "green": (30, 150, 50), "blue": (30, 70, 200),
          "yellow": (230, 210, 40), "brown": (130, 80, 40)}

def get_color(crop: Image.Image) -> str:
    """Find the most common palette color in an object crop."""
    counts = {}
    for pixel in crop.resize((40, 40)).getdata():
        name = min(COLORS, key=lambda n: sum((a - b) ** 2 for a, b in zip(pixel, COLORS[n])))
        counts[name] = counts.get(name, 0) + 1
    return max(counts, key=counts.get)

class YoloDetector:
    """Choose three distinct labels and describe each bounding box."""

    def __init__(self, model_name: str = "yolo11m") -> None:
        self.model_name = model_name

    def run(self, images: Path = ROOT / "data/images", output: Path = ROOT / "outputs") -> dict:
        """Export three distinct detections for each eligible photograph."""
        files = sorted(p for p in images.glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        if not files:
            raise FileNotFoundError(f"No input images in {images}")
        from ultralytics import YOLO

        model = YOLO(f"{self.model_name}.pt")
        self.metrics = []
        annotated = output / "annotated"
        annotated.mkdir(parents=True, exist_ok=True)
        results = {}
        for path in files:
            file = path.name
            image = Image.open(path).convert("RGB")
            width, height = image.size
            result = model(image, imgsz=640, conf=0.25, device="cpu", verbose=False)[0]

            # keep only the clearest box of each type
            best = {}
            for i, box in enumerate(result.boxes):
                label = model.names[int(box.cls)]
                if label not in best or float(box.conf) > float(result.boxes[best[label]].conf):
                    best[label] = i
            self.metrics.append({
                "model": self.model_name, "image": file, "labels": len(best),
                "inference_ms": result.speed["inference"],
                "accepted": len(best) >= 3,
            })
            if len(best) < 3:
                print(file, "skipped, fewer than three distinct labels")
                continue

            keep = sorted(best.values(), key=lambda i: float(result.boxes[i].conf), reverse=True)[:3]
            objects = []
            for i in keep:
                box = result.boxes[i]
                label = model.names[int(box.cls)]
                x1, y1, x2, y2 = [int(v) for v in box.xyxy[0]]
                area = (x2 - x1) * (y2 - y1) / (width * height)
                size = "small" if area < 0.05 else "medium" if area < 0.25 else "large"
                center = (x1 + x2) / 2
                position = "left" if center < width / 3 else "right" if center > 2 * width / 3 else "center"
                ObjectClass = type(label.title().replace(" ", ""), (DetectedObject,), {})
                obj = ObjectClass(label, round(float(box.conf), 2), (x1, y1, x2, y2),
                                  get_color(image.crop((x1, y1, x2, y2))), size, position)
                objects.append(obj.to_dict())

            results[file] = objects
            result[keep].save(filename=str(annotated / file))  # draws the 3 boxes only

        if not results and output == ROOT / "outputs":
            raise ValueError("No images with three distinct detections.")
        with open(output / "image_objects.json", "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(len(results), "good images")
        return results
