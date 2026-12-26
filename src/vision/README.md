# Image Detection Pipeline

Collects public Instagram photos, detects objects with YOLO, and turns 3 different objects per photo into structured Python data.

**Programming Languages for Data Science**,
Lebanese University, 2026–2027
**Instructor:** Dr. Hussein Hazimeh ·
**Project 1**, image part ·
**Author:** Rim Nasser.

## Contents
[Architecture](#architecture) · [Setup](#setup) · [Usage](#usage) · [Technical details](#technical-details) · [Output](#output) · [Design decisions](#design-decisions) · [Results](#results) · [Troubleshooting](#troubleshooting) · [Limitations](#limitations)

## Architecture

Reem collected original photos with Apify and selected 16 for detection.
The integration uses src/scraping/instagram_scraper.py and src/vision/yolo_detector.py.
The full collection is restored to data/raw/images and the selection to data/images.

## Setup

Use the [repository setup](../../README.md). Run the commands below from the
repository root in an activated environment. The restore task uses Git history.
Only fresh collection requires an Apify token.

## Usage

~~~powershell
python run_pipeline.py --task restore-images
python run_pipeline.py --task vision
python run_pipeline.py --task compare-vision
~~~

The default run writes outputs/image_objects.json and outputs/annotated.
Use the JSON to identify current results. Older annotations may remain.
The comparison runs both detectors on all 74 originals in separate folders.

## Technical details

### Data collection
| Parameter | Value |
|---|---|
| Actor | `apify/instagram-scraper` |
| Source | `beirutheritage` (public page) |
| `resultsType` | `posts` |
| `resultsLimit` | 40 |
| Download timeout | 30 seconds per photo |

Video posts are skipped. All photos of a carousel are downloaded. Check for interrupted downloads before using a new collection.

### Detection
- **Model:** `yolo11m.pt`, pre-trained on the 80 COCO object classes, downloaded on first run
- **Thresholds:** Ultralytics defaults (no custom training or tuning)
- **Selection:** the most confident box per class, then the 3 most confident classes
- **Rejection:** photos with fewer than 3 distinct classes are skipped

### Attribute extraction
**Colour.** The box is cropped and resized to 40 × 40 pixels. Each pixel is assigned to the nearest reference colour by squared RGB distance, and the most frequent colour wins. Reference colours: black, white, gray, red, green, blue, yellow, brown.

**Size.** `box area / image area`

| Ratio | Size |
|---|---|
| below 0.05 | small |
| 0.05 to below 0.25 | medium |
| 0.25 and above | large |

**Position.** The horizontal centre of the box decides: `left` (first third), `center`, or `right` (last third).

### Object model
`DetectedObject` is a `dataclass`. For each detected label, `type()` creates a subclass such as `Person` or `Chair`, so each object prints with its own class name. `to_dict()` converts it for JSON export.

## Output
Structure of `image_objects.json` (illustrative values):

```json
{
  "img_001.jpg": [
    {
      "label": "person",
      "confidence": 0.91,
      "bbox": [120, 80, 340, 620],
      "color": "black",
      "size": "medium",
      "position": "left"
    }
  ]
}
```

Each photo has 3 such entries. `bbox` is `[x1, y1, x2, y2]` in pixels.

## Design decisions
| Decision | Reason |
|---|---|
| `yolo11m` instead of `yolo11n` | The small model named some objects wrongly; the larger one is slower but generally more accurate |
| One box per class | The 3 objects must be different, not 3 people |
| Manual photo selection | To remove photos with wrong labels |
| Token in `.env` | Keeps the secret out of the code and GitHub |

## Results
| Measure | Value |
|---|---|
| Photos collected | 74 |
| Photos selected | 16 |
| Photos with 3 distinct objects | 16 |

Across all 74 images, 40 failed the three-label rule with both models. The team should document specific misclassifications after visual review.

## Troubleshooting
| Problem | Solution |
|---|---|
| `ModuleNotFoundError` | Install and run with the same Python version |
| `UnauthorizedError` | Check `APIFY_TOKEN` in `.env` |
| Connection error while downloading | Check the internet connection and run again |
| First run seems frozen | The model is being downloaded and loaded |

## Limitations
- Only the 80 trained classes can be detected (for example, not trees).
- The colour may be influenced by the background inside the box.
- Results were checked by eye, so no accuracy metric is reported. Manual selection means they do not measure the model's accuracy on all photos.

## Privacy
Photos come from a public page. No usernames are saved in the results, and the API token is not in the repository.
