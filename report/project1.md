# Project 1 | Lebanese Arabic on Instagram

Lebanese University | Programming Languages for Data Science | 2026-2027

Dr. Hussein Hazimeh | 27 December 2026

**Zeinab / Reem / Fatima**

## Research question

What can specialised models tell us about the language and visual content of Lebanese Instagram posts? We measured how the models classified comments, how often two object detectors found three distinct categories, and how much editing Whisper transcripts required. Only the speech experiment has reference-based error rates at this stage.

## Findings

Of the 550 comments retained for analysis, the classifier labelled 432 positive. In one case even a single letter received a positive label. We need independent labels to assess these predictions.

YOLO11m found at least three categories in 30 of 74 photos. The faster YOLO11n did so in 20. We retained Medium for the offline workflow. The 16 selected images illustrate the output format and the limits of selecting examples after inference.

Whisper transcribed five recordings in just over 31 minutes. Across 835 normalized reference words we counted 379 word edits. The resulting 45.39% word error rate shows why readers should check the transcript against the recording when the exact dialect matters.

---

## Data and architecture

The Python runner separates collection from analysis so that repeated experiments reuse the same files without incurring new Apify charges. The team used the Python client to invoke the following actors.

| Input | Actor | Processing path |
|---|---|---|
| 800 comments from eight posts | automly/instagram-comments-scraper | Raw JSON to anonymized CSV to sentiment and entity predictions |
| 74 photos | apify/instagram-scraper | Original images to boxes, object attributes, JSON and annotations |
| Six candidate reels | apify/instagram-reel-scraper | Five selected recordings to mono WAV, Arabic transcription and scoring |

Each modality has its own sample identifiers. We do not assume that a particular comment describes one of the selected images or recordings. We used the project runner to invoke each component separately. The offline audit checks saved outputs against their inputs and can be repeated without model downloads.

### Pipeline design

Each task runs independently through run_pipeline.py. The scraping module uses an environment variable for Apify authentication. The text, vision and speech packages write separate files. The speech runner holds predictions in memory until all five tracks succeed.

### Scope and handling

The photos came from Beirut Heritage. Some depict artwork or historical scenes. The comments include culinary discussion, and the recordings include Lebanese speech about everyday experiences. This convenience sample cannot support claims about all Lebanese users or a single location.

The shared CSV uses project IDs, masks mentions and redacts a possible phone number in one row after inference. This can affect exact reproduction on that row. Photographs and voices can still identify people. Raw actor responses and credentials remain local. We could not verify the total acquisition charges from the available records.

---

## Text preparation and classification

Of 800 raw records, cleaning removed 223 without words or numbers, 18 empty entries, one URL-only entry and eight duplicates. The 550 retained records represent 68.75% of the original sample. The pipeline assigns anonymous author IDs, masks mentions and removes links. It stores normalized Arabic for duplicate detection and passes the cleaned text to the models. Deduplicating repeated expressions and excluding emoji-only reactions can change the observed sentiment distribution.

The sentiment classifier was AbdelrahmanAkl/arabic-sentiment-compass-arabert. The entity recognizer was CAMeL-Lab/bert-base-arabic-camelbert-mix-ner. We used batches of 32, a 128-token limit and seed 42. The recognizer groups token predictions and maps PERSON and PERS to PER. A pinned Safetensors conversion lets the recognizer load without enabling unsafe pickle deserialization.

| Predicted sentiment | Comments | Share |
|---|---:|---:|
| Positive | 432 | 78.55% |
| Neutral | 73 | 13.27% |
| Negative | 45 | 8.18% |

![Predicted sentiment among 550 cleaned comments](../outputs/figures/sentiment_distribution.png)

---

## Reading the text predictions

All 550 result IDs and texts matched the inputs. The model produced 59 person, 44 location and 18 organization mentions. These are counts of mentions, including repetitions. The audit independently reconstructed the top-ten rankings from the JSON lists. Model confidence alone cannot establish classification accuracy. Dialect, sarcasm and mixed-language text are priorities for a labelled review.

### Spot check of 15 comments

A seeded review (Python random sample, seed 42, saved row order) covered 15 of the 550 results. C0229 expresses care and received a positive label. C0282 asks whether a dish is molokhia and received a neutral label. C0224 contains just one Arabic letter, yet the classifier assigned a positive label. We retained it because the cleaning rule accepts letters.

C0096 compares ingredients used in Libya and received a negative prediction. A contrast between two recipes can look like disagreement even when the writer is simply explaining a difference. This example needs a second reader before assigning a gold label.

### Entity representation

The output stores each detected span as a word, type and confidence inside a JSON list. We verified all three top-ten rankings from the saved lists. Another 57 mentions were tagged MISC and remain in the results. Differences in spelling and tokenization can split one entity across entries.

### Evaluation boundary

A stronger test would stratify comments by language and length, assign two independent Arabic-speaking readers and resolve disagreements after measuring agreement. Entity precision and recall also require a consistent policy on boundaries.

---

## Vision and object attributes

The detector retains the highest-confidence box for each label, then keeps the three highest-scoring distinct labels. A street scene with several cars and one truck can therefore fail the selection rule. Each retained box becomes a dynamically generated subclass of DetectedObject. Its dictionary includes the label, confidence, bounding box and three additional attributes.

- Color is the most frequent nearest palette color in a resized crop.
- Relative area below 5% is small. From 5% to below 25% is medium. Larger boxes are large.
- The horizontal third containing the box center determines left, center or right.

The final selection contains 16 annotated photos and 48 object records. Each photo has three distinct labels.

![YOLO11m detections on a tram scene](../outputs/annotated/img_009.jpg)

### Visual review

We inspected all 16 annotated outputs and recomputed the attributes for 48 boxes. The tram in img_009 is labelled train, a broader class than the local transport category. In img_002 the cup box includes a drinking glass and part of a book cover. The recorded color describes the crop, which can differ from the object itself.

---

## Comparing two YOLO models

Both variants processed the same 74 originals on CPU with image size 640 and confidence threshold 0.25. Time covers model inference only. Mean confidence uses the retained boxes on accepted images. The two models can retain different subsets.

| Model | Accepted | Coverage | Mean confidence | Mean inference |
|---|---:|---:|---:|---:|
| YOLO11n | 20 | 27.03% | 62.42% | 42.52 ms |
| YOLO11m | 30 | 40.54% | 67.74% | 253.33 ms |

![Coverage and CPU inference time for both models](../outputs/figures/yolo_comparison.png)

Both models accepted 16 photos. Medium alone accepted 14, Nano alone accepted four and neither accepted 40. Medium improved coverage by 13.51 percentage points at about six times the inference time. We chose Medium for the offline batch because three distinct categories were required. Nano remains useful where latency matters. These counts do not measure object precision.

### Selection bias

The 16 manually selected photos all meet the category rule. Reporting 16 out of 16 as general detection accuracy would hide the 44 images that failed the rule with Medium. We therefore compare coverage on all 74. Independent annotations are still needed to estimate correctness.

---

## Speech recognition

We selected five Lebanese Arabic recordings with a combined duration of 517.79 seconds. FFmpeg converts video input to 16 kHz mono 16-bit PCM WAV. Prepared files can be read directly with SoundFile. Whisper large-v3 uses an explicit Arabic language setting and the transcription task. The language field records that configuration. Separate UTF-8 files hold manual references and predictions.

For scoring, we normalized Unicode, removed diacritics and elongation, standardized Alef, then normalized punctuation and spacing. JiWER measures the substitutions, insertions and deletions required relative to reference word or character counts. Corpus rates use the combined reference lengths.

| Track | Audio seconds | WER | CER | Processing seconds |
|---|---:|---:|---:|---:|
| R001 | 68.01 | 44.59% | 16.12% | 308.75 |
| R002 | 81.34 | 50.86% | 19.06% | 261.40 |
| R003 | 94.67 | 31.82% | 10.96% | 434.68 |
| R004 | 112.04 | 51.65% | 20.63% | 502.60 |
| R005 | 161.73 | 47.71% | 20.00% | 363.22 |
| Corpus | 517.79 | 45.39% | 17.47% | 1,870.65 |

The local batch took about 3.61 seconds per second of audio. R003 had the lowest WER and R004 the highest. Earlier listening notes described R004 as clear, so background noise alone does not explain the difference. Review aligned audio and transcription examples before attributing errors to particular dialect features.

The earlier Colab experiment reported 45.15% WER and 17.26% CER. The local differences were 0.24 and 0.21 percentage points respectively. Four tracks matched the earlier rates to two decimal places.

---

## Speech errors and conclusions

Across the five normalized references, 292 substitutions, 41 deletions and 46 insertions account for the 379 word edits. Substitutions made up 77% of these edits. The saved error table contains aligned spans, so one row may represent several edits.

In R001 the reference uses a Lebanese construction for showing something to the audience. The prediction uses a more formal Arabic expression. In R005 the hypothesis omits an opening invocation. Both affect verbatim scoring even if the listener can still follow the narrative. The refreshed error table records the exact aligned words.

R004 had 125 edits across 242 words. R003 had 56 across 176. This difference motivates checking challenging segments against the original recording before changing the model.

### Additional speech experiment

On the same 835 reference words, Gemma 4 E2B made 355 word edits and Whisper large-v3 made 379. Most of the difference came from R004. Gemma also needed a fallback parser for 16 of 20 responses. See the [speech comparison](speech_comparison.md) for the five paired examples, scoring method and limitations.

### Responsibilities

Zeinab developed comment preparation, classification and entity recognition. Reem developed image collection, detection, object representations and attribute extraction. Fatima developed the audio pipeline and speech evaluation and coordinated integration.

### Next experiment

Project 3 will require a common dataset, independent labels and a single multimodal model. Selection and annotation history must be recorded before comparing accuracy, runtime, cost and failed outputs. The current text and image results are useful baselines for that work.

### Reproducibility and assistance

Use the README for commands, report/environment.txt for installed dependencies and outputs/tables for the measurements. The validate and audit tasks check the included data without new inference.

AI assistance included Python development, integration, debugging, validation and drafting. The team is responsible for reviewing the implementation, verifying the results and explaining the work.
