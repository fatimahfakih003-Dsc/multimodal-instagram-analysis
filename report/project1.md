# Project 1 | Lebanese Arabic on Instagram

Lebanese University | Programming Languages for Data Science | 2026-2027

Team draft | Local baseline from 27 December 2026

## Research question

What can specialised models tell us about the language and visual content of Lebanese Instagram posts? We measured how the models classified comments, how often two object detectors found three distinct categories, and how much editing Whisper transcripts required. Only the speech experiment has reference-based error rates at this stage.

## Data and architecture

The Python runner separates collection from analysis so that repeated experiments reuse the same files without incurring new Apify charges. The team used the Python client to invoke the following actors.

| Input | Actor | Processing path |
|---|---|---|
| 800 comments from eight posts | automly/instagram-comments-scraper | Raw JSON to anonymized CSV to sentiment and entity predictions |
| 74 photos | apify/instagram-scraper | Original images to boxes, object attributes, JSON and annotations |
| Six candidate reels | apify/instagram-reel-scraper | Five selected recordings to mono WAV, Arabic transcription and scoring |

Each modality has its own sample identifiers. We do not assume that a particular comment describes one of the selected images or recordings. We used the project runner to invoke each component separately. The offline audit checks saved outputs against their inputs and can be repeated without model downloads.

## Text | Zeinab

Of 800 raw records, cleaning removed 223 without words or numbers, 18 empty entries, one URL-only entry and eight duplicates. The 550 retained records represent 68.75% of the original sample. The pipeline assigns anonymous author IDs, masks mentions and removes links. It stores normalized Arabic for duplicate detection and passes the cleaned text to the models. Deduplicating repeated expressions and excluding emoji-only reactions can change the observed sentiment distribution.

The sentiment classifier was AbdelrahmanAkl/arabic-sentiment-compass-arabert. The entity recognizer was CAMeL-Lab/bert-base-arabic-camelbert-mix-ner. We used batches of 32, a 128-token limit and seed 42. The recognizer groups token predictions and maps PERSON and PERS to PER. A pinned Safetensors conversion lets the recognizer load without enabling unsafe pickle deserialization.

| Predicted sentiment | Comments | Share |
|---|---:|---:|
| Positive | 432 | 78.55% |
| Neutral | 73 | 13.27% |
| Negative | 45 | 8.18% |

![Predicted sentiment among 550 cleaned comments](../outputs/figures/sentiment_distribution.png)

All 550 result IDs and texts matched the inputs. The model produced 59 person, 44 location and 18 organization mentions. These are counts of mentions, including repetitions. The audit independently reconstructed the top-ten rankings from the JSON lists. Model confidence alone cannot establish classification accuracy. Dialect, sarcasm and mixed-language text are priorities for a labelled review.

## Vision | Reem

The detector retains the highest-confidence box for each label, then keeps the three highest-scoring distinct labels. A street scene with several cars and one truck can therefore fail the selection rule. Each retained box becomes a dynamically generated subclass of DetectedObject. Its dictionary includes the label, confidence, bounding box and three additional attributes.

- Color is the most frequent nearest palette color in a resized crop.
- Relative area below 5% is small. From 5% to below 25% is medium. Larger boxes are large.
- The horizontal third containing the box center determines left, center or right.

### Controlled comparison

Both variants processed the same 74 originals on CPU with image size 640 and confidence threshold 0.25. Time covers model inference only. Mean confidence uses the retained boxes on accepted images. The two models can retain different subsets.

| Model | Accepted | Coverage | Mean confidence | Mean inference |
|---|---:|---:|---:|---:|
| YOLO11n | 20 | 27.03% | 62.42% | 42.52 ms |
| YOLO11m | 30 | 40.54% | 67.74% | 253.33 ms |

![Coverage and CPU inference time for both models](../outputs/figures/yolo_comparison.png)

Both models accepted 16 photos. Medium alone accepted 14, Nano alone accepted four and neither accepted 40. Medium improved coverage by 13.51 percentage points at about six times the inference time. We chose Medium for the offline batch because three distinct categories were required. Nano remains useful where latency matters. These counts do not measure object precision.

The final selection contains 16 annotated photos and 48 object records. Each photo has three distinct labels. A person should still check that the boxes and attributes agree with the scene. A bounding box may include background colors and a small object can be missed. For a fair future comparison, choose evaluation images independently of detector success.

## Speech | Fatima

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

The earlier Colab experiment reported 45.15% WER and 17.26% CER. The local differences were 0.24 and 0.21 percentage points respectively. Four tracks matched the earlier rates to two decimal places. The saved historical error examples should be refreshed before drawing conclusions about the new R004 prediction.

## Contributions and next experiment

Zeinab developed comment preparation, classification and entity recognition. Reem developed image collection, detection, object representations and attribute extraction. Fatima developed the audio pipeline and speech evaluation and coordinated integration. The team should verify these contributions against its Git and Notion records.

Project 3 will require a common dataset, independent labels and a single multimodal model. Selection and annotation history must be recorded before comparing accuracy, runtime, cost and failed outputs. The current text and image results are useful baselines for that work.

AI assistance included Python development, integration, debugging, validation and drafting. The team is responsible for reviewing the implementation, verifying the results and explaining the work.
