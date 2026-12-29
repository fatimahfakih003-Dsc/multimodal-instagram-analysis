# PLDS 2026 — Arabic Multimodal Data Analysis

## Academic Information

- University: Lebanese University
- Course: Programming Languages for Data Science
- Instructor: Dr. Hussein Hazimeh
- Academic Year: 2026–2027

## Project Overview

This project investigates the use of artificial intelligence
models for processing Lebanese Arabic social media content
across three modalities: text, images and speech.

The Instagram sample includes Lebanese speech, comments on food and other topics, and Beirut Heritage photos. The modalities have separate sample IDs.

## Team Responsibilities

| Member | Responsibilities |
|--------|------------------|
| Zeinab - Member A | Comment collection, sentiment analysis and NER |
| Reem - Member B | Image processing, YOLO and object detection |
| Fatima - Member C | Reel collection, audio preparation, Whisper transcription, speech evaluation, Gemma comparison and pipeline integration |

## Pipeline Lab | Interactive demo

Run locally with Python 3.12 or 3.13. See the [demo guide](demo/README.md)
for setup, the code viewer, optional Colab transcription and activity tracking.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
.\.venv\Scripts\python.exe demo/app.py
~~~

The saved-results walkthrough works without API keys. Live collection is optional
and may incur charges. Fresh inference needs locally cached models.

[Final team report](report/PLDS_multimodal-instagram-analysis_Report.pdf)

## Run from PowerShell

Open a terminal in the repository root. Skip the first command if the virtual
environment already exists. Use Python 3.10 or newer. Model libraries are large.

~~~powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_pipeline.py --task validate
~~~

The default task checks local inputs without calling an API or loading models.
Use --help to list tasks. All paths are relative to the repository root.

## Check the saved Project 1 results

Run `python run_pipeline.py --task audit` after cloning this branch.
This reads the cleaned comments, detailed predictions, entity rankings,
selected photos, annotations, WAVs, gold transcripts and speech outputs.
It checks alignment and recomputes speech error rates without downloading
models or changing results. The branch includes the processed dataset and saved results.
See the [report PDF](report/Project1.pdf), [report source](report/project1.md), [slides](report/Presentation.pdf) and [submission review](report/review.md).

## Repository layout

~~~text
README.md  requirements.txt  .env.example
data/        comments.csv  images/  audio/  gold/
prompts/     Project 3 transcription prompt
src/         scraping/  text/  vision/  speech/  llm/  evaluation/
run_pipeline.py
outputs/     text_results.csv  image_objects.json  annotated/
             transcripts/  tables/  figures/
report/
~~~

Zeinab maintains src/text/, Reem maintains src/vision/ and Fatima maintains
src/speech/ and speech evaluation. Shared Instagram collection is in src/scraping/.

## Zeinab's text pipeline (Task 1.1)

Start with the inputs you have. If data/comments.csv is already cleaned, skip
straight to text. To reuse a previous raw export, put it under data/raw/ and
substitute its filename in the first command. Each preparation processes one
export and saves the cleaned comments to data/comments_from_raw.csv,
preserving the original 550-comment baseline. Preserve any frozen dataset separately.

~~~powershell
.\.venv\Scripts\python.exe run_pipeline.py --task prepare-comments --raw data/raw/scrape_test_4.json
.\.venv\Scripts\python.exe run_pipeline.py --task text
.\.venv\Scripts\python.exe run_pipeline.py --task text-report --samples
~~~

Only if a fresh scrape is needed, use --task collect-comments with APIFY_TOKEN.
The automly/instagram-comments-scraper actor receives eight reel URLs and a
resultsLimit of 1200. The command prints the new JSON path to use with --raw.

Preprocessing removes empty, link-only, emoji-only and duplicate comments.
It assigns anonymous user IDs, masks mentions and keeps Arabic normalization
separate from the cleaned text used for inference. Input columns are comment_id,
post_id, user_id, date, likes, text_normalized and text_clean. Review the
anonymized data before sharing. Label the evaluation set before seeing predictions.

Zeinab's analyzer uses AbdelrahmanAkl/arabic-sentiment-compass-arabert and
CAMeL-Lab/bert-base-arabic-camelbert-mix-ner. It uses CUDA when available
and otherwise CPU. To override its defaults, run the module directly.

~~~powershell
.\.venv\Scripts\python.exe -m src.text.analyzer --input data/comments.csv --output outputs/text_results.csv --batch-size 32 --max-length 128 --seed 42
~~~
The final integrated dataset contains 550 cleaned comments.
The sentiment model classified 432 as positive (78.55%),
73 as neutral (13.27%) and 45 as negative (8.18%).
These percentages represent model predictions, not measured accuracy.
The text task saves three files under outputs/.

- text_results.csv contains comment_id, text, sentiment, sentiment_score and entities (a JSON list). The score is model confidence.
- figures/sentiment_distribution.png shows positive, negative and neutral counts.
- top_10_entities.json lists the ten most frequent PER, LOC, ORG and MISC mentions per type.

### Reproducibility and acquisition improvements

- Automatic model configuration logging in outputs/model_log.json.
- Recording of model revisions and installed package versions.
- Random seed configuration for Python, NumPy, PyTorch and CUDA.
- Extended entity reporting for PER, LOC, ORG and MISC.
- Configurable Apify spending limits.
- Automatic scraping receipts.
- Protection of the original cleaned dataset.

### Apify spending configuration

Set APIFY_MAX_TOTAL_CHARGE_USD in the local .env file.
The default limit is 0.10 USD per comment or reel collection run.

## Reem's vision experiment

[Vision implementation and design decisions](src/vision/README.md)

The original inputs are already included. To verify the image files, use a full Git clone. Run these commands from the project root after activating the environment.

~~~powershell
python run_pipeline.py --task restore-images
python run_pipeline.py --task compare-vision
python run_pipeline.py --task vision
~~~

The restore task reads Reem's commit 6418670 from local Git history. It verifies
74 originals under data/raw/images and 16 selected images under data/images.
It refuses to overwrite different files. Back up older datasets outside those
folders first. The optional collect-images task is for a fresh collection only.

The comparison runs YOLO11n and YOLO11m on all originals using CPU, 640 px
and confidence threshold 0.25. Use --task vision --model yolo11n or
--model yolo11m to repeat just one experiment. Each has a separate directory
in outputs/experiments. See outputs/tables/yolo_comparison.csv,
outputs/tables/yolo_per_image.csv and outputs/figures/yolo_comparison.png.
Coverage counts images with at least three distinct predicted labels.
Confidence averages the three retained scores per accepted image, rounded
individually to two decimals. Timing uses model inference only. A manual
reference set is needed for precision. Avoid selecting Project 3 evaluation
images based on one model's predictions.

Default vision uses YOLO11m on the selected images.

## Fatima's speech recognition pipeline (Task 1.3)

Fatima developed the speech pipeline and coordinated the integration of the
three tasks in `run_pipeline.py`. She also compared Whisper with Gemma on the
same five recordings.

- **Collection and preparation.** `collect_reels()` in `src/scraping/instagram_scraper.py`
  handles Reel collection. `AudioProcessor` in `src/speech/whisper_recognizer.py`
  prepares 16 kHz mono WAV files.
- **Transcription.** `WhisperSpeechRecognizer` uses `openai/whisper-large-v3`
  with Arabic transcription enabled. Predictions are in `outputs/transcripts/`.
- **Evaluation.** `src/evaluation/speech_evaluator.py` normalizes the predictions
  and references and computes word error rate (WER) and character error rate
  (CER). Whisper scored **45.39% WER** and **17.47% CER**.

To verify the saved scores without loading Whisper, run
`python run_pipeline.py --task audit`. To regenerate the evaluation tables
from saved transcripts, run `python run_pipeline.py --task evaluate`.

The [additional Gemma experiment](report/speech_comparison.md) used 20 audio
segments and reconstructed five transcripts. Gemma scored **42.51% WER**
and **14.83% CER**. See [the comparison code](src/evaluation/compare_speech.py)
and [the Colab notebook](notebooks/PLDS_Gemma_Experiment.ipynb).

## Included dataset

This branch contains the 550 cleaned comments and their predictions, 74 original
photos and 16 selected inputs, five WAV files, reference transcripts and the
saved outputs for each model. Both YOLO experiments are under outputs/experiments.
No scraping is needed for validation. Use a separate copy for fresh collection.

Comment and post IDs are local aliases shared by inputs and results. The text
of one comment was redacted after inference to mask a possible phone number.
Predictions reflect the original run. The data still includes public content,
voices, images and names mentioned in comments. Review before redistributing.
The raw Apify metadata and credentials are excluded.

## Local inputs

Keep IDs unchanged. New raw exports remain local. Annotated
photos and predicted transcripts are unsuitable as raw inputs or gold labels.

- data/comments.csv holds 500 or more cleaned, anonymized comments.
- data/images/ holds original JPEG or PNG files with stable names such as img_002.jpg.
  Use at least ten images with three distinct objects. Confirm the original
  Beirut Heritage example fits the team's agreed topic before collecting.
- data/audio/R001.wav through R005.wav are 16 kHz mono 16-bit PCM, 30 to 300 seconds.
  Alternatively supply matching MP4 files in data/videos/ with FFmpeg on PATH.
- data/gold/transcripts/R001.txt through R005.txt hold manual UTF-8 references.
  Whether the writers saw model predictions before labeling remains unverified.
- For optional paid acquisition only, copy .env.example to .env and set APIFY_TOKEN.
  Use public content, anonymize usernames and keep secrets and raw files local.
  Review saved outputs before committing.

## Command line

From the repository root run the input check first.

~~~powershell
.\.venv\Scripts\python.exe run_pipeline.py --task validate
~~~

Replace validate with one of the following tasks. Model runs can download
weights on first use and update the corresponding outputs. Only explicit collection tasks call Apify and may incur charges. The input check reports missing files with exit code 1.

| Task | Behavior |
|---|---|
| audit | Check saved Project 1 results offline |
| restore-images | Verify or restore the published image set from Git history |
| compare-vision | Run both YOLO models on all 74 originals |
| compare-speech | Reconstruct and score the locally available Gemma checkpoint against Whisper |
| collect-comments | Downloads a new raw comments JSON via Apify |
| prepare-comments | Cleans one local JSON file specified with --raw |
| text-report | Rebuilds the chart and rankings from saved results. Add --samples for a reproducible spot check. |
| collect-reels | Refreshes reel metadata and downloads missing selected videos |
| collect-images | Requires --page followed by a public Instagram URL and an empty image folder |
| segment | Project 3. Splits the five WAV files into verified 30-second chunks |
| gemma | Project 3. Runs experimental transcription after segment |
| vision | Writes outputs/image_objects.json and outputs/annotated/. Check the JSON for current filenames. Older annotations are retained. |
| speech | Writes five UTF-8 files and transcripts.csv under outputs/transcripts/. Uses CPU or CUDA. |
| evaluate | Scores Whisper against full gold tracks and updates outputs/tables/evaluation_metrics.csv. Also refreshes the corpus summary and aligned error spans. |
| text | Runs sentiment and NER on data/comments.csv and generates the three outputs |
| all | Runs text, vision and speech in order. |

## Reproducibility and Project 3

The December 27 local speech run used Whisper large-v3 with Arabic forced
and seed 42. Corpus WER was 45.39% and CER was 17.47% over five recordings.
The earlier Colab run reported 45.15% and 17.26% respectively. The evaluate
task regenerates both evaluation_metrics.csv and whisper_overall.csv.
environment.json describes the earlier environment. For the direct dependency
versions installed during the local audit, see report/environment.txt.
The audit did not test installation on a clean machine.

Freeze sample IDs for both pipelines. Independently double-label at least
150 comments, label the objects and attributes in the ten comparison images,
and transcribe at least the first minute of each track before viewing predictions.
Compare identical time intervals. The experimental Gemma runner needs CUDA
and model access. It reads prompts/audio_prompt_v2.txt and resumes from
outputs/gemma/segment_predictions.jsonl. Use a fresh output file if the dataset,
model or prompt changes.

After GPU inference, copy the checkpoint to the same path locally. Run
`python run_pipeline.py --task compare-speech` with the matching manifest,
original WAVs, gold references and Project 1 Whisper outputs. No GPU is needed
for this step. Missing or failed segments stop scoring. Resume with
`--task gemma` on the GPU and repeat the comparison. The latest successful
record per segment is used, including empty transcriptions for silence.

Find the five reconstructed files in `outputs/gemma/transcripts/` and the
normalized WER and CER in `outputs/gemma/per_track.csv` and
`outputs/gemma/comparison.csv`. This ignored folder also contains the evaluator
inputs, including a copy of the references. Gemma time sums successful
segment timings only. Failed attempts and model loading are excluded.
Failure rate describes final recordings only. Compare hardware separately.
The command also refreshes [the speech chart](outputs/figures/speech_comparison.png).
See the [speech report](report/speech_comparison.md) for five examples.

### Reproduce the GPU run

For a new run, build a private archive from the repository root using PowerShell.

```powershell
git archive --format=zip --output=GemmaAudio.zip HEAD run_pipeline.py src/__init__.py src/llm src/speech prompts/audio_prompt_v2.txt data/audio
```

Open [the clean Colab notebook](notebooks/PLDS_Gemma_Experiment.ipynb) with
a GPU runtime. Select a new Drive folder in the setup cell if a previous
experiment already exists. Upload the ZIP when prompted. The pilot and
batch share one model and checkpoint. Download both result files before
disconnecting. Keep the original Colab notebook for historical evidence.

AI assistance was used during text pipeline development, repository integration and offline testing. Record
assistance and individual contributions in the final report.
