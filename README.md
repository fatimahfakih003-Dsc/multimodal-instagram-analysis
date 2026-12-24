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

The selected platform is Instagram, focusing on Lebanese
Arabic vlogs documenting local life and experiences
in South Lebanon.

## Team Responsibilities

| Member | Responsibilities |
|--------|------------------|
| Member A | Comment collection, sentiment analysis and NER |
| Rim - Member B | Image processing, YOLO and object detection |
| Fatima — Member C | Apify scraping, audio preprocessing, Whisper and speech evaluation |

## Technologies

- Python
- Google Colab
- Apify Python Client
- Pandas
- FFmpeg
- Hugging Face Transformers
- PyTorch
- Whisper large-v3
- JiWER
- VS code

## Dataset

- Six Instagram reels.
- Five selected Lebanese Arabic audio recordings.
- Total audio duration: 517.79 seconds.
- At least 10 images collected from Instagram page url.

## Speech Recognition

Audio recordings were converted to 16 kHz mono,
16-bit PCM WAV format using FFmpeg.

Whisper large-v3 was configured for Arabic transcription.

Five complete manual reference transcriptions were
prepared before model inference.

## Preliminary Speech Evaluation Results

| Metric | Result |
|--------|--------|
| Word Error Rate | 45.15% |
| Character Error Rate | 17.26% |
| Total processing time | 174.44 seconds |
| Successful transcriptions | 5/5 |

These results were calculated after applying identical
Arabic normalization rules to references and predictions.

## Data Privacy

API credentials are excluded from version control.
Only public content is used. Personal identifiers
must be anonymized before dataset publication.

## AI Assistance Declaration

ChatGPT and Claude were used to assist with project
planning, code generation, debugging, technical
explanations and documentation.

The team is responsible for reviewing, testing and
understanding the generated code and interpreting
the experimental results.

The speech reference transcriptions were prepared
manually by the student.

## Project Status

Under development. Installation instructions,
execution commands and remaining experimental
results will be added during final integration.

## Speech Pipeline — Installation and Execution

### Requirements

- Python 3.10 or higher
- FFmpeg
- GPU recommended
- Internet connection for the initial model download

### Install dependencies

Run the following command from the repository root:

```bash
python -m pip install -r requirements_member_c.txt
```

### Required input files

Place the five WAV recordings and manual reference
transcriptions in the following directories:

```text
data/
├── audio/
│   ├── R001.wav
│   ├── R002.wav
│   ├── R003.wav
│   ├── R004.wav
│   └── R005.wav
└── gold_transcripts/
    ├── R001.txt
    ├── R002.txt
    ├── R003.txt
    ├── R004.txt
    └── R005.txt
```

### Transcribe a single recording

```bash
python src/speech/run_speech.py data/audio/R001.wav
```

### Transcribe all recordings

```bash
python src/speech/batch_speech.py
```

### Evaluate speech recognition

After batch transcription, run:

```bash
python src/evaluation/run_evaluation.py
```

### Generated outputs

- outputs/batch_test/transcripts/ — Predictions and metadata.
- outputs/batch_test/tables/ — Evaluation metrics.
- logs/pipeline.log — Execution logs.

### Reproducibility

- Model: openai/whisper-large-v3
- Language: Arabic (explicitly configured)
- Random seed: 42 for the standalone pipeline
- Evaluation library: JiWER
- Experimental GPU: NVIDIA Tesla T4

The standalone evaluation reproduced the original
notebook metrics to two decimal places.

| Metric | Result |
|--------|--------|
| Overall WER | 45.15% |
| Overall CER | 17.26% |
| Standalone transcription time | 163.63 seconds |
| Successfully processed recordings | 5/5 |
