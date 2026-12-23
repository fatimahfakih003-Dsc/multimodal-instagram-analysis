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
| Member B | Image processing, YOLO and object detection |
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

## Dataset

- Six Instagram reels.
- Five selected Lebanese Arabic audio recordings.
- Total audio duration: 517.79 seconds.
- Text and image datasets under preparation.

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
