# Pipeline Lab

An interactive local interface for the Instagram analysis project. The right panel shows the Python function, file, line numbers and lines reached during a run. Use **Hide code** for a larger results area.

## Start on Windows

From the repository root, use Python 3.12 or 3.13. The live code view uses Python 3.12's monitoring API.

~~~powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r demo/requirements.txt
.\.venv\Scripts\python.exe demo/app.py
~~~

After setup, double-click **Start Demo.cmd** in this folder. Keep the terminal open. If the browser does not open, copy the printed localhost address. Press Ctrl+C in the terminal to exit. Use one browser tab and one server instance per checkout.

## Walkthrough without external requests

1. **Inputs** checks the dataset, predictions, boxes and speech scores.
2. **Text** rebuilds the chart and verifies all four entity rankings. The 800-row cleaning totals are documented in the report. The original raw export stays private. Try [the example workbook](comments.xlsx) to inspect exclusions. Use the first worksheet with a comment or text column and optional likes and id columns.
3. **Vision** recomputes colors from the saved boxes. The project filter keeps the best box per category and at most three categories. All mode shows the individual instances after detector suppression.
4. **Speech** recomputes WER and CER. Open a recording and select start and end in seconds to listen to a section.
5. **Comparison** shows [the saved metrics](../outputs/gemma/comparison.csv). Rescoring requires the matching local manifest and Gemma checkpoint described in the [main README](../README.md).
6. **Instagram** identifies a link type locally. The offline profile example teaches the filtering rules using illustrative metadata.

## Optional services

- Fresh inference requires locally cached model weights. The demo starts Transformers in offline mode. The CLI can populate caches when running the corresponding tasks with network access in a separate working copy. YOLO requires yolo11m.pt in the repository root. Large models need substantial RAM.
- Install FFmpeg on PATH for audio or video uploads. Use the Colab option to download a WAV and its matching notebook. Upload the notebook to Colab and use a GPU runtime. Run its first cell and provide the WAV. Bring the downloaded JSON back to the same recording. Only upload audio you have permission to process. An optional local PLDS_COLAB_URL in the root .env can point to a personal Lebanese Transcriber Drive notebook with edited.txt export.
- A local transcription can run alongside one other service. Stop cancels local work. End cloud jobs in Colab. Activity records local launches, requests, runtime, browser latency and optional reviews. Export a CSV from Activity. Timings include startup and differ from the reported inference metrics.
- Public Instagram collection requires APIFY_TOKEN in a private root .env and confirmation per request. The demo requests a maximum charge of USD 0.10 or the lower configured cap. Check billing before repeating. Local cancellation may leave an external run active. Profile ranking uses known comment counts among up to 10 returned posts. The comment service requests up to 50 rows.

## Privacy

Keep the server on localhost. Uploads, temporary transcripts, Excel imports and usage records stay in the ignored demo/sandbox directory. Review on-screen comments and entities for identifiers before sharing. Never commit your .env, runtime data or private model caches.
