# Project 1 submission review | 27 December 2026

The team confirmed the division of work, instructor access to the Notion workspace and suitability of Beirut Heritage as the image source. Student IDs remain private. Run the validate and audit tasks after changing any dataset.

| Rubric item | Review evidence |
|---|---|
| Acquisition, 15% | Eight comment sources, 74 original images and five full recordings. The Notion image log records 20 December 2026. Actual actor charges were unavailable. |
| Text, 15% | 550 aligned IDs, verified rankings, chart and a seeded review of 15 comments. See C0224 and C0096 in the report. One possible phone number was masked after inference. |
| Images, 15% | Visually inspected all 16 annotations. Recomputed color, size and position from the original crops for all 48 boxes. The tram and glass examples illustrate category ambiguity. |
| Speech, 10% | All five WAVs pass format checks. Recomputed corpus and individual errors and refreshed word alignments. The Notion method describes manual transcription. Prediction exposure and dates remain unverified. |
| Code, 20% | CLI, classes, dependency snapshot, logs, saved results and offline audit. The individual model runs were verified from their outputs. A fresh install and continuous all-task run remain untested. |
| Team, 10% | Zeinab handled comments, Reem images and Fatima audio. Instructor access was confirmed by the team. Git history shows Fatima and Rim accounts. A commit under Zeinab's name could not be verified. |
| Report and presentation, 15% | Eight-page report, presentation and timed demonstration plan. Rehearsal is a team task. |

## Live demo and presentation plan

| Minutes | Speaker | Demonstration |
|---|---|---|
| 0-2 | Fatima | Explain the question, actors and input checks. Run python run_pipeline.py --task validate. |
| 2-6 | Zeinab | Show the cleaning counts, sentiment chart and a reviewed entity example. Explain confidence versus accuracy. |
| 6-10 | Reem | Show two annotated images and the paired comparison. Explain why more cars may still mean only one category. |
| 10-14 | Fatima | Play a short reviewed sample. Run python run_pipeline.py --task audit. Explain the R003 and R004 differences. |
| 14-15 | Team | Summarize limitations and the independent evaluation plan. Allow five further minutes for questions. |

## Before the oral exam

- Rehearse the 15-minute demo and reserve five minutes for questions. Use the saved outputs for slow inference.
- Reconcile Zeinab's Git attribution with her own work. Record actual Apify billing from the account dashboard if available. Never infer charges from an actor limit.
- Keep identifiers off slides. The shared project includes voices, photos and entity names. Check access before distributing it further.
- For Project 3, verify annotation independence or use unseen samples and independent readers. Prepare 150 double-labelled comments, ten independently chosen images and five transcript references covering matched intervals.
