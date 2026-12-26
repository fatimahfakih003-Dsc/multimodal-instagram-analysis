# Project 1 submission review | 27 December 2026

The checks below apply to the local integration branch. Re-run the validate and audit tasks after changing any dataset. Preserve the current results before running all three models again.

| Rubric item | Evidence | Remaining review |
|---|---|---|
| Acquisition, 15% | Python Apify actors, 550 comments, 74 originals, five WAVs | Confirm the approved topic includes the image source. Add dates, actor runs and actual charges to Notion. |
| Text, 15% | Inputs aligned with 550 outputs, valid labels and scores, top-ten lists and chart | Check dialect examples and redact contact details before sharing. |
| Images, 15% | 16 annotated photos, 48 objects, three attributes each, dynamic classes | Visually verify boxes, colors, sizes and positions. |
| Speech, 10% | Five recordings pass format and duration checks. Saved scores reproduced from references. | Record who prepared the references and when. Refresh qualitative examples. |
| Code and reproducibility, 20% | CLI, classes, validation, logging, dependency snapshot | Some helper methods still lack annotations and docstrings. Verify a clean installation and end-to-end execution. |
| Teamwork, 10% | Reem and Fatima appear in local Git history | Check Zeinab's contributions and attribution. Each member should commit their own work. Verify shared Notion access and meeting records. |
| Report and presentation, 15% | Draft, charts and demo plan | Add course details and IDs, documented costs and verified examples. Format and check the required 8-15 pages. Rehearse together. |

## Live demo and presentation plan

| Minutes | Speaker | Demonstration |
|---|---|---|
| 0-2 | Fatima | Explain the question, actors and input checks. Run python run_pipeline.py --task validate. |
| 2-6 | Zeinab | Show the cleaning counts, sentiment chart and a reviewed entity example. Explain confidence versus accuracy. |
| 6-10 | Reem | Show two annotated images and the paired comparison. Explain why more cars may still mean only one category. |
| 10-14 | Fatima | Play a short reviewed sample. Run python run_pipeline.py --task audit. Explain the R003 and R004 differences. |
| 14-15 | Team | Summarize limitations and the independent evaluation plan. Allow five further minutes for questions. |

## Release checklist

- Keep raw data, user IDs, potential contact numbers, entity names and credentials off public slides. Share reviewed data and detailed outputs through the agreed private submission channel.
- Verify gold-label independence. For Project 3, prepare 150 double-labelled comments, ten independently selected images and five reference transcripts with matching evaluation intervals. Keep prediction files hidden from annotators.
- Review the pull request before merging. Tag the verified merged commit project1-v1.0 and create the comparison branch from that commit.
