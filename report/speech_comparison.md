# Whisper and Gemma on Lebanese Arabic speech

**Gemma made 24 fewer word errors across five recordings.** Its word error rate was lower on four recordings, but one recording, R004, accounts for the overall advantage. The two systems also differed in how reliably they preserved dialect and followed formatting instructions.

## Results

| System | Word edits | WER | CER | Recorded time |
|---|---:|---:|---:|---:|
| Whisper large-v3 | 379 | 45.39% | 17.47% | 1,870.65 s |
| Gemma 4 E2B IT | 355 | 42.51% | 14.83% | 133.83 s |

![Word and character error rates by recording and across the corpus](../outputs/figures/speech_comparison.png)

**R004 drove the difference.** Whisper made 125 word edits and Gemma made 98. Gemma had 17 fewer substitutions and 12 fewer insertions, with two more deletions. Across the other four recordings, Whisper made 254 edits and Gemma made 257.

**R003 favored Whisper.** Gemma made 68 edits against Whisper's 56. Gemma had seven more deletions and six more substitutions, offset by one fewer insertion. These counts describe where the scores diverge. They cannot establish an acoustic cause.

## Five examples from the normalized transcripts

| Track | Reference | Whisper | Gemma | Interpretation |
|---|---|---|---|---|
| R001 | كنت ناطر هيدي | كنت انتظر هذه | كنت ناطر هيدي | Gemma retains the dialect. Whisper uses a more formal equivalent. |
| R002 | لا تقترب لا تلمس | لا تقترب لا تلمس | لا تخطرب لا تلميص | Whisper preserves both verbs in the warning. |
| R003 | بلشت بالتعزيل | بلشت بالتعزيل | بلشت بالتعزيز | Gemma changes the word for clearing out to one meaning reinforcement. |
| R004 | بزيد حجار | بزيادة حشار | بزيد حجار | Gemma preserves the reference to adding stones. |
| R005 | محاولة تعمير بيت | محاولة تعمير بيت | محاوله تعمير بيت | A spelling difference counts as an error even when the meaning survives. |

## Method and limitations

Both systems covered the same 517.79 seconds of audio. We joined 20 non-overlapping Gemma segments of up to 30 seconds in chronological order and scored the five full tracks against the same manual references. We normalized Arabic diacritics, elongation, alif variants, punctuation and whitespace. Corpus rates use pooled edits and reference lengths, including 835 words. The examples above illustrate selected differences rather than their frequency.

Gemma ran in FP16 on a Colab Tesla T4 with greedy decoding. Its saved segment times exclude model loading and unsuccessful attempts. Whisper ran separately. Hardware, segmentation and timing procedures differed, so these timings cannot establish an intrinsic speed advantage.

**Output reliability.** Four of 20 responses were strict JSON. Two needed Markdown fences removed and 14 contained plain Arabic. The parser recovered all 20 with no empty transcripts. The 0% final recording failure rate coexists with 80% raw format noncompliance. The retained responses used 18,166 input tokens and 1,528 output tokens.

**Recommendation.** Use Gemma for a first draft on similar material with format checks and human review. Check warnings and dialect-sensitive wording against the audio. Both word error rates exceed 40%. The sample is small, and we could not verify whether reference writers saw predictions before labeling. Treat this as an exploratory comparison.
