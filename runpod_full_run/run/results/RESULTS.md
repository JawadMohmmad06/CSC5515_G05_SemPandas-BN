# SemPandas-BN: results

All numbers are **execution accuracy (%)**: the code's output equals the gold output (dtype, row order unless required, and 0.1% float tolerance normalized).
Base and teacher systems: mean ± SD over 3 sampling seeds (temperature 0.2). Fine-tuned system: mean ± SD over 3 QLoRA training seeds (run k = adapter k, sampling seed k). Retrieval is deterministic (1 run). 95% CI = item bootstrap.

> **Headline = the `human` split** (written by the author, never used for training; second-annotator agreement reported separately). The synthetic splits were labelled by the teacher, which favours the fine-tuned student, so they are secondary.

## Split: human (SemPandas-BN-Human, written by the author: HEADLINE)

| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |
|---|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 307 | 9.8 | 9.8 | 9.8 | 9.8 | 6.2–13.4 | 82.1 | 1.00 |
| Baseline A: base 3B zero-shot | 307 | 25.2 ± 0.8 | 25.3 ± 0.7 | 25.3 ± 0.7 | 25.3 ± 0.7 | 21.1–30.1 | 92.2 ± 0.9 | 1.24 |
| Baseline A: base 3B few-shot | 307 | 32.8 ± 0.8 | 33.0 ± 0.7 | 33.0 ± 0.7 | 33.0 ± 0.7 | 27.9–38.0 | 95.1 ± 0.3 | 1.15 |
| Main: QLoRA fine-tuned 3B | 307 | 61.5 ± 0.4 | 61.6 ± 0.3 | 61.6 ± 0.3 | 61.6 ± 0.3 | 56.0–66.8 | 97.7 ± 0.3 | 1.07 |
| Baseline B: teacher Qwen3.8-27B zero-shot | 307 | 79.0 ± 1.0 | 79.2 ± 1.1 | 79.2 ± 1.1 | 79.2 ± 1.1 | 74.8–83.7 | 100.0 ± 0.0 | 1.00 |

**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**

| Comparison | n | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Main: QLoRA fine-tuned 3B − Baseline A: base 3B zero-shot | 307 | +36.3 | +30.9 to +41.6 | < 0.001 |
| Main: QLoRA fine-tuned 3B − Baseline A: base 3B few-shot | 307 | +28.6 | +23.7 to +33.6 | < 0.001 |
| Main: QLoRA fine-tuned 3B − Baseline B: teacher Qwen3.8-27B zero-shot | 307 | -17.6 | -22.3 to -13.0 | < 0.001 |
| Baseline B: teacher Qwen3.8-27B zero-shot − Baseline A: base 3B few-shot | 307 | +46.1 | +40.7 to +51.5 | < 0.001 |

**RQ2: repair loop**

| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |
|---|---|---|---|
| Baseline A: base 3B zero-shot | 78 | 1 (1%) | 72 |
| Baseline A: base 3B few-shot | 47 | 2 (4%) | 45 |
| Main: QLoRA fine-tuned 3B | 22 | 1 (5%) | 21 |
| Baseline B: teacher Qwen3.8-27B zero-shot | 1 | 1 (100%) | 0 |

**RQ3: by language form (final accuracy, after repairs)**

| System | Bangla | Banglish | Mixed |
|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 0.8 (n=124) | 18.9 (n=122) | 9.8 (n=61) |
| Baseline A: base 3B zero-shot | 34.4 ± 0.9 (n=124) | 18.6 ± 1.3 (n=122) | 20.2 ± 2.5 (n=61) |
| Baseline A: base 3B few-shot | 37.6 ± 0.5 (n=124) | 31.1 ± 0.8 (n=122) | 27.3 ± 0.9 (n=61) |
| Main: QLoRA fine-tuned 3B | 56.5 ± 1.6 (n=124) | 62.3 ± 1.4 (n=122) | 70.5 ± 1.6 (n=61) |
| Baseline B: teacher Qwen3.8-27B zero-shot | 83.9 ± 0.8 (n=124) | 70.8 ± 0.9 (n=122) | 86.3 ± 2.5 (n=61) |

**By query category (final accuracy, all seeds pooled)**

| System | date | filter | groupby | join | multi-step | pivot | string |
|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 3.1 | 0.0 | 45.5 | 3.1 | 2.6 | 7.4 | 0.0 |
| Baseline A: base 3B zero-shot | 50.0 | 45.7 | 9.1 | 11.5 | 8.5 | 8.6 | 22.2 |
| Baseline A: base 3B few-shot | 68.8 | 49.6 | 35.2 | 5.2 | 10.3 | 7.4 | 26.9 |
| Main: QLoRA fine-tuned 3B | 82.3 | 57.0 | 73.9 | 62.5 | 45.3 | 44.4 | 64.8 |
| Baseline B: teacher Qwen3.8-27B zero-shot | 89.6 | 86.0 | 74.5 | 88.5 | 65.0 | 56.8 | 84.3 |

## Split: test_unseen (synthetic, unseen domains: secondary)

| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |
|---|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 248 | 12.5 | 12.5 | 12.5 | 12.5 | 8.1–16.5 | 96.8 | 1.00 |
| Baseline A: base 3B zero-shot | 248 | 65.6 ± 0.5 | 66.3 ± 0.2 | 66.3 ± 0.2 | 66.3 ± 0.2 | 60.8–71.8 | 95.2 ± 0.7 | 1.15 |
| Baseline A: base 3B few-shot | 248 | 70.0 ± 1.0 | 70.4 ± 1.0 | 70.4 ± 1.0 | 70.4 ± 1.0 | 64.9–75.8 | 96.1 ± 0.6 | 1.12 |
| Main: QLoRA fine-tuned 3B | 248 | 87.8 ± 1.2 | 87.8 ± 1.2 | 87.8 ± 1.2 | 87.8 ± 1.2 | 84.0–91.5 | 98.1 ± 0.5 | 1.06 |

**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**

| Comparison | n | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Main: QLoRA fine-tuned 3B − Baseline A: base 3B zero-shot | 248 | +21.5 | +16.1 to +27.0 | < 0.001 |
| Main: QLoRA fine-tuned 3B − Baseline A: base 3B few-shot | 248 | +17.3 | +12.0 to +22.7 | < 0.001 |

**RQ2: repair loop**

| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |
|---|---|---|---|
| Baseline A: base 3B zero-shot | 42 | 5 (12%) | 36 |
| Baseline A: base 3B few-shot | 32 | 3 (9%) | 29 |
| Main: QLoRA fine-tuned 3B | 15 | 0 (0%) | 14 |

**RQ3: by language form (final accuracy, after repairs)**

| System | Bangla | Banglish | Mixed |
|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 15.0 (n=80) | 10.5 (n=133) | 14.3 (n=35) |
| Baseline A: base 3B zero-shot | 73.3 ± 0.7 (n=80) | 65.7 ± 0.4 (n=133) | 52.4 ± 1.6 (n=35) |
| Baseline A: base 3B few-shot | 78.8 ± 0.0 (n=80) | 69.7 ± 3.1 (n=133) | 54.3 ± 4.9 (n=35) |
| Main: QLoRA fine-tuned 3B | 86.2 ± 3.3 (n=80) | 90.0 ± 0.4 (n=133) | 82.9 ± 0.0 (n=35) |

**By query category (final accuracy, all seeds pooled)**

| System | date | filter | groupby | join | multi-step | pivot | string |
|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 18.9 | 4.2 | 25.5 | 11.8 | 3.7 | 15.4 | 11.1 |
| Baseline A: base 3B zero-shot | 67.6 | 80.3 | 66.0 | 27.5 | 38.3 | 53.8 | 81.5 |
| Baseline A: base 3B few-shot | 64.0 | 80.8 | 81.6 | 33.3 | 50.6 | 53.8 | 80.6 |
| Main: QLoRA fine-tuned 3B | 82.0 | 95.3 | 92.9 | 78.4 | 72.8 | 82.1 | 89.8 |

## Split: test_seen (synthetic, seen domains: secondary)

| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |
|---|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 81 | 12.3 | 12.3 | 12.3 | 12.3 | 4.9–19.8 | 82.7 | 1.00 |
| Baseline A: base 3B zero-shot | 81 | 57.2 ± 0.7 | 57.2 ± 0.7 | 57.2 ± 0.7 | 57.2 ± 0.7 | 46.5–66.7 | 92.6 ± 1.2 | 1.22 |
| Baseline A: base 3B few-shot | 81 | 65.8 ± 1.4 | 67.9 ± 1.2 | 67.9 ± 1.2 | 67.9 ± 1.2 | 57.6–77.0 | 95.9 ± 0.7 | 1.14 |
| Main: QLoRA fine-tuned 3B | 81 | 86.8 ± 1.4 | 87.7 ± 1.2 | 87.7 ± 1.2 | 87.7 ± 1.2 | 80.7–93.4 | 100.0 ± 0.0 | 1.01 |

**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**

| Comparison | n | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Main: QLoRA fine-tuned 3B − Baseline A: base 3B zero-shot | 81 | +30.5 | +19.8 to +41.2 | < 0.001 |
| Main: QLoRA fine-tuned 3B − Baseline A: base 3B few-shot | 81 | +19.8 | +10.3 to +29.6 | < 0.001 |

**RQ2: repair loop**

| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |
|---|---|---|---|
| Baseline A: base 3B zero-shot | 18 | 0 (0%) | 18 |
| Baseline A: base 3B few-shot | 15 | 5 (33%) | 10 |
| Main: QLoRA fine-tuned 3B | 2 | 2 (100%) | 0 |

**RQ3: by language form (final accuracy, after repairs)**

| System | Bangla | Banglish | Mixed |
|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 22.2 (n=18) | 10.7 (n=56) | 0.0 (n=7) |
| Baseline A: base 3B zero-shot | 42.6 ± 3.2 (n=18) | 61.9 ± 2.1 (n=56) | 57.1 ± 0.0 (n=7) |
| Baseline A: base 3B few-shot | 72.2 ± 0.0 (n=18) | 64.9 ± 2.1 (n=56) | 81.0 ± 8.2 (n=7) |
| Main: QLoRA fine-tuned 3B | 88.9 ± 0.0 (n=18) | 88.7 ± 2.1 (n=56) | 76.2 ± 8.2 (n=7) |

**By query category (final accuracy, all seeds pooled)**

| System | date | filter | groupby | join | multi-step | pivot | string |
|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 0.0 | 5.3 | 18.8 | 0.0 | 12.5 | 12.5 | 33.3 |
| Baseline A: base 3B zero-shot | 36.1 | 93.0 | 39.6 | 55.6 | 25.0 | 58.3 | 66.7 |
| Baseline A: base 3B few-shot | 50.0 | 100.0 | 70.8 | 72.2 | 33.3 | 58.3 | 58.3 |
| Main: QLoRA fine-tuned 3B | 66.7 | 89.5 | 97.9 | 66.7 | 91.7 | 100.0 | 91.7 |

![human](fig_human.png)
![test_unseen](fig_test_unseen.png)
![test_seen](fig_test_seen.png)
![training loss](fig_training_loss.png)
## DS-1000 pandas regression check (English, general pandas; greedy pass@1)

291 pandas problems; 47 excluded because the dataset's own reference solution fails on this pandas version (same items excluded for every system).

| System | n | pass@1 | vs base (paired bootstrap) |
|---|---|---|---|
| base | 244 | 23.8 |  |
| ft_seed1 | 244 | 20.9 | -2.9 points (95% CI -6.1 to +0.4, p=0.104) |
| ft_seed2 | 244 | 20.9 | -2.9 points (95% CI -6.6 to +0.4, p=0.121) |
| ft_seed3 | 244 | 22.1 | -1.6 points (95% CI -4.9 to +1.6, p=0.376) |

A clear drop for the fine-tuned adapters would mean the Bangla training hurt general pandas skill.

## Multi-model execution voting

See `vote/VOTE_RESULTS.md` (includes the human split).
