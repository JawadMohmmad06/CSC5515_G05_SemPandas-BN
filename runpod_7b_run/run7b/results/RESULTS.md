# SemPandas-BN: results

All numbers are **execution accuracy (%)**: the code's output equals the gold output (dtype, row order unless required, and 0.1% float tolerance normalized).
Base and teacher systems: mean ± SD over 3 sampling seeds (temperature 0.2). Fine-tuned system: 1 adapter, 3 sampling seeds. Retrieval is deterministic (1 run). 95% CI = item bootstrap.

> **Headline = the `human` split** (written by the author, never used for training; second-annotator agreement reported separately). The synthetic splits were labelled by the teacher, which favours the fine-tuned student, so they are secondary.

## Split: human (SemPandas-BN-Human, written by the author: HEADLINE)

| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |
|---|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 307 | 9.8 | 9.8 | 9.8 | 9.8 | 6.2–13.4 | 82.1 | 1.00 |
| Baseline A: base 7B zero-shot | 307 | 46.4 ± 0.5 | 47.7 ± 0.8 | 47.7 ± 0.8 | 47.7 ± 0.8 | 42.1–53.2 | 94.5 ± 0.6 | 1.20 |
| Baseline A: base 7B few-shot | 307 | 55.5 ± 0.5 | 55.8 ± 0.5 | 55.8 ± 0.5 | 55.8 ± 0.5 | 50.2–61.1 | 96.6 ± 0.4 | 1.12 |
| Main: QLoRA fine-tuned 7B | 307 | 72.6 ± 1.1 | 72.6 ± 1.1 | 72.6 ± 1.1 | 72.6 ± 1.1 | 67.6–77.1 | 98.8 ± 0.2 | 1.04 |
| Baseline B: teacher Qwen3.8-27B zero-shot | 307 | 79.0 ± 1.0 | 79.2 ± 1.1 | 79.2 ± 1.1 | 79.2 ± 1.1 | 74.8–83.7 | 100.0 ± 0.0 | 1.00 |

**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**

| Comparison | n | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Main: QLoRA fine-tuned 7B − Baseline A: base 7B zero-shot | 307 | +25.0 | +20.2 to +30.0 | < 0.001 |
| Main: QLoRA fine-tuned 7B − Baseline A: base 7B few-shot | 307 | +16.8 | +12.2 to +21.6 | < 0.001 |
| Main: QLoRA fine-tuned 7B − Baseline B: teacher Qwen3.8-27B zero-shot | 307 | -6.5 | -10.6 to -2.4 | 0.002 |
| Baseline B: teacher Qwen3.8-27B zero-shot − Baseline A: base 7B few-shot | 307 | +23.3 | +18.2 to +28.7 | < 0.001 |

**RQ2: repair loop**

| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |
|---|---|---|---|
| Baseline A: base 7B zero-shot | 79 | 12 (15%) | 51 |
| Baseline A: base 7B few-shot | 41 | 3 (7%) | 31 |
| Main: QLoRA fine-tuned 7B | 11 | 0 (0%) | 11 |
| Baseline B: teacher Qwen3.8-27B zero-shot | 1 | 1 (100%) | 0 |

**RQ3: by language form (final accuracy, after repairs)**

| System | Bangla | Banglish | Mixed |
|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 0.8 (n=124) | 18.9 (n=122) | 9.8 (n=61) |
| Baseline A: base 7B zero-shot | 56.5 ± 0.0 (n=124) | 35.2 ± 1.6 (n=122) | 54.6 ± 0.9 (n=61) |
| Baseline A: base 7B few-shot | 57.3 ± 0.8 (n=124) | 54.1 ± 1.6 (n=122) | 56.3 ± 1.9 (n=61) |
| Main: QLoRA fine-tuned 7B | 71.8 ± 1.6 (n=124) | 72.4 ± 1.7 (n=122) | 74.9 ± 0.9 (n=61) |
| Baseline B: teacher Qwen3.8-27B zero-shot | 83.9 ± 0.8 (n=124) | 70.8 ± 0.9 (n=122) | 86.3 ± 2.5 (n=61) |

**By query category (final accuracy, all seeds pooled)**

| System | date | filter | groupby | join | multi-step | pivot | string |
|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 3.1 | 0.0 | 45.5 | 3.1 | 2.6 | 7.4 | 0.0 |
| Baseline A: base 7B zero-shot | 75.0 | 70.2 | 34.5 | 21.9 | 14.5 | 35.8 | 57.4 |
| Baseline A: base 7B few-shot | 85.4 | 69.0 | 64.8 | 22.9 | 25.6 | 49.4 | 50.9 |
| Main: QLoRA fine-tuned 7B | 81.2 | 74.0 | 77.6 | 69.8 | 65.8 | 63.0 | 71.3 |
| Baseline B: teacher Qwen3.8-27B zero-shot | 89.6 | 86.0 | 74.5 | 88.5 | 65.0 | 56.8 | 84.3 |

## Split: test_unseen (synthetic, unseen domains: secondary)

| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |
|---|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 248 | 12.5 | 12.5 | 12.5 | 12.5 | 8.1–16.5 | 96.8 | 1.00 |
| Baseline A: base 7B zero-shot | 248 | 69.2 ± 0.2 | 70.6 ± 0.4 | 70.6 ± 0.4 | 70.6 ± 0.4 | 64.9–76.1 | 97.8 ± 0.5 | 1.09 |
| Baseline A: base 7B few-shot | 248 | 74.9 ± 0.5 | 75.5 ± 0.2 | 75.5 ± 0.2 | 75.5 ± 0.2 | 69.8–80.5 | 98.9 ± 0.2 | 1.05 |
| Main: QLoRA fine-tuned 7B | 248 | 92.6 ± 0.6 | 92.9 ± 0.6 | 92.9 ± 0.6 | 92.9 ± 0.6 | 89.5–95.8 | 99.5 ± 0.2 | 1.02 |

**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**

| Comparison | n | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Main: QLoRA fine-tuned 7B − Baseline A: base 7B zero-shot | 248 | +22.3 | +16.9 to +27.8 | < 0.001 |
| Main: QLoRA fine-tuned 7B − Baseline A: base 7B few-shot | 248 | +17.3 | +12.4 to +22.4 | < 0.001 |

**RQ2: repair loop**

| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |
|---|---|---|---|
| Baseline A: base 7B zero-shot | 32 | 10 (31%) | 16 |
| Baseline A: base 7B few-shot | 18 | 5 (28%) | 8 |
| Main: QLoRA fine-tuned 7B | 6 | 2 (33%) | 4 |

**RQ3: by language form (final accuracy, after repairs)**

| System | Bangla | Banglish | Mixed |
|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 15.0 (n=80) | 10.5 (n=133) | 14.3 (n=35) |
| Baseline A: base 7B zero-shot | 73.8 ± 1.3 (n=80) | 68.2 ± 1.1 (n=133) | 72.4 ± 3.3 (n=35) |
| Baseline A: base 7B few-shot | 79.2 ± 0.7 (n=80) | 76.2 ± 1.1 (n=133) | 64.8 ± 1.6 (n=35) |
| Main: QLoRA fine-tuned 7B | 90.0 ± 1.3 (n=80) | 95.0 ± 0.4 (n=133) | 91.4 ± 0.0 (n=35) |

**By query category (final accuracy, all seeds pooled)**

| System | date | filter | groupby | join | multi-step | pivot | string |
|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 18.9 | 4.2 | 25.5 | 11.8 | 3.7 | 15.4 | 11.1 |
| Baseline A: base 7B zero-shot | 71.2 | 81.2 | 78.7 | 37.3 | 43.2 | 87.2 | 68.5 |
| Baseline A: base 7B few-shot | 75.7 | 91.1 | 85.8 | 25.5 | 51.9 | 92.3 | 66.7 |
| Main: QLoRA fine-tuned 7B | 86.5 | 94.8 | 97.9 | 92.2 | 81.5 | 100.0 | 95.4 |

## Split: test_seen (synthetic, seen domains: secondary)

| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |
|---|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 81 | 12.3 | 12.3 | 12.3 | 12.3 | 4.9–19.8 | 82.7 | 1.00 |
| Baseline A: base 7B zero-shot | 81 | 58.4 ± 3.1 | 58.4 ± 3.1 | 58.4 ± 3.1 | 58.4 ± 3.1 | 48.1–68.3 | 93.8 ± 1.2 | 1.19 |
| Baseline A: base 7B few-shot | 81 | 73.3 ± 1.4 | 73.3 ± 1.4 | 74.1 ± 1.2 | 74.1 ± 1.2 | 64.6–82.7 | 100.0 ± 0.0 | 1.03 |
| Main: QLoRA fine-tuned 7B | 81 | 87.7 ± 1.2 | 87.7 ± 1.2 | 87.7 ± 1.2 | 87.7 ± 1.2 | 80.2–94.2 | 100.0 ± 0.0 | 1.00 |

**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**

| Comparison | n | Difference (points) | 95% CI | p (two-sided) |
|---|---|---|---|---|
| Main: QLoRA fine-tuned 7B − Baseline A: base 7B zero-shot | 81 | +29.2 | +18.5 to +40.3 | < 0.001 |
| Main: QLoRA fine-tuned 7B − Baseline A: base 7B few-shot | 81 | +13.6 | +3.3 to +23.9 | 0.008 |

**RQ2: repair loop**

| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |
|---|---|---|---|
| Baseline A: base 7B zero-shot | 15 | 0 (0%) | 15 |
| Baseline A: base 7B few-shot | 5 | 2 (40%) | 0 |
| Main: QLoRA fine-tuned 7B | 0 | 0 (0%) | 0 |

**RQ3: by language form (final accuracy, after repairs)**

| System | Bangla | Banglish | Mixed |
|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 22.2 (n=18) | 10.7 (n=56) | 0.0 (n=7) |
| Baseline A: base 7B zero-shot | 53.7 ± 3.2 (n=18) | 60.7 ± 3.1 (n=56) | 52.4 ± 8.2 (n=7) |
| Baseline A: base 7B few-shot | 77.8 ± 0.0 (n=18) | 73.2 ± 1.8 (n=56) | 71.4 ± 0.0 (n=7) |
| Main: QLoRA fine-tuned 7B | 88.9 ± 0.0 (n=18) | 87.5 ± 1.8 (n=56) | 85.7 ± 0.0 (n=7) |

**By query category (final accuracy, all seeds pooled)**

| System | date | filter | groupby | join | multi-step | pivot | string |
|---|---|---|---|---|---|---|---|
| Baseline 0: TF-IDF retrieval (non-LLM) | 0.0 | 5.3 | 18.8 | 0.0 | 12.5 | 12.5 | 33.3 |
| Baseline A: base 7B zero-shot | 41.7 | 93.0 | 43.8 | 55.6 | 25.0 | 62.5 | 61.1 |
| Baseline A: base 7B few-shot | 50.0 | 100.0 | 87.5 | 83.3 | 25.0 | 54.2 | 80.6 |
| Main: QLoRA fine-tuned 7B | 66.7 | 89.5 | 100.0 | 72.2 | 83.3 | 100.0 | 91.7 |

![human](fig_human.png)
![test_unseen](fig_test_unseen.png)
![test_seen](fig_test_seen.png)
![training loss](fig_training_loss.png)
## DS-1000 pandas regression check (English, general pandas; greedy pass@1)

291 pandas problems; 47 excluded because the dataset's own reference solution fails on this pandas version (same items excluded for every system).

| System | n | pass@1 | vs base (paired bootstrap) |
|---|---|---|---|
| base | 244 | 33.2 |  |
| ft_seed1 | 244 | 34.0 | +0.8 points (95% CI -3.3 to +4.9, p=0.766) |

A clear drop for the fine-tuned adapters would mean the Bangla training hurt general pandas skill.
