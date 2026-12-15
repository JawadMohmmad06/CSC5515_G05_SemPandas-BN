# Multi-model execution-voting agent: results

Members (sample 0 = temperature 0.2; samples 1-5 = temperature 0.7; agent with up to 3 repairs):

- **ft3b**: our QLoRA fine-tuned Qwen2.5-Coder-3B (seed-1 adapter), zero-shot `Qwen/Qwen2.5-Coder-3B-Instruct@488639f1ff`, dev accuracy weight 0.927
- **base3b**: Qwen2.5-Coder-3B-Instruct, not fine-tuned, 3-shot `Qwen/Qwen2.5-Coder-3B-Instruct@488639f1ff`, dev accuracy weight 0.760
- **coder7b**: Qwen2.5-Coder-7B-Instruct, 3-shot (Apache-2.0) `Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d3582`, dev accuracy weight 0.822
- **granite8b**: Granite-3.3-8B-instruct, 3-shot (Apache-2.0) `ibm-granite/granite-3.3-8b-instruct@51dd4bc2ad`, dev accuracy weight 0.774
- **phi4mini**: Phi-4-mini-instruct 3.8B, 3-shot (MIT) `microsoft/Phi-4-mini-instruct@cfbefacb99`, dev accuracy weight 0.502
- **qwen3_4b**: Qwen3-4B, thinking off, 3-shot (Apache-2.0) `Qwen/Qwen3-4B@1cfa9a7208`, dev accuracy weight 0.812

Abstention threshold chosen on dev (>=95% accuracy on answered items): **0.55**

## test_unseen (n=248)

| Strategy | Accuracy % | 95% CI | vs single ft3b (pts, p) | bangla | banglish | mixed |
|---|---|---|---|---|---|---|
| single:ft3b | 88.3 | 84.3–92.3 | — | 88.8 | 89.5 | 82.9 |
| single:base3b | 69.8 | 64.1–75.4 | -18.6, p=0.000 | 80.0 | 68.4 | 51.4 |
| single:coder7b | 75.4 | 69.8–80.6 | -12.9, p=0.000 | 80.0 | 75.9 | 62.9 |
| single:granite8b | 66.1 | 60.1–72.2 | -22.2, p=0.000 | 75.0 | 63.9 | 54.3 |
| single:phi4mini | 37.1 | 31.0–43.1 | -51.2, p=0.000 | 43.8 | 34.6 | 31.4 |
| single:qwen3_4b | 77.4 | 72.6–82.3 | -10.9, p=0.000 | 81.2 | 78.2 | 65.7 |
| sc6:ft3b | 89.1 | 85.1–92.7 | +0.8, p=0.522 | 86.2 | 91.7 | 85.7 |
| sc6:base3b | 70.6 | 64.9–76.2 | -17.7, p=0.000 | 78.8 | 69.9 | 54.3 |
| sc6:coder7b | 77.0 | 71.8–81.9 | -11.3, p=0.000 | 78.8 | 77.4 | 71.4 |
| sc6:granite8b | 71.0 | 65.3–76.6 | -17.3, p=0.000 | 78.8 | 69.2 | 60.0 |
| sc6:phi4mini | 41.9 | 36.3–48.0 | -46.4, p=0.000 | 48.8 | 39.1 | 37.1 |
| sc6:qwen3_4b | 79.0 | 74.2–83.9 | -9.3, p=0.002 | 82.5 | 78.9 | 71.4 |
| cross6 | 85.9 | 81.0–89.9 | -2.4, p=0.277 | 90.0 | 86.5 | 74.3 |
| cross6_w | 85.5 | 80.6–89.5 | -2.8, p=0.239 | 88.8 | 86.5 | 74.3 |
| cross5_no_ft | 77.8 | 72.6–83.1 | -10.5, p=0.000 | 85.0 | 78.2 | 60.0 |
| all36_w | 85.1 | 80.6–89.1 | -3.2, p=0.172 | 87.5 | 85.7 | 77.1 |
| oracle6 | 96.0 | 93.5–98.4 | +7.7, p=0.000 | 95.0 | 97.7 | 91.4 |

**Selective answering** (answer only the most confident x% of questions; accuracy on answered):

| Confidence from | 100% | 90% | 80% | 70% | 60% | 50% |
|---|---|---|---|---|---|---|
| cross6_w | 85.5 | 89.7 | 93.9 | 96.6 | 98.7 | 99.2 |
| sc6:ft3b | 89.1 | 92.8 | 95.5 | 94.8 | 94.6 | 95.2 |
| all36_w | 85.1 | 89.7 | 94.9 | 97.7 | 98.7 | 98.4 |

With the dev-tuned threshold 0.55, the agent answers **76.2%** of questions with **94.7%** accuracy, giving 10 wrong answers instead of 36 when it always answers.

**Error overlap**: of the questions the row model gets wrong, % that the column model also gets wrong (lower = more complementary):

| | ft3b | base3b | coder7b | granite8b | phi4mini | qwen3_4b |
|---|---|---|---|---|---|---|
| ft3b | — | 69 | 66 | 59 | 90 | 62 |
| base3b | 27 | — | 57 | 63 | 92 | 52 |
| coder7b | 31 | 70 | — | 69 | 88 | 62 |
| granite8b | 20 | 56 | 50 | — | 86 | 40 |
| phi4mini | 17 | 44 | 35 | 46 | — | 32 |
| qwen3_4b | 32 | 70 | 68 | 61 | 89 | — |

## test_seen (n=81)

| Strategy | Accuracy % | 95% CI | vs single ft3b (pts, p) | bangla | banglish | mixed |
|---|---|---|---|---|---|---|
| single:ft3b | 86.4 | 79.0–93.8 | — | 88.9 | 87.5 | 71.4 |
| single:base3b | 65.4 | 55.6–75.3 | -21.0, p=0.000 | 72.2 | 64.3 | 57.1 |
| single:coder7b | 75.3 | 66.7–85.2 | -11.1, p=0.040 | 77.8 | 75.0 | 71.4 |
| single:granite8b | 60.5 | 49.4–70.4 | -25.9, p=0.000 | 61.1 | 66.1 | 14.3 |
| single:phi4mini | 45.7 | 34.6–56.8 | -40.7, p=0.000 | 50.0 | 46.4 | 28.6 |
| single:qwen3_4b | 67.9 | 56.8–77.8 | -18.5, p=0.000 | 72.2 | 71.4 | 28.6 |
| sc6:ft3b | 86.4 | 79.0–93.8 | +0.0, p=1.000 | 88.9 | 87.5 | 71.4 |
| sc6:base3b | 69.1 | 59.3–79.0 | -17.3, p=0.003 | 72.2 | 67.9 | 71.4 |
| sc6:coder7b | 74.1 | 64.2–84.0 | -12.3, p=0.028 | 77.8 | 73.2 | 71.4 |
| sc6:granite8b | 66.7 | 55.6–76.5 | -19.8, p=0.000 | 72.2 | 71.4 | 14.3 |
| sc6:phi4mini | 44.4 | 33.3–55.6 | -42.0, p=0.000 | 50.0 | 44.6 | 28.6 |
| sc6:qwen3_4b | 67.9 | 56.8–77.8 | -18.5, p=0.000 | 72.2 | 71.4 | 28.6 |
| cross6 | 82.7 | 74.1–90.1 | -3.7, p=0.354 | 83.3 | 83.9 | 71.4 |
| cross6_w | 82.7 | 74.1–90.1 | -3.7, p=0.344 | 83.3 | 83.9 | 71.4 |
| cross5_no_ft | 74.1 | 64.2–84.0 | -12.3, p=0.027 | 72.2 | 75.0 | 71.4 |
| all36_w | 82.7 | 74.1–90.1 | -3.7, p=0.361 | 83.3 | 83.9 | 71.4 |
| oracle6 | 96.3 | 91.4–100.0 | +9.9, p=0.001 | 94.4 | 98.2 | 85.7 |

**Selective answering** (answer only the most confident x% of questions; accuracy on answered):

| Confidence from | 100% | 90% | 80% | 70% | 60% | 50% |
|---|---|---|---|---|---|---|
| cross6_w | 82.7 | 82.2 | 86.2 | 91.2 | 93.9 | 95.0 |
| sc6:ft3b | 86.4 | 91.8 | 90.8 | 93.0 | 93.9 | 97.5 |
| all36_w | 82.7 | 84.9 | 86.2 | 89.5 | 98.0 | 97.5 |

With the dev-tuned threshold 0.55, the agent answers **75.3%** of questions with **88.5%** accuracy, giving 7 wrong answers instead of 14 when it always answers.

**Error overlap**: of the questions the row model gets wrong, % that the column model also gets wrong (lower = more complementary):

| | ft3b | base3b | coder7b | granite8b | phi4mini | qwen3_4b |
|---|---|---|---|---|---|---|
| ft3b | — | 73 | 54 | 64 | 46 | 73 |
| base3b | 29 | — | 68 | 71 | 71 | 68 |
| coder7b | 30 | 95 | — | 70 | 70 | 80 |
| granite8b | 22 | 62 | 44 | — | 84 | 62 |
| phi4mini | 11 | 46 | 32 | 61 | — | 46 |
| qwen3_4b | 31 | 73 | 62 | 77 | 77 | — |

## human (n=307)

| Strategy | Accuracy % | 95% CI | vs single ft3b (pts, p) | bangla | banglish | mixed |
|---|---|---|---|---|---|---|
| single:ft3b | 61.9 | 56.4–67.4 | — | 58.1 | 63.1 | 67.2 |
| single:base3b | 32.6 | 27.7–37.8 | -29.3, p=0.000 | 37.1 | 30.3 | 27.9 |
| single:coder7b | 55.4 | 49.8–61.2 | -6.5, p=0.016 | 57.3 | 53.3 | 55.7 |
| single:granite8b | 42.7 | 37.5–48.2 | -19.2, p=0.000 | 50.0 | 37.7 | 37.7 |
| single:phi4mini | 19.9 | 15.3–24.4 | -42.0, p=0.000 | 26.6 | 14.8 | 16.4 |
| single:qwen3_4b | 44.6 | 38.8–50.2 | -17.3, p=0.000 | 50.8 | 38.5 | 44.3 |
| sc6:ft3b | 63.5 | 58.0–68.7 | +1.6, p=0.012 | 59.7 | 63.9 | 70.5 |
| sc6:base3b | 35.8 | 30.3–41.4 | -26.1, p=0.000 | 41.1 | 32.0 | 32.8 |
| sc6:coder7b | 57.0 | 51.5–62.9 | -4.9, p=0.092 | 58.1 | 54.9 | 59.0 |
| sc6:granite8b | 45.0 | 39.4–50.5 | -16.9, p=0.000 | 54.0 | 37.7 | 41.0 |
| sc6:phi4mini | 22.8 | 18.2–27.7 | -39.1, p=0.000 | 27.4 | 19.7 | 19.7 |
| sc6:qwen3_4b | 46.9 | 41.0–52.4 | -15.0, p=0.000 | 54.0 | 40.2 | 45.9 |
| cross6 | 61.6 | 56.0–67.1 | -0.3, p=0.907 | 65.3 | 54.9 | 67.2 |
| cross6_w | 61.2 | 55.7–66.4 | -0.7, p=0.793 | 64.5 | 54.9 | 67.2 |
| cross5_no_ft | 53.1 | 47.6–59.0 | -8.8, p=0.002 | 59.7 | 46.7 | 52.5 |
| all36_w | 64.2 | 59.0–69.4 | +2.3, p=0.331 | 68.5 | 56.6 | 70.5 |
| oracle6 | 73.6 | 68.7–78.5 | +11.7, p=0.000 | 75.8 | 69.7 | 77.0 |

**Selective answering** (answer only the most confident x% of questions; accuracy on answered):

| Confidence from | 100% | 90% | 80% | 70% | 60% | 50% |
|---|---|---|---|---|---|---|
| cross6_w | 61.2 | 65.2 | 71.5 | 72.1 | 76.6 | 79.2 |
| sc6:ft3b | 63.5 | 69.2 | 72.4 | 77.2 | 78.8 | 82.5 |
| all36_w | 64.2 | 67.8 | 70.3 | 73.0 | 76.6 | 77.3 |

With the dev-tuned threshold 0.55, the agent answers **51.5%** of questions with **77.8%** accuracy, giving 35 wrong answers instead of 119 when it always answers.

**Error overlap**: of the questions the row model gets wrong, % that the column model also gets wrong (lower = more complementary):

| | ft3b | base3b | coder7b | granite8b | phi4mini | qwen3_4b |
|---|---|---|---|---|---|---|
| ft3b | — | 95 | 80 | 81 | 92 | 84 |
| base3b | 54 | — | 65 | 72 | 90 | 75 |
| coder7b | 68 | 98 | — | 86 | 96 | 88 |
| granite8b | 54 | 85 | 67 | — | 90 | 78 |
| phi4mini | 44 | 76 | 53 | 64 | — | 63 |
| qwen3_4b | 58 | 91 | 71 | 81 | 92 | — |
