# CSC5515 G05: SemPandas-BN (code package)

Semantic parsing of Bangla, Banglish and mixed questions into executable pandas code.
Teacher–student distillation (Qwen3.8-27B → QLoRA Qwen2.5-Coder-3B / 7B), an execution agent with a repair loop,
and a 307-item human-written test set. Individual project: Jawad Mohmmad (26-94236-3).

## Contents

| Path | What it is |
|---|---|
| `sempandas_bn/` | All code (see the table below) |
| `requirements.txt` | Pinned package versions used on the GPU pod |
| `human_set/` | The human-written test set: `human.jsonl` (307 questions + gold code + gold answers), `tables/` (34 CSVs), `tables.json` (source and licence of every table), `ANNOTATION_GUIDELINES.md`, the automatic check report, and the second-annotator agreement (`agreement.json`, `agreement_report.md`, sample ids) |
| `runpod_full_run/run/` | Main run (3B student, 3 training seeds): `data/` (teacher-generated tables, questions and splits), `results/` (per-item results, summaries, figures, `RESULTS.md`), `logs/` (pipeline timeline, environment record with code checksums, GPU trace, every model call and code execution) |
| `runpod_full_run/smoke/` | Logs of the small smoke test run before the full run |
| `runpod_7b_run/run7b/` | Model-size ablation (7B student, 1 training seed, same data): `results/`, `logs/` |

Trained adapters (3 × 125 MB for 3B, 165 MB for 7B) are not in the zip because of their size; they are
available on request. Everything else needed to check or recompute every number in the report is included.

## Code

| File | Step |
|---|---|
| `common.py`, `prompts.py`, `sandbox.py`, `tables.py` | Paths, model IDs and revisions, prompt templates, sandboxed execution, answer comparison (0.1% tolerance) |
| `teacher_generate.py` | 01: teacher designs tables, writes questions + code; execution and two-generation agreement filter |
| `split_dedup.py` | 02: splits by domain/table, removes duplicates and leakage |
| `pack_human.py` | 03: copies the human set to the pod, re-executes all gold code, checks overlap with training data |
| `train_qlora.py` | 04: QLoRA fine-tuning (4-bit NF4, LoRA r=16, 2 epochs) |
| `evaluate.py`, `baseline_retrieval.py` | 05: agent loop with up to 3 repairs; TF-IDF retrieval baseline, zero-shot, 3-shot, fine-tuned, teacher |
| `report.py` | 06: metrics, bootstrap CIs, paired tests, figures → `results/RESULTS.md` |
| `ds1000_check.py` | 07: DS-1000 pandas subset (general-skill / forgetting check) |
| `vote_generate.py`, `vote_analyze.py` | 08–09: optional multi-model execution voting |
| `run_full.sh` | **Runs the whole pipeline end to end** (01–10). `SP_SMOKE=1` gives a ~15-minute smoke test |
| `run_7b.sh` | The 7B ablation on the main run's data |
| `make_report_assets.py` | Builds every report table (LaTeX), the appendix and the error-analysis sheet from the saved results |
| `annotate.py`, `prepare_human.py`, `check_human_set.py`, `agreement.py`, `build_library.py` | Tools used to build and check the human test set and compute Cohen's κ |
| `app.py`, `mcp_server.py`, `lora_to_gguf.py` | Local demo app / MCP tool (runs the adapter through llama.cpp; not needed for the results) |

## Reproduce

**A. Recompute the report tables from the saved results (CPU, seconds):**

```bash
pip install pandas numpy openpyxl
python sempandas_bn/make_report_assets.py      # -> report_assets/tables/*.tex, appendix, error sheet
# Table 13 (error analysis) is built from the manually verified sheet error_analysis/error_analysis.xlsx
```

`runpod_full_run/run/results/RESULTS.md` and `runpod_7b_run/run7b/results/RESULTS.md` were produced on the pod by
`report.py` from `per_item_results.jsonl`; to recompute them locally, run it with
`SP_ROOT=runpod_full_run/run python sempandas_bn/report.py` (needs `scikit-learn`, `matplotlib`).

**B. Re-run the full experiment (1 × A100 80 GB, about 2.5 h):**

```bash
pip install -r requirements.txt
export SP_ROOT=/workspace/run HF_HOME=/workspace/hf
SP_HUMAN_SRC=$PWD/human_set bash sempandas_bn/run_full.sh      # main run: data, 3 seeds, all evaluations, report
bash sempandas_bn/run_7b.sh                                 # optional: 7B ablation on the same data
```

Seeds are fixed (training seeds 1–3; sampling seeds derived from seed + item id). Model revisions are pinned in
`common.py` and `run_7b.sh`. No API keys are needed: all models are open-weight and downloaded from Hugging Face
(set `HF_TOKEN` in the environment only if your network requires it). Nothing secret is stored in the code.

## Models and data licences

- Teacher: `Qwen/Qwen3.8-27B` @ `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` (Apache-2.0)
- Student: `Qwen/Qwen2.5-Coder-3B-Instruct` @ `488639f1ff808d1d3d0ba301aef8c11461451ec5`; 7B ablation
  `Qwen/Qwen2.5-Coder-7B-Instruct` @ `c03e6d358207e414f1eca0bb1891e29f1db0e242`
- Voting members and their licences are listed in `runpod_full_run/run/results/vote/VOTE_RESULTS.md`
- DS-1000: `xlangai/DS-1000` (loaded at run time, not redistributed here)
- Human-set tables: own synthetic data (Faker; all names, numbers and IDs are fake), World Bank and OWID (CC BY 4.0),
  Wikipedia (CC BY-SA 4.0); see `human_set/tables.json` for each table's source
- Tools used, not copied: vLLM, Hugging Face Transformers/PEFT/bitsandbytes, llama.cpp (demo app only)
