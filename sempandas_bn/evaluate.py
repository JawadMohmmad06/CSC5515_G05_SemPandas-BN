"""Step 3/5: run every system on the test splits with the execute-and-repair agent.

Systems (proposal section 4):
  retrieval  Baseline 0, non-LLM TF-IDF retrieval (deterministic, 1 run)
  base_zero  Baseline A, Qwen2.5-Coder-3B-Instruct zero-shot
  base_few   Baseline A, few-shot (3 fixed training examples: one Bangla, one Banglish, one mixed)
  ft_zero    Main approach, QLoRA fine-tuned 3B (zero-shot prompt). Full run: 3 QLoRA training seeds; run k uses
             adapter seed k with sampling seed k, so the SD over runs includes training-seed variance.
  teacher_zero  Baseline B, the teacher Qwen3.8-27B zero-shot (thinking off). Only on the human set, because the
             teacher wrote the synthetic test labels. Run in its own process (--teacher) to fit GPU memory.
Each LLM system runs inside the same agent loop: generate code -> sandbox tool call ->
if error / empty result, feed the observation back and repair (up to MAX_REPAIRS times).
Accuracy is recorded after 0,1,2,3 repairs, so single-shot = "after 0 repairs".
3 sampling seeds (temperature 0.2). EVERY tool call is logged to logs/tool_calls/.
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from baseline_retrieval import RetrievalBaseline
from common import (DATA, MAX_REPAIRS, RESULTS, STUDENT, STUDENT_REV, TOOL_LOGS, append_jsonl, extract_code,
                    get_logger, read_jsonl, write_jsonl)
from prompts import build_messages, code_block, describe_table, repair_msg
from sandbox import execute, is_trivial, results_equal

log = get_logger("05_evaluate")
POOL = ThreadPoolExecutor(32)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def tool_call(item, code, attempt, logfile):
    obs = execute(code, item["csv"])
    correct = bool(obs.get("ok")) and results_equal(item["gold"], obs["result"], item.get("order_matters", False))
    append_jsonl(logfile, {"ts": now(), "item": item["id"], "attempt": attempt, "code": code,
                           "ok": obs.get("ok"), "error": (obs.get("error") or "")[-400:],
                           "result_preview": (obs.get("preview") or "")[:300],
                           "elapsed_s": obs["elapsed_s"], "correct": correct})
    return obs, correct


def pick_fewshot(train, descs):
    shots = []
    for form in ("bangla", "banglish", "mixed"):
        cands = sorted([t for t in train if t["form"] == form and len(t["code"]) < 260 and
                        t["csv_id"] not in {s["csv_id"] for s in shots}], key=lambda t: t["id"])
        if cands:
            c = cands[0]
            shots.append({"table_desc": describe_table(c["csv"], 3), "question": c["question"], "code": c["code"],
                          "csv_id": c["csv_id"], "id": c["id"]})
    return shots


def run_retrieval(items, split, baseline):
    logfile = TOOL_LOGS / f"{split}_retrieval_seed0.jsonl"
    logfile.unlink(missing_ok=True)

    def one(it):
        code, src, mapping = baseline.predict(it["question"], it["csv"])
        obs, ok = tool_call(it, code, 0, logfile)
        executable = bool(obs.get("ok")) and not is_trivial(obs)
        return {"system": "retrieval", "seed": 0, "split": split, "id": it["id"], "form": it["form"],
                "category": it["category"], "n_calls": 1, "retrieved": src,
                **{f"correct@{k}": ok for k in range(MAX_REPAIRS + 1)},
                **{f"exec@{k}": executable for k in range(MAX_REPAIRS + 1)}}
    return list(POOL.map(one, items))


def run_agent(llm, items, split, system, seed, descs, fewshot, lora, chat_kwargs=None, train_seed=None):
    from vllm import SamplingParams
    logfile = TOOL_LOGS / f"{split}_{system}_seed{seed}.jsonl"
    logfile.unlink(missing_ok=True)
    state = [{"msgs": build_messages(descs[it["csv"]], it["question"], fewshot), "hist": []} for it in items]
    active = list(range(len(items)))
    for attempt in range(MAX_REPAIRS + 1):
        if not active:
            break
        sps = [SamplingParams(temperature=0.2, top_p=0.95, max_tokens=700,
                              seed=int(hashlib.md5(f"{seed}|{items[i]['id']}|{attempt}".encode()).hexdigest()[:7], 16))
               for i in active]
        outs = llm.chat([state[i]["msgs"] for i in active], sps, lora_request=lora, use_tqdm=False,
                        **({"chat_template_kwargs": chat_kwargs} if chat_kwargs else {}))
        codes = [extract_code(o.outputs[0].text) for o in outs]
        obs_list = list(POOL.map(lambda a: tool_call(items[a[0]], a[1], attempt, logfile), zip(active, codes)))
        nxt = []
        for i, code, (obs, ok) in zip(active, codes, obs_list):
            st = state[i]
            executable = bool(obs.get("ok")) and not is_trivial(obs)
            st["hist"].append({"correct": ok, "exec": executable})
            if not executable and attempt < MAX_REPAIRS:
                st["msgs"] = st["msgs"] + [{"role": "assistant", "content": code_block(code)},
                                           {"role": "user", "content": repair_msg(obs)}]
                nxt.append(i)
        log.info("  %s/%s seed %d attempt %d: %d calls, %d need repair", split, system, seed, attempt,
                 len(active), len(nxt))
        active = nxt
    rows = []
    for it, st in zip(items, state):
        h = st["hist"]
        rows.append({"system": system, "seed": seed, "train_seed": train_seed, "split": split, "id": it["id"], "form": it["form"],
                     "category": it["category"], "n_calls": len(h),
                     **{f"correct@{k}": h[min(k, len(h) - 1)]["correct"] for k in range(MAX_REPAIRS + 1)},
                     **{f"exec@{k}": h[min(k, len(h) - 1)]["exec"] for k in range(MAX_REPAIRS + 1)}})
    acc0 = sum(r["correct@0"] for r in rows) / len(rows)
    accN = sum(r[f"correct@{MAX_REPAIRS}"] for r in rows) / len(rows)
    log.info("RESULT %s %s seed %s: single-shot acc %.3f, after %d repairs %.3f, avg tool calls %.2f",
             split, system, seed, acc0, MAX_REPAIRS, accN, sum(r["n_calls"] for r in rows) / len(rows))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", default=["test_unseen", "test_seen"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--adapter", default=None, help="one adapter (pilot); used with every sampling seed")
    ap.add_argument("--adapters", nargs="+", default=None,
                    help="full run: SEED=PATH per QLoRA training seed; seed k is sampled once with sampling seed k")
    ap.add_argument("--human", default=None, help="jsonl of the human-written test items (test only)")
    ap.add_argument("--teacher", action="store_true", help="Baseline B: evaluate only the teacher, on the human set")
    ap.add_argument("--out", default="per_item_results.jsonl")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: first N items per split")
    args = ap.parse_args()
    t0 = time.time()

    train = read_jsonl(DATA / "train.jsonl")
    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in args.splits}
    if args.human and Path(args.human).exists():
        splits["human"] = read_jsonl(args.human)
    if args.limit:
        splits = {k: v[:args.limit] for k, v in splits.items()}
    if args.teacher:
        splits = {k: v for k, v in splits.items() if k == "human"}
        if not splits:
            raise SystemExit("--teacher needs --human")
    descs = {it["csv"]: describe_table(it["csv"]) for v in splits.values() for it in v}
    fewshot = pick_fewshot(train, descs)
    log.info("few-shot examples: %s", [s["id"] for s in fewshot])
    log.info("splits: %s", {k: len(v) for k, v in splits.items()})
    json.dump(fewshot, open(RESULTS / "fewshot_examples.json", "w"), indent=2, ensure_ascii=False)

    from vllm import LLM
    from vllm.lora.request import LoRARequest
    rows = []
    if args.teacher:
        from common import TEACHER, TEACHER_REV
        llm = LLM(model=TEACHER, revision=TEACHER_REV, dtype="bfloat16", max_model_len=8192,
                  gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=0)
        for split, items in splits.items():
            for seed in args.seeds:
                rows += run_agent(llm, items, split, "teacher_zero", seed, descs, None, None,
                                  chat_kwargs={"enable_thinking": False})
    else:
        baseline = RetrievalBaseline(train)
        for split, items in splits.items():
            r = run_retrieval(items, split, baseline)
            log.info("RESULT %s retrieval: acc %.3f (n=%d)", split, sum(x["correct@0"] for x in r) / len(r), len(r))
            rows += r
        llm = LLM(model=STUDENT, revision=STUDENT_REV, dtype="bfloat16", enable_lora=True, max_lora_rank=16,
                  max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
        for split, items in splits.items():
            for name, shots in (("base_zero", None), ("base_few", fewshot)):
                for seed in args.seeds:
                    rows += run_agent(llm, items, split, name, seed, descs, shots, None)
            if args.adapters:
                for k, spec in enumerate(args.adapters):
                    ts, path = spec.split("=", 1)
                    lora = LoRARequest(f"sempandas_ft_s{ts}", k + 1, path)
                    rows += run_agent(llm, items, split, "ft_zero", int(ts), descs, None, lora, train_seed=int(ts))
            elif args.adapter:
                lora = LoRARequest("sempandas_ft", 1, args.adapter)
                for seed in args.seeds:
                    rows += run_agent(llm, items, split, "ft_zero", seed, descs, None, lora, train_seed=1)
    write_jsonl(RESULTS / args.out, rows)
    log.info("DONE evaluation: %d result rows in %.1f min -> %s", len(rows), (time.time() - t0) / 60, args.out)


if __name__ == "__main__":
    main()
