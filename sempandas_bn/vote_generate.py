"""Multi-model voting agent, step 1/2: collect candidate answers from ONE member model.

Novelty experiment (extension of the proposal): instead of trusting one model, several small open models
each write pandas code inside the same execute-and-repair agent loop; the sandbox runs every candidate and
the agent votes on the EXECUTED RESULTS (not on the code text). Agreement between models also gives a
confidence score, so the agent can say "not sure" instead of returning a wrong number.

This script runs one member (one vLLM process per member keeps GPU memory clean) and saves, for every
question and every sample, the final executed result after up to MAX_REPAIRS repairs.
  sample 0   : temperature 0.2 (same setting as the pilot evaluation -> the member's "single" answer)
  samples 1-5: temperature 0.7 (diverse samples for self-consistency)
Every tool call is logged to logs/tool_calls/vote_<member>_<split>.jsonl.

Run:  python vote_generate.py --member coder7b
"""
import argparse
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

from common import (DATA, MAX_REPAIRS, RESULTS, STUDENT, STUDENT_REV, TOOL_LOGS, append_jsonl, extract_code,
                    get_logger, read_jsonl, write_jsonl)
from prompts import build_messages, code_block, describe_table, repair_msg
from sandbox import execute, is_trivial, results_equal

# All members are public (not gated), permissively licensed, from 5 different model families/sizes.
# Revisions pinned to the commit that was current when the experiment was written (HF API, 2026-12-10).
MEMBERS = {
    "ft3b":      {"model": STUDENT, "rev": STUDENT_REV, "lora": True, "fewshot": False,
                  "about": "our QLoRA fine-tuned Qwen2.5-Coder-3B (seed-1 adapter), zero-shot"},
    "base3b":    {"model": STUDENT, "rev": STUDENT_REV, "lora": False, "fewshot": True,
                  "about": "Qwen2.5-Coder-3B-Instruct, not fine-tuned, 3-shot"},
    "coder7b":   {"model": "Qwen/Qwen2.5-Coder-7B-Instruct", "rev": "c03e6d358207e414f1eca0bb1891e29f1db0e242",
                  "lora": False, "fewshot": True, "about": "Qwen2.5-Coder-7B-Instruct, 3-shot (Apache-2.0)"},
    "qwen3_4b":  {"model": "Qwen/Qwen3-4B", "rev": "1cfa9a7208912126459214e8b04321603b3df60c",
                  "lora": False, "fewshot": True, "no_think": True, "about": "Qwen3-4B, thinking off, 3-shot (Apache-2.0)"},
    "phi4mini":  {"model": "microsoft/Phi-4-mini-instruct", "rev": "cfbefacb99257ffa30c83adab238a50856ac3083",
                  "lora": False, "fewshot": True, "about": "Phi-4-mini-instruct 3.8B, 3-shot (MIT)"},
    "granite8b": {"model": "ibm-granite/granite-3.3-8b-instruct", "rev": "51dd4bc2ade4059a6bd87649d68aa11e4fb2529b",
                  "lora": False, "fewshot": True, "about": "Granite-3.3-8B-instruct, 3-shot (Apache-2.0)"},
}
POOL = ThreadPoolExecutor(32)
OUT = RESULTS / "vote"
OUT.mkdir(parents=True, exist_ok=True)


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--member", required=True, choices=list(MEMBERS))
    ap.add_argument("--splits", nargs="+", default=["dev", "test_unseen", "test_seen"])
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="only the first N items per split (smoke test)")
    ap.add_argument("--adapter", default=str(RESULTS.parent / "models" / "qlora_seed1"))
    args = ap.parse_args()
    m = MEMBERS[args.member]
    log = get_logger(f"vote_{args.member}")
    t0 = time.time()
    log.info("MEMBER %s: %s @ %s | %s", args.member, m["model"], m["rev"], m["about"])

    splits = {s: read_jsonl(DATA / f"{s}.jsonl") for s in args.splits}
    if args.limit:
        splits = {s: v[:args.limit] for s, v in splits.items()}
    descs = {it["csv"]: describe_table(it["csv"]) for v in splits.values() for it in v}
    # the exact few-shot examples of the pilot evaluation (same prompt for every few-shot member)
    fewshot = json.load(open(RESULTS / "fewshot_examples.json")) if m["fewshot"] else None
    log.info("few-shot: %s", [s["id"] for s in fewshot] if fewshot else "none (zero-shot)")

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    extra = {"enable_lora": True, "max_lora_rank": 16} if m["lora"] else {}
    llm = LLM(model=m["model"], revision=m["rev"], dtype="bfloat16", max_model_len=8192,
              gpu_memory_utilization=0.88, seed=0, **extra)
    lora = LoRARequest("sempandas_ft", 1, args.adapter) if m["lora"] else None
    chat_kw = {"chat_template_kwargs": {"enable_thinking": False}} if m.get("no_think") else {}
    log.info("model loaded in %.1f min", (time.time() - t0) / 60)

    rows = []
    for split, items in splits.items():
        logfile = TOOL_LOGS / f"vote_{args.member}_{split}.jsonl"
        logfile.unlink(missing_ok=True)
        states = [{"it": it, "s": s, "msgs": build_messages(descs[it["csv"]], it["question"], fewshot),
                   "hist": [], "final": None, "code": ""}
                  for it in items for s in range(args.samples)]
        active = list(range(len(states)))
        for attempt in range(MAX_REPAIRS + 1):
            if not active:
                break
            sps = [SamplingParams(temperature=0.2 if states[i]["s"] == 0 else 0.7, top_p=0.95, max_tokens=700,
                                  seed=int(hashlib.md5(f"{args.member}|{states[i]['it']['id']}|{states[i]['s']}|{attempt}"
                                                       .encode()).hexdigest()[:7], 16))
                   for i in active]
            outs = llm.chat([states[i]["msgs"] for i in active], sps, lora_request=lora, use_tqdm=False, **chat_kw)
            codes = [extract_code(o.outputs[0].text) for o in outs]

            def run(a):
                i, code = a
                st = states[i]
                obs = execute(code, st["it"]["csv"])
                ok = bool(obs.get("ok")) and results_equal(st["it"]["gold"], obs["result"],
                                                           st["it"].get("order_matters", False))
                append_jsonl(logfile, {"ts": now(), "member": args.member, "item": st["it"]["id"], "sample": st["s"],
                                       "attempt": attempt, "code": code, "ok": obs.get("ok"),
                                       "error": (obs.get("error") or "")[-300:],
                                       "result_preview": (obs.get("preview") or "")[:200], "correct": ok})
                return obs, ok
            obs_list = list(POOL.map(run, zip(active, codes)))
            nxt = []
            for i, code, (obs, ok) in zip(active, codes, obs_list):
                st = states[i]
                executable = bool(obs.get("ok")) and not is_trivial(obs)
                st["hist"].append({"correct": ok, "exec": executable})
                st["code"] = code
                st["final"] = obs["result"] if executable else None
                if not executable and attempt < MAX_REPAIRS:
                    st["msgs"] = st["msgs"] + [{"role": "assistant", "content": code_block(code)},
                                               {"role": "user", "content": repair_msg(obs)}]
                    nxt.append(i)
            log.info("  %s attempt %d: %d calls, %d need repair", split, attempt, len(active), len(nxt))
            active = nxt
        for st in states:
            it, h = st["it"], st["hist"]
            rows.append({"member": args.member, "sample": st["s"], "split": split, "id": it["id"], "form": it["form"],
                         "category": it["category"], "order_matters": it.get("order_matters", False),
                         "n_calls": len(h), "correct_first": h[0]["correct"], "correct_final": h[-1]["correct"],
                         "exec_final": h[-1]["exec"], "pred": st["final"], "code_final": st["code"]})
        s0 = [r for r in rows if r["split"] == split and r["sample"] == 0]
        sa = [r for r in rows if r["split"] == split]
        log.info("RESULT %s %s: sample-0 acc %.3f | mean acc over %d samples %.3f | executable %.3f",
                 args.member, split, sum(r["correct_final"] for r in s0) / len(s0), args.samples,
                 sum(r["correct_final"] for r in sa) / len(sa), sum(r["exec_final"] for r in sa) / len(sa))
    write_jsonl(OUT / f"{args.member}.jsonl", rows)
    json.dump({"member": args.member, **m, "samples": args.samples, "splits": {s: len(v) for s, v in splits.items()},
               "minutes": round((time.time() - t0) / 60, 1), "finished_utc": now()},
              open(OUT / f"{args.member}.meta.json", "w"), indent=1)
    log.info("DONE %s: %d rows in %.1f min", args.member, len(rows), (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
