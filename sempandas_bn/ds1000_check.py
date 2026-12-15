"""Step 7: DS-1000 (pandas subset) regression check — does fine-tuning hurt general English pandas coding?

DS-1000 (Lai et al., 2023; HF dataset xlangai/DS-1000, CC BY-SA 4.0) has 291 pandas problems with
execution-based tests. We compare the base Qwen2.5-Coder-3B with each QLoRA adapter, greedy decoding, pass@1.

Harness (as in the official DS-1000 evaluation): the model's solution string is put into the problem's
`code_context`, which defines test_execution(solution) (and sometimes test_string(solution)); a problem passes
if that program exits without error within 60 s. Runs in a separate subprocess per problem.

Self-check first: the dataset's own reference solutions are run through the same harness. DS-1000 was written for
pandas 1.x, so a few references break on newer pandas; those problems are excluded for every system (same items for
base and fine-tuned, so the comparison stays fair) and the count is reported. Below 70% the harness is considered
broken and the step fails instead of reporting misleading numbers.
Writes results/ds1000.json and logs every attempt to logs/tool_calls/ds1000_<system>.jsonl.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

from common import RESULTS, STUDENT, STUDENT_REV, TOOL_LOGS, append_jsonl, get_logger

log = get_logger("07_ds1000")
DS_REV = os.environ.get("SP_DS1000_REV", "main")

SYSTEM = ("You are an expert Python data scientist. Complete the code so the problem is solved. "
          "Reply with only the code that replaces [insert] / goes after BEGIN SOLUTION, in one ```python block, "
          "with no explanations.")


def load_pandas_problems():
    from datasets import load_dataset
    ds = load_dataset("xlangai/DS-1000", split="test", revision=DS_REV)
    probs = [dict(p) for p in ds if p["metadata"]["library"] == "Pandas"]
    log.info("DS-1000 revision %s: %d pandas problems", DS_REV, len(probs))
    return probs


def clean_solution(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    code = m[-1] if m else text
    for stop in ("</code>", "END SOLUTION", "```"):
        code = code.split(stop)[0]
    code = re.sub(r"^\s*<code>\s*", "", code)
    return code.rstrip() + "\n"


def run_test(problem, solution, timeout=60):
    prog = problem["code_context"] + "\n" + f"code = {solution!r}\n" + "test_execution(code)\n"
    if "test_string(" in problem["code_context"]:
        prog += "test_string(code)\n"
    with tempfile.TemporaryDirectory() as d:
        f = os.path.join(d, "prog.py")
        open(f, "w").write(prog)
        try:
            r = subprocess.run([sys.executable, f], cwd=d, capture_output=True, text=True, timeout=timeout)
            return r.returncode == 0, (r.stderr or "")[-300:]
        except subprocess.TimeoutExpired:
            return False, "timeout"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapters", nargs="*", default=[], help="SEED=PATH per QLoRA adapter")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    t0 = time.time()
    probs = load_pandas_problems()
    if args.limit:
        probs = probs[:args.limit]
    pool = ThreadPoolExecutor(16)

    ref = list(pool.map(lambda p: run_test(p, p["reference_code"]), probs))
    ref_rate = sum(ok for ok, _ in ref) / len(probs)
    log.info("harness self-check: %d / %d reference solutions pass (%.1f%%)", sum(ok for ok, _ in ref), len(probs),
             100 * ref_rate)
    bad_ref = {i for i, (ok, _) in enumerate(ref) if not ok}
    for i in sorted(bad_ref)[:10]:
        log.warning("  reference fails: problem %s: %s", probs[i]["metadata"].get("problem_id"), ref[i][1][-150:])
    if ref_rate < 0.70:
        log.error("FAILED: harness self-check below 70%% — not reporting DS-1000 numbers")
        sys.exit(1)

    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest
    llm = LLM(model=STUDENT, revision=STUDENT_REV, dtype="bfloat16", enable_lora=True, max_lora_rank=16,
              max_model_len=8192, gpu_memory_utilization=0.85, seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=1024)
    systems = [("base", None)] + [(f"ft_seed{s.split('=')[0]}", LoRARequest(f"ft{k}", k + 1, s.split("=", 1)[1]))
                                  for k, s in enumerate(args.adapters)]
    out = {"dataset": "xlangai/DS-1000", "revision": DS_REV, "n_problems": len(probs),
           "reference_pass_rate": ref_rate, "excluded_reference_failures": len(bad_ref), "systems": {}}
    usable = [i for i in range(len(probs)) if i not in bad_ref]
    for name, lora in systems:
        convs = [[{"role": "system", "content": SYSTEM}, {"role": "user", "content": p["prompt"]}] for p in probs]
        gens = llm.chat(convs, sp, lora_request=lora, use_tqdm=False)
        sols = [clean_solution(g.outputs[0].text) for g in gens]
        res = list(pool.map(lambda a: run_test(*a), zip(probs, sols)))
        logf = TOOL_LOGS / f"ds1000_{name}.jsonl"
        logf.unlink(missing_ok=True)
        for p, s, (ok, err) in zip(probs, sols, res):
            append_jsonl(logf, {"problem_id": p["metadata"].get("problem_id"), "pass": ok, "solution": s, "error": err})
        acc = sum(res[i][0] for i in usable) / len(usable)
        out["systems"][name] = {"pass@1": acc, "n": len(usable), "per_item": [bool(res[i][0]) for i in usable]}
        log.info("RESULT DS-1000 pandas %s: pass@1 %.1f%% (n=%d)", name, 100 * acc, len(usable))
    json.dump(out, open(RESULTS / "ds1000.json", "w"), indent=1)
    log.info("DONE DS-1000 check in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
