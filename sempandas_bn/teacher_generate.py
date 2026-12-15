"""Step 1: teacher (Qwen3.8-27B) builds the synthetic SemPandas-BN pilot data.

  1a  teacher designs a schema per CSV (30 domains, mixed-language headers)
  1b  script fills rows with Faker/numpy  -> data/tables/tNNN.csv
  1c  teacher writes ~20 (question, code) pairs per table (Bangla / Banglish / mixed)
  1d  teacher independently re-writes code for each question (second generation)
  1e  both snippets are executed in the sandbox; keep only items where both run,
      give a non-trivial result, and agree.  -> data/verified.jsonl
Every decision is logged; drop reasons are saved per item in data/filter_log.jsonl.
"""
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from common import (CATEGORIES, DATA, DOMAINS, FORMS, N_CSV, Q_PER_CSV, RESULTS, SEED, TABLES, TEACHER,
                    TEACHER_REV, extract_code, extract_json, get_logger, write_jsonl)
from prompts import QA_PROMPT, SCHEMA_PROMPT, build_messages, describe_table
from sandbox import execute, is_trivial, results_equal
from tables import fill_table, valid_schema

log = get_logger("01_teacher_generate")


def main():
    from vllm import LLM, SamplingParams

    t0 = time.time()
    log.info("loading teacher %s @ %s", TEACHER, TEACHER_REV)
    llm = LLM(model=TEACHER, revision=TEACHER_REV, dtype="bfloat16", max_model_len=16384,
              gpu_memory_utilization=0.92, limit_mm_per_prompt={"image": 0, "video": 0}, seed=SEED)
    log.info("teacher loaded in %.1fs", time.time() - t0)

    def chat(prompts_or_convs, temperature, max_tokens):
        convs = [[{"role": "user", "content": p}] if isinstance(p, str) else p for p in prompts_or_convs]
        sp = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens)
        t = time.time()
        outs = llm.chat(convs, sp, chat_template_kwargs={"enable_thinking": False}, use_tqdm=True)
        n_tok = sum(len(o.outputs[0].token_ids) for o in outs)
        log.info("  generated %d responses, %d tokens in %.1fs (%.0f tok/s)", len(outs), n_tok,
                 time.time() - t, n_tok / max(time.time() - t, 1e-6))
        return [o.outputs[0].text for o in outs]

    # ---------- 1a/1b schemas and tables ----------
    log.info("STAGE 1a: designing %d table schemas over %d domains", N_CSV, len(DOMAINS))
    todo = list(range(N_CSV))
    schemas = {}
    for attempt in range(3):
        if not todo:
            break
        texts = chat([SCHEMA_PROMPT.format(domain=DOMAINS[i % len(DOMAINS)], seed=f"{i}-{attempt}") for i in todo],
                     temperature=0.8, max_tokens=2000)
        failed = []
        for i, txt in zip(todo, texts):
            try:
                s = extract_json(txt)
                if not valid_schema(s):
                    raise ValueError("invalid schema shape")
                schemas[i] = s
            except Exception as e:
                failed.append(i)
                log.warning("  schema %03d attempt %d failed: %s", i, attempt, str(e)[:120])
        todo = failed
    log.info("schemas ok: %d / %d", len(schemas), N_CSV)

    tables = []
    for i, s in sorted(schemas.items()):
        try:
            df = fill_table(s, seed=SEED * 1000 + i)
            path = TABLES / f"t{i:03d}.csv"
            df.to_csv(path, index=False)
            tables.append({"csv_id": f"t{i:03d}", "domain": DOMAINS[i % len(DOMAINS)], "path": str(path),
                           "n_rows": len(df), "columns": list(df.columns), "schema": s})
        except Exception as e:
            log.warning("  table %03d fill failed: %s", i, e)
    write_jsonl(DATA / "tables.jsonl", tables)
    log.info("STAGE 1b: wrote %d CSV tables to %s", len(tables), TABLES)

    # ---------- 1c questions + gold code ----------
    log.info("STAGE 1c: teacher writes %d (question, code) pairs per table", Q_PER_CSV)
    n_bn = round(Q_PER_CSV * 0.4)
    n_bl = round(Q_PER_CSV * 0.4)
    n_mx = Q_PER_CSV - n_bn - n_bl
    descs = {t["csv_id"]: describe_table(t["path"]) for t in tables}
    texts = chat([QA_PROMPT.format(table_desc=descs[t["csv_id"]], n=Q_PER_CSV, n_bn=n_bn, n_bl=n_bl, n_mx=n_mx,
                                    n_per_cat=max(1, round(Q_PER_CSV / len(CATEGORIES))))
                  for t in tables], temperature=0.7, max_tokens=9000)
    raw = []
    for t, txt in zip(tables, texts):
        try:
            items = extract_json(txt)
            assert isinstance(items, list)
        except Exception as e:
            log.warning("  QA parse failed for %s: %s", t["csv_id"], str(e)[:120])
            continue
        for k, it in enumerate(items):
            if not isinstance(it, dict) or not it.get("question") or not it.get("code"):
                continue
            form = str(it.get("form", "")).lower().strip()
            cat = str(it.get("category", "")).lower().strip().replace("multistep", "multi-step")
            raw.append({"id": f"{t['csv_id']}_q{k:02d}", "csv_id": t["csv_id"], "domain": t["domain"],
                        "csv": t["path"], "question": str(it["question"]).strip(),
                        "form": form if form in FORMS else "mixed",
                        "category": cat if cat in CATEGORIES else "multi-step",
                        "order_matters": bool(it.get("order_matters", False)),
                        "code": str(it["code"]).strip()})
    log.info("raw generations: %d items", len(raw))

    # ---------- 1d independent second generation ----------
    log.info("STAGE 1d: independent second code generation for agreement check")
    texts = chat([build_messages(descs[r["csv_id"]], r["question"]) for r in raw], temperature=0.7, max_tokens=800)
    for r, txt in zip(raw, texts):
        r["code2"] = extract_code(txt)

    # ---------- 1e execution filtering ----------
    log.info("STAGE 1e: executing %d x 2 snippets in the sandbox", len(raw))

    def check(r):
        o1 = execute(r["code"], r["csv"])
        o2 = execute(r["code2"], r["csv"])
        if not o1["ok"]:
            return r, None, "gold_code_error"
        if is_trivial(o1):
            return r, None, "gold_trivial_result"
        if not o2["ok"] or is_trivial(o2):
            return r, None, "second_generation_failed"
        if not results_equal(o1["result"], o2["result"], r["order_matters"]):
            return r, None, "two_generations_disagree"
        return r, o1, "kept"

    with ThreadPoolExecutor(32) as ex:
        checked = list(ex.map(check, raw))
    kept, flog, reasons = [], [], Counter()
    for r, o1, reason in checked:
        reasons[reason] += 1
        flog.append({"id": r["id"], "reason": reason, "question": r["question"]})
        if o1 is not None:
            r = dict(r)
            r["gold"] = o1["result"]
            r["gold_preview"] = o1["preview"]
            kept.append(r)
    write_jsonl(DATA / "raw_qa.jsonl", raw)
    write_jsonl(DATA / "filter_log.jsonl", flog)
    write_jsonl(DATA / "verified.jsonl", kept)
    stats = {"tables": len(tables), "raw_items": len(raw), "kept": len(kept),
             "discard_rate": round(1 - len(kept) / max(len(raw), 1), 3), "reasons": dict(reasons),
             "kept_by_form": dict(Counter(k["form"] for k in kept)),
             "kept_by_category": dict(Counter(k["category"] for k in kept)),
             "minutes": round((time.time() - t0) / 60, 1)}
    json.dump(stats, open(RESULTS / "data_generation_stats.json", "w"), indent=2, ensure_ascii=False)
    log.info("filter results: %s", json.dumps(stats, ensure_ascii=False))
    log.info("DONE step 1 in %.1f min", (time.time() - t0) / 60)


if __name__ == "__main__":
    main()
