"""Check the human-written test set before it is used for evaluation (no language model involved).

For every saved question in human_set/human_items.jsonl:
  1. re-run the gold code in the evaluation sandbox and confirm it gives the SAME answer as when it was saved
  2. confirm the answer is non-trivial and the table file exists
  3. check the language-form label against the script actually typed
  4. flag codes whose shape doesn't fit the category label (rule-based hints, for YOU to judge)
  5. flag values in the code's filters that do not appear in the question (possible extra conditions)
  6. near-duplicate questions, quotas, table/topic coverage, overlap with the training data
Writes human_set/check_report.md and human_set/check_report.csv. Run:  python check_human_set.py
"""
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
os.environ.setdefault("SP_ROOT", str(PROJECT / "app_data"))
sys.path.insert(0, str(HERE))
from sandbox import execute, is_trivial, results_equal  # noqa: E402

HS = Path(os.environ.get("SP_HUMAN_SET", PROJECT / "human_set"))
QUOTA = {"total": 300, "form": {"bangla": 100, "banglish": 100, "mixed": 60}, "category": 25}
BN = re.compile(r"[ঀ-৿]")
LAT = re.compile(r"[A-Za-z]")


def script_form(q):
    q = re.sub(r"[A-Z]{2,}\d+|\d+", "", q)          # ids like MR00013 and digits don't decide the form
    bn, lat = bool(BN.search(q)), bool(LAT.search(q))
    return "mixed" if bn and lat else "bangla" if bn else "banglish" if lat else "?"


def category_hints(cat, code):
    c = code
    has = {"group": "groupby(" in c or "value_counts(" in c, "pivot": "pivot" in c or "crosstab" in c or "unstack" in c,
           "merge": "merge(" in c or "join(" in c or ".map(" in c, "str": ".str." in c or "contains" in c,
           "date": bool(re.search(r"date|tarikh|mash|year|month|\d{4}-\d{2}", c, re.I)),
           "steps": len([l for l in c.splitlines() if l.strip() and not l.strip().startswith("#")]) >= 2
                    or c.count("df[") >= 3 or "idxmax" in c or "idxmin" in c}
    need = {"groupby": "group", "pivot": "pivot", "join": "merge", "string": "str", "date": "date", "multi-step": "steps"}
    if cat in need and not has[need[cat]]:
        return f"labelled {cat}, but the code has no {need[cat]} operation"
    return ""


def literals(code):
    return [m for m in re.findall(r"==\s*['\"]([^'\"]+)['\"]", code)]


def norm(s):
    return re.sub(r"[^\wঀ-৿]+", "", s.lower())


def in_question(val, q):
    """True when the filter value is plausibly named in the question. Dates written as words (March 2025 -> 2025-03)
    and names written in the other script (ঢামরাই -> Dhamrai, murgi -> মুরগি) are accepted: only same-script
    values that clearly aren't there are flagged."""
    if re.fullmatch(r"\d{4}(-\d{2}){0,2}", val.strip()):
        return True
    v_bn, q_bn = bool(BN.search(val)), bool(BN.search(q))
    v_lat, q_lat = bool(LAT.search(val)), bool(LAT.search(q))
    if (v_bn and not v_lat and q_lat) or (v_lat and not v_bn and q_bn):
        return True                                  # value in the other script than (part of) the question
    v, qq = norm(val), norm(q)
    return bool(v) and (v in qq or (len(v) >= 4 and v[:4] in qq))


def grams(t, n=3):
    t = re.sub(r"\s+", " ", t.lower())
    return {t[i:i + n] for i in range(max(1, len(t) - n + 1))}


def main():
    items = [json.loads(l) for l in (HS / "human_items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tables = json.loads((HS / "tables.json").read_text(encoding="utf-8"))
    train_domains = json.loads((HERE / "train_domains.json").read_text())
    rows, problems = [], defaultdict(list)
    REGION = re.compile(r"World|income|IDA|IBRD|OECD|dividend|Euro area|European Union|Fragile|small states|Asia|Africa|"
                        r"America|Caribbean|Middle East|Pacific|Arab World|Least developed|Heavily indebted|members|total")
    region_tables = {}
    for tid in tables:
        p = HS / "tables" / f"{tid}.csv"
        if p.exists():
            import pandas as pd
            d = pd.read_csv(p)
            if "country" in d.columns and "iso" in d.columns:
                names = [c for c in d["country"].dropna().unique() if REGION.search(str(c))
                         and c not in ("Central African Republic", "South Africa", "American Samoa")]
                if names:
                    region_tables[tid] = names
    for it in items:
        r = {"id": it["id"], "table": it["table"], "form": it["form"], "category": it["category"],
             "question": it["question"], "status": "ok", "issues": []}
        csvp = HS / "tables" / f"{it['table']}.csv"
        if not csvp.exists():
            r["issues"].append("table file missing")
        else:
            obs = execute(it["code"], str(csvp))
            if not obs.get("ok"):
                r["issues"].append("CODE FAILS NOW: " + (obs.get("error") or "").strip().splitlines()[-1][:150])
            elif is_trivial(obs):
                r["issues"].append("answer is empty/trivial")
            elif not results_equal(it["gold"], obs["result"], it.get("order_matters", False)):
                r["issues"].append("answer CHANGED since saving (table edited?)")
            r["answer"] = (obs.get("preview") or "")[:120].replace("\n", " | ")
        sf = script_form(it["question"])
        if sf != it["form"]:
            r["issues"].append(f"form label '{it['form']}' but the question's letters look '{sf}'")
        h = category_hints(it["category"], it["code"])
        if h:
            r["issues"].append("check category: " + h)
        missing = [v for v in literals(it["code"]) if not in_question(v, it["question"])]
        if missing:
            r["issues"].append("code filters on value(s) not visible in the question: " + ", ".join(missing[:3]))
        if re.search(r"\.round\(\s*0?\s*\)|\bround\([^,()]+\)(?!\s*,)|astype\(int\)", it["code"]) and it["answer_type"] == "scalar" and isinstance(it["gold"].get("value"), int) and re.search(r"mean\(|/", it["code"]):
            r["issues"].append("rounds to a whole number (may reject correct model answers)")
        if re.search(r"\.head\(\s*\d+\s*\)", it["code"]) and not re.search(r"top|প্রথম|\d+\s*(ta|টি|জন)|head", it["question"], re.I):
            r["issues"].append("code cuts the answer with .head(n) but the question does not ask for the first n")
        if it["table"] in region_tables and not re.search(r"\[['\"]country['\"]\]\s*==|str\.contains\(", it["code"]):
            hit = [n for n in region_tables[it["table"]] if n in (it.get("gold_preview") or "")]
            r["issues"].append("table has region rows (World, High income, ...) that are not countries"
                               + (f"; answer includes: {', '.join(hit[:3])}" if hit else "; counts/averages/rankings include them"))
        if r["issues"]:
            r["status"] = "error" if any(x.startswith(("CODE FAILS", "answer CHANGED", "table file", "answer is empty"))
                                         for x in r["issues"]) else "check"
        rows.append(r)

    # near-duplicates
    G = [grams(it["question"]) for it in items]
    dups = []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            sim = len(G[i] & G[j]) / max(1, len(G[i] | G[j]))
            if sim >= 0.75:
                dups.append((items[i]["id"], items[j]["id"], round(sim, 2), items[i]["table"] == items[j]["table"]))
    exact = [k for k, v in Counter(norm(it["question"]) for it in items).items() if v > 1]

    # overlap with training data (questions and tables)
    train_q = set()
    for f in ("train", "dev"):
        p = PROJECT / "runpod_pilot_run" / "data" / f"{f}.jsonl"
        if p.exists():
            train_q |= {norm(json.loads(l)["question"]) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()}
    leak = [it["id"] for it in items if norm(it["question"]) in train_q]
    clash = sorted({m["domain"] for m in tables.values()
                    if any(d.lower() in m["domain"].lower() or m["domain"].lower() in d.lower() for d in train_domains)})

    per_table = Counter(it["table"] for it in items)
    form, cat = Counter(it["form"] for it in items), Counter(it["category"] for it in items)
    n_err = sum(r["status"] == "error" for r in rows)
    n_chk = sum(r["status"] == "check" for r in rows)

    with open(HS / "check_report.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["id", "status", "table", "form", "category", "question", "answer", "issues"])
        for r in rows:
            w.writerow([r["id"], r["status"], r["table"], r["form"], r["category"], r["question"], r.get("answer", ""),
                        " ; ".join(r["issues"])])

    ok = lambda b: "✓" if b else "✗"
    md = ["# Human test set check", "",
          f"Questions: **{len(items)}** · code errors: **{n_err}** · to look at: **{n_chk}** · clean: **{len(items) - n_err - n_chk}**", "",
          "## Quotas", "", "| Target | Have | Need | |", "|---|---|---|---|",
          f"| Total | {len(items)} | {QUOTA['total']} | {ok(len(items) >= QUOTA['total'])} |"]
    for k, v in QUOTA["form"].items():
        md.append(f"| {k} | {form[k]} | {v} | {ok(form[k] >= v)} |")
    for k in ("filter", "groupby", "pivot", "date", "string", "join", "multi-step"):
        md.append(f"| {k} | {cat[k]} | {QUOTA['category']} | {ok(cat[k] >= QUOTA['category'])} |")
    md += ["", f"Tables used: {len(per_table)} (questions per table: min {min(per_table.values())}, max {max(per_table.values())})",
           f"Topics that clash with training topics: {', '.join(clash) or 'none'}",
           f"Questions identical to a training/dev question: {', '.join(leak) or 'none'}",
           f"Exact duplicate questions: {len(exact)} · near-duplicates (≥75% similar): {len(dups)}", ""]
    if dups:
        md += ["| A | B | similarity | same table |", "|---|---|---|---|"] + [f"| {a} | {b} | {s} | {t} |" for a, b, s, t in dups]
        md.append("")
    md += ["## Questions to fix or confirm", "", "| id | status | question | issues |", "|---|---|---|---|"]
    for r in rows:
        if r["status"] != "ok":
            md.append(f"| {r['id']} | {r['status']} | {r['question'][:80]} | {' ; '.join(r['issues'])} |")
    (HS / "check_report.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:40]))
    print(f"\n... full report: {HS / 'check_report.md'} and check_report.csv")


if __name__ == "__main__":
    main()
