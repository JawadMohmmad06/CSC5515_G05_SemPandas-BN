"""Inter-annotator agreement for SemPandas-BN-Human (proposal section 3.1). No language model involved.

Compares the second annotator's filled-in sheet with your saved questions:
  a  language form   -> Cohen's kappa + % agreement (+ bootstrap 95% CI)
  b  category        -> Cohen's kappa + % agreement (+ bootstrap 95% CI)
  c  valid/ambiguous -> % judged valid; every 'ambiguous' item is listed for you to fix or drop
  d  their own code  -> run in the evaluation sandbox; % whose answer matches your gold answer
                        (same 0.1% numeric tolerance and order rules as the model evaluation)

Usage:
  python agreement.py                                   # reads human_set/second_annotator_sheet.xlsx
  python agreement.py --sheet path/to/filled_sheet.xlsx
Writes human_set/agreement_report.md and human_set/agreement.json.
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
os.environ.setdefault("SP_ROOT", str(PROJECT / "app_data"))
sys.path.insert(0, str(HERE))
from sandbox import execute, is_trivial, results_equal  # noqa: E402

HS = Path(os.environ.get("SP_HUMAN_SET", PROJECT / "human_set"))
FORMS = ["bangla", "banglish", "mixed"]
CATS = ["filter", "groupby", "pivot", "date", "string", "join", "multi-step"]

ALIASES = {
    # forms
    "বাংলা": "bangla", "bengali": "bangla", "bn": "bangla", "bangla": "bangla",
    "banglish": "banglish", "romanized": "banglish", "roman": "banglish", "বাংলিশ": "banglish",
    "mixed": "mixed", "mix": "mixed", "code-mixed": "mixed", "codemixed": "mixed", "মিশ্র": "mixed",
    # categories
    "filter": "filter", "groupby": "groupby", "group by": "groupby", "group": "groupby", "aggregation": "groupby",
    "pivot": "pivot", "crosstab": "pivot", "date": "date", "time": "date", "string": "string", "text": "string",
    "join": "join", "merge": "join", "multi-step": "multi-step", "multistep": "multi-step", "multi step": "multi-step",
    "multi": "multi-step",
    # validity
    "valid": "valid", "v": "valid", "yes": "valid", "ok": "valid", "ambiguous": "ambiguous", "a": "ambiguous",
    "amb": "ambiguous", "no": "ambiguous", "unclear": "ambiguous",
}


def norm_label(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = re.sub(r"\s+", " ", str(x).strip().lower())
    return ALIASES.get(s, ALIASES.get(s.replace("_", "-"), s or None))


def cohen_kappa(a, b, labels):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[l] * cb[l] for l in labels) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def boot_ci(a, b, labels, B=2000, seed=5515):
    rng = random.Random(seed)
    n, ks = len(a), []
    if n == 0:
        return float("nan"), float("nan")
    for _ in range(B):
        idx = [rng.randrange(n) for _ in range(n)]
        k = cohen_kappa([a[i] for i in idx], [b[i] for i in idx], labels)
        if k == k:
            ks.append(k)
    ks.sort()
    return (ks[int(0.025 * len(ks))], ks[int(0.975 * len(ks)) - 1]) if ks else (float("nan"), float("nan"))


def landis_koch(k):
    if k != k:
        return "n/a"
    return ("poor" if k < 0 else "slight" if k < 0.21 else "fair" if k < 0.41 else "moderate" if k < 0.61
            else "substantial" if k < 0.81 else "almost perfect")


def confusion(a, b, labels):
    rows = ["| you \\ annotator | " + " | ".join(labels) + " |", "|---" * (len(labels) + 1) + "|"]
    for l in labels:
        rows.append(f"| **{l}** | " + " | ".join(str(sum(x == l and y == m for x, y in zip(a, b))) for m in labels) + " |")
    return rows


def find_col(df, prefix):
    for c in df.columns:
        if str(c).strip().lower().startswith(prefix):
            return c
    raise SystemExit(f"Column starting with '{prefix}' not found in the sheet. Columns: {list(df.columns)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet", default=str(HS / "second_annotator_sheet.xlsx"))
    args = ap.parse_args()

    sheet = pd.read_excel(args.sheet, dtype=str)
    items = {json.loads(l)["id"]: json.loads(l) for l in (HS / "human_items.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()}
    ca, cb, cc, cd = (find_col(sheet, p) for p in ("a_", "b_", "c_", "d_"))

    if sheet[[ca, cb, cc, cd]].isna().all().all():
        raise SystemExit("The sheet is still empty: columns a–d have not been filled in yet. "
                         "Give it to the second annotator first, then run this on their filled-in copy.")
    rows, warn = [], []
    for _, s in sheet.iterrows():
        iid = str(s["id"]).strip()
        it = items.get(iid)
        if it is None:
            warn.append(f"{iid}: not in human_items.jsonl (deleted after export?) — skipped")
            continue
        if str(s.get("question", "")).strip() and str(s["question"]).strip() != it["question"].strip():
            warn.append(f"{iid}: question was edited after the sheet was exported — the annotator saw the old wording")
        r = {"id": iid, "question": it["question"], "table": it["table"],
             "form_you": it["form"], "form_ann": norm_label(s[ca]),
             "cat_you": it["category"], "cat_ann": norm_label(s[cb]),
             "valid_ann": norm_label(s[cc]), "code_ann": "" if pd.isna(s[cd]) else str(s[cd]).strip()}
        for k, allowed in (("form_ann", FORMS), ("cat_ann", CATS), ("valid_ann", ["valid", "ambiguous"])):
            if r[k] is not None and r[k] not in allowed:
                warn.append(f"{iid}: unrecognised value '{r[k]}' in {k.split('_')[0]} column (counted as disagreement)")
        if r["code_ann"]:
            obs = execute(r["code_ann"], str(HS / "tables" / f"{it['table']}.csv"))
            if not obs.get("ok"):
                r["exec"] = "error"
                r["exec_detail"] = (obs.get("error") or "").strip().splitlines()[-1][:120] if obs.get("error") else ""
            elif is_trivial(obs):
                r["exec"] = "trivial"
            else:
                r["exec"] = "match" if results_equal(it["gold"], obs["result"], it.get("order_matters", False)) else "differs"
                r["ann_preview"] = (obs.get("preview") or "")[:100].replace("\n", " | ")
        else:
            r["exec"] = "blank"
        rows.append(r)

    if not rows:
        raise SystemExit("No usable rows in the sheet.")
    filled = lambda k: [r for r in rows if r[k] is not None]
    res = {"n_sheet": len(sheet), "n_used": len(rows)}

    md = ["# Second-annotator agreement (SemPandas-BN-Human)", "",
          f"Sheet: `{Path(args.sheet).name}` · items compared: **{len(rows)}** of {len(sheet)}", ""]
    md += ["| Measure | n | Agreement | Cohen's κ (95% CI) | Reading |", "|---|---|---|---|---|"]
    for key, labels, name in (("form", FORMS, "a · language form"), ("cat", CATS, "b · category")):
        fr = filled(f"{key}_ann")
        a, b = [r[f"{key}_you"] for r in fr], [r[f"{key}_ann"] for r in fr]
        k = cohen_kappa(a, b, labels)
        lo, hi = boot_ci(a, b, labels)
        po = sum(x == y for x, y in zip(a, b)) / max(1, len(a))
        res[key] = {"n": len(a), "agreement": po, "kappa": k, "ci": [lo, hi]}
        md.append(f"| {name} | {len(a)} | {po:.1%} | {k:.3f} ({lo:.2f}–{hi:.2f}) | {landis_koch(k)} |")
    vr = filled("valid_ann")
    nv = sum(r["valid_ann"] == "valid" for r in vr)
    res["valid"] = {"n": len(vr), "valid": nv, "pct_valid": nv / max(1, len(vr))}
    md.append(f"| c · judged valid | {len(vr)} | {nv / max(1, len(vr)):.1%} valid | — (you marked all valid) | |")
    ex = [r for r in rows if r["exec"] != "blank"]
    nm = sum(r["exec"] == "match" for r in ex)
    res["code"] = {"n": len(ex), "match": nm, "pct_match": nm / max(1, len(ex)),
                   "breakdown": dict(Counter(r["exec"] for r in ex))}
    md.append(f"| d · their code gives your gold answer | {len(ex)} | {nm / max(1, len(ex)):.1%} | — | "
              f"{', '.join(f'{k} {v}' for k, v in sorted(Counter(r['exec'] for r in ex).items()))} |")
    md += ["", "Kappa readings follow Landis & Koch (1977). For the report: κ ≥ 0.61 is usually called substantial agreement.", ""]

    md += ["## Language form: confusion", ""] + confusion([r["form_you"] for r in filled("form_ann")],
                                                        [r["form_ann"] for r in filled("form_ann")], FORMS)
    md += ["", "## Category: confusion", ""] + confusion([r["cat_you"] for r in filled("cat_ann")],
                                                       [r["cat_ann"] for r in filled("cat_ann")], CATS)

    md += ["", "## What to look at", "",
           "Fix or drop questions the annotator called **ambiguous**. Where their code gives a different answer, decide who "
           "read the question correctly: if both readings are reasonable, the question is ambiguous — reword it. "
           "Label disagreements do not change your gold answers; mention them in the report.", "",
           "| id | issue | question | detail |", "|---|---|---|---|"]
    for r in rows:
        iss = []
        if r["valid_ann"] == "ambiguous":
            iss.append("annotator: ambiguous")
        if r["exec"] in ("differs", "error", "trivial"):
            iss.append(f"their code: {r['exec']}")
        if r["form_ann"] and r["form_ann"] != r["form_you"]:
            iss.append(f"form {r['form_you']}≠{r['form_ann']}")
        if r["cat_ann"] and r["cat_ann"] != r["cat_you"]:
            iss.append(f"category {r['cat_you']}≠{r['cat_ann']}")
        if iss:
            md.append(f"| {r['id']} | {'; '.join(iss)} | {r['question'][:70]} | "
                      f"{r.get('exec_detail') or r.get('ann_preview', '')} |")
    if warn:
        md += ["", "## Warnings", ""] + [f"- {w}" for w in warn]

    (HS / "agreement_report.md").write_text("\n".join(md), encoding="utf-8")
    (HS / "agreement.json").write_text(json.dumps({"summary": res, "rows": rows, "warnings": warn},
                                                  ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print("\n".join(md[:12]))
    if warn:
        print(f"\n{len(warn)} warning(s) — see the report.")
    print(f"\nFull report: {HS / 'agreement_report.md'}")


if __name__ == "__main__":
    main()
