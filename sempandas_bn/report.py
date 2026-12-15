"""Step 6: aggregate per-item results into tables + figures and write results/RESULTS.md.

Mean ± SD over sampling seeds; paired-free item bootstrap 95% CI (1000 resamples)
on each system's per-item accuracy (averaged over seeds).
Also writes results/manifest.json with SHA-256 of every artifact (proof of the run).
"""
import json
import os
from collections import defaultdict

import numpy as np

from common import DATA, LOGS, MAX_REPAIRS, MODELS, RESULTS, ROOT, STUDENT_SIZE, get_logger, read_jsonl, sha256_file

log = get_logger("06_report")
K = MAX_REPAIRS
COLORS = {"retrieval": "#7f7f7f", "base_zero": "#1f77b4", "base_few": "#ff7f0e", "ft_zero": "#2ca02c",
          "teacher_zero": "#9467bd"}
SYS_NAMES = {"retrieval": "Baseline 0: TF-IDF retrieval (non-LLM)", "base_zero": f"Baseline A: base {STUDENT_SIZE} zero-shot",
             "base_few": f"Baseline A: base {STUDENT_SIZE} few-shot", "ft_zero": f"Main: QLoRA fine-tuned {STUDENT_SIZE}",
             "teacher_zero": "Baseline B: teacher Qwen3.8-27B zero-shot"}
SPLIT_NAMES = {"human": "human (SemPandas-BN-Human, written by the author: HEADLINE)",
               "test_unseen": "test_unseen (synthetic, unseen domains: secondary)",
               "test_seen": "test_seen (synthetic, seen domains: secondary)"}


def paired_test(a_items, b_items, n=10000, seed=0):
    """Paired item bootstrap on per-item accuracy (averaged over runs). Returns diff (points), CI, two-sided p."""
    ids = sorted(set(a_items) & set(b_items))
    d = np.array([np.mean(a_items[i]) - np.mean(b_items[i]) for i in ids])
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return 100 * d.mean(), 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5), min(1.0, p), len(ids)


def mean_sd(xs):
    xs = np.array(xs, dtype=float)
    return (100 * xs.mean(), 100 * xs.std(ddof=1) if len(xs) > 1 else 0.0)


def fmt(m, s, n_seeds):
    return f"{m:.1f}" if n_seeds == 1 else f"{m:.1f} ± {s:.1f}"


def bootstrap_ci(per_item, n=1000, seed=0):
    rng = np.random.default_rng(seed)
    a = np.array(per_item, dtype=float)
    boots = [a[rng.integers(0, len(a), len(a))].mean() for _ in range(n)]
    return 100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)


def main():
    rows = read_jsonl(RESULTS / "per_item_results.jsonl")
    if (RESULTS / "teacher_results.jsonl").exists():
        rows += read_jsonl(RESULTS / "teacher_results.jsonl")
    by = defaultdict(list)
    for r in rows:
        by[(r["split"], r["system"])].append(r)
    splits = sorted({r["split"] for r in rows}, key=lambda s: ["human", "test_unseen", "test_seen"].index(s)
                    if s in ("test_unseen", "test_seen", "human") else 9)
    systems = [s for s in SYS_NAMES if any(k[1] == s for k in by)]
    summary, paired = {}, {}
    has_human = "human" in splits
    n_train_seeds = len({r.get("train_seed") for r in rows if r["system"] == "ft_zero"})
    md = ["# SemPandas-BN: results", "",
          "All numbers are **execution accuracy (%)**: the code's output equals the gold output "
          "(dtype, row order unless required, and 0.1% float tolerance normalized).",
          "Base and teacher systems: mean ± SD over 3 sampling seeds (temperature 0.2). "
          + (f"Fine-tuned system: mean ± SD over {n_train_seeds} QLoRA training seeds (run k = adapter k, sampling seed k). "
             if n_train_seeds > 1 else "Fine-tuned system: 1 adapter, 3 sampling seeds. ")
          + "Retrieval is deterministic (1 run). 95% CI = item bootstrap.", "",
          ("> **Headline = the `human` split** (written by the author, never used for training; second-annotator "
           "agreement reported separately). The synthetic splits were labelled by the teacher, which favours the "
           "fine-tuned student, so they are secondary." if has_human else
           "> These tests are **synthetic (teacher-labelled) and therefore secondary**."), ""]

    for split in splits:
        md += [f"## Split: {SPLIT_NAMES.get(split, split)}", "",
               "| System | n | Single-shot | After 1 repair | After 2 | After 3 | 95% CI (final) | Executable (final) | Avg tool calls |",
               "|---|---|---|---|---|---|---|---|---|"]
        for sysname in systems:
            rs = by.get((split, sysname))
            if not rs:
                continue
            seeds = sorted({r["seed"] for r in rs})
            n_items = len({r["id"] for r in rs})
            accs = {k: mean_sd([np.mean([r[f"correct@{k}"] for r in rs if r["seed"] == s]) for s in seeds])
                    for k in range(K + 1)}
            ex = mean_sd([np.mean([r[f"exec@{K}"] for r in rs if r["seed"] == s]) for s in seeds])
            calls = np.mean([r["n_calls"] for r in rs])
            per_item = defaultdict(list)
            for r in rs:
                per_item[r["id"]].append(r[f"correct@{K}"])
            lo, hi = bootstrap_ci([np.mean(v) for v in per_item.values()])
            # repair stats (RQ2)
            first_fail = [r for r in rs if not r["exec@0"]]
            recovered = sum(r[f"correct@{K}"] for r in first_fail)
            unrecov = sum(not r[f"exec@{K}"] for r in first_fail)
            per_form = {}
            for form in ("bangla", "banglish", "mixed"):
                fs = [r for r in rs if r["form"] == form]
                if fs:
                    per_form[form] = {
                        "n": len({r["id"] for r in fs}),
                        "single": mean_sd([np.mean([r["correct@0"] for r in fs if r["seed"] == s]) for s in seeds]),
                        "final": mean_sd([np.mean([r[f"correct@{K}"] for r in fs if r["seed"] == s]) for s in seeds])}
            per_cat = {c: round(100 * np.mean([r[f"correct@{K}"] for r in rs if r["category"] == c]), 1)
                       for c in sorted({r["category"] for r in rs})}
            summary[f"{split}/{sysname}"] = {
                "n_items": n_items, "seeds": seeds, "acc_by_repairs": {k: accs[k] for k in accs},
                "ci95_final": (lo, hi), "executable_final": ex, "avg_tool_calls": calls,
                "first_attempt_failures": len(first_fail), "recovered_by_repair": recovered,
                "unrecoverable_loops": unrecov, "per_form": per_form, "per_category_final": per_cat}
            cols = [fmt(*accs[k], len(seeds)) for k in range(K + 1)]
            md.append(f"| {SYS_NAMES[sysname]} | {n_items} | " + " | ".join(cols) +
                      f" | {lo:.1f}–{hi:.1f} | {fmt(*ex, len(seeds))} | {calls:.2f} |")
        md.append("")
        pairs = [("ft_zero", "base_zero"), ("ft_zero", "base_few"), ("ft_zero", "teacher_zero"), ("teacher_zero", "base_few")]
        lines = []
        for a, b in pairs:
            ra, rb = by.get((split, a)), by.get((split, b))
            if ra and rb:
                ia, ib = defaultdict(list), defaultdict(list)
                for r in ra:
                    ia[r["id"]].append(r[f"correct@{K}"])
                for r in rb:
                    ib[r["id"]].append(r[f"correct@{K}"])
                d, lo, hi, p, n = paired_test(ia, ib)
                paired[f"{split}/{a}-vs-{b}"] = {"diff": d, "ci95": (lo, hi), "p": p, "n": n}
                lines.append(f"| {SYS_NAMES[a]} − {SYS_NAMES[b]} | {n} | {d:+.1f} | {lo:+.1f} to {hi:+.1f} | "
                             f"{'< 0.001' if p < 0.001 else f'{p:.3f}'} |")
        if lines:
            md += ["**Paired comparisons (final accuracy, same items; paired bootstrap, 10,000 resamples)**", "",
                   "| Comparison | n | Difference (points) | 95% CI | p (two-sided) |", "|---|---|---|---|---|"] + lines + [""]
        md += ["**RQ2: repair loop**", "", "| System | First-attempt failures (runs) | Recovered by repair | Still failing after 3 repairs |",
               "|---|---|---|---|"]
        for sysname in systems:
            s = summary.get(f"{split}/{sysname}")
            if s and sysname != "retrieval":
                ff = s["first_attempt_failures"]
                md.append(f"| {SYS_NAMES[sysname]} | {ff} | {s['recovered_by_repair']} "
                          f"({100 * s['recovered_by_repair'] / max(ff, 1):.0f}%) | {s['unrecoverable_loops']} |")
        md += ["", "**RQ3: by language form (final accuracy, after repairs)**", "",
               "| System | Bangla | Banglish | Mixed |", "|---|---|---|---|"]
        for sysname in systems:
            s = summary.get(f"{split}/{sysname}")
            if s:
                cells = []
                for f in ("bangla", "banglish", "mixed"):
                    pf = s["per_form"].get(f)
                    cells.append(f"{fmt(*pf['final'], len(s['seeds']))} (n={pf['n']})" if pf else "–")
                md.append(f"| {SYS_NAMES[sysname]} | " + " | ".join(cells) + " |")
        md += ["", "**By query category (final accuracy, all seeds pooled)**", "",
               "| System | " + " | ".join(sorted({c for k, v in summary.items() if k.startswith(split) for c in v["per_category_final"]})) + " |"]
        cats = sorted({c for k, v in summary.items() if k.startswith(split) for c in v["per_category_final"]})
        md.append("|---" * (len(cats) + 1) + "|")
        for sysname in systems:
            s = summary.get(f"{split}/{sysname}")
            if s:
                md.append(f"| {SYS_NAMES[sysname]} | " + " | ".join(str(s["per_category_final"].get(c, "–")) for c in cats) + " |")
        md.append("")

    # figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for split in splits:
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for sysname in systems:
                s = summary.get(f"{split}/{sysname}")
                if not s or sysname == "retrieval":
                    continue
                m = [s["acc_by_repairs"][k][0] for k in range(K + 1)]
                sd = [s["acc_by_repairs"][k][1] for k in range(K + 1)]
                ax[0].errorbar(range(K + 1), m, yerr=sd, marker="o", capsize=3, label=SYS_NAMES[sysname],
                               color=COLORS[sysname])
            if f"{split}/retrieval" in summary:
                ax[0].axhline(summary[f"{split}/retrieval"]["acc_by_repairs"][0][0], ls="--", c="gray",
                              label=SYS_NAMES["retrieval"])
            ax[0].set(xlabel="number of repairs allowed", ylabel="execution accuracy (%)",
                      title=f"RQ2 repair loop ({split})", xticks=range(K + 1))
            ax[0].legend(fontsize=7)
            forms = ["bangla", "banglish", "mixed"]
            w = 0.8 / max(len(systems), 1)
            for j, sysname in enumerate(systems):
                s = summary.get(f"{split}/{sysname}")
                if s:
                    ax[1].bar([i + j * w for i in range(3)],
                              [s["per_form"].get(f, {"final": (0, 0)})["final"][0] for f in forms], w,
                              label=SYS_NAMES[sysname], color=COLORS[sysname])
            ax[1].set_xticks([i + w * (len(systems) - 1) / 2 for i in range(3)], forms)
            ax[1].set(ylabel="execution accuracy (%)", title=f"RQ3 by language form ({split})")
            ax[1].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(RESULTS / f"fig_{split}.png", dpi=130)
            md.append(f"![{split}](fig_{split}.png)")
        tls = sorted(RESULTS.glob("train_log_seed*.json"))
        if tls:
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for tl in tls:
                sd = tl.stem.split("seed")[-1]
                h = json.load(open(tl))["history"]
                tr = [(x["step"], x["loss"]) for x in h if "loss" in x]
                ev = [(x["step"], x["eval_loss"]) for x in h if "eval_loss" in x]
                line, = ax.plot(*zip(*tr), label=f"train loss (seed {sd})", alpha=0.8)
                if ev:
                    ax.plot(*zip(*ev), "o--", color=line.get_color(), label=f"dev loss (seed {sd})")
            ax.set(xlabel="step", ylabel="loss", title=f"QLoRA training ({len(tls)} seed(s))")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(RESULTS / "fig_training_loss.png", dpi=130)
            md.append("![training loss](fig_training_loss.png)")
    except Exception as e:
        log.warning("figure generation failed: %s", e)

    ds = RESULTS / "ds1000.json"
    if ds.exists():
        d = json.load(open(ds))
        md += ["## DS-1000 pandas regression check (English, general pandas; greedy pass@1)", "",
               f"{d['n_problems']} pandas problems; {d['excluded_reference_failures']} excluded because the dataset's own "
               f"reference solution fails on this pandas version (same items excluded for every system).", "",
               "| System | n | pass@1 | vs base (paired bootstrap) |", "|---|---|---|---|"]
        base = d["systems"].get("base")
        for name, v in d["systems"].items():
            cmp = ""
            if base and name != "base":
                dd, lo, hi, p, n = paired_test({i: [x] for i, x in enumerate(v["per_item"])},
                                               {i: [x] for i, x in enumerate(base["per_item"])})
                cmp = f"{dd:+.1f} points (95% CI {lo:+.1f} to {hi:+.1f}, p={p:.3f})"
            md.append(f"| {name} | {v['n']} | {100 * v['pass@1']:.1f} | {cmp} |")
        md += ["", "A clear drop for the fine-tuned adapters would mean the Bangla training hurt general pandas skill.", ""]
        paired["ds1000"] = {k: {"pass@1": v["pass@1"], "n": v["n"]} for k, v in d["systems"].items()}
    vs = RESULTS / "vote" / "VOTE_RESULTS.md"
    if vs.exists():
        md += ["## Multi-model execution voting", "", "See `vote/VOTE_RESULTS.md` (includes the human split).", ""]

    summary["_paired_and_extra"] = paired
    json.dump(summary, open(RESULTS / "summary.json", "w"), indent=2, ensure_ascii=False, default=float)
    (RESULTS / "RESULTS.md").write_text("\n".join(md), encoding="utf-8")

    manifest = {}
    for base in (DATA, RESULTS, LOGS, MODELS):
        for dirpath, _, files in os.walk(base):
            for f in files:
                p = os.path.join(dirpath, f)
                if "/ckpt/" in p or f == "manifest.json":
                    continue
                manifest[os.path.relpath(p, ROOT)] = {"sha256": sha256_file(p), "bytes": os.path.getsize(p)}
    json.dump(manifest, open(RESULTS / "manifest.json", "w"), indent=1)
    log.info("DONE report: %d summary rows, %d files in manifest", len(summary), len(manifest))


if __name__ == "__main__":
    main()
