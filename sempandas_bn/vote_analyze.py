"""Multi-model voting agent, step 2/2: combine the members' executed answers and evaluate (CPU only).

Voting is done on EXECUTED RESULTS: two candidates agree when the sandbox outputs are equal under the same
tolerant comparison the evaluation uses (results_equal). Candidates that crash or return an empty result
cannot vote. Strategies (all compared on the same items):
  single:<m>      sample 0 (temperature 0.2) of one member: what that model alone would answer
  sc6:<m>         self-consistency: majority over 6 samples of ONE model (same compute as cross6)
  cross6          majority over sample 0 of all 6 members (one vote per model)
  cross6_w        same, each vote weighted by the member's accuracy on the DEV split (no test leakage)
  cross5_no_ft    cross6_w without our fine-tuned model (does fine-tuning still add value inside a team?)
  all36_w         all 6 samples of all 6 members, weighted
  oracle6         upper bound: at least one member's sample 0 is correct
Ties are broken toward the cluster that contains the highest-weight member.
Confidence = winning weight / total weight of all voters (including voters that failed), used for
selective answering: the agent abstains ("not sure, please check") below a threshold, tuned on DEV.

Outputs: results/vote/VOTE_RESULTS.md, vote_summary.json, fig_vote_*.png
"""
import json
import random
from collections import defaultdict

from common import FORMS, RESULTS, get_logger, read_jsonl
from sandbox import results_equal

log = get_logger("vote_analyze")
VOTE = RESULTS / "vote"
B = 2000
rng = random.Random(13)


def load():
    rows = []
    for f in sorted(VOTE.glob("*.jsonl")):
        rows += read_jsonl(f)
    members = sorted({r["member"] for r in rows}, key=lambda m: (m != "ft3b", m))
    by = defaultdict(lambda: defaultdict(dict))      # split -> id -> (member, sample) -> row
    for r in rows:
        by[r["split"]][r["id"]][(r["member"], r["sample"])] = r
    return members, by


def vote(cands, order_matters, priority):
    """cands: list of (row, weight). Returns (correct, confidence, n_clusters)."""
    total = sum(w for _, w in cands) or 1.0
    clusters = []                                   # [rep_row, weight, best_priority]
    for r, w in cands:
        if r["pred"] is None:
            continue
        for c in clusters:
            if results_equal(c[0]["pred"], r["pred"], order_matters):
                c[1] += w
                c[2] = min(c[2], priority[r["member"]])
                break
        else:
            clusters.append([r, w, priority[r["member"]]])
    if not clusters:
        return False, 0.0, 0
    best = max(clusters, key=lambda c: (round(c[1], 9), -c[2]))
    return bool(best[0]["correct_final"]), best[1] / total, len(clusters)


def ci(vals):
    n = len(vals)
    if not n:
        return [0, 0]
    bs = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(B))
    return [100 * bs[int(0.025 * B)], 100 * bs[int(0.975 * B)]]


def paired(a, b):
    """paired bootstrap p-value (two-sided) for mean(a) - mean(b) and exact McNemar counts."""
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    obs = sum(d) / n
    bs = [sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(B)]
    p = 2 * min(sum(1 for s in bs if s <= 0), sum(1 for s in bs if s >= 0)) / B
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    return {"diff_pts": round(100 * obs, 2), "p_boot": round(min(1.0, p), 4),
            "only_a_correct": only_a, "only_b_correct": only_b}


def strategies(members, items, weights, priority):
    """returns {strategy: [(correct, conf), ...]} aligned with items."""
    out = defaultdict(list)
    w1 = {m: 1.0 for m in members}
    for it in items:
        om = next(iter(it.values()))["order_matters"]
        s0 = [(it[(m, 0)], 1.0) for m in members if (m, 0) in it]
        for m in members:
            if (m, 0) in it:
                r = it[(m, 0)]
                out[f"single:{m}"].append((r["correct_final"], 1.0 if r["pred"] is not None else 0.0))
                own = [(it[(m, s)], 1.0) for s in range(6) if (m, s) in it]
                out[f"sc6:{m}"].append(vote(own, om, priority)[:2])
        out["cross6"].append(vote(s0, om, priority)[:2])
        out["cross6_w"].append(vote([(r, weights[r["member"]]) for r, _ in s0], om, priority)[:2])
        out["cross5_no_ft"].append(vote([(r, weights[r["member"]]) for r, _ in s0 if r["member"] != "ft3b"],
                                        om, priority)[:2])
        out["all36_w"].append(vote([(r, weights[r["member"]]) for r in it.values()], om, priority)[:2])
        out["oracle6"].append((any(r["correct_final"] for r, _ in s0), 1.0))
    return out


def risk_coverage(pairs):
    """accuracy of the answered items when answering only the most confident x% (ties kept together)."""
    srt = sorted(pairs, key=lambda p: -p[1])
    res = {}
    for cov in (100, 90, 80, 70, 60, 50):
        k = max(1, round(len(srt) * cov / 100))
        res[cov] = round(100 * sum(c for c, _ in srt[:k]) / k, 1)
    return res


def at_threshold(pairs, t):
    ans = [c for c, conf in pairs if conf >= t]
    return {"threshold": t, "coverage": round(100 * len(ans) / max(1, len(pairs)), 1),
            "acc_answered": round(100 * sum(ans) / max(1, len(ans)), 1),
            "wrong_answers_given": sum(1 for c in ans if not c),
            "wrong_answers_if_always_answer": sum(1 for c, _ in pairs if not c)}


def main():
    members, by = load()
    log.info("members: %s | splits: %s", members, {s: len(v) for s, v in by.items()})

    # ---- weights from DEV only ----
    weights = {}
    if "dev" in by:
        for m in members:
            v = [it[(m, 0)]["correct_final"] for it in by["dev"].values() if (m, 0) in it]
            weights[m] = max(0.05, sum(v) / len(v))
    else:
        weights = {m: 1.0 for m in members}
    priority = {m: i for i, m in enumerate(sorted(members, key=lambda m: -weights[m]))}
    log.info("dev weights: %s", {m: round(w, 3) for m, w in weights.items()})

    # ---- abstention threshold chosen on DEV: highest coverage with >= 95% accuracy on answered items ----
    thr = 0.5
    if "dev" in by:
        dev_pairs = strategies(members, list(by["dev"].values()), weights, priority)["cross6_w"]
        best = None
        for t in [x / 20 for x in range(0, 20)]:
            r = at_threshold(dev_pairs, t)
            if r["acc_answered"] >= 95 and (best is None or r["coverage"] > best[1]):
                best = (t, r["coverage"])
        thr = best[0] if best else 0.5
    log.info("abstention threshold (from dev): %.2f", thr)

    summary = {"members": members, "dev_weights": weights, "threshold": thr, "splits": {}}
    md = ["# Multi-model execution-voting agent: results", "",
          "Members (sample 0 = temperature 0.2; samples 1-5 = temperature 0.7; agent with up to 3 repairs):", ""]
    for m in members:
        meta = json.load(open(VOTE / f"{m}.meta.json")) if (VOTE / f"{m}.meta.json").exists() else {}
        md.append(f"- **{m}**: {meta.get('about', '')} `{meta.get('model', '')}@{str(meta.get('rev', ''))[:10]}`"
                  f", dev accuracy weight {weights[m]:.3f}")
    md += ["", f"Abstention threshold chosen on dev (>=95% accuracy on answered items): **{thr:.2f}**", ""]

    for split in [s for s in ("test_unseen", "test_seen", "human") if s in by]:
        items = list(by[split].values())
        st = strategies(members, items, weights, priority)
        base = [c for c, _ in st["single:ft3b"]] if "single:ft3b" in st else None
        S = {"n_items": len(items), "strategies": {}}
        md += [f"## {split} (n={len(items)})", "",
               "| Strategy | Accuracy % | 95% CI | vs single ft3b (pts, p) | " + " | ".join(FORMS) + " |",
               "|---|---|---|---|" + "---|" * len(FORMS)]
        order = ([f"single:{m}" for m in members] + [f"sc6:{m}" for m in members] +
                 ["cross6", "cross6_w", "cross5_no_ft", "all36_w", "oracle6"])
        for name in order:
            if name not in st:
                continue
            corr = [c for c, _ in st[name]]
            acc = 100 * sum(corr) / len(corr)
            entry = {"acc": round(acc, 2), "ci95": [round(x, 1) for x in ci(corr)],
                     "per_form": {f: round(100 * sum(c for c, it in zip(corr, items)
                                                     if next(iter(it.values()))["form"] == f) /
                                           max(1, sum(1 for it in items if next(iter(it.values()))["form"] == f)), 1)
                                  for f in FORMS}}
            if base and name != "single:ft3b":
                entry["vs_single_ft3b"] = paired([int(c) for c in corr], [int(c) for c in base])
            S["strategies"][name] = entry
            vs = entry.get("vs_single_ft3b")
            vs_s = f"{vs['diff_pts']:+.1f}, p={vs['p_boot']:.3f}" if vs else "—"
            md.append(f"| {name} | {acc:.1f} | {entry['ci95'][0]:.1f}–{entry['ci95'][1]:.1f} | {vs_s} | " +
                      " | ".join(f"{entry['per_form'][f]:.1f}" for f in FORMS) + " |")

        # selective answering
        S["risk_coverage"] = {k: risk_coverage(st[k]) for k in ("cross6_w", "sc6:ft3b", "all36_w") if k in st}
        S["abstain_at_dev_threshold"] = at_threshold(st["cross6_w"], thr)
        a = S["abstain_at_dev_threshold"]
        md += ["", "**Selective answering** (answer only the most confident x% of questions; accuracy on answered):", "",
               "| Confidence from | " + " | ".join(f"{c}%" for c in (100, 90, 80, 70, 60, 50)) + " |",
               "|---|" + "---|" * 6]
        for k, rc in S["risk_coverage"].items():
            md.append(f"| {k} | " + " | ".join(f"{rc[c]:.1f}" for c in (100, 90, 80, 70, 60, 50)) + " |")
        md += ["", f"With the dev-tuned threshold {thr:.2f}, the agent answers **{a['coverage']}%** of questions "
                   f"with **{a['acc_answered']}%** accuracy, giving {a['wrong_answers_given']} wrong answers instead of "
                   f"{a['wrong_answers_if_always_answer']} when it always answers.", ""]

        # error overlap between members (why voting can help: errors must differ)
        ov = {}
        for m1 in members:
            for m2 in members:
                both = [(it[(m1, 0)]["correct_final"], it[(m2, 0)]["correct_final"]) for it in items
                        if (m1, 0) in it and (m2, 0) in it]
                w1 = [x for x, _ in both if not x]
                ov[f"{m1}|{m2}"] = round(100 * sum(1 for x, y in both if not x and not y) / max(1, len(w1)), 1)
        S["error_overlap_pct"] = ov
        md += ["**Error overlap**: of the questions the row model gets wrong, % that the column model also gets wrong "
               "(lower = more complementary):", "",
               "| | " + " | ".join(members) + " |", "|---|" + "---|" * len(members)]
        for m1 in members:
            md.append(f"| {m1} | " + " | ".join(("—" if m1 == m2 else f"{ov[f'{m1}|{m2}']:.0f}") for m2 in members) + " |")
        md.append("")
        summary["splits"][split] = S
        plot(split, S, members)

    json.dump(summary, open(VOTE / "vote_summary.json", "w"), indent=1)
    (VOTE / "VOTE_RESULTS.md").write_text("\n".join(md), encoding="utf-8")
    log.info("wrote %s", VOTE / "VOTE_RESULTS.md")
    for split, S in summary["splits"].items():
        for k, v in S["strategies"].items():
            log.info("RESULT %s %-16s %.1f%%", split, k, v["acc"])


def plot(split, S, members):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    names = [k for k in S["strategies"] if not k.startswith("sc6:") or k == "sc6:ft3b"]
    accs = [S["strategies"][k]["acc"] for k in names]
    errs = [[a - S["strategies"][k]["ci95"][0] for a, k in zip(accs, names)],
            [S["strategies"][k]["ci95"][1] - a for a, k in zip(accs, names)]]
    col = ["#98a2b3" if k.startswith("single") else "#2e90fa" if k.startswith("sc6") else
           "#d0d5dd" if k == "oracle6" else "#0f766e" for k in names]
    fig, ax = plt.subplots(figsize=(11, 4.2))
    ax.bar(range(len(names)), accs, yerr=errs, color=col, capsize=3)
    ax.set_xticks(range(len(names)), names, rotation=35, ha="right", fontsize=8.5)
    ax.set_ylabel("accuracy % (95% CI)")
    ax.set_title(f"{split}: single models vs self-consistency vs multi-model execution voting")
    ax.set_ylim(0, 100)
    for i, a in enumerate(accs):
        ax.text(i, a + 1.5, f"{a:.1f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(VOTE / f"fig_vote_{split}.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 4))
    covs = (100, 90, 80, 70, 60, 50)
    for k, rc in S["risk_coverage"].items():
        ax.plot(covs, [rc[c] for c in covs], marker="o", label=k)
    ax.invert_xaxis()
    ax.set_xlabel("coverage % (questions answered)")
    ax.set_ylabel("accuracy on answered %")
    ax.set_title(f"{split}: selective answering")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(VOTE / f"fig_vote_coverage_{split}.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
