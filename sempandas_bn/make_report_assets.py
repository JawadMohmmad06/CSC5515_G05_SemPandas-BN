"""Build the report's LaTeX tables, figures, appendix and the error-analysis sheet from the saved run outputs.

Every number in the tables is read from the result files written by the pipeline (no hand-typed numbers):
  - main run (3B, 3 training seeds):    runpod_full_run/run/results/
  - extra run (7B, 1 training seed):    runpod_7b_run/run7b/results/
  - second-annotator agreement:         human_set/agreement.json
The appendix copies prompt templates and settings straight from the code (prompts.py, train_qlora.py, ...).

Run (from the project folder):  .venv/bin/python sempandas_bn/make_report_assets.py
Output: report_assets/  (tables/*.tex, figures/*.png, appendix_*.tex, error_analysis.xlsx, preview.tex)
The tables use booktabs; add \\usepackage{booktabs} to the course template if it is not already there.
"""
import inspect
import json
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent
PROJ = CODE.parent
R3 = PROJ / "runpod_full_run" / "run"
R7 = PROJ / "runpod_7b_run" / "run7b"
OUT = PROJ / "report_assets"
TAB, FIG = OUT / "tables", OUT / "figures"

FORMS = ["bangla", "banglish", "mixed"]
CATS = ["date", "filter", "groupby", "join", "multi-step", "pivot", "string"]


def load(p):
    return json.load(open(p, encoding="utf-8"))


def jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def esc(s):
    s = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"),
                 ("_", r"\_"), ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"), ("^", r"\textasciicircum{}")]:
        s = s.replace(a, b)
    return s


def ms(v, sd=True):
    """[mean, sd] -> 'm ± s' (sd hidden when 0 / single run)."""
    m, s = v
    return f"{m:.1f}" if (not sd or s == 0) else f"{m:.1f} $\\pm$ {s:.1f}"


def paired_test(a_items, b_items, n=10000, seed=0):
    """Same paired item bootstrap as report.py (copied so this script needs no pod paths)."""
    import numpy as np
    ids = sorted(set(a_items) & set(b_items))
    d = np.array([np.mean(a_items[i]) - np.mean(b_items[i]) for i in ids])
    rng = np.random.default_rng(seed)
    boots = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)])
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return {"diff": 100 * d.mean(), "ci95": [100 * np.percentile(boots, 2.5), 100 * np.percentile(boots, 97.5)],
            "p": min(1.0, p), "n": len(ids)}


def pval(p):
    return "$<$0.001" if p < 0.001 else f"{p:.3f}"


def table(name, caption, label, cols, header, rows, note=None, size=r"\small"):
    lines = [r"\begin{table}[htbp]", r"\centering", size, f"\\caption{{{caption}}}", f"\\label{{{label}}}",
             f"\\begin{{tabular}}{{{cols}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    for r in rows:
        lines.append(r"\midrule" if r == "MID" else " & ".join(str(c) for c in r) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    if note:
        lines += [r"\par\smallskip\parbox{0.95\linewidth}{\footnotesize " + note + "}"]
    lines += [r"\end{table}", ""]
    (TAB / f"{name}.tex").write_text("\n".join(lines), encoding="utf-8")
    return name


# ----------------------------------------------------------------------------------------------------- tables
def build_tables():
    s3 = load(R3 / "results/summary.json")
    s7 = load(R7 / "results/summary.json")
    p3, p7 = s3["_paired_and_extra"], s7["_paired_and_extra"]
    made = []

    # T1 data
    g = load(R3 / "results/data_generation_stats.json")
    sp = load(R3 / "results/split_stats.json")
    hum = jsonl(R3 / "data/human.jsonl")
    hf, hc = Counter(x["form"] for x in hum), Counter(x["category"] for x in hum)
    sz = sp["sizes"]
    rows = [["Teacher-generated (raw)", g["raw_items"], g["tables"], "--"],
            ["Kept after execution + agreement filter", g["kept"], g["tables"],
             f"{g['kept_by_form']['bangla']} / {g['kept_by_form']['banglish']} / {g['kept_by_form']['mixed']}"],
            "MID",
            ["Train", sz["train"], sp["csvs"]["train"], "--"],
            ["Dev", sz["dev"], sp["csvs"]["dev"], "--"],
            ["Test, unseen domains (synthetic)", sz["test_unseen"], sp["csvs"].get("test_unseen", "--"), "--"],
            ["Test, seen domains (synthetic)", sz["test_seen"], sp["csvs"].get("test_seen", "--"), "--"],
            "MID",
            ["SemPandas-BN-Human (test only)", len(hum), len({x["table"] for x in hum}),
             f"{hf['bangla']} / {hf['banglish']} / {hf['mixed']}"]]
    made.append(table("t_data", "Dataset sizes. Form counts are Bangla / Banglish / mixed.", "tab:data",
                      "lrrr", ["Set", "Questions", "Tables", "Forms (bn / bl / mx)"], rows,
                      note=(f"Discarded: two teacher generations disagree {g['reasons']['two_generations_disagree']}, "
                            f"trivial gold result {g['reasons']['gold_trivial_result']}, second generation failed "
                            f"{g['reasons']['second_generation_failed']}, gold code error {g['reasons']['gold_code_error']}. "
                            f"Split step removed {sp['within_table_duplicates_removed']} within-table duplicates and "
                            f"{sp['train_items_removed_for_leakage']} train items for leakage. Human-set categories: "
                            + ", ".join(f"{c} {hc[c]}" for c in CATS) + ".")))
    # teacher data by category
    kc = g["kept_by_category"]
    made.append(table("t_data_cats", "Kept teacher-generated questions by category (all splits).", "tab:datacats",
                      "l" + "r" * len(CATS), ["", *CATS], [["Questions", *[kc.get(c, 0) for c in CATS]]]))

    # T2 main human results
    def row(lbl, s, key):
        v = s[f"human/{key}"]
        return [lbl, ms(v["acc_by_repairs"]["0"]), ms(v["acc_by_repairs"]["3"]),
                f"{v['ci95_final'][0]:.1f}--{v['ci95_final'][1]:.1f}", ms(v["executable_final"])]
    rows = [row("TF-IDF retrieval (non-LLM)", s3, "retrieval"), "MID",
            row("Qwen2.5-Coder-3B, zero-shot", s3, "base_zero"),
            row("Qwen2.5-Coder-3B, 3-shot", s3, "base_few"),
            row("\\textbf{QLoRA 3B (main, 3 train seeds)}", s3, "ft_zero"), "MID",
            row("Qwen2.5-Coder-7B, zero-shot", s7, "base_zero"),
            row("Qwen2.5-Coder-7B, 3-shot", s7, "base_few"),
            row("QLoRA 7B (1 train seed)", s7, "ft_zero"), "MID",
            row("Teacher Qwen3.8-27B, zero-shot", s3, "teacher_zero")]
    made.append(table("t_main_human", "Execution accuracy (\\%) on the 307 human-written test questions. "
                      "Final = after up to 3 repair turns.", "tab:main", "lcccc",
                      ["System", "Single-shot", "Final", "95\\% CI (final)", "Executable"], rows,
                      note="Mean $\\pm$ SD over 3 runs: sampling seeds for base and teacher models, QLoRA training "
                           "seeds for the 3B adapter (run $k$ = adapter $k$ + sampling seed $k$), sampling seeds of one "
                           "adapter for the 7B. CI = item bootstrap. Retrieval is deterministic."))

    # T3 paired
    def prow(lbl, p, key):
        v = p[key]
        return [lbl, v["n"], f"{v['diff']:+.1f}", f"{v['ci95'][0]:+.1f} to {v['ci95'][1]:+.1f}", pval(v["p"])]
    rows = [prow("QLoRA 3B $-$ base 3B zero-shot", p3, "human/ft_zero-vs-base_zero"),
            prow("QLoRA 3B $-$ base 3B 3-shot", p3, "human/ft_zero-vs-base_few"),
            prow("QLoRA 3B $-$ teacher", p3, "human/ft_zero-vs-teacher_zero"), "MID",
            prow("QLoRA 7B $-$ base 7B zero-shot", p7, "human/ft_zero-vs-base_zero"),
            prow("QLoRA 7B $-$ base 7B 3-shot", p7, "human/ft_zero-vs-base_few"),
            prow("QLoRA 7B $-$ teacher", p7, "human/ft_zero-vs-teacher_zero"), "MID",
            prow("Teacher $-$ base 3B 3-shot", p3, "human/teacher_zero-vs-base_few")]
    made.append(table("t_paired", "Paired comparisons on the human set (final accuracy, same items, paired "
                      "bootstrap with 10{,}000 resamples).", "tab:paired", "lrrcr",
                      ["Comparison", "$n$", "$\\Delta$ (pts)", "95\\% CI", "$p$"], rows))

    # T4 per form, T5 per category, T6 repair
    systems = [("Retrieval", s3, "retrieval"), ("Base 3B 3-shot", s3, "base_few"), ("QLoRA 3B", s3, "ft_zero"),
               ("Base 7B 3-shot", s7, "base_few"), ("QLoRA 7B", s7, "ft_zero"), ("Teacher 27B", s3, "teacher_zero")]
    n_form = s3["human/ft_zero"]["per_form"]
    rows = [[lbl] + [ms(s[f"human/{k}"]["per_form"][f]["final"]) for f in FORMS] for lbl, s, k in systems]
    made.append(table("t_form", "Final accuracy (\\%) on the human set by language form (RQ3).", "tab:form",
                      "lccc", ["System"] + [f"{f.capitalize()} ($n$={n_form[f]['n']})" for f in FORMS], rows))
    rows = [[lbl] + [f"{s[f'human/{k}']['per_category_final'].get(c, 0):.1f}" for c in CATS] for lbl, s, k in systems]
    made.append(table("t_category", "Final accuracy (\\%) on the human set by query category (all runs pooled).",
                      "tab:category", "l" + "c" * len(CATS), ["System", *CATS], rows, size=r"\footnotesize"))
    rows = []
    for lbl, s, k in [("Base 3B zero-shot", s3, "base_zero"), ("Base 3B 3-shot", s3, "base_few"),
                      ("QLoRA 3B", s3, "ft_zero"), ("Base 7B zero-shot", s7, "base_zero"),
                      ("Base 7B 3-shot", s7, "base_few"), ("QLoRA 7B", s7, "ft_zero"), ("Teacher 27B", s3, "teacher_zero")]:
        v = s[f"human/{k}"]
        f, r = v["first_attempt_failures"], v["recovered_by_repair"]
        rows.append([lbl, f, f"{r} ({100 * r / f:.0f}\\%)" if f else "0", v["unrecoverable_loops"],
                     f"{v['avg_tool_calls']:.2f}"])
    made.append(table("t_repair", "Repair loop on the human set (RQ2), counted over all 3 runs (921 attempts per "
                      "system). A failure is code that crashes or returns an empty result.", "tab:repair", "lrrrr",
                      ["System", "1st-attempt failures", "Recovered", "Still failing", "Avg. calls"], rows))

    # T7 synthetic
    rows = []
    for lbl, s, k in [("Retrieval", s3, "retrieval"), ("Base 3B zero-shot", s3, "base_zero"),
                      ("Base 3B 3-shot", s3, "base_few"), ("QLoRA 3B", s3, "ft_zero"),
                      ("Base 7B zero-shot", s7, "base_zero"), ("Base 7B 3-shot", s7, "base_few"), ("QLoRA 7B", s7, "ft_zero")]:
        rows.append([lbl] + [ms(s[f"{sp_}/{k}"]["acc_by_repairs"]["3"]) for sp_ in ("test_unseen", "test_seen")])
    made.append(table("t_synthetic", "Final accuracy (\\%) on the teacher-labelled synthetic test sets (secondary).",
                      "tab:synthetic", "lcc", ["System", f"Unseen domains ($n$={s3['test_unseen/ft_zero']['n_items']})",
                                               f"Seen domains ($n$={s3['test_seen/ft_zero']['n_items']})"], rows))

    # T8 DS-1000
    d3, d7 = load(R3 / "results/ds1000.json"), load(R7 / "results/ds1000.json")
    sy3, sy7 = d3["summary"] if "summary" in d3 else d3["systems"], d7["summary"] if "summary" in d7 else d7["systems"]
    def dsrow(lbl, sy, k, _unused=None):
        v = None
        if k != "base":
            v = paired_test({i: [x] for i, x in enumerate(sy[k]["per_item"])},
                            {i: [x] for i, x in enumerate(sy["base"]["per_item"])})
        extra = f"{v['diff']:+.1f} ({v['ci95'][0]:+.1f} to {v['ci95'][1]:+.1f}), $p$={pval(v['p'])}" if v else "--"
        return [lbl, sy[k]["n"], f"{100 * sy[k]['pass@1']:.1f}", extra]
    rows = [dsrow("Base 3B", sy3, "base")] + \
           [dsrow(f"QLoRA 3B seed {k[-1]}", sy3, k) for k in sorted(sy3) if k.startswith("ft_")] + ["MID"] + \
           [dsrow("Base 7B", sy7, "base")] + \
           [dsrow(f"QLoRA 7B seed {k[-1]}", sy7, k) for k in sorted(sy7) if k.startswith("ft_")]
    made.append(table("t_ds1000", "DS-1000 pandas subset (English), greedy pass@1 (\\%): does Bangla fine-tuning "
                      "hurt general pandas skill?", "tab:ds1000", "lrrl", ["System", "$n$", "pass@1", "$\\Delta$ vs base (95\\% CI)"],
                      rows, note=f"{d3['n_problems']} pandas problems; {d3['excluded_reference_failures']} excluded "
                                 f"because the dataset's own reference solution fails in our pandas version "
                                 f"(same items excluded for every system)."))

    # T9 voting
    vs = load(R3 / "results/vote/vote_summary.json")
    vh = vs["splits"]["human"]
    names = {"single:ft3b": "QLoRA 3B, single answer", "sc6:ft3b": "QLoRA 3B, self-consistency (6 samples)",
             "single:coder7b": "Base Coder-7B 3-shot, single", "cross6_w": "6 models, weighted vote (1 sample each)",
             "all36_w": "6 models $\\times$ 6 samples, weighted vote", "cross5_no_ft": "5 models without QLoRA 3B",
             "oracle6": "Oracle: any of the 6 models correct"}
    rows = []
    for k, lbl in names.items():
        v = vh["strategies"][k]
        c = v.get("vs_single_ft3b")
        rows.append([lbl, f"{v['acc']:.1f}", f"{v['ci95'][0]:.1f}--{v['ci95'][1]:.1f}",
                     f"{c['diff_pts']:+.1f} ($p$={pval(c['p_boot'])})" if c else "--"])
    ab = vh["abstain_at_dev_threshold"]
    made.append(table("t_vote", "Multi-model execution voting on the human set (accuracy \\%).", "tab:vote", "lccl",
                      ["Strategy", "Acc.", "95\\% CI", "vs QLoRA 3B single"], rows,
                      note=f"Members: " + esc(", ".join(vs["members"])) + f". With the abstention threshold chosen on dev "
                           f"({ab['threshold']}), the system answers {ab['coverage']}\\% of questions at "
                           f"{ab['acc_answered']}\\% accuracy ({ab['wrong_answers_given']} wrong answers instead of "
                           f"{ab['wrong_answers_if_always_answer']})."))

    # T10 agreement
    ag = load(PROJ / "human_set/agreement.json")["summary"]
    rows = [["Language form", ag["form"]["n"], f"{100 * ag['form']['agreement']:.1f}",
             f"{ag['form']['kappa']:.3f}", f"{ag['form']['ci'][0]:.2f}--{ag['form']['ci'][1]:.2f}"],
            ["Query category", ag["cat"]["n"], f"{100 * ag['cat']['agreement']:.1f}",
             f"{ag['cat']['kappa']:.3f}", f"{ag['cat']['ci'][0]:.2f}--{ag['cat']['ci'][1]:.2f}"]]
    made.append(table("t_agreement", "Inter-annotator agreement on a fixed 10\\% sample of the human set.",
                      "tab:agreement", "lrrrr", ["Label", "$n$", "Agreement \\%", "Cohen's $\\kappa$", "95\\% CI"], rows,
                      note=f"Second annotator also judged {ag['valid']['valid']}/{ag['valid']['n']} questions valid; "
                           f"their own code reproduced the gold answer on {ag['code']['match']}/{ag['code']['n']}."))

    # T11 training
    rows = []
    for lbl, root, seeds in [("3B", R3, (1, 2, 3)), ("7B", R7, (1,))]:
        for s in seeds:
            t = load(root / f"results/train_log_seed{s}.json")
            ev = [x["eval_loss"] for x in t["history"] if "eval_loss" in x]
            rows.append([f"{lbl} seed {s}", t["n_train"], f"{t['trainable_params'] / 1e6:.1f}M",
                         " / ".join(f"{e:.4f}" for e in ev), f"{t['minutes']:.1f}"])
    made.append(table("t_training", "QLoRA training runs (1$\\times$A100 80GB).", "tab:training", "lrrcr",
                      ["Run", "Train items", "Trainable params", "Dev loss (ep.\\,1 / ep.\\,2)", "Minutes"], rows))
    return made


# ---------------------------------------------------------------------------------------------------- figures
def build_figures():
    figs = {R3 / "results/fig_human.png": "fig_human_3b.png", R7 / "results/fig_human.png": "fig_human_7b.png",
            R3 / "results/fig_training_loss.png": "fig_training_loss_3b.png",
            R7 / "results/fig_training_loss.png": "fig_training_loss_7b.png",
            R3 / "results/vote/fig_vote_human.png": "fig_vote_human.png",
            R3 / "results/vote/fig_vote_coverage_human.png": "fig_vote_coverage_human.png"}
    for src, dst in figs.items():
        if src.exists():
            shutil.copy2(src, FIG / dst)
    return [d for s, d in figs.items() if s.exists()]


# --------------------------------------------------------------------------------------------------- appendix
def build_appendix():
    sys.path.insert(0, str(CODE))
    import prompts
    bn = lambda t: re.sub(r"([\u0980-\u09FF]+)", r"(*@{\\bn \1}@*)", t)   # Bangla runs -> Bangla font
    v = lambda title, body: (f"\\paragraph{{{title}}}\n\\begin{{lstlisting}}\n{bn(body.strip())}\n\\end{{lstlisting}}\n")
    parts = [r"% Generated by make_report_assets.py from prompts.py. Needs \usepackage{listings};",
             r"% Bangla text is wrapped as (*@{\bn ...}@*): set \lstset{escapeinside={(*@}{@*)}} and define \bn as a",
             r"% Bangla font, e.g. XeLaTeX + fontspec: \newfontfamily\bn{Noto Sans Bengali}.", "",
             r"\subsection*{Prompt templates}",
             v("Agent system prompt (student, baselines, teacher at test time)", prompts.AGENT_SYSTEM),
             v("User message", inspect.getsource(prompts.agent_user_msg) + "\n" + inspect.getsource(prompts.describe_table)),
             v("Repair message (fed back after a crash or empty result)", inspect.getsource(prompts.repair_msg)),
             v("Teacher: table schema prompt", prompts.SCHEMA_PROMPT),
             v("Teacher: question + code generation prompt", prompts.QA_PROMPT)]
    fs = load(R3 / "results/fewshot_examples.json")
    parts.append(v("3-shot examples (picked from train, fixed for all runs)",
                   "\n\n".join(f"Q: {e['question']}\n{e['code']}" for e in fs)))
    (OUT / "appendix_prompts.tex").write_text("\n".join(parts), encoding="utf-8")

    # settings: copied verbatim from the code
    rows = []
    for f in ["common.py", "teacher_generate.py", "evaluate.py", "ds1000_check.py", "vote_generate.py", "train_qlora.py"]:
        src = (CODE / f).read_text(encoding="utf-8").splitlines()
        for i, line in enumerate(src, 1):
            if re.search(r"(STUDENT|TEACHER)(_REV)? = |SamplingParams\(|LoraConfig\(|BitsAndBytesConfig\(|"
                         r"TrainingArguments\(|MAX_LEN = |MAX_REPAIRS = |LLM\(model=", line):
                block = [line.strip()]
                j = i
                while block[-1].count("(") + sum(b.count("(") for b in block[:-1]) > \
                        sum(b.count(")") for b in block) and j < len(src):
                    block.append(src[j].strip()); j += 1
                rows.append((f, i, " ".join(block)))
    body = "\n".join(f"# {f}:{i}\n{b}" for f, i, b in rows)
    env = (R3 / "logs/00_environment.txt").read_text(encoding="utf-8", errors="replace")
    pk = []
    for l in env.splitlines():
        m = re.match(r"^(vllm|torch|transformers|peft|bitsandbytes|pandas|datasets|accelerate|numpy)\s*(?:==|\s)\s*(\S+)$",
                     l.strip(), re.I)
        if m:
            pk.append(f"{m.group(1)} {m.group(2)}")
    gpu = [l for l in env.splitlines() if "A100" in l][:1]
    text = [r"% Generated by make_report_assets.py: lines copied verbatim from the code.",
            r"\subsection*{Models, decoding and fine-tuning settings}",
            r"\begin{lstlisting}", body, r"\end{lstlisting}",
            r"\paragraph{Derived training settings} Effective batch size 16 (8 $\times$ 2 gradient accumulation), "
            r"2 epochs, cosine schedule with 5\% linear warm-up, sequences longer than 1536 tokens dropped, loss only on "
            r"the assistant answer. Repair loop: up to 3 repairs, triggered by a crash or empty result. "
            r"The 7B experiment sets \texttt{SP\_STUDENT=Qwen/Qwen2.5-Coder-7B-Instruct}, "
            r"\texttt{SP\_STUDENT\_REV=c03e6d358207e414f1eca0bb1891e29f1db0e242} (see \texttt{run\_7b.sh}); "
            r"all other settings are identical.",
            r"\paragraph{Software} \texttt{" + esc(", ".join(p.strip() for p in pk)) + "}",
            (r"\paragraph{Hardware} \texttt{" + esc(gpu[0].strip()[:120]) + "}") if gpu else ""]
    (OUT / "appendix_settings.tex").write_text("\n".join(text), encoding="utf-8")


# ---------------------------------------------------------------------------------------------- error sheet
def kind(preview):
    p = (preview or "").strip()
    if not p:
        return "empty"
    if "DataFrame" in p or re.search(r"\n\s*\d+\s+\S", p) and "dtype" not in p and "Name:" not in p:
        return "table"
    if "dtype" in p or "Name:" in p:
        return "series"
    if p.startswith("[") or p.startswith("("):
        return "list"
    if re.fullmatch(r"(np\.\w+\()?-?[\d.,e+]+\)?", p.replace("'", "")):
        return "number"
    return "text/other"


def num(p):
    m = re.fullmatch(r"(?:np\.\w+\()?(-?[\d.]+(?:e[+-]?\d+)?)\)?", (p or "").strip())
    return float(m.group(1)) if m else None


# ------------------------------------------------------------------ rule-based error pre-tagger (mechanical)
AGG = ["sum", "mean", "median", "count", "size", "nunique", "max", "min", "idxmax", "idxmin", "std", "len(",
       "value_counts", "cumsum", "pct_change", "round"]
ORDER = ["sort_values", "nlargest", "nsmallest", "head(", "tail(", "rank(", "idxmax", "idxmin"]
DATE = ["dt.", "to_datetime", "resample", "Timestamp", "pd.Period", "to_period"]
STR = ["str.", "contains", "startswith", "endswith", "lower(", "upper(", "split("]
AUTO_TAGS = {
    "crash": "The final code raised an error (see the error text).",
    "wrong answer shape": "Code ran, but the answer has a different shape than gold (e.g. table vs number).",
    "wrong column": "Model code uses different data columns than the gold code.",
    "wrong filter value": "A value the gold code filters on (string/number literal) is missing in the model code.",
    "wrong aggregation": "Model uses different aggregation functions than gold (e.g. sum vs mean vs count).",
    "wrong grouping": "Different groupby keys than gold.",
    "date handling": "Different date operations than gold (dt accessor, resample, parsing).",
    "string matching": "Different string operations than gold (contains, startswith, case).",
    "ordering / top-k": "Different sorting / top-k / head-tail logic than gold.",
    "rounding / precision": "Both answers are numbers and differ by less than 1%.",
    "other (check)": "No rule fired; read the two codes.",
}


def _cols(code):
    c = code or ""
    out = set(re.findall(r"\[\s*['\"]([^'\"]+)['\"]\s*\]", c))
    out |= set(re.findall(r"\.(?:groupby|sort_values|pivot_table|nlargest|nsmallest)\(\s*\[?\s*['\"]([^'\"]+)['\"]", c))
    out |= set(re.findall(r"\b(?:values|index|columns|on|by|subset)\s*=\s*\[?\s*['\"]([^'\"]+)['\"]", c))
    for grp in re.findall(r"\[\s*\[([^\]]*)\]\s*\]", c):        # df[['a','b']]
        out |= set(re.findall(r"['\"]([^'\"]+)['\"]", grp))
    return out


def _lits(code):
    """literals compared against: == 'x', != 'x', isin([...]), contains('x'), > 5 ..."""
    out = set(re.findall(r"(?:==|!=|>=|<=|>|<)\s*['\"]([^'\"]+)['\"]", code or ""))
    out |= set(re.findall(r"(?:contains|startswith|endswith)\(\s*['\"]([^'\"]+)['\"]", code or ""))
    for grp in re.findall(r"isin\(\s*\[([^\]]*)\]", code or ""):
        out |= set(re.findall(r"['\"]([^'\"]+)['\"]", grp))
    out |= set(re.findall(r"(?:==|!=|>=|<=|>|<)\s*(-?\d+(?:\.\d+)?)", code or ""))
    return out


def _has(code, keys):
    """A key counts when used as a method/accessor (.sum(, .dt., str.contains), aggfunc='sum', or a call like len(."""
    c, hit = code or "", set()
    for k in keys:
        name = k.rstrip("(.")
        if k.endswith("("):
            pat = rf"(?<![\w]){re.escape(name)}\(" if not k.startswith(".") else rf"\.{re.escape(name)}\("
        elif k.endswith("."):
            pat = rf"\.{re.escape(name)}\."
        else:
            pat = rf"\.{re.escape(name)}\b|aggfunc\s*=\s*\[?['\"]{re.escape(name)}['\"]|\b{re.escape(name)}\("
        if re.search(pat, c):
            hit.add(name)
    return hit


def _gby(code):
    return set(re.findall(r"groupby\(\s*\[?\s*['\"]([^'\"]+)['\"]", code or ""))


def auto_tag(gold, model, crashed, gk, mk, gn, mn):
    """First matching rule wins. Returns (tag, evidence). Purely mechanical: the user verifies every tag."""
    if crashed:
        return "crash", ""
    g_scalar = gk == "scalar"
    m_scalar = mk in ("number", "text/other")
    if mk not in ("--", "empty") and g_scalar != m_scalar:
        return "wrong answer shape", f"gold {gk}, model {mk}"
    gc, mc = _cols(gold), _cols(model)
    if gc - mc:
        return "wrong column", f"gold uses {sorted(gc - mc)}; model uses {sorted(mc - gc)}"
    gl, ml = _lits(gold), _lits(model)
    if gl - ml:
        return "wrong filter value", f"gold literal(s) {sorted(gl - ml)} not in model; model has {sorted(ml - gl)}"
    if _gby(gold) != _gby(model):
        return "wrong grouping", f"gold groupby {sorted(_gby(gold))}, model {sorted(_gby(model))}"
    ga, ma = _has(gold, AGG), _has(model, AGG)
    if ga != ma:
        return "wrong aggregation", f"gold {sorted(ga)}, model {sorted(ma)}"
    if _has(gold, DATE) != _has(model, DATE):
        return "date handling", f"gold {sorted(_has(gold, DATE))}, model {sorted(_has(model, DATE))}"
    if _has(gold, STR) != _has(model, STR):
        return "string matching", f"gold {sorted(_has(gold, STR))}, model {sorted(_has(model, STR))}"
    if _has(gold, ORDER) != _has(model, ORDER):
        return "ordering / top-k", f"gold {sorted(_has(gold, ORDER))}, model {sorted(_has(model, ORDER))}"
    if gn is not None and mn is not None and gn and abs(mn - gn) / abs(gn) < 0.01:
        return "rounding / precision", f"gold {gn}, model {mn}"
    return "other (check)", ""


def build_error_sheet():
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    hum = {x["id"]: x for x in jsonl(R3 / "data/human.jsonl")}
    per = jsonl(R3 / "results/per_item_results.jsonl")
    per7 = jsonl(R7 / "results/per_item_results.jsonl")
    tch = jsonl(R3 / "results/teacher_results.jsonl")
    ok3 = defaultdict(list)
    for r in per:
        if r["split"] == "human" and r["system"] == "ft_zero":
            ok3[r["id"]].append(r["correct@3"])
    ok7 = defaultdict(list)
    for r in per7:
        if r["split"] == "human" and r["system"] == "ft_zero":
            ok7[r["id"]].append(r["correct@3"])
    okt = defaultdict(list)
    for r in tch:
        if r["split"] == "human":
            okt[r["id"]].append(r["correct@3"])

    # final attempt per item of the seed-1 adapter (the adapter also used in the app and the voting study)
    last = {}
    for c in jsonl(R3 / "logs/tool_calls/human_ft_zero_seed1.jsonl"):
        if c["item"] not in last or c["attempt"] >= last[c["item"]]["attempt"]:
            last[c["item"]] = c
    seed1 = {r["id"]: r for r in per if r["split"] == "human" and r["system"] == "ft_zero" and r.get("seed") == 1}
    errors = [i for i, r in seed1.items() if not r["correct@3"]]

    wb = Workbook()
    ws = wb.active
    ws.title = "errors"
    head = ["id", "form", "category", "table", "question", "gold code", "gold answer", "model code (final attempt)",
            "model answer / error", "attempts", "HINT: outcome", "HINT: answer shape (gold -> model)",
            "HINT: numeric gap", "AUTO pre-tag (verify!)", "AUTO rule evidence", "wrong in all 3 seeds?", "QLoRA 7B correct (of 3)", "teacher correct (of 3)",
            "YOUR error category", "YOUR likely cause", "YOUR notes"]
    ws.append(head)
    for i in sorted(errors, key=lambda k: (hum[k]["category"], k)):
        it, c = hum[i], last.get(i, {})
        crashed = not c.get("ok", False)
        etype = ""
        if crashed:
            m = re.findall(r"(\w+(?:Error|Exception))", c.get("error", ""))
            etype = m[-1] if m else "error"
        gk, mk = it.get("answer_type", kind(it.get("gold_preview"))), ("--" if crashed else kind(c.get("result_preview")))
        gap = ""
        gn, mn = num(it.get("gold_preview")), num(c.get("result_preview"))
        if gn is not None and mn is not None:
            gap = f"{(mn - gn) / abs(gn) * 100:+.1f}%" if gn else f"{mn - gn:+g}"
        outcome = (f"crash: {etype}" if crashed else
                   "empty result" if not (c.get("result_preview") or "").strip() else "runs, wrong answer")
        ws.append([i, it["form"], it["category"], it["table"], it["question"], it["code"],
                   (it.get("gold_preview") or "")[:500], c.get("code", ""),
                   (c.get("error", "")[-400:] if crashed else (c.get("result_preview") or "")[:500]),
                   c.get("attempt", 0) + 1, outcome, f"{gk} -> {mk}", gap,
                   *auto_tag(it["code"], c.get("code", ""), crashed, gk, mk, gn, mn),
                   "yes" if not any(ok3[i]) else "no", sum(ok7[i]), sum(okt[i]), "", "", ""])
    widths = [7, 9, 10, 18, 45, 45, 25, 45, 35, 8, 22, 18, 10, 20, 35, 10, 10, 10, 22, 30, 25]
    for k, w in enumerate(widths):
        ws.column_dimensions[chr(65 + k)].width = w
    for cell in ws[1]:
        cell.font = Font(bold=True)
        if cell.value.startswith("YOUR"):
            cell.fill = PatternFill("solid", fgColor="FFF2CC")
        elif cell.value.startswith("HINT") or cell.value.startswith("AUTO"):
            cell.fill = PatternFill("solid", fgColor="DDEBF7")
    for r in ws.iter_rows(min_row=2):
        for cell in r:
            cell.alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "F2"
    ws.auto_filter.ref = ws.dimensions

    cats = wb.create_sheet("my categories")
    cats.append(["Your category name", "Definition (your words)", "Count (auto)", "Example ids"])
    names = list(AUTO_TAGS) + [""] * 6
    for r, nm in enumerate(names, start=2):
        cats.append([nm, AUTO_TAGS.get(nm, ""), f'=COUNTIF(errors!S:S,A{r})', ""])
    cats.column_dimensions["A"].width = 28
    cats.column_dimensions["B"].width = 60
    dv = DataValidation(type="list", formula1=f"='my categories'!$A$2:$A${len(AUTO_TAGS) + 7}", allow_blank=True)
    ws.add_data_validation(dv)
    dv.add(f"S2:S{ws.max_row}")

    info = wb.create_sheet("read me")
    for line in [
        "Errors of the main approach (QLoRA 3B, seed-1 adapter) on the 307 human questions, after up to 3 repairs.",
        f"{len(errors)} errors in total (the guideline asks for at least 50 to be categorised).",
        "Blue HINT/AUTO columns are computed mechanically by rules in the script (crash type, answer shape, numeric gap, "
        "and a rule-based pre-tag comparing the gold and model code). They are suggestions, not your categories.",
        "Yellow YOUR columns are yours: check each AUTO pre-tag against the two codes, pick the right category from the "
        "dropdown (rename or add categories in 'my categories'), and write the likely cause in your own words.",
        "In the report, describe this as rule-based pre-tagging followed by manual verification.",
        "'wrong in all 3 seeds' = a stable error rather than sampling noise. '7B / teacher correct' shows whether a "
        "bigger model solves it.",
        "Generated by sempandas_bn/make_report_assets.py from runpod_full_run/ (no numbers typed by hand)."]:
        info.append([line])
    info.column_dimensions["A"].width = 140
    wb.move_sheet("read me", offset=-2)
    dst = OUT / "error_analysis.xlsx"
    if user_filled(dst):        # never overwrite the user's verified categories
        dst = OUT / "error_analysis_NEW.xlsx"
        print(f"error_analysis.xlsx already has your categories: kept it, wrote the fresh sheet to {dst.name}")
    wb.save(dst)
    return len(errors), len(seed1)


def user_filled(path):
    """True if the sheet exists and the user has filled at least one YOUR error category."""
    if not path.exists():
        return False
    from openpyxl import load_workbook
    ws = load_workbook(path, read_only=True)["errors"]
    head = [c.value for c in next(ws.iter_rows(max_row=1))]
    k = head.index("YOUR error category")
    return any(len(r) > k and r[k] for r in ws.iter_rows(min_row=2, values_only=True))


def build_error_table():
    """Error-analysis table from the user's VERIFIED categories (YOUR column). Until filled, writes a placeholder."""
    path = OUT / "error_analysis.xlsx"
    if not user_filled(path) and user_filled(PROJ / "error_analysis" / "error_analysis.xlsx"):
        path = PROJ / "error_analysis" / "error_analysis.xlsx"  # the verified sheet shipped with the code package
    if not user_filled(path):
        (TAB / "t_errors.tex").write_text(
            "% Fill the YOUR error category column in error_analysis.xlsx, then rerun make_report_assets.py.\n"
            "\\begin{table}[t]\\centering\\small\\caption{Error categories of the main approach (to be filled).}"
            "\\label{tab:errors}\\fbox{\\parbox{0.8\\linewidth}{\\centering Fill the error sheet first.}}\\end{table}\n",
            encoding="utf-8")
        return 0
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    ws = wb["errors"]
    rows = list(ws.iter_rows(values_only=True))
    h = rows[0]
    K, C, F, I, S7, T = (h.index("YOUR error category"), h.index("category"), h.index("form"), h.index("id"),
                         h.index("QLoRA 7B correct (of 3)"), h.index("teacher correct (of 3)"))
    data = [r for r in rows[1:] if len(r) > K and r[K]]
    defs = {r[0]: r[1] for r in wb["my categories"].iter_rows(min_row=2, values_only=True) if len(r) > 1 and r[0]}
    cnt = Counter(r[K] for r in data)
    out = []
    for cat, n in cnt.most_common():
        sub = [r for r in data if r[K] == cat]
        top = Counter(r[C] for r in sub).most_common(2)
        out.append([esc(cat), n, f"{100 * n / len(data):.0f}\\%", esc(", ".join(f"{c} {k}" for c, k in top)),
                    sum(1 for r in sub if (r[S7] or 0) >= 2), sum(1 for r in sub if (r[T] or 0) >= 2),
                    esc(", ".join(str(r[I]) for r in sub[:3]))])
    table("t_errors", f"Error categories of the main approach (QLoRA 3B, seed-1 adapter) on the human set: "
          f"{len(data)} errors, rule-based pre-tagging followed by manual verification.", "tab:errors",
          "lrrlrrl", ["Category", "$n$", "Share", "Most common query types", "7B fixes", "Teacher fixes", "Examples"],
          out, note="``7B fixes'' / ``Teacher fixes'' = items that model answers correctly in at least 2 of 3 runs.",
          size=r"\footnotesize")
    return len(data)


def build_preview(tables, figs):
    body = [r"\documentclass[11pt]{article}", r"\usepackage[margin=2cm]{geometry}",
            r"\usepackage{booktabs,graphicx,listings,fontspec}",
            r"\IfFontExistsTF{Noto Sans Bengali}{\newfontfamily\bn{Noto Sans Bengali}}{\newcommand\bn{}}",
            r"\lstset{basicstyle=\ttfamily\scriptsize,breaklines=true,columns=fullflexible,escapeinside={(*@}{@*)}}",
            r"\begin{document}", r"\section*{SemPandas-BN report assets (preview only, not the report)}"]
    body += [f"\\input{{tables/{t}}}" for t in tables]
    body += [r"\clearpage"] + [f"\\begin{{figure}}[h]\\centering\\includegraphics[width=0.8\\linewidth]{{figures/{f}}}"
                               f"\\caption*{{\\texttt{{{esc(f)}}}}}\\end{{figure}}" for f in figs]
    body += [r"\clearpage\section*{Appendix}", r"\input{appendix_settings}", r"\input{appendix_prompts}",
             r"\end{document}"]
    (OUT / "preview.tex").write_text("\n".join(body), encoding="utf-8")


def main():
    for d in (OUT, TAB, FIG):
        d.mkdir(parents=True, exist_ok=True)
    tables = build_tables()
    figs = build_figures()
    build_appendix()
    n_err, n = build_error_sheet()
    n_ver = build_error_table()
    tables.append("t_errors")
    build_preview(tables, figs)
    print(f"verified error categories in t_errors: {n_ver}")
    print(f"tables: {len(tables)}  figures: {len(figs)}  errors in sheet: {n_err} of {n} human items -> {OUT}")


if __name__ == "__main__":
    main()
