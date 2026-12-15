"""SemPandas-BN-Human annotation tool: write the 300 human test questions quickly.

No language model is involved (proposal section 3.1: no LLM writes or paraphrases test questions).
The tool only stores tables, runs YOUR gold code in the same sandbox the evaluation uses, checks the
result is non-trivial, tracks quotas, warns about near-duplicates and exports the files you need.

Start:  python annotate.py      then open http://127.0.0.1:7861
Data:   human_set/  (tables/, human_items.jsonl, exports)
"""
import base64
import json
import os
import random
import re
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
os.environ.setdefault("SP_ROOT", str(PROJECT / "app_data"))

import pandas as pd  # noqa: E402

from app import with_real_header  # noqa: E402  (header-row detection + date normalization)
from sandbox import execute, is_trivial  # noqa: E402

HS = Path(os.environ.get("SP_HUMAN_SET", PROJECT / "human_set"))
TABLES = HS / "tables"
ITEMS = HS / "human_items.jsonl"
TABLE_META = HS / "tables.json"
TABLES.mkdir(parents=True, exist_ok=True)
PORT = int(os.environ.get("SP_ANNOTATE_PORT", "7861"))

CATEGORIES = ["filter", "groupby", "pivot", "date", "string", "join", "multi-step"]
FORMS = ["bangla", "banglish", "mixed"]
QUOTA = {"total": 300, "form": {"bangla": 100, "banglish": 100, "mixed": 60}, "category": 25}
# the 30 synthetic training domains: test tables must come from OTHER domains (proposal section 3)
TRAIN_DOMAINS = json.loads((HERE / "train_domains.json").read_text()) if (HERE / "train_domains.json").exists() else []


# ---------------- storage ----------------

def load_items():
    if not ITEMS.exists():
        return []
    return [json.loads(l) for l in ITEMS.read_text(encoding="utf-8").splitlines() if l.strip()]


def save_items(items):
    tmp = ITEMS.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items), encoding="utf-8")
    tmp.replace(ITEMS)


def load_tables():
    return json.loads(TABLE_META.read_text(encoding="utf-8")) if TABLE_META.exists() else {}


def save_tables(meta):
    TABLE_META.write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def table_info(tid, meta):
    m = meta[tid]
    df = pd.read_csv(TABLES / f"{tid}.csv")
    cols = []
    for c in df.columns:
        dt = "date (text YYYY-MM-DD)" if c in m.get("date_cols", []) else str(df[c].dtype)
        cols.append({"name": c, "dtype": dt})
    prev = json.loads(df.head(15).to_json(orient="split", force_ascii=False))
    return {"id": tid, "domain": m["domain"], "source": m["source"], "rows": len(df), "columns": cols,
            "preview": {"columns": prev["columns"], "data": prev["data"]}}


def slug(s):
    s = re.sub(r"[^\w]+", "_", str(s), flags=re.UNICODE).strip("_").lower()
    return s[:40] or "table"


# ---------------- actions ----------------

def upload(filename, data, domain):
    domain = (domain or "").strip()
    if not domain:
        raise ValueError("Please type the domain/topic of this table (e.g. 'hospital pharmacy stock').")
    tmp = TABLES / f"_upload{Path(filename).suffix.lower()}"
    tmp.write_bytes(data)
    try:
        if tmp.suffix in (".xlsx", ".xls", ".xlsm"):
            frames = pd.read_excel(tmp, sheet_name=None, header=None)
        elif tmp.suffix in (".csv", ".txt"):
            frames = {Path(filename).stem: pd.read_csv(tmp, header=None)}
        else:
            raise ValueError("Upload an Excel (.xlsx/.xls) or CSV file.")
    finally:
        tmp.unlink(missing_ok=True)
    meta, added = load_tables(), []
    for name, raw in frames.items():
        df = with_real_header(raw)
        if df.empty:
            continue
        base = slug(Path(filename).stem) + ("" if len(frames) == 1 else "__" + slug(name))
        tid, k = base, 2
        while tid in meta:
            tid, k = f"{base}_{k}", k + 1
        df.to_csv(TABLES / f"{tid}.csv", index=False)
        meta[tid] = {"domain": domain, "source": f"{filename} / {name}", "date_cols": df.attrs.get("date_cols", []),
                     "added": datetime.now().isoformat(timespec="seconds")}
        added.append(tid)
    if not added:
        raise ValueError("No non-empty sheet found.")
    save_tables(meta)
    return {"added": added}


LIB = PROJECT / "human_set_library"


def library():
    """Candidate tables built by build_library.py (real public + synthetic, all on non-training topics)."""
    cat = json.loads((LIB / "library.json").read_text(encoding="utf-8")) if (LIB / "library.json").exists() else []
    meta = load_tables()
    used = {m.get("library_id") for m in meta.values()}
    out = []
    for c in cat:
        df = pd.read_csv(LIB / f"{c['id']}.csv")
        prev = json.loads(df.head(8).to_json(orient="split", force_ascii=False))
        out.append({**c, "added": c["id"] in used, "preview": {"columns": prev["columns"], "data": prev["data"]}})
    return out


def add_library(lid):
    cat = {c["id"]: c for c in json.loads((LIB / "library.json").read_text(encoding="utf-8"))}
    if lid not in cat:
        raise ValueError(f"Unknown library table {lid}")
    meta = load_tables()
    for tid, m in meta.items():
        if m.get("library_id") == lid:
            return {"added": [tid], "already": True}
    c = cat[lid]
    df = pd.read_csv(LIB / f"{lid}.csv")
    dates = [col for col in df.columns if not pd.api.types.is_numeric_dtype(df[col])
             and df[col].dropna().astype(str).str.fullmatch(r"\d{4}-\d{2}-\d{2}").mean() > 0.9]
    df.to_csv(TABLES / f"{lid}.csv", index=False)
    meta[lid] = {"domain": c["topic"], "source": f"{c['source']} [{c['licence']}]", "library_id": lid,
                 "date_cols": dates, "added": datetime.now().isoformat(timespec="seconds")}
    save_tables(meta)
    return {"added": [lid]}


def remove_table(tid):
    if any(it["table"] == tid for it in load_items()):
        raise ValueError("This table already has saved questions. Delete those questions first.")
    meta = load_tables()
    meta.pop(tid, None)
    save_tables(meta)
    (TABLES / f"{tid}.csv").unlink(missing_ok=True)
    return {"removed": tid}


def run(table, code):
    meta = load_tables()
    if table not in meta:
        raise ValueError("Choose a table first.")
    obs = execute(code, TABLES / f"{table}.csv")
    out = {"ok": bool(obs.get("ok")), "trivial": is_trivial(obs), "error": (obs.get("error") or "")[-700:],
           "preview": (obs.get("preview") or "")[:1500], "result": obs.get("result"), "seconds": obs.get("elapsed_s")}
    if out["ok"]:
        r = obs["result"]
        out["answer_type"] = "scalar" if r["kind"] == "scalar" else ("series" if len(r["columns"]) <= 2 else "dataframe")
    return out


def _grams(t):
    t = " ".join(t.lower().split())
    return {t[i:i + 3] for i in range(max(len(t) - 2, 1))}


def similar(question, table, exclude_id=None):
    g = _grams(question)
    hits = []
    for it in load_items():
        if it["id"] == exclude_id:
            continue
        h = _grams(it["question"])
        j = len(g & h) / max(len(g | h), 1)
        if j >= 0.6:
            hits.append({"id": it["id"], "question": it["question"], "similarity": round(j, 2),
                         "same_table": it["table"] == table})
    return sorted(hits, key=lambda x: -x["similarity"])[:3]


def save(req):
    q = (req.get("question") or "").strip()
    if not q:
        raise ValueError("Question is empty.")
    if req.get("form") not in FORMS:
        raise ValueError("Choose the language form.")
    if req.get("category") not in CATEGORIES:
        raise ValueError("Choose the category.")
    res = run(req.get("table"), req.get("code") or "")
    if not res["ok"]:
        raise ValueError("Gold code does not run. Fix it first:\n" + res["error"][-300:])
    if res["trivial"]:
        raise ValueError("Gold code returns an empty / trivial result. The guidelines require a non-trivial answer.")
    items = load_items()
    meta = load_tables()
    item = {"question": q, "form": req["form"], "category": req["category"],
            "order_matters": bool(req.get("order_matters")), "code": req["code"].strip(),
            "table": req["table"], "csv": str(TABLES / f"{req['table']}.csv"), "csv_id": req["table"],
            "domain": meta[req["table"]]["domain"], "answer_type": res["answer_type"],
            "gold": res["result"], "gold_preview": res["preview"][:800], "notes": (req.get("notes") or "").strip(),
            "author": "human", "updated": datetime.now().isoformat(timespec="seconds")}
    if req.get("id"):
        for i, it in enumerate(items):
            if it["id"] == req["id"]:
                item["id"] = it["id"]
                item["created"] = it.get("created", item["updated"])
                items[i] = item
                break
        else:
            raise ValueError("Item to update not found.")
    else:
        n = max([int(it["id"][1:]) for it in items] + [0]) + 1
        item["id"] = f"h{n:03d}"
        item["created"] = item["updated"]
        items.append(item)
    save_items(items)
    return {"saved": item["id"], "similar": similar(q, req["table"], item["id"])}


def delete(item_id):
    items = [it for it in load_items() if it["id"] != item_id]
    save_items(items)
    return {"deleted": item_id}


def progress():
    items = load_items()
    meta = load_tables()
    form = {f: sum(it["form"] == f for it in items) for f in FORMS}
    cat = {c: sum(it["category"] == c for it in items) for c in CATEGORIES}
    per_table = {t: sum(it["table"] == t for it in items) for t in meta}
    domains = sorted({m["domain"] for m in meta.values()})
    clash = [d for d in domains if d.lower() in {x.lower() for x in TRAIN_DOMAINS}]
    return {"total": len(items), "quota": QUOTA, "form": form, "category": cat, "per_table": per_table,
            "n_tables": len(meta), "n_domains": len(domains), "domain_clash": clash, "train_domains": TRAIN_DOMAINS,
            "items": [{k: it[k] for k in ("id", "question", "form", "category", "table", "answer_type")}
                      for it in reversed(items)]}


def export():
    items = load_items()
    if not items:
        raise ValueError("Nothing to export yet.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    ev = HS / "human.jsonl"   # evaluation-ready (evaluate.py --human human_set/human.jsonl)
    ev.write_text("".join(json.dumps(it, ensure_ascii=False) + "\n" for it in items), encoding="utf-8")
    pd.DataFrame([{k: it.get(k) for k in ("id", "table", "domain", "form", "category", "question", "code",
                                          "answer_type", "order_matters", "gold_preview", "notes")}
                  for it in items]).to_excel(HS / f"human_set_{stamp}.xlsx", index=False)
    # second annotator: stratified random 10% (min 30), WITHOUT the gold code/answer (proposal section 3.1)
    rng = random.Random(5515)
    k = max(30, round(0.1 * len(items))) if len(items) >= 30 else len(items)
    by_form = {f: [it for it in items if it["form"] == f] for f in FORMS}
    sample = []
    for f, lst in by_form.items():
        take = round(k * len(lst) / len(items))
        sample += rng.sample(lst, min(take, len(lst)))
    rest = [it for it in items if it not in sample]
    sample += rng.sample(rest, max(0, min(k - len(sample), len(rest))))
    sample = sorted(sample[:k], key=lambda it: it["id"])
    rows = [{"id": it["id"], "table_file": f"{it['table']}.csv", "question": it["question"],
             "a_language_form (bangla/banglish/mixed)": "", "b_category (filter/groupby/pivot/date/string/join/multi-step)": "",
             "c_valid_or_ambiguous": "", "d_your_pandas_code": ""} for it in sample]
    pd.DataFrame(rows).to_excel(HS / "second_annotator_sheet.xlsx", index=False)
    (HS / "second_annotator_ids.json").write_text(json.dumps([it["id"] for it in sample]), encoding="utf-8")
    d = HS.name
    return {"files": [f"{d}/human.jsonl (for evaluation)", f"{d}/human_set_{stamp}.xlsx (all questions, readable)",
                      f"{d}/second_annotator_sheet.xlsx (give this to your second annotator)"],
            "items": len(items), "second_annotator_items": len(rows)}


# ---------------- http ----------------

class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        try:
            if self.path in ("/", "/index.html"):
                return self._send(200, (HERE / "annotate_ui.html").read_bytes(), "text/html; charset=utf-8")
            if self.path == "/progress":
                return self._send(200, progress())
            if self.path == "/tables":
                meta = load_tables()
                return self._send(200, [table_info(t, meta) for t in meta])
            if self.path == "/library":
                return self._send(200, library())
            if self.path.startswith("/item/"):
                iid = self.path.split("/")[-1]
                for it in load_items():
                    if it["id"] == iid:
                        return self._send(200, it)
                return self._send(404, {"error": "not found"})
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})

    def do_POST(self):
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/upload":
                return self._send(200, upload(req["filename"], base64.b64decode(req["data"]), req.get("domain")))
            if self.path == "/run":
                return self._send(200, run(req.get("table"), req.get("code") or ""))
            if self.path == "/similar":
                return self._send(200, similar(req.get("question", ""), req.get("table"), req.get("id")))
            if self.path == "/save":
                return self._send(200, save(req))
            if self.path == "/delete":
                return self._send(200, delete(req["id"]))
            if self.path == "/add_library":
                return self._send(200, add_library(req["id"]))
            if self.path == "/remove_table":
                return self._send(200, remove_table(req["id"]))
            if self.path == "/export":
                return self._send(200, export())
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": str(e)})


if __name__ == "__main__":
    print(f"SemPandas-BN annotation tool: open http://127.0.0.1:{PORT}   (data in {HS})", flush=True)
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
