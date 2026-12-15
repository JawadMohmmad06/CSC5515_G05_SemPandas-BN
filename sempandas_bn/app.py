"""SemPandas-BN web app: upload an Excel/CSV file and ask questions in Bangla / Banglish / English.

Runs fully on this computer:
  * llama.cpp `llama-server` serves Qwen2.5-Coder-3B-Instruct (4-bit) + the SemPandas-BN QLoRA adapter
  * the agent writes pandas code, runs it in the same sandbox as the experiments, and repairs on errors
Start:  python app.py      then open http://127.0.0.1:7860
"""
import ast
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
APP_DATA = PROJECT / "app_data"
os.environ.setdefault("SP_ROOT", str(APP_DATA))

import pandas as pd  # noqa: E402

from common import extract_code  # noqa: E402
from prompts import build_messages, code_block, describe_table, repair_msg  # noqa: E402
from sandbox import execute, is_trivial  # noqa: E402

MODEL = PROJECT / "app_models" / "qwen2.5-coder-3b-instruct-q4_k_m.gguf"
LORA = PROJECT / "app_models" / "sempandas_lora.gguf"
LLM_PORT = int(os.environ.get("SP_LLM_PORT", "18081"))  # 8081 clashes with Expo/React Native dev servers
APP_PORT = int(os.environ.get("SP_APP_PORT", "7860"))
MAX_REPAIRS = 3
UPLOADS = APP_DATA / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)
HISTORY = APP_DATA / "question_log.jsonl"


# ---------------- model server ----------------

def llm_alive():
    try:
        r = urllib.request.urlopen(f"http://127.0.0.1:{LLM_PORT}/health", timeout=2)
        return json.loads(r.read()).get("status") == "ok"   # make sure it is llama-server, not another program
    except Exception:
        return False


def start_llm():
    if llm_alive():
        return None
    exe = shutil.which("llama-server") or "/opt/homebrew/bin/llama-server"
    log = open(APP_DATA / "llama_server.log", "w")
    proc = subprocess.Popen([exe, "-m", str(MODEL), "--lora", str(LORA), "--port", str(LLM_PORT),
                             "--host", "127.0.0.1", "-c", "8192", "-ngl", "99", "--parallel", "1"],
                            stdout=log, stderr=subprocess.STDOUT)
    print("starting model server (llama.cpp) ...", flush=True)
    for _ in range(180):
        if llm_alive():
            print("model ready", flush=True)
            return proc
        if proc.poll() is not None:
            sys.exit(f"llama-server exited; see {APP_DATA / 'llama_server.log'}")
        time.sleep(1)
    sys.exit("model server did not start in 3 minutes")


def chat(messages, use_adapter=True, temperature=0.2):
    body = {"messages": messages, "temperature": temperature, "top_p": 0.95, "max_tokens": 700,
            "lora": [{"id": 0, "scale": 1.0 if use_adapter else 0.0}]}
    req = urllib.request.Request(f"http://127.0.0.1:{LLM_PORT}/v1/chat/completions",
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"]


# ---------------- files ----------------

def safe_sheet_name(name, i):
    s = re.sub(r"[^\w\-]+", "_", str(name), flags=re.UNICODE).strip("_")
    return f"{i:02d}_{s or 'sheet'}"


_DMY = re.compile(r"^(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{4})$")          # 29/10/1994, 20-12-2026, 01.04.1962
_YMD = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})(?:[ T]00:00:00(?:\.0+)?)?$")  # 1967-10-05 00:00:00


def normalize_dates(s: pd.Series):
    """If every value in a text column is a date (in any of the usual Bangladeshi spellings,
    day first), return them as YYYY-MM-DD; otherwise None. Phone numbers etc. never match."""
    if len(s) == 0:
        return None
    out = []
    for v in s:
        m = _DMY.match(v)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            m = _YMD.match(v)
            if not m:
                return None
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        try:
            out.append(pd.Timestamp(year=y, month=mo, day=d).strftime("%Y-%m-%d"))
        except ValueError:
            return None
    return pd.Series(out, index=s.index)


def with_real_header(raw: pd.DataFrame) -> pd.DataFrame:
    """Many Bangladeshi forms start with title rows above the real header.
    Use the first row (within the top 15) that fills most columns with distinct text labels."""
    raw = raw.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if raw.empty:
        return raw
    width = raw.shape[1]
    hdr = 0
    for i in range(min(15, len(raw))):
        vals = [v for v in raw.iloc[i].tolist() if pd.notna(v)]
        texty = [v for v in vals if isinstance(v, str) and v.strip()]
        if len(vals) >= max(2, 0.6 * width) and len(texty) >= 0.8 * len(vals) and len(set(texty)) == len(texty):
            hdr = i
            break
    names, seen = [], {}
    for j, v in enumerate(raw.iloc[hdr].tolist()):
        n = " ".join(str(v).split()) if pd.notna(v) and str(v).strip() else f"column_{j + 1}"
        seen[n] = seen.get(n, 0) + 1
        names.append(n if seen[n] == 1 else f"{n}_{seen[n]}")
    df = raw.iloc[hdr + 1:].reset_index(drop=True)
    df.columns = names
    # re-infer types now that the header row is gone, but keep codes such as phone numbers
    # ("01718...") and IDs with leading zeros as text
    df = pd.read_csv(io.StringIO(df.to_csv(index=False)), dtype=str)
    for c in df.columns:
        s = df[c].dropna().str.strip()
        iso = normalize_dates(s)
        if iso is not None:
            df.loc[s.index, c] = iso
            df.attrs.setdefault("date_cols", []).append(c)
            continue
        if len(s) and not s.str.match(r"^0\d").any():
            num = pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")
            if num.notna().all():
                df[c] = pd.to_numeric(df[c].str.replace(",", "", regex=False))
    return df


def handle_upload(filename, data):
    sid = uuid.uuid4().hex[:12]
    d = UPLOADS / sid
    d.mkdir()
    ext = Path(filename).suffix.lower()
    raw = d / f"original{ext}"
    raw.write_bytes(data)
    if ext in (".xlsx", ".xlsm", ".xls"):
        frames = pd.read_excel(raw, sheet_name=None, header=None)
    elif ext in (".csv", ".txt"):
        frames = {Path(filename).stem: pd.read_csv(raw, header=None)}
    else:
        raise ValueError("Please upload an Excel (.xlsx/.xls) or CSV file.")
    sheets = []
    for i, (name, df) in enumerate(frames.items()):
        df = with_real_header(df)
        if df.empty:
            continue
        csv = d / f"{safe_sheet_name(name, i)}.csv"
        df.to_csv(csv, index=False)
        dates = df.attrs.get("date_cols", [])
        Path(str(csv) + ".dates.json").write_text(json.dumps(dates, ensure_ascii=False))
        sheets.append({"id": csv.name, "name": str(name), "rows": len(df), "cols": len(df.columns),
                       "columns": [{"name": c, "dtype": "date" if c in dates else str(df[c].dtype)} for c in df.columns],
                       "preview": json.loads(df.head(8).to_json(orient="split", date_format="iso", force_ascii=False))})
    if not sheets:
        raise ValueError("The file has no non-empty sheets.")
    return {"session": sid, "filename": filename, "sheets": sheets}


def csv_path(session, sheet):
    if not re.fullmatch(r"[0-9a-f]{12}", session or ""):
        raise ValueError("bad session")
    p = (UPLOADS / session / sheet).resolve()
    if p.parent != (UPLOADS / session).resolve() or not p.exists():
        raise ValueError("sheet not found")
    return p


# ---------------- agent ----------------

_WHO = re.compile(r"(\bkar\b|\bke\b|\bkara\b|\bkader\b|\bwho\b|\bwhose\b|\bnaam\b|\bname\b|"
                  r"কার|কারা|কাদের|^কে\s|\sকে[\s?]|নাম)", re.I)


def check(question, code, obs, path):
    """Decide whether an executed answer is acceptable; if not, return the repair hint."""
    if not obs.get("ok") or is_trivial(obs):
        hint = repair_msg(obs)
        if "KeyError" in (obs.get("error") or ""):
            hint += "\nThe exact column names are: " + ", ".join(repr(c) for c in pd.read_csv(path, nrows=0).columns)
        if obs.get("ok") and code.count("==") + code.count("&") >= 2:
            hint += ("\nYour filter has several conditions. Keep ONLY the conditions that the question "
                     "explicitly mentions and remove every other condition.")
        return False, hint
    res = obs["result"]
    scalar = res["kind"] == "scalar"
    val = res.get("value") if scalar else None
    filtered = "==" in code or ">" in code or "<" in code or ".str." in code
    if scalar and filtered and (val == 0 or val is False):
        return False, ("Your filter matched no rows (the result is " + repr(val) + "). Keep ONLY the conditions "
                       "that the question explicitly mentions, and match values exactly as they appear in the sample rows. "
                       "Reply with only the corrected ```python code block.")
    asks_count = re.search(r"koto|kto|koyta|koyjon|kotojon|কত|কয়|কতজন|how many|count|total|mot\b|মোট", question, re.I)
    if _WHO.search(question) and not asks_count and scalar and isinstance(val, (int, float, bool)):
        return False, ("The question asks WHO / whose / which person. Return the matching rows (or their name "
                       "columns), not a count or True/False. Reply with only the corrected ```python code block.")
    return True, ""


_MONTHS = {}
for _i, _names in enumerate([
        ("january", "jan", "জানুয়ারি", "জানুয়ারী"), ("february", "feb", "ফেব্রুয়ারি", "ফেব্রুয়ারী"),
        ("march", "mar", "মার্চ"), ("april", "apr", "এপ্রিল"), ("may", "মে"), ("june", "jun", "জুন"),
        ("july", "jul", "জুলাই"), ("august", "aug", "আগস্ট", "অগাস্ট"), ("september", "sep", "সেপ্টেম্বর"),
        ("october", "oct", "অক্টোবর"), ("november", "nov", "নভেম্বর"), ("december", "dec", "ডিসেম্বর")], 1):
    for _n in _names:
        _MONTHS[_n] = _i


def _mentioned(value, question: str) -> bool:
    """Is this filter value something the user actually wrote in the question?"""
    q = question.lower()
    v = str(value).strip().lower()
    if not v:
        return True
    if v in q:
        return True
    # dates / numbers: every digit group (without leading zeros) must appear in the question's digits
    groups = [g.lstrip("0") or "0" for g in re.findall(r"\d+", v)]
    if groups:
        q = q.translate(str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789"))  # Bangla digits
        for name, num in _MONTHS.items():
            if name in q:
                q += f" {num}"
        q_groups = {g.lstrip("0") or "0" for g in re.findall(r"\d+", q)}
        return all(g in q_groups for g in groups)
    return False


class _DropUnmentioned(ast.NodeTransformer):
    """Remove `& (df['col'] == 'value')` parts whose constant value is not in the question."""

    def __init__(self, question):
        self.question, self.dropped = question, []

    def _unmentioned(self, node):
        if isinstance(node, ast.Compare) and len(node.comparators) == 1 and isinstance(node.ops[0], ast.Eq):
            c = node.comparators[0]
            if isinstance(c, ast.Constant) and isinstance(c.value, str) and not _mentioned(c.value, self.question):
                return True
        return False

    def visit_BinOp(self, node):
        self.generic_visit(node)
        if isinstance(node.op, ast.BitAnd):
            if self._unmentioned(node.right):
                self.dropped.append(ast.unparse(node.right))
                return node.left
            if self._unmentioned(node.left):
                self.dropped.append(ast.unparse(node.left))
                return node.right
        return node


def relax(code: str, question: str):
    try:
        t = _DropUnmentioned(question)
        tree = t.visit(ast.parse(code))
        return (ast.unparse(tree), t.dropped) if t.dropped else (None, [])
    except Exception:
        return None, []


def run_one(msgs, use_adapter, temperature, path, dates, question):
    code = extract_code(chat(msgs, use_adapter, temperature=temperature))
    obs = execute(code, path, parse_dates=dates)
    good, hint = check(question, code, obs, path)
    if not good and obs.get("ok"):
        # the model often adds filter conditions the user never asked for; drop them and re-run
        relaxed, dropped = relax(code, question)
        if relaxed:
            obs2 = execute(relaxed, path, parse_dates=dates)
            good2, hint2 = check(question, relaxed, obs2, path)
            if good2:
                obs2["note"] = "Removed condition(s) not in your question: " + "; ".join(dropped)
                return relaxed, obs2, True, ""
    return code, obs, good, hint


def record(attempt, code, obs, good, model):
    return {"attempt": attempt, "code": code, "ok": bool(obs.get("ok")), "good": good,
            "error": (obs.get("error") or "")[-900:], "result": obs.get("result"),
            "preview": (obs.get("preview") or "")[:2000], "elapsed_s": obs.get("elapsed_s"), "model": model,
            "note": obs.get("note", "")}


def ask(session, sheet, question, use_adapter=True):
    path = csv_path(session, sheet)
    dp = Path(str(path) + ".dates.json")
    dates = json.loads(dp.read_text()) if dp.exists() else []
    t0 = time.time()
    model = "fine-tuned (QLoRA)" if use_adapter else "base 3B"
    first_msgs = build_messages(describe_table(path, parse_dates=dates), question)
    msgs, attempts = first_msgs, []
    for attempt in range(MAX_REPAIRS + 1):
        # first try is near-greedy; repairs sample more freely so the model does not repeat the same bug
        code, obs, good, hint = run_one(msgs, use_adapter, 0.2 if attempt == 0 else 0.8, path, dates, question)
        attempts.append(record(attempt, code, obs, good, model))
        if good:
            break
        msgs = msgs + [{"role": "assistant", "content": code_block(code)}, {"role": "user", "content": hint}]
    if use_adapter and not attempts[-1]["good"]:
        # safety net: the base model (adapter off), with one repair of its own
        msgs = first_msgs
        for k in range(2):
            code, obs, good, hint = run_one(msgs, False, 0.2 if k == 0 else 0.8, path, dates, question)
            attempts.append(record(len(attempts), code, obs, good, "base 3B (fallback)"))
            if good:
                model = "base 3B (fallback after fine-tuned failed)"
                break
            msgs = msgs + [{"role": "assistant", "content": code_block(code)}, {"role": "user", "content": hint}]
    out = {"question": question, "attempts": attempts, "answered": attempts[-1]["good"],
           "seconds": round(time.time() - t0, 1), "model": model}
    with open(HISTORY, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "file": session, "sheet": sheet,
                            "question": question, "model": out["model"], "answered": out["answered"],
                            "tool_calls": len(attempts), "final_code": attempts[-1]["code"]},
                           ensure_ascii=False) + "\n")
    return out


# ---------------- http ----------------

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, (HERE / "app_ui.html").read_bytes(), "text/html; charset=utf-8")
        if self.path == "/health":
            return self._send(200, {"model": llm_alive()})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > 60 * 1024 * 1024:
                return self._send(413, {"error": "File too large (max 40 MB)."})
            req = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/upload":
                return self._send(200, handle_upload(req["filename"], base64.b64decode(req["data"])))
            if self.path == "/ask":
                q = (req.get("question") or "").strip()
                if not q:
                    return self._send(400, {"error": "Please type a question."})
                return self._send(200, ask(req["session"], req["sheet"], q, bool(req.get("use_adapter", True))))
            self._send(404, {"error": "not found"})
        except Exception as e:
            self._send(400, {"error": f"{type(e).__name__}: {e}"})


def main():
    for p in (MODEL, LORA):
        if not p.exists():
            sys.exit(f"missing model file: {p}")
    proc = start_llm()
    srv = ThreadingHTTPServer(("127.0.0.1", APP_PORT), Handler)
    print(f"SemPandas-BN is running: open http://127.0.0.1:{APP_PORT}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if proc:
            proc.terminate()


if __name__ == "__main__":
    main()
