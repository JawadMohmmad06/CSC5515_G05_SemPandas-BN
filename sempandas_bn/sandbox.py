"""Sandboxed pandas executor: the agent's only tool.

Each call runs in a fresh Python subprocess with:
  * a wall-clock timeout and CPU / memory limits,
  * an audit hook that blocks network, subprocesses, and file writes/reads outside
    the Python installation (the CSV is loaded *before* the lock is applied),
  * pandas/numpy preloaded and the table available as `df`.
The code must put its answer in a variable called `result`.
Returns ok / error (traceback) / a canonical, comparable form of the result.
"""
import json
import math
import os
import subprocess
import sys
import time

_CHILD = r'''
import sys, json, io, contextlib, traceback, resource, math
resource.setrlimit(resource.RLIMIT_CPU, (20, 20))
try:
    resource.setrlimit(resource.RLIMIT_AS, (4 << 30, 4 << 30))
except Exception:
    pass
req = json.loads(sys.stdin.read())
import numpy as np, pandas as pd
import re, datetime, collections, itertools, statistics
df = pd.read_csv(req["csv"], parse_dates=req.get("dates") or False)
import os
ALLOWED = tuple(sorted({os.path.realpath(p) for p in [sys.prefix, sys.base_prefix, sys.exec_prefix,
                        "/usr/lib", "/usr/share/zoneinfo", *sys.path] if p and os.path.isdir(p)}))
_realpath = os.path.realpath
BLOCK_PREFIX = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn", "os.fork",
                "os.spawn", "os.kill", "os.remove", "os.unlink", "os.rmdir", "os.rename",
                "os.mkdir", "shutil.", "ctypes.", "urllib.", "http.", "ftplib.", "smtplib.", "webbrowser.")
def hook(event, args):
    if event.startswith(BLOCK_PREFIX):
        raise PermissionError(f"sandbox: '{event}' is not allowed")
    if event == "open":
        path, mode = args[0], (args[1] or "r")
        if isinstance(path, int):
            return
        writing = any(c in str(mode) for c in "wax+")
        if writing or not _realpath(str(path)).startswith(ALLOWED):
            raise PermissionError(f"sandbox: file access to {path!r} is not allowed")
sys.addaudithook(hook)

def sc(v):
    if v is None: return None
    if isinstance(v, (np.generic,)): v = v.item()
    if isinstance(v, (pd.Timestamp, datetime.date, datetime.datetime)): return str(pd.Timestamp(v).date()) if pd.Timestamp(v).time() == datetime.time(0) else str(v)
    if isinstance(v, pd.Timedelta): return v.total_seconds()
    if isinstance(v, float):
        if math.isnan(v): return None
        return round(v, 4)
    if isinstance(v, (int, bool, str)): return v
    return str(v)

def canon(x):
    if isinstance(x, pd.DataFrame):
        if not isinstance(x.index, pd.RangeIndex):
            x = x.reset_index()
        rows = [[sc(v) for v in r] for r in x.itertuples(index=False)]
        return {"kind": "table", "columns": [str(c) for c in x.columns], "rows": rows[:500], "n_rows": len(rows)}
    if isinstance(x, pd.Series):
        return canon(x.to_frame())
    if isinstance(x, pd.Index):
        return canon(pd.Series(list(x)).to_frame())
    if isinstance(x, (list, tuple, set, np.ndarray)):
        return canon(pd.Series(list(x)).to_frame())
    if isinstance(x, dict):
        return canon(pd.Series(x).to_frame())
    return {"kind": "scalar", "value": sc(x)}

buf = io.StringIO()
out = {"ok": False}
try:
    ns = {"pd": pd, "np": np, "df": df, "re": re, "datetime": datetime}
    with contextlib.redirect_stdout(buf):
        exec(compile(req["code"], "<agent_code>", "exec"), ns)
    if "result" not in ns:
        raise NameError("the code must assign the final answer to a variable named `result`")
    r = ns["result"]
    out = {"ok": True, "result": canon(r), "preview": repr(r)[:800]}
except BaseException as e:
    tb = traceback.format_exc(limit=3)
    out = {"ok": False, "error": tb[-1500:]}
out["stdout"] = buf.getvalue()[-500:]
sys.__stdout__.write("\n@@RESULT@@" + json.dumps(out, ensure_ascii=False, default=str))
'''


def execute(code: str, csv_path: str, timeout: float = 15.0, parse_dates=None) -> dict:
    t0 = time.time()
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "1",
           "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "HOME": "/tmp"}
    try:
        p = subprocess.run([sys.executable, "-I", "-c", _CHILD],
                           input=json.dumps({"code": code, "csv": str(csv_path), "dates": parse_dates or []}),
                           capture_output=True, text=True, timeout=timeout, env=env, cwd="/tmp")
        raw = p.stdout
        if "@@RESULT@@" in raw:
            out = json.loads(raw.rsplit("@@RESULT@@", 1)[1])
        else:
            out = {"ok": False, "error": (p.stderr or "no output")[-1500:]}
    except subprocess.TimeoutExpired:
        out = {"ok": False, "error": f"TimeoutError: execution exceeded {timeout}s"}
    out["elapsed_s"] = round(time.time() - t0, 3)
    return out


# ---------- result comparison (execution accuracy) ----------

def _flatten(res):
    """Turn a canonical result into (list_of_row_tuples) ignoring column names."""
    if res is None:
        return None
    if res["kind"] == "scalar":
        return [(res["value"],)]
    rows = res["rows"]
    if len(rows) == 1 and len(rows[0]) == 1:
        return [(rows[0][0],)]
    return [tuple(r) for r in rows]


def _num_eq(a, b, tol=1e-3):
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if math.isnan(a) and math.isnan(b):
            return True
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return str(a).strip() == str(b).strip()


def _row_eq(r1, r2):
    if len(r1) != len(r2):
        return False
    return all(_num_eq(a, b) for a, b in zip(r1, r2))


def _rows_match(g, p):
    if len(g) != len(p):
        return False
    return all(_row_eq(a, b) for a, b in zip(g, p))


def results_equal(gold, pred, order_matters: bool = False) -> bool:
    g, p = _flatten(gold), _flatten(pred)
    if g is None or p is None:
        return False
    key = lambda r: json.dumps(r, default=str, sort_keys=True)
    candidates = [(g, p)]
    if not order_matters:
        candidates.append((sorted(g, key=key), sorted(p, key=key)))
    for gg, pp in candidates:
        if _rows_match(gg, pp):
            return True
    # tolerate extra/missing columns when the row count matches: compare the
    # columns of the narrower result against a same-width projection of the wider one
    if len(g) == len(p) and g and p and len(g[0]) != len(p[0]):
        w = min(len(g[0]), len(p[0]))
        for gg, pp in candidates:
            for proj_g in (lambda r: r[-w:], lambda r: r[:w]):
                for proj_p in (lambda r: r[-w:], lambda r: r[:w]):
                    a = [proj_g(r) for r in gg]
                    b = [proj_p(r) for r in pp]
                    if not order_matters:
                        a, b = sorted(a, key=key), sorted(b, key=key)
                    if _rows_match(a, b):
                        return True
    return False


def is_trivial(out: dict) -> bool:
    """Empty / None / all-NaN results are 'trivial' (filtered in data gen, trigger repair in the agent)."""
    if not out.get("ok"):
        return True
    r = out["result"]
    if r["kind"] == "scalar":
        return r["value"] is None or r["value"] == ""
    return r["n_rows"] == 0 or all(all(v is None for v in row) for row in r["rows"])
