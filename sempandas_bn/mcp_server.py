"""SemPandas-BN as an MCP tool server, so any agent (Claude Code, Claude Desktop, Cursor, ...) can use it.

Tools
  describe_excel(file_path)                          -> sheets, columns, types, sample rows
  ask_excel(file_path, question, sheet, use_finetuned) -> answer computed by pandas code (Bangla/Banglish/English)
  run_pandas(file_path, code, sheet)                 -> run your own pandas code on the sheet in the sandbox

Same engine as the web app (app.py): local Qwen2.5-Coder-3B + SemPandas-BN QLoRA adapter via llama.cpp,
header-row detection, date normalization, sandboxed execution, repair loop, extra-condition removal,
base-model fallback. Everything runs on this computer; files are never sent anywhere.

Run (stdio):  .venv/bin/python sempandas_bn/mcp_server.py
"""
import atexit
import contextlib
import json
import os
import sys
from pathlib import Path

import app  # noqa: E402  (sets SP_ROOT, loads the engine)
from mcp.server.mcpserver import MCPServer
from mcp.types import ToolAnnotations
from sandbox import execute

server = MCPServer(
    name="sempandas-bn",
    instructions=(
        "Answer questions about Excel/CSV files written in Bangla, Banglish (romanized Bangla) or English. "
        "Call describe_excel first to see the sheets and exact column names, then ask_excel with the user's "
        "question in their own words. Answers are computed by running pandas code on the real data; always "
        "show the returned `code` to the user so they can check what was computed. Use run_pandas when you "
        "want to run specific pandas code yourself (the table is available as `df`, put the answer in `result`)."),
)

_cache = {}        # (path, size, mtime) -> upload info
_llm_proc = None


def _load(file_path: str):
    p = Path(os.path.expanduser(file_path)).resolve()
    if not p.is_file():
        raise ValueError(f"File not found: {p}")
    st = p.stat()
    key = (str(p), st.st_size, st.st_mtime)
    if key not in _cache:
        _cache[key] = app.handle_upload(p.name, p.read_bytes())
    return _cache[key]


def _sheet(info, sheet):
    sheets = info["sheets"]
    if sheet in (None, ""):
        return sheets[0]
    for i, s in enumerate(sheets):
        if str(sheet) in (s["name"], str(i)):
            return s
    raise ValueError(f"Sheet {sheet!r} not found. Available: {[s['name'] for s in sheets]}")


def _ensure_model():
    global _llm_proc
    if not app.llm_alive():
        with contextlib.redirect_stdout(sys.stderr):  # stdout is reserved for the MCP protocol
            _llm_proc = app.start_llm()
        if _llm_proc:
            atexit.register(_llm_proc.terminate)


def _answer(res, max_rows=50):
    if not res:
        return None
    if res["kind"] == "scalar":
        return res["value"]
    return {"columns": res["columns"], "rows": res["rows"][:max_rows], "total_rows": res["n_rows"],
            "truncated": res["n_rows"] > max_rows}


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def describe_excel(file_path: str) -> dict:
    """List the sheets of an Excel (.xlsx/.xls) or CSV file with their exact column names, column types
    and the first rows. Title rows above the real header are skipped and date columns are detected.

    Args:
        file_path: absolute path to the .xlsx, .xls or .csv file on this computer.
    """
    info = _load(file_path)
    return {"file": info["filename"], "sheets": [
        {"name": s["name"], "rows": s["rows"], "columns": s["columns"],
         "first_rows": {"columns": s["preview"]["columns"], "rows": s["preview"]["data"][:3]}}
        for s in info["sheets"]]}


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def ask_excel(file_path: str, question: str, sheet: str | None = None, use_finetuned: bool = True) -> dict:
    """Answer a question about a sheet of an Excel/CSV file. The question can be in Bangla
    (e.g. "জেলা অনুযায়ী মোট বিক্রি কত?"), Banglish (e.g. "kar jormodin 29th October 1994") or English.
    A local model writes pandas code, the code runs in a sandbox on the real data, errors are repaired
    automatically. Returns the computed answer plus the exact code, so the result can be checked.

    Args:
        file_path: absolute path to the .xlsx, .xls or .csv file.
        question: the question, in the user's own words.
        sheet: sheet name or index (default: first sheet).
        use_finetuned: True = SemPandas-BN fine-tuned model (default); False = base model, for comparison.
    """
    info = _load(file_path)
    s = _sheet(info, sheet)
    _ensure_model()
    out = app.ask(info["session"], s["id"], question, use_finetuned)
    last = out["attempts"][-1]
    return {
        "answered": out["answered"],
        "answer": _answer(last["result"]) if out["answered"] else None,
        "code": last["code"],
        "note": last.get("note") or None,
        "error": None if out["answered"] else (last["error"] or "no usable result after repairs")[-400:],
        "model": out["model"],
        "tool_calls": len(out["attempts"]),
        "seconds": out["seconds"],
        "sheet": s["name"],
    }


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def run_pandas(file_path: str, code: str, sheet: str | None = None) -> dict:
    """Run your own pandas code on a sheet, in the same sandbox (no network, no file access, 15 s limit).
    The sheet is loaded as `df` (`pd` and `np` are available). Put the final answer in a variable `result`.

    Args:
        file_path: absolute path to the .xlsx, .xls or .csv file.
        code: Python/pandas code, e.g. "result = df.groupby('জেলা').size()".
        sheet: sheet name or index (default: first sheet).
    """
    info = _load(file_path)
    s = _sheet(info, sheet)
    path = app.csv_path(info["session"], s["id"])
    dp = Path(str(path) + ".dates.json")
    dates = json.loads(dp.read_text()) if dp.exists() else []
    obs = execute(code, path, parse_dates=dates)
    return {"ok": bool(obs.get("ok")), "result": _answer(obs.get("result")) if obs.get("ok") else None,
            "error": None if obs.get("ok") else obs.get("error", "")[-600:], "seconds": obs.get("elapsed_s")}


if __name__ == "__main__":
    server.run("stdio")
