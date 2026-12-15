"""Shared config, logging and file helpers for the SemPandas-BN pilot.

Every script writes a timestamped log to $SP_ROOT/logs/<step>.log (and to stdout),
so the whole run can be audited afterwards.
"""
import hashlib
import json
import logging
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("SP_ROOT", "/workspace/run"))
DATA = ROOT / "data"
TABLES = DATA / "tables"
LOGS = ROOT / "logs"
TOOL_LOGS = LOGS / "tool_calls"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
for _d in (DATA, TABLES, LOGS, TOOL_LOGS, MODELS, RESULTS):
    _d.mkdir(parents=True, exist_ok=True)

# Exact model IDs and pinned revisions (proposal section 4).
TEACHER = "Qwen/Qwen3.8-27B"
TEACHER_REV = "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0"  # 14 Aug 2026 release
# The main run uses the 3B student. The 7B extra experiment (run_7b.sh) overrides these via environment variables.
STUDENT = os.environ.get("SP_STUDENT", "Qwen/Qwen2.5-Coder-3B-Instruct")
STUDENT_REV = os.environ.get("SP_STUDENT_REV", "488639f1ff808d1d3d0ba301aef8c11461451ec5")
STUDENT_SIZE = os.environ.get("SP_STUDENT_SIZE", "3B")

N_CSV = int(os.environ.get("SP_N_CSV", "100"))          # pilot: 100 CSVs
Q_PER_CSV = int(os.environ.get("SP_Q_PER_CSV", "20"))   # ~20 questions each
MAX_REPAIRS = int(os.environ.get("SP_MAX_REPAIRS", "3"))
SEED = 13

CATEGORIES = ["filter", "groupby", "pivot", "date", "string", "join", "multi-step"]
FORMS = ["bangla", "banglish", "mixed"]

# ~30 domains, several Bangladesh-specific (proposal section 3).
DOMAINS = [
    "bKash mobile money transactions", "HSC/SSC exam results", "garments factory production",
    "rice and jute agriculture yields", "BPL cricket player statistics", "Dhaka bus routes and fares",
    "Padma bridge toll collection", "union parishad budget", "rickshaw rental income",
    "fish farming in Khulna", "tea garden workers in Sylhet", "remittance inflows by district",
    "school attendance", "hospital patient admissions", "e-commerce orders (Daraz-like)",
    "electricity bills (DESCO)", "monsoon rainfall by station", "microfinance loans (NGO)",
    "university course grades", "restaurant sales", "pharmacy inventory",
    "mobile phone recharge sales", "garment export shipments", "land records and mutation",
    "football league results", "library book loans", "ride-sharing trips",
    "household survey (HIES-like)", "vaccination campaign", "supermarket product prices",
]


def get_logger(step: str) -> logging.Logger:
    log = logging.getLogger(step)
    if log.handlers:
        return log
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s [%(name)s] %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(LOGS / f"{step}.log", encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    return log


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def append_jsonl(path, row):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


_THINK = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    return _THINK.sub("", text or "").strip()


def extract_json(text: str):
    """Pull the first JSON object/array out of a model response."""
    text = strip_think(text)
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    starts = [i for i in (text.find("["), text.find("{")) if i != -1]
    if not starts:
        raise ValueError("no JSON found")
    start = min(starts)
    opener = text[start]
    closer = "]" if opener == "[" else "}"
    end = text.rfind(closer)
    return json.loads(text[start:end + 1])


def extract_code(text: str) -> str:
    text = strip_think(text)
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    if blocks:
        return blocks[-1].strip()
    return text.strip().strip("`").strip()
