"""Prompt templates shared by the teacher, the student and the agent loop."""
import pandas as pd

AGENT_SYSTEM = (
    "You are a data-analysis assistant. The user asks a question in Bangla, Banglish "
    "(romanized Bangla) or a mix, about a pandas DataFrame named `df` that is already loaded. "
    "Write Python pandas code that answers the question. `pd` and `np` are imported. "
    "Store the final answer in a variable named `result`. Do not read or write files, "
    "do not print. Reply with only one ```python code block."
)


def describe_table(csv_path, n_sample: int = 4, parse_dates=None) -> str:
    df = pd.read_csv(csv_path, parse_dates=parse_dates or False)
    lines = ["Columns (name: dtype):"]
    for c in df.columns:
        lines.append(f"- {c}: {df[c].dtype}")
    lines.append(f"Number of rows: {len(df)}")
    lines.append("Sample rows:")
    lines.append(df.head(n_sample).to_csv(index=False).strip())
    return "\n".join(lines)


def agent_user_msg(table_desc: str, question: str) -> str:
    return f"{table_desc}\n\nQuestion: {question}"


def code_block(code: str) -> str:
    return f"```python\n{code.strip()}\n```"


def repair_msg(obs: dict) -> str:
    if not obs.get("ok"):
        return ("The code raised an error when executed:\n" + obs.get("error", "")[-1200:] +
                "\nFix the code. Reply with only the corrected ```python code block.")
    return ("The code ran but returned an empty or missing result:\n" + obs.get("preview", "")[:400] +
            "\nCheck column names and filter values in the sample rows, then fix the code. "
            "Reply with only the corrected ```python code block.")


def build_messages(table_desc, question, fewshot=None):
    msgs = [{"role": "system", "content": AGENT_SYSTEM}]
    for ex in fewshot or []:
        msgs.append({"role": "user", "content": agent_user_msg(ex["table_desc"], ex["question"])})
        msgs.append({"role": "assistant", "content": code_block(ex["code"])})
    msgs.append({"role": "user", "content": agent_user_msg(table_desc, question)})
    return msgs


# ---------------- teacher prompts ----------------

SCHEMA_PROMPT = """Design one realistic data table for the domain: "{domain}" (context: Bangladesh).
Return ONLY a JSON object:
{{"table_name": "...", "n_rows": <integer 80-300>, "columns": [ ... 6 to 10 columns ... ]}}
Each column is an object with "name" and "type" and generator fields:
- "int":      {{"name":..., "type":"int", "min":0, "max":100}}
- "float":    {{"name":..., "type":"float", "min":0.0, "max":1.0}}
- "category": {{"name":..., "type":"category", "values":["...", "..."]}}   (3-12 values; may be Bangla or English)
- "date":     {{"name":..., "type":"date", "start":"2023-01-01", "end":"2025-12-31"}}
- "bool":     {{"name":..., "type":"bool", "p_true":0.3}}
- "text":     {{"name":..., "type":"text", "faker":"name_en|name_bn|city_en|company|phone|email|sentence"}}
- "id":       {{"name":..., "type":"id", "prefix":"TX"}}
Column names must MIX styles: some English (e.g. "amount"), some Bangla script (e.g. "জেলা"),
some Banglish (e.g. "jela", "mot_taka"). Include at least one category, one numeric and one date column.
Variation seed: {seed}."""

QA_PROMPT = """You create training data for a Bangla/Banglish text-to-pandas system.
Table (pandas DataFrame `df`):
{table_desc}

Write {n} different questions a Bangladeshi analyst might ask about this table, each with pandas code that answers it.
Rules:
- Language forms: {n_bn} in Bangla script ("bangla"), {n_bl} in romanized Banglish ("banglish") and {n_mx} mixed Bangla+English/Banglish ("mixed").
  Banglish must use natural, varied spelling (e.g. "koto", "kto", "koyta"; "gorpor"/"gor"); do not normalize.
- Categories: spread the questions roughly evenly over all 7 categories (about {n_per_cat} each): filter, groupby, pivot,
  date, string, join, multi-step. join = merge df with a derived table built from df (e.g. a groupby summary merged back
  onto every row, then compared); multi-step = the answer of one step is used to filter or compute the next.
- Each question has exactly one correct answer. Use exact column names and existing values from the sample rows.
- Code uses only `df`, `pd`, `np`; no file I/O, no printing; final answer stored in `result`.
Return ONLY a JSON list of objects:
[{{"question":"...","form":"bangla|banglish|mixed","category":"filter|groupby|pivot|date|string|join|multi-step","order_matters":false,"code":"..."}}]"""
