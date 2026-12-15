"""Turn YOUR human-written test questions into an evaluation file.

Input: a JSONL file, one item per line, written by you (not by an LLM):
  {"id": "h001", "csv": "/path/to/table.csv", "question": "Dhaka jelar mot bikri koto?",
   "form": "banglish", "category": "groupby", "order_matters": false,
   "code": "result = df[df['jela']=='Dhaka']['bikri'].sum()"}
`code` is your gold answer. This script runs it in the same sandbox and stores the gold output.
Items whose gold code fails or returns an empty result are reported so you can fix them.

Usage:  python prepare_human.py my_questions.jsonl data/human.jsonl
Then:   python evaluate.py --human data/human.jsonl --adapter models/qlora_seed1
"""
import sys

from common import read_jsonl, write_jsonl
from sandbox import execute, is_trivial


def main(src, dst):
    out, bad = [], 0
    for it in read_jsonl(src):
        o = execute(it["code"], it["csv"])
        if not o["ok"] or is_trivial(o):
            bad += 1
            print(f"[fix needed] {it['id']}: {(o.get('error') or 'empty result')[-200:]}")
            continue
        it = dict(it, gold=o["result"], gold_preview=o["preview"], csv_id=it.get("csv_id", it["csv"]))
        out.append(it)
    write_jsonl(dst, out)
    print(f"{len(out)} items ready, {bad} need fixing -> {dst}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
