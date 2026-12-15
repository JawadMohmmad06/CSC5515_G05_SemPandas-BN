"""Bring the human-written test set onto the GPU machine (test data only — never used for training).

Input  (uploaded):  <src>/human.jsonl  +  <src>/tables/*.csv   (made locally by the Question Builder export)
Output (on pod):    $SP_ROOT/data/human.jsonl with csv paths pointing at $SP_ROOT/data/human_tables/

Proof checks, all logged to logs/03_pack_human.log:
  * every gold code is re-executed here, on the pod's pandas, and must give the SAME answer as when it was saved
  * the human questions and tables must not overlap the training data (exact question text, table file hash)
Fails loudly if any check fails, so the evaluation never runs on a broken or leaked test set.
"""
import shutil
import sys
from pathlib import Path

from common import DATA, get_logger, read_jsonl, sha256_file, write_jsonl
from sandbox import execute, is_trivial, results_equal

log = get_logger("03_pack_human")


def main(src):
    src = Path(src)
    items = read_jsonl(src / "human.jsonl")
    out_tables = DATA / "human_tables"
    out_tables.mkdir(parents=True, exist_ok=True)
    for f in (src / "tables").glob("*.csv"):
        shutil.copy2(f, out_tables / f.name)
    log.info("copied %d human tables", len(list(out_tables.glob('*.csv'))))

    bad, out = [], []
    for it in items:
        csv = out_tables / Path(it["csv"]).name
        if not csv.exists():
            bad.append(f"{it['id']}: table {csv.name} missing")
            continue
        it = dict(it, csv=str(csv), split="human")
        o = execute(it["code"], it["csv"])
        if not o.get("ok"):
            bad.append(f"{it['id']}: gold code fails on the pod: {(o.get('error') or '')[-160:]}")
        elif is_trivial(o):
            bad.append(f"{it['id']}: gold result trivial on the pod")
        elif not results_equal(it["gold"], o["result"], it.get("order_matters", False)):
            bad.append(f"{it['id']}: gold answer differs on the pod's pandas version")
        out.append(it)

    # leakage checks against the synthetic training data
    train = read_jsonl(DATA / "train.jsonl") + read_jsonl(DATA / "dev.jsonl")
    norm = lambda s: " ".join(s.lower().split())
    tq = {norm(t["question"]) for t in train}
    leaked_q = [it["id"] for it in out if norm(it["question"]) in tq]
    th = {sha256_file(t["csv"]) for t in train}
    leaked_t = sorted({Path(it["csv"]).name for it in out if sha256_file(it["csv"]) in th})
    if leaked_q:
        bad.append(f"human questions identical to training questions: {leaked_q}")
    if leaked_t:
        bad.append(f"human tables identical to training tables: {leaked_t}")

    for b in bad:
        log.error(b)
    if bad:
        log.error("FAILED: %d problem(s) — the human set is not evaluated", len(bad))
        sys.exit(1)
    write_jsonl(DATA / "human.jsonl", out)
    log.info("OK: %d human test items, all gold answers reproduced on this machine, no overlap with %d train/dev items",
             len(out), len(train))


if __name__ == "__main__":
    main(sys.argv[1])
