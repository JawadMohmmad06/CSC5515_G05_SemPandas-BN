"""Step 2: near-duplicate removal (MinHash) and split by whole CSV / domain.

  test_unseen : all CSVs of 2 held-out domains        (unseen domain, primary synthetic test)
  dev         : all CSVs of 2 other held-out domains   (model selection)
  test_seen   : 5 whole CSVs from training domains     (seen domain, unseen table)
  train       : the rest
Train items that are near-duplicates of any dev/test question are removed.
"""
import json
import random
from collections import Counter

from datasketch import MinHash, MinHashLSH

from common import DATA, RESULTS, SEED, get_logger, read_jsonl, write_jsonl

log = get_logger("02_split_dedup")


def minhash(text):
    m = MinHash(num_perm=128, seed=SEED)
    t = " ".join(text.lower().split())
    for i in range(max(len(t) - 2, 1)):
        m.update(t[i:i + 3].encode("utf-8"))
    return m


def main():
    items = read_jsonl(DATA / "verified.jsonl")
    log.info("loaded %d verified items", len(items))

    # within-set near-duplicate removal (same table only, so different tables may share phrasing)
    lsh, kept, mh = MinHashLSH(threshold=0.85, num_perm=128), [], {}
    dup = 0
    for it in items:
        m = minhash(it["question"])
        hits = [h for h in lsh.query(m) if h.split("|")[0] == it["csv_id"]]
        if hits:
            dup += 1
            continue
        lsh.insert(f"{it['csv_id']}|{it['id']}", m)
        mh[it["id"]] = m
        kept.append(it)
    log.info("removed %d near-duplicates within tables -> %d items", dup, len(kept))

    rng = random.Random(SEED)
    domains = sorted({it["domain"] for it in kept})
    rng.shuffle(domains)
    test_domains, dev_domains = set(domains[:2]), set(domains[2:4])
    train_csvs = sorted({it["csv_id"] for it in kept if it["domain"] not in test_domains | dev_domains})
    rng.shuffle(train_csvs)
    seen_test_csvs = set(train_csvs[:5])

    split = {"train": [], "dev": [], "test_unseen": [], "test_seen": []}
    for it in kept:
        if it["domain"] in test_domains:
            split["test_unseen"].append(it)
        elif it["domain"] in dev_domains:
            split["dev"].append(it)
        elif it["csv_id"] in seen_test_csvs:
            split["test_seen"].append(it)
        else:
            split["train"].append(it)

    # cross-split leakage check: drop train items that near-duplicate any eval question
    eval_lsh = MinHashLSH(threshold=0.8, num_perm=128)
    for name in ("dev", "test_unseen", "test_seen"):
        for it in split[name]:
            eval_lsh.insert(it["id"], mh[it["id"]])
    before = len(split["train"])
    split["train"] = [it for it in split["train"] if not eval_lsh.query(mh[it["id"]])]
    leak = before - len(split["train"])
    log.info("removed %d train items near-duplicate to dev/test", leak)

    for name, rows in split.items():
        write_jsonl(DATA / f"{name}.jsonl", rows)
        log.info("%-12s %4d items, %3d CSVs, forms=%s", name, len(rows), len({r['csv_id'] for r in rows}),
                 dict(Counter(r["form"] for r in rows)))
    stats = {"test_unseen_domains": sorted(test_domains), "dev_domains": sorted(dev_domains),
             "test_seen_csvs": sorted(seen_test_csvs), "within_table_duplicates_removed": dup,
             "train_items_removed_for_leakage": leak,
             "sizes": {k: len(v) for k, v in split.items()},
             "csvs": {k: len({r['csv_id'] for r in v}) for k, v in split.items()}}
    json.dump(stats, open(RESULTS / "split_stats.json", "w"), indent=2, ensure_ascii=False)
    log.info("DONE step 2: %s", json.dumps(stats, ensure_ascii=False))


if __name__ == "__main__":
    main()
