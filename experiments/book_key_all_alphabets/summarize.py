"""列挙結果の独立照合、英文較正、事前に定めた同点処理。"""

import collections
import gzip
import itertools
import json
import random

import numpy as np

from experiments.book_key_all_alphabets.enumerate_tables import alphabet_batches, canonical_table
from experiments.book_key_all_alphabets.run import ARCHIVE, CORPUS, HERE, WORK, nums, scores


def brute_small():
    rng = random.Random(142)
    all_tables = np.array(list(itertools.permutations(range(6))), dtype=np.int16)
    for _ in range(32):
        secret = rng.choice(all_tables)
        inv = np.argsort(secret)
        a = np.zeros((6, 6), dtype=np.int16)
        for row in a:
            b, c = rng.choices(range(6), k=2)
            total = inv[(secret[b] + secret[c]) % 6]
            row[total] += 1
            row[b] -= 1
            row[c] -= 1
        if np.count_nonzero(np.any(a != 0, axis=0)) <= 2:
            continue
        exact = all_tables[np.all(all_tables @ a.T % 6 == 0, axis=1)]
        brute = {tuple(canonical_table(a, rank, 3)) for rank in exact}
        generated = [tuple(rank) for batch in alphabet_batches(a, 3) for rank in batch]
        assert set(generated) == brute and len(generated) == len(brute)


def best(rows, replica, metric):
    def order(row):
        data = row["states"][replica][metric]
        meta = row["meta"]
        return (-data["score"], int(meta["book"]), meta["offset"], meta["map_id"],
                meta["mode"], data["alphabet"])
    winner = min(rows, key=order)
    return {**winner["meta"], **winner["states"][replica][metric], "id": winner["id"]}


def summarize(rows, replica=0):
    return {"candidates": len(rows), "tables": sum(row["count"] for row in rows),
            "training_winner": best(rows, replica, "training"),
            "all_unknown_diagnostic": best(rows, replica, "diagnostic")}


if __name__ == "__main__":
    brute_small()
    rows = [json.loads(line) for line in (WORK / "enumerated_with_domains.jsonl").read_text().splitlines()]
    groups = collections.defaultdict(list)
    for row in rows:
        groups[row["group"]].append(row)
    real = sorted(groups["real"], key=lambda r: r["id"])
    previous = json.loads((HERE.parent / "position40_book_keys/results.json").read_text())["K4"]["rows"]
    assert len(real) == len(previous) == 911
    for row, old in zip(real, previous, strict=True):
        assert row["id"] == old["index"] and row["at_forty"] == old["possible"] and not old["unknown"]
    with gzip.open(ARCHIVE / "book_index.tsv.gz", "rt") as f:
        first_books = {book for book, batch, length in (line.split() for line in f) if int(batch) == 0}
    assert len(first_books) == 504
    samples = []
    rng = random.Random(142)
    for name in ("pg120", "pg36"):
        book = (CORPUS / f"{name}.alpha").read_text()
        for _ in range(1000):
            start = rng.randrange(len(book) - 96)
            samples.append(nums(book[start:start + 97]))
    reference = {}
    for label, metric in zip(("train", "valid", "all"), scores(np.array(samples)), strict=True):
        reference[label] = {str(q): float(np.quantile(metric, q)) for q in (0, .01, .05, .5, 1)}
    results = {"real": summarize(real), "conditional_shuffles": [summarize(real, n) for n in (1, 2, 3)],
               "first_504": summarize([row for row in real if row["meta"]["book"] in first_books]),
               "archive_shuffles": [summarize(groups[f"archive{i}"]) for i in range(3)],
               "positive_total": len(groups["positive"]),
               "positive_full_recovery": sum(r["ref_calibration"] for r in groups["positive"]),
               "english_windows": len(samples), "english": reference, "matched_domains": len(real),
               "tables_per_candidate": sorted(collections.Counter(r["count"] for r in real).items())}
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
