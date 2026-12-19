"""H263　全97字窓、独立の著者群による評価、度数保存対照。"""

import os
from collections import Counter
from hashlib import sha256
from random import Random

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS

from .census import census, evaluate, select, sizes
from .common import (
    AREAS,
    AZ,
    LONG,
    PUBLIC,
    SAMPLES,
    SEED,
    TARGET,
    C,
    I,
    T,
    encrypt,
    exposed,
    pattern,
    read,
    save,
    shuffle,
)


def trials(entry, text, rng, records, digest):
    for j in rng.sample(range(len(text) - 96), SAMPLES):
        seed = SEED * 1000000 + len(records)
        pt = "".join(PUBLIC.get(i, x) for i, x in enumerate(text[j : j + 97]))
        c = encrypt(pt, seed)
        visible = exposed(c)
        assert all(visible[i] == C[i] for i in PUBLIC)
        record = [
            entry["split"],
            entry["pg_id"],
            j + 1,
            seed,
            pt[TARGET],
            "".join(visible[i] for i in LONG),
        ]
        digest.update(c.encode())
        for slots in AREAS.values():
            neg = shuffle(c, slots, rng)
            digest.update(neg.encode())
            record.append("".join(neg[i] for i in slots))
        records.append(record)


def exact(test, ref, slots):
    choice = np.argmax(ref, axis=1)
    n = int(test.sum())
    select = choice == I[T]
    real = pattern(C, slots)
    win = int(test[np.arange(len(choice)), choice].sum())
    return {
        "total": n,
        "hits": win,
        "accuracy": win / n,
        "always_T": float(test[:, I[T]].sum() / n),
        "predict_T": int(test[select].sum()),
        "correct_T": int(test[select, I[T]].sum()),
        "same_prediction": AZ[choice[real]],
        "same_weight_T": float(test[real, I[T]] / test[real].sum()),
    }


def assess(all_tables, records):
    result = {}
    for group, other in zip(GROUPS, GROUPS[::-1], strict=True):
        test, ref = all_tables[group], all_tables[other]
        out = result[group] = {}
        for k, (name, slots) in enumerate(AREAS.items()):
            row = out[name] = {
                "positive": Counter(),
                "negative": Counter(),
                "paired": Counter(),
                "all": exact(test[name], ref[name], slots),
            }
            decisions = np.argmax(ref[name], axis=1)
            for g, _, _, _, truth, positive, *negatives in records:
                if g != group:
                    continue
                full = dict(zip(LONG, positive, strict=True))
                neg = dict(zip(slots, negatives[k], strict=True))
                bits = []
                matches = []
                for status, source in (("positive", full), ("negative", neg)):
                    code = pattern(source, slots)
                    guess = AZ[decisions[code]]
                    counter = row[status]
                    counter["n"] += 1
                    counter["hit"] += guess == truth
                    counter["actual_T"] += truth == T
                    counter["guess_T"] += guess == T
                    counter["correct_T"] += truth == guess == T
                    if code == pattern(C, slots):
                        counter["same"] += 1
                        counter["same_truth_T"] += truth == T
                        counter["same_hit"] += truth == guess
                    bits.append(code)
                    matches.append(truth == guess)
                row["paired"]["unchanged_pattern"] += bits[0] == bits[1]
                row["paired"]["gain"] += matches == [True, False]
                row["paired"]["loss"] += matches == [False, True]
    return result


def main():
    rng = Random(SEED)
    tables = {}
    report = {
        "actual": {k: pattern(C, slots) for k, slots in AREAS.items()},
        "seed": SEED,
    }
    books = []
    records = []
    digest = sha256()
    for group in GROUPS:
        total = np.zeros((4096, 26), dtype=np.int64)
        docs = []
        for entry in ITEMS:
            if entry["split"] != group:
                continue
            text = read(entry)
            table = census(text)
            total += table
            info = {"group": group, "id": entry["pg_id"], "windows": len(text) - 96}
            info.update({k: select(table, ids).tolist() for k, ids in AREAS.items()})
            docs.append(info)
            trials(entry, text, rng, records, digest)
            if len(docs) % 6 == 0:
                print(group, len(docs), len(records), flush=True)
        books.extend(docs)
        tables[group] = sizes(total)
        report[group] = evaluate(total, docs)
        for area in AREAS:
            r = report[group][area]
            print(group, area, r["top"], r["books_T_first"], r["null"], flush=True)
    save("results.json", report)
    save("bookwise.json", books)
    save("tables.json.gz", {g: x["long"].tolist() for g, x in tables.items()})
    save("samples.json.gz", {"sha256": digest.hexdigest(), "records": records})
    save("control.json", assess(tables, records))


if __name__ == "__main__":
    main()
