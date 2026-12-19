"""H245　著者別の実例で、41への予測を検査。"""

import gzip
import hashlib
import json
from collections import Counter
from itertools import product
from math import comb
from pathlib import Path
from random import Random

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS, clean_to_alpha, path
from experiments.width_markov.constraints import AZ, CT, PUBLIC, N, constraints, groups

HERE = Path(__file__).resolve().parent
SEED = 24541
PER_BOOK = 512
TARGET = 40
NEXT = 41
FOLLOW = AZ.index(PUBLIC[NEXT - 16])
Q, PARTS = groups(CT)
FIX = {AZ.index(x): Q[i] for i, x in PUBLIC.items()}
FREE = sorted(set(range(26)) - set(FIX))
NEED = 13 - sum(FIX.values())
TOTAL = comb(len(FREE), NEED)
assert TOTAL == len(PARTS) == 1716 and CT[NEXT] == CT[NEXT - 16]
FLAG = np.array([1 << FREE.index(i) if i in FREE else 0 for i in range(26)], np.uint16)
WEIGHT = np.array(
    [
        [
            comb(len(FREE) - a - b, NEED - b) if 0 <= NEED - b <= len(FREE) - a - b else 0
            for b in range(14)
        ]
        for a in range(14)
    ]
)
COUNT = np.array([i.bit_count() for i in range(1 << len(FREE))])
OK = np.array([[FIX.get(i, k) == k for i in range(26)] for k in range(2)])
WINDOWS = [(39, 42), (38, 43), (37, 44), (36, 45), (34, 47), (34, 63)]
FOCUS = tuple(range(37, 44))
STYLES = ["first16", "second16"]
ALLOW = {s: np.array([[x in word for x in AZ] for word in constraints(CT, s)[1]]) for s in STYLES}


def read(item):
    s = clean_to_alpha(path(item).read_bytes().decode("utf8", errors="replace"))
    assert hashlib.sha256(s.encode()).hexdigest() == item["alpha_sha256"]
    return s


def numeric(s):
    return np.frombuffer(s.encode(), np.uint8) - ord(AZ[0])


def hist(x, ids, w=None):
    return np.bincount(x[ids + TARGET], weights=w, minlength=26).astype(np.int64)


def census(x, ids, slots, bits, allow=None):
    # 有効な窓だけを次の位置に渡す。固定された位置を先に処理。
    zeros = ones = np.zeros(len(ids), np.uint16)
    if allow is not None:
        slots = sorted(slots, key=lambda i: allow[i].sum())
    for i in slots:
        y = x[ids + i]
        b = bits[i]
        mark = FLAG[y]
        keep = OK[b, y] & ((mark & (zeros if b else ones)) == 0)
        if allow is not None:
            keep &= allow[i, y]
        ids = ids[keep]
        zeros = zeros[keep] if b else (zeros | mark)[keep]
        ones = (ones | mark)[keep] if b else ones[keep]
        if len(ids) == 0:
            break
    wt = WEIGHT[COUNT[zeros], COUNT[ones]]
    return hist(x, ids, wt), hist(x, ids[wt > 0])


def pattern(code):
    return "".join(str((i + 1 + AZ.index(code[i])) % 2) for i in FOCUS)


def book(x):
    all_ids = np.arange(len(x) - N + 1, dtype=np.int32)
    ids = all_ids[x[all_ids + NEXT] == FOLLOW]
    tab = {}
    raw = hist(x, ids)
    for bits in product((0, 1), repeat=len(FOCUS)):
        if bits[FOCUS.index(NEXT)] != Q[NEXT]:
            continue
        k = "".join(map(str, bits))
        tab[k] = census(x, ids, FOCUS, dict(zip(FOCUS, bits, strict=True)))[0]
    assert np.array_equal(sum(tab.values()), raw * TOTAL)
    items = {"next_only": (raw * TOTAL, raw)}
    for begin, end in WINDOWS:
        slots = sorted(range(begin, end), key=lambda i: abs(i - TARGET))
        prefix = f"{begin + 1}-{end}/"
        items[prefix + "parity"] = census(x, all_ids, slots, Q)
        items[prefix + "next"] = census(x, ids, slots, Q)
        items[prefix + "hidden"] = census(x, ids, [i for i in slots if i != TARGET], Q)
        for style in STYLES:
            items[prefix + style] = census(x, ids, slots, Q, ALLOW[style])
    assert np.array_equal(items["38-44/next"][0], tab[pattern(CT)])
    return ids, tab, items


def keyparts(seed):
    rng = Random(seed)
    partition = PARTS[rng.randrange(TOTAL)]
    rows = [rng.sample([x for x, b in zip(AZ, partition, strict=True) if b == k], 13) for k in (0, 1)]
    alphabet = "".join(x for pair in zip(*rows, strict=True) for x in pair)
    shifts = [2 * rng.randrange(13) + (i + 1) % 2 for i in range(N)]
    for i, x in {**PUBLIC, NEXT: AZ[FOLLOW]}.items():
        shifts[i] = (AZ.index(CT[i]) - alphabet.index(x)) % 26
    assert all((a + i + 1) % 2 == 0 for i, a in enumerate(shifts))
    return alphabet, shifts


def sample(s, offset, seed):
    text = "".join(PUBLIC.get(i, x) for i, x in enumerate(s[offset : offset + N]))
    a, steps = keyparts(seed)
    code = "".join(AZ[(a.index(x) + d) % 26] for x, d in zip(text, steps, strict=True))
    assert code[NEXT] == CT[NEXT]
    return text, code


def mix(code, rng):
    pos = [i for i in FOCUS if i != NEXT]
    out = list(code)
    for i, j in zip(pos, rng.sample(pos, len(pos)), strict=True):
        out[i] = code[j]
    out = "".join(out)
    assert sorted(out) == sorted(code)
    return out


def predict(table, code):
    k = pattern(code)
    return AZ[int(np.argmax(table[k]))], k


def aggregate(data):
    out = {}
    for name in data[0]:
        w = np.stack([d[name][0] for d in data])
        counts = sum(d[name][1] for d in data)
        h = w.sum(axis=0)
        active = w.sum(axis=1) > 0
        total = int(h.sum())
        ranks = sorted(AZ, key=lambda x: -h[AZ.index(x)])
        out[name] = {
            "top": ranks[:4] if total else [],
            "total": total,
            "raw": int(counts.sum()),
            "A": float(h[0] / total) if total else None,
            "books": int(active.sum()),
            "A_first": int(np.sum(active & (w[:, 0] > w[:, 1:].max(axis=1)))),
            "max_book": float(w.sum(axis=1).max() / total) if total else None,
            "weight": h.tolist(),
            "raw_by_letter": counts.tolist(),
        }
    return out


def main():
    rng = Random(SEED)
    tables = {}
    summary = {}
    books = []
    samples = []
    for group in GROUPS:
        all_books = []
        table = Counter()
        for item in ITEMS:
            if item["split"] != group:
                continue
            s = read(item)
            x = numeric(s)
            ids, tab, record = book(x)
            for k, v in tab.items():
                table[k] += v
            all_books.append(record)
            first = len(samples)
            for j in rng.sample(range(len(ids)), PER_BOOK):
                start = int(ids[j])
                seed = SEED * 1000000 + len(samples)
                plain, c = sample(s, start, seed)
                samples.append([group, item["pg_id"], start, seed, plain[TARGET], c, mix(c, rng)])
            books.append(
                {
                    "pg_id": item["pg_id"],
                    "start": first,
                    "n": len(x) - N + 1,
                    "counts": {k: [a.tolist(), b.tolist()] for k, (a, b) in record.items()},
                }
            )
            if len(all_books) % 6 == 0:
                print(group, len(all_books), flush=True)
        tables[group] = {k: v.tolist() for k, v in table.items()}
        summary[group] = aggregate(all_books)
    control = {}
    for g, ref in zip(GROUPS, GROUPS[::-1], strict=True):
        ctrl = {t: Counter() for t in ("positive", "negative")}
        for group, _, _, _, label, c, neg in samples:
            if group != g:
                continue
            for k, code in zip(ctrl, (c, neg), strict=True):
                pred, bits = predict(tables[ref], code)
                d = ctrl[k]
                d["cases"] += 1
                d["correct"] += int(pred == label)
                d["actual_A"] += int(label == "A")
                d["same"] += int(bits == pattern(c))
                if pred == "A":
                    d["pred_A"] += 1
                    d["correct_A"] += int(pred == label)
                if bits == pattern(CT):
                    d["match"] += 1
                    d["match_correct"] += int(pred == label)
                    d["match_A"] += int(label == "A")
        control[g] = ctrl
        print(g, ctrl, flush=True)
    with gzip.GzipFile(filename=str(HERE / "samples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(samples, separators=(",", ":")).encode())
    out = {
        "actual": pattern(CT),
        "groups": summary,
        "controls": control,
        "tables": tables,
        "books": books,
    }
    (HERE / "results.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf8")
    (HERE / "summary.json").write_text(
        json.dumps({k: out[k] for k in ("actual", "groups", "controls")}, indent=2) + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main()
