"""H271　生の ST 窓について、両方の範囲で全偶奇パターンの前2文字を数える。"""

from collections import Counter
from math import comb

import numpy as np

from experiments.width_st_books.common import (
    AN,
    AREAS,
    AZ,
    CT,
    FREE,
    KNOWN,
    LONG,
    NEED,
    PAIRS,
    PARTS,
    ST,
    N,
    Q,
)

TAG = np.array([KNOWN.get(x, -1) for x in AZ])
FLAG = np.array([0 if x in KNOWN else 1 << FREE.index(x) for x in AZ], np.uint16)
WEIGHT = np.zeros((14, 14), dtype=np.int64)
for i in range(14):
    for j in range(14 - i):
        if 0 <= NEED - j <= 13 - i - j:
            WEIGHT[i, j] = comb(13 - i - j, NEED - j)


def digits(text):
    a = np.frombuffer(text.encode(), dtype=np.uint8) - ord(AZ[0])
    n = len(a) - N + 1
    ids = np.flatnonzero((a[42 : 42 + n] == AZ.index(ST[0])) & (a[43 : 43 + n] == AZ.index(ST[1])))
    return a, ids


def pair(x, ids):
    return x[ids + 40].astype(np.int64) * 26 + x[ids + 41]


def vector(x, ids, slots):
    # 各文字の偶奇に矛盾しない窓で、残る自由な分割を数える。
    choice = [np.zeros(len(ids), np.uint16) for _ in (0, 1)]
    good = np.ones(len(ids), bool)
    for i in slots:
        k = (1 + i + AZ.index(CT[i])) % 2
        z = x[ids + i]
        good &= TAG[z] != 1 - k
        choice[k] |= FLAG[z]
    a, b = choice
    return WEIGHT[np.bitwise_count(a), np.bitwise_count(b)] * good * ((a & b) == 0)


def book(x, ids):
    words = pair(x, ids)
    mass = {}
    details = {}
    for name, slots in AREAS.items():
        weight = vector(x, ids, slots)
        mass[name] = weight
        details[name] = {
            "weighted": np.bincount(words, weights=weight, minlength=676).astype(np.int64).tolist(),
            "raw": np.bincount(words[weight > 0], minlength=676).tolist(),
        }
    return details, mass


def expand(table, x, ids):
    # 公開にない文字が初めて現れたときだけ2通りに分ける。
    for off in range(0, len(ids), 4096):
        rows = ids[off : off + 4096]
        zeros, ones, bits = (np.zeros(len(rows), np.uint16) for _ in range(3))
        for j, i in enumerate(LONG):
            letters = x[rows + i]
            flags = FLAG[letters]
            fresh = (flags & (ones | zeros) == 0) & (flags != 0)
            high = ((ones & flags) > 0) | (TAG[letters] == 1)
            rows = np.concatenate((rows, rows[fresh]))
            bits = np.concatenate((bits | (high.astype(np.uint16) << j), bits[fresh] | (1 << j)))
            zeros = np.concatenate((zeros | (flags * fresh), zeros[fresh]))
            ones = np.concatenate((ones, ones[fresh] | flags[fresh]))
        weight = WEIGHT[np.bitwise_count(zeros), np.bitwise_count(ones)]
        np.add.at(table, (bits, pair(x, rows)), weight)


def project(table):
    shape = (1 << 6, 4, 1 << 6, 676)
    cube = table.reshape(shape)
    return {
        "st": table.sum(axis=0, keepdims=True),
        "short_hide": cube.sum(axis=(0, 1)),
        "short": cube.sum(axis=0).reshape(256, 676),
        "long_hide": cube.sum(axis=1).reshape(4096, 676),
        "long": table,
        "target": cube.sum(axis=(0, 2)),
    }


def ranks(values):
    order = np.argsort(-values, kind="stable")
    total = int(values.sum())
    if not total:
        return {"total": 0}
    return {
        "total": total,
        "AN": float(values[AN] / total),
        "rank": 1 + int((values > values[AN]).sum()),
        "top": [[PAIRS[j], float(values[j] / total)] for j in order[:12] if values[j]],
        "weights": values.tolist(),
    }


def null(table, name):
    slots = AREAS[name]
    pos = sum(((i + 1) % 2) << k for k, i in enumerate(slots))
    key = Q[name]
    n = (key ^ pos).bit_count()
    subset = [v for v in range(len(table)) if (v ^ pos).bit_count() == n]
    actual = table[key]
    ref = int(actual.sum())
    a = int(actual[AN])
    assert ref > 0 and len(subset) == comb(len(slots), n)
    ctr = Counter()
    for idx in subset:
        v = table[idx]
        mass = int(v.sum())
        ctr["n"] += 1
        if not mass:
            ctr["empty"] += 1
            continue
        ctr["ge"] += int(int(v[AN]) * ref >= a * mass)
        ctr["tie"] += int(int(v[AN]) * ref == a * mass)
        ctr["first"] += int(v[AN] == v.max() and (v == v[AN]).sum() == 1)
    return dict(ctr)


def evaluate(tables, books):
    out = {}
    for name, counts in tables.items():
        row = counts[Q[name]]
        weights = np.array([b["data"][name]["weighted"] for b in books])
        raw = np.array([b["data"][name]["raw"] for b in books])
        assert np.array_equal(row, weights.sum(0))
        assert np.array_equal(counts.sum(0), tables["st"][0])
        if name == "st":
            assert np.array_equal(row, raw.sum(0) * PARTS)
        left = row - weights
        usable = weights.sum(1) > 0
        live = left.sum(1) > 0

        def first(m):
            return (m[:, AN] == m.max(1)) & ((m == m[:, AN, None]).sum(1) == 1)

        out[name] = ranks(row) | {
            "raw": ranks(raw.sum(0)),
            "active": int(usable.sum()),
            "AN_books": int((weights[:, AN] > 0).sum()),
            "AN_first": int(first(weights).sum()),
            "AN_first_loo": int(first(left).sum()),
            "loo_top": dict(Counter(PAIRS[k] for k in left[live].argmax(1))),
            "max_book": float(weights.sum(1).max() / row.sum()),
            "AN_without_one": [float(v) for v in left[live, AN] / left[live].sum(1)],
            "null": null(counts, name),
        }
    return out
