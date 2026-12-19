"""可視12位置の全4,096通りを数え、隠す位置を和で消す。"""

import numpy as np

from .common import (
    AZ,
    FREE,
    KNOWN,
    LONG,
    NEED,
    PARTS,
    SHORT,
    TARGET,
    C,
    I,
    T,
    comb,
    pattern,
)

FLAG = np.array([1 << FREE.index(x) if x in FREE else 0 for x in AZ], np.uint16)
OK = np.array([[KNOWN.get(x, b) == b for x in AZ] for b in (0, 1)])
WT = np.zeros((14, 14), dtype=np.int64)
for u in range(14):
    for v in range(14 - u):
        if 0 <= NEED - v <= 13 - u - v:
            WT[u, v] = comb(13 - u - v, NEED - v)
INDEX = np.arange(1 << len(LONG))
ACTUAL = pattern(C, LONG)
ORDER = SHORT + tuple(x for x in LONG if x not in SHORT)
SHORT_MASK = sum(1 << LONG.index(i) for i in SHORT)
MAPPED = np.zeros_like(INDEX)
for j, p in enumerate(SHORT):
    MAPPED |= ((INDEX >> LONG.index(p)) & 1) << j


def census(text, drop46=False):
    x = np.frombuffer(text.encode(), np.uint8) - ord(AZ[0])
    n = len(x) - 96
    initial = np.arange(n, dtype=np.int32)
    if drop46:
        initial = initial[x[45 : 45 + n] != 0]
    raw = np.bincount(x[initial + TARGET], minlength=26).astype(np.int64)
    table = np.zeros((4096, 26), dtype=np.int64)
    direct = {}

    def go(k, p, ids, zero, one):
        if not len(ids):
            return
        if k == 6 and (p & SHORT_MASK) == (ACTUAL & SHORT_MASK):
            counts = WT[np.bitwise_count(zero), np.bitwise_count(one)]
            direct["short"] = np.bincount(
                x[ids + TARGET], weights=counts, minlength=26
            ).astype(np.int64)
        if k == 12:
            counts = WT[np.bitwise_count(zero), np.bitwise_count(one)]
            table[p] = np.bincount(x[ids + TARGET], weights=counts, minlength=26)
            return
        i = ORDER[k]
        v = x[ids + i]
        token = FLAG[v]
        keep = OK[0, v] & ((token & one) == 0)
        go(k + 1, p, ids[keep], (zero | token)[keep], one[keep])
        keep = OK[1, v] & ((token & zero) == 0)
        go(k + 1, p | (1 << LONG.index(i)), ids[keep], zero[keep], (one | token)[keep])

    go(
        0,
        0,
        initial,
        np.zeros(len(initial), np.uint16),
        np.zeros(len(initial), np.uint16),
    )
    assert np.array_equal(raw * PARTS, table.sum(0))
    assert np.array_equal(direct["short"], select(table, SHORT))
    return table


def sizes(table):
    short = np.zeros((64, 26), dtype=np.int64)
    np.add.at(short, MAPPED, table)
    return {"short": short, "long": table}


def select(table, slots):
    keep = sum(1 << LONG.index(i) for i in slots)
    return table[(INDEX & keep) == (ACTUAL & keep)].sum(0)


def summary(v):
    total = int(v.sum())
    if not total:
        return {"total": 0}
    p = v / total
    best = sorted(AZ, key=lambda x: -v[I[x]])
    rival = next(x for x in best if x != T)
    return {
        "total": total,
        "weights": v.tolist(),
        "T": float(p[I[T]]),
        "rank_T": int(1 + (v > v[I[T]]).sum()),
        "rival": rival,
        "margin": float(p[I[T]] - p[I[rival]]),
        "top": [[x, float(p[I[x]])] for x in best[:5]],
    }


def examine(table, slots):
    actual = pattern(C, slots)
    row = summary(table[actual])
    # 可視刻字の個数を保つ全ての並べ替えは、奇数の場所の各選択を等回数生じさせる。
    pos = sum(((i + 1) % 2) << k for k, i in enumerate(slots))
    count = (actual ^ pos).bit_count()
    null = [j for j in range(len(table)) if (j ^ pos).bit_count() == count]
    assert len(null) == comb(len(slots), count) and actual in null
    rates = [summary(table[j]) for j in null]
    row["null"] = {
        "patterns": len(null),
        "T_sole": sum(s["margin"] > 0 for s in rates),
        "mean_T": float(np.mean([s["T"] for s in rates])),
        "ge_T": sum(s["T"] >= row["T"] - 1e-14 for s in rates),
        "ge_margin": sum(s["margin"] >= row["margin"] - 1e-14 for s in rates),
    }
    return row


def evaluate(table, docs):
    scores = {"baseline": summary(table.sum(0))}
    for name, sub in sizes(table).items():
        slots = SHORT if name == "short" else LONG
        overall = examine(sub, slots)
        m = [summary(np.asarray(entry[name])) for entry in docs]
        overall["books_T_first"] = sum(row["margin"] > 0 for row in m)
        overall["left"] = summary(select(table, [i for i in slots if i < TARGET]))
        overall["right"] = summary(select(table, [i for i in slots if i > TARGET]))
        overall["drop"] = {
            i + 1: summary(select(table, [j for j in slots if i != j])) for i in slots
        }
        scores[name] = overall
    scores["right_prefix"] = {
        j + 1: summary(select(table, range(44, j + 1))) for j in range(44, 50)
    }
    return scores
