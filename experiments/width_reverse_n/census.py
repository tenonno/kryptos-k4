"""実在窓の可視5位置について全32通りの偶奇を同時に数える。"""

from hashlib import sha256

import numpy as np

from experiments.anchors_replication.restore import clean_to_alpha, path

from .common import (
    ACTUAL,
    AZ,
    FOCUS,
    FREE,
    LEFT,
    LEFT_Q,
    NEED,
    NUM,
    TARGET,
    TOTAL,
    A,
    D,
    N,
    Q,
    S,
    T,
    comb,
)

TAG = np.array([[Q.get(x, b) == b for x in AZ] for b in range(2)])
FLAG = np.array([1 << FREE.index(x) if x in FREE else 0 for x in AZ], dtype=np.uint32)
WEIGHT = np.zeros((len(FREE) + 1, len(FREE) + 1), dtype=np.int64)
for u in range(len(FREE) + 1):
    for v in range(len(FREE) + 1 - u):
        k = NEED - v
        if 0 <= k <= len(FREE) - u - v:
            WEIGHT[u, v] = comb(len(FREE) - u - v, k)
SHAPE = (4, 26, 26)


def read(entry):
    text = clean_to_alpha(path(entry).read_bytes().decode("utf8", errors="replace"))
    assert sha256(text.encode()).hexdigest() == entry["alpha_sha256"]
    return text


def collapse(suffix):
    if not suffix:
        return slice(None)
    if suffix == T:
        return slice(1, 4)
    return slice(2, 3) if suffix == S + T else slice(3, 4)


def joint(cube, suffix):
    return cube[..., collapse(suffix), :, :].sum(axis=-3)


def histogram(cube, left, suffix):
    pairs = joint(cube, suffix)
    return pairs[..., NUM[A], :] if left else pairs.sum(axis=-2)


def count(idx, weights=None, shape=SHAPE):
    return (
        np.bincount(idx, weights=weights, minlength=np.prod(shape))
        .astype(np.int64)
        .reshape(shape)
    )


def add(symbol, b, zero, one):
    flag = FLAG[symbol]
    keep = TAG[b, symbol] & (((zero if b else one) & flag) == 0)
    if b:
        return keep, zero[keep], (one | flag)[keep]
    return keep, (zero | flag)[keep], one[keep]


def mass(zero, one):
    return WEIGHT[np.bitwise_count(zero), np.bitwise_count(one)]


def book(text, at40=None):
    a = np.frombuffer(text.encode(), dtype=np.uint8) - ord(AZ[0])
    n = len(a) - 96
    idx = np.arange(n, dtype=np.int32)
    if at40 is not None:
        idx = idx[a[39 : 39 + n] == NUM[at40]]
    end = a[44 - 1 : 44 - 1 + n] == NUM[T]
    y = a[43 - 1 : 43 - 1 + n]
    category = end.astype(np.int32) * (1 + (y == NUM[S]) + 2 * (y == NUM[D]))
    pair = (category * 26 + a[LEFT : LEFT + n]) * 26 + a[TARGET : TARGET + n]
    raw = count(pair[idx])
    table = np.zeros((32, *SHAPE), dtype=np.int64)
    extra = {}

    def descend(level, code, ids, zero, one):
        if level < len(FOCUS):
            letter = a[ids + FOCUS[level]]
            for b in (0, 1):
                keep, z, u = add(letter, b, zero, one)
                descend(level + 1, code + (b << level), ids[keep], z, u)
            return
        weight = mass(zero, one)
        table[code] = count(pair[ids], weight)
        if code != ACTUAL:
            return
        extra["raw"] = count(pair[ids[weight > 0]])
        keep, z, u = add(a[ids + LEFT], LEFT_Q, zero, one)
        extra["q41"] = count(pair[ids[keep]], mass(z, u))
        # 44 T のとき43の全26通りを残す。
        keep = end[ids]
        sel = ids[keep]
        detail = (
            (a[sel + LEFT] == NUM[A]).astype(np.int32) * 26 + a[sel + TARGET]
        ) * 26 + y[sel]
        extra["detail"] = count(detail, weight[keep], (2, 26, 26))

    descend(0, 0, idx, np.zeros(len(idx), np.uint32), np.zeros(len(idx), np.uint32))
    assert np.array_equal(table.sum(axis=0), raw * TOTAL)
    assert np.array_equal(extra["q41"][:, NUM[A]], table[ACTUAL, :, NUM[A]])
    return table, raw, extra, pair


def distribution(weights):
    n = int(weights.sum())
    if not n:
        return {"total": 0}
    order = sorted(AZ, key=lambda x: -weights[NUM[x]])
    return {
        "total": n,
        "N": float(weights[NUM[N]] / n),
        "rank_N": int(1 + (weights > weights[NUM[N]]).sum())
        if weights[NUM[N]]
        else None,
        "top": [[x, float(weights[NUM[x]] / n)] for x in order[:4] if weights[NUM[x]]],
        "weights": weights.tolist(),
    }


def association(v):
    a, n = NUM[A], NUM[N]
    z = v.sum()
    return {
        "A": float(v[a].sum() / z),
        "N": float(v[:, n].sum() / z),
        "AN": float(v[a, n] / z),
        "A_given_N": float(v[a, n] / v[:, n].sum()),
        "N_given_A": float(v[a, n] / v[a].sum()),
    }
