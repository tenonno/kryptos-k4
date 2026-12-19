"""H236 後半から前半の保留検査。学習側だけで幅分布を固定する。"""

import gzip
import json
from collections import defaultdict
from itertools import combinations
from math import perm
from pathlib import Path
from random import Random

import numpy as np

from experiments.anchors_scales.run import ALL, MATCH, MODES, RATIO
from experiments.anchors_weights.run import F, colors
from k4.data import CRIB_CHARS as P
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
B = {i: x for i, x in P.items() if i not in F}
N = len(CT)
CODE = list(map(AZ.index, CT))
SEED = 23609
TARGETS = (35, 39, 40, 41, 42, 43, 45, 77)
GROUPS = {"small9": (9, 3), "free9": (9, 13), "fixed16": (16, 0), "small6": (6, 3)}
LABELS = ["six_steps", "standard", "limit3"]


def combine(rows):
    return np.stack([rows.mean(-1), rows[..., :7].mean(-1), rows[..., 1]], axis=-1)


def evaluate(codes, pins):
    """列の送り候補を共通部分に絞り、互いに異なるマスの確率を補正。"""
    arr = np.asarray(codes, dtype=np.int16)
    out = np.empty((len(arr), 48, len(MODES)))
    for w in range(1, 49):
        cols = defaultdict(list)
        for i in pins:
            cols[i % w].append(i)
        row = out[:, w - 1, :]
        row.fill(1)
        for col in cols.values():
            if len(col) < 2:
                continue
            valid = np.full(len(arr), ALL, dtype=np.uint16)
            for i, j in combinations(col, 2):
                same = MATCH[w % 2, ((j - i) // w) % 26, (arr[:, j] - arr[:, i]) % 26]
                valid &= same if pins[i] == pins[j] else ALL ^ same
            if not valid.any():
                row.fill(0)
                break
            unique = {pins[i]: i for i in col}
            count = sum((i + 1 + arr[:, i]) % 2 for i in unique.values())
            m = len(unique)
            den = np.array([perm(13, k) * perm(13, m - k) for k in range(m + 1)], float)
            assert np.all((den[count] > 0) | (valid == 0))
            row *= RATIO[w % 2, valid]
            row *= (float(13 ** len(col)) / np.maximum(den[count], 1))[:, None]
    return out


def marginals(codes, base):
    prior = np.array([colors(code, B) for code in codes], float)
    assert np.all(prior > 0)
    out = np.zeros((len(codes), len(TARGETS), 26, 3))
    unused = sorted(set(AZ) - set(B.values()))
    for j, i in enumerate(TARGETS):
        for x in sorted(set(B.values()) | {unused[0]}):
            pins = B | {i: x}
            prob = np.array([colors(code, pins) for code in codes], float) / prior / 13
            if prob.any():
                out[:, j, AZ.index(x)] = combine(evaluate(codes, pins).sum(1)) * prob[:, None] / base
        for x in unused[1:]:
            out[:, j, AZ.index(x)] = out[:, j, AZ.index(unused[0])]
    assert np.allclose(out.sum(2), 1, atol=1e-11, rtol=0)
    return out


def generate(width, limit, rng):
    ones = set(rng.sample(AZ, 13))
    shifts = []
    rows = []
    for j in range(width):
        shifts.append(
            rng.choice(sorted({d % 26 for d in range(-limit, limit + 1) if (d - width) % 2 == 0}))
        )
        slots = [list(range(b, 26, 2)) for b in (0, 1)]
        for seq in slots:
            rng.shuffle(seq)
        rows.append("".join(AZ[slots[(j + 1 + (x in ones)) % 2].pop()] for x in AZ))
    pt = "".join(P.get(i, rng.choice(AZ)) for i in range(N))
    assert check_cribs(pt) == (len(P), len(P))
    code = [
        (AZ.index(rows[i % width][AZ.index(x)]) + (i // width) * shifts[i % width]) % 26
        for i, x in enumerate(pt)
    ]
    assert colors(code, P) > 0
    return {"plain": pt, "code": code, "shifts": shifts, "rows": rows}


def shuffle(code, inner, rng):
    copy = code.copy()
    for bit in (0, 1):
        ids = [i for i in (F if inner else range(N)) if i not in B and code[i] % 2 == bit]
        for a, b in zip(ids, rng.sample(ids, len(ids)), strict=True):
            copy[a] = code[b]
    assert sorted(copy) == sorted(code)
    return copy


def fit(codes, pins):
    return combine(evaluate(codes, pins))


def stats(codes, base):
    all_scores = []
    for j in range(0, len(codes), 512):
        den = base if len(base) == 1 else base[j : j + 512]
        all_scores.append(fit(codes[j : j + 512], P).sum(axis=1) / den)
    return np.concatenate(all_scores)


def ranks(row, w):
    tied = np.abs(row - row[:, w - 1 : w]) <= 1e-11
    ahead = (row > row[:, w - 1 : w] + 1e-11).sum(1)
    return ahead + 1, ahead + tied.sum(1)


def main():
    rng = Random(SEED)
    rows = fit([CODE], B)
    base = rows.sum(1)
    probs = marginals([CODE], base)
    full = fit([CODE], P)
    score = full.sum(1) / base
    lo, hi = ranks(rows, 9)
    actual = {
        "back": rows[0].tolist(),
        "both": full[0].tolist(),
        "predictions": {
            str(i + 1): dict(zip(AZ, probs[0, j].tolist(), strict=True)) for j, i in enumerate(TARGETS)
        },
        "back9": (rows[0, 8] / base[0]).tolist(),
        "rank9": [lo[0].tolist(), hi[0].tolist()],
        "after9": (full[0, 8] / full.sum(1)[0]).tolist(),
        "scores": score[0].tolist(),
        "first_widths": [(1 + np.flatnonzero(col >= max(col) - 1e-11)).tolist() for col in rows[0].T],
    }
    print({k: v for k, v in actual.items() if k not in ("back", "both", "predictions")}, flush=True)
    neg = {}
    for inner in (False, True):
        pool = [shuffle(CODE, inner, rng) for _ in range(9999)]
        x = stats(pool, base)
        neg["inner" if inner else "outer"] = {
            "count": len(pool),
            "bigger": (x > score + 1e-11).sum(0).tolist(),
            "tie": (abs(x - score) <= 1e-11).sum(0).tolist(),
            "rank": ((1 + (x >= score - 1e-11).sum(0)) / (1 + len(x))).tolist(),
            "median": np.median(x, axis=0).tolist(),
        }
    print(neg, flush=True)
    pos = {}
    witnesses = {}
    for key, (w, limit) in GROUPS.items():
        bank = [generate(w, limit, rng) for _ in range(128)]
        witnesses[key] = bank
        inputs = [item["code"] for item in bank]
        rows = fit(inputs, B)
        base = rows.sum(1)
        probs = marginals(inputs, base)
        test = [
            z for code in inputs for z in (code, shuffle(code, False, rng), shuffle(code, True, rng))
        ]
        ys = stats(test, np.repeat(base, 3, axis=0)).reshape(len(bank), 3, 3)
        dif = ys[:, 0:1] - ys[:, 1:]
        lo, hi = ranks(rows, w)
        predicted = probs >= probs.max(2, keepdims=True) - 1e-11
        correct = predicted[
            np.arange(len(bank))[:, None],
            np.arange(len(TARGETS))[None, :],
            np.array([[AZ.index(item["plain"][i]) for i in TARGETS] for item in bank]),
        ]
        uniq = predicted.sum(2) == 1
        pos[key] = {
            "first": (lo == 1).sum(0).tolist(),
            "sole": (hi == 1).sum(0).tolist(),
            "predictions": uniq.sum(0).tolist(),
            "hits": (uniq & correct).sum(0).tolist(),
            "win": (dif > 1e-11).sum(0).tolist(),
            "tie": (abs(dif) <= 1e-11).sum(0).tolist(),
            "scores": ys.tolist(),
        }
        print(key, pos[key]["sole"], pos[key]["win"], flush=True)
    with gzip.GzipFile(filename=str(HERE / "samples.json.gz"), mode="wb", mtime=0) as stream:
        stream.write(json.dumps(witnesses, separators=(",", ":")).encode())
    result = {"seed": SEED, "models": LABELS, "actual": actual, "negative": neg, "positive": pos}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
