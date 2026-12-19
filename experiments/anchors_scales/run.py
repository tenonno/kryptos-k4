"""H197　送りの許容範囲と刻みを混ぜた保留検査。"""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import json
from collections import defaultdict
from itertools import combinations
from math import perm
from pathlib import Path
from random import Random

import numpy as np

from experiments.anchors_weights.run import F, colors, plant, shuffle
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 19736
H = sorted(set(PUBLIC) - set(F))
COEFF = tuple(range(1, 12, 2))
MODES = [(a, k) for a in COEFF for k in range(1, 8)]
CODE = list(map(AZ.index, CT))
ALL = (1 << 13) - 1


def prepare():
    ratios = np.zeros((2, ALL + 1, len(MODES)))
    matches = np.zeros((2, 26, 26), dtype=np.uint16)
    for b in (0, 1):
        for n, (a, k) in enumerate(MODES):
            steps = {j * a % 26 for j in range(-(2 * k - 2 + b), 2 * k - 1 + b, 2)}
            mask = sum(1 << (t // 2) for t in steps)
            ratios[b, :, n] = [(s & mask).bit_count() / len(steps) for s in range(ALL + 1)]
        for r in range(26):
            for d in range(b, 26, 2):
                matches[b, r, r * d % 26] |= 1 << (d // 2)
    return ratios, matches


RATIO, MATCH = prepare()


def evaluate(arr, pins, keep=False):
    """各試料の全42条件の重み。観測ごとの偶奇を群の標識に使う。"""
    arr = np.asarray(arr, dtype=np.int16)
    n = len(arr)
    total = np.zeros((n, len(MODES)))
    report = []
    for w in range(1, 49):
        groups = defaultdict(list)
        for i in pins:
            groups[i % w].append(i)
        row = np.ones_like(total)
        for col in groups.values():
            if len(col) < 2:
                continue
            mask = np.full(n, ALL, dtype=np.uint16)
            # 二つの同列位置で行0のマスが一致する送り。
            for i, j in combinations(col, 2):
                equal = MATCH[w % 2, ((j - i) // w) % 26, (arr[:, j] - arr[:, i]) % 26]
                mask &= equal if pins[i] == pins[j] else ALL ^ equal
            if not np.any(mask):
                row.fill(0)
                break
            seen = {pins[i]: i for i in col}
            ones = sum((arr[:, i] + i + 1) % 2 for i in seen.values())
            size = len(seen)
            counts = np.array([perm(13, x) * perm(13, size - x) for x in range(size + 1)], float)
            factor = 13.0 ** len(col) / counts[ones]
            row *= RATIO[w % 2, mask]
            row *= factor[:, None]
        total += row
        if keep:
            report.append(row[0].copy())
    return np.array(report) if keep else total


def mix(v):
    return np.stack([v[..., :7].mean(axis=-1), v.mean(axis=-1)], axis=-1)


def post(pins):
    rows = evaluate([CODE], pins, True)
    ways = colors(CODE, pins)
    assert ways
    return rows, ways


def scores(arr, denom):
    return mix(evaluate(arr, PUBLIC)) / denom


def real():
    f, _ = post(F)
    m, den = post(PUBLIC)
    fsum = f.sum(axis=0)
    msum = m.sum(axis=0)
    main = mix(msum) / mix(fsum)
    probs = {}
    for i, x in [(35, "O"), (35, "I"), *enumerate("LANSTIN", 39), (77, "N")]:
        extra, n = post(PUBLIC | {i: x})
        sums = extra.sum(axis=0)
        scale = n / (13 * den)
        rates = scale * mix(sums) / mix(msum)
        probs[str(i + 1) + x] = {
            "averages": rates.tolist(),
            "standard": (scale * sums[:7] / msum[:7]).tolist(),
        }
    excluded = {}
    for i in H:
        v, _ = post({k: x for k, x in PUBLIC.items() if k != i})
        miss = mix(v.sum(axis=0)) / mix(fsum)
        excluded[i + 1] = {
            "without": miss.tolist(),
            "gain": (main / miss).tolist(),
            "width9": float(m[8, 1] / v[8, 1]),
        }
    profiles = {
        "front": (mix(f[8]) / mix(fsum)).tolist(),
        "all": (mix(m[8]) / mix(msum)).tolist(),
        "front_by_k": (f[8, :7] / fsum[:7]).tolist(),
        "all_by_k": (m[8, :7] / msum[:7]).tolist(),
    }
    return {
        "holdout": main.tolist(),
        "by_k": (msum[:7] / fsum[:7]).tolist(),
        "weights9": profiles,
        "probs": probs,
        "leave_one": excluded,
        "per_width_front": f.tolist(),
        "per_width_all": m.tolist(),
    }, mix(fsum)


def inner(code, rng):
    result = code.copy()
    for b in [0, 1]:
        ids = [i for i in H if code[i] % 2 == b]
        for j, k in zip(ids, rng.sample(ids, len(ids)), strict=True):
            result[j] = code[k]
    return result


def evaluate_null(arr, base, bench):
    value = np.concatenate([scores(arr[i : i + 3000], base) for i in range(0, len(arr), 3000)])
    win = (value > bench + 1e-11).sum(axis=0)
    tie = (abs(value - bench) <= 1e-11).sum(axis=0)
    return {
        "wins": win.tolist(),
        "ties": tie.tolist(),
        "upper": ((win + tie + 1) / (len(value) + 1)).tolist(),
        "quantiles": np.quantile(value, [0.5, 0.95, 0.99, 0.999], axis=0).tolist(),
    }


def main():
    rng = Random(SEED)
    results, denom = real()
    print(
        results["holdout"],
        results["weights9"],
        results["probs"]["36O"],
        results["leave_one"][72],
        flush=True,
    )
    null = {}
    for func in (shuffle, inner):
        neg = [func(CODE, rng) for _ in range(9999)]
        null[func.__name__] = evaluate_null(neg, denom, np.array(results["holdout"]))
    print(null, flush=True)
    positive = {}
    for n, (kind, w) in enumerate([("full", 9), ("small", 9), ("fixed", 16)]):
        pairs = []
        for _ in range(64):
            code, _ = plant(n, w, rng)
            pairs.extend([code, shuffle(code, rng), inner(code, rng)])
        out = scores(pairs, denom).reshape(-1, 3, 2)
        diff = out[:, 0:1] - out[:, 1:]
        wins = (diff > 1e-11).sum(axis=0)
        ties = (abs(diff) <= 1e-11).sum(axis=0)
        positive[kind] = {"wins": wins.tolist(), "ties": ties.tolist(), "scores": out.tolist()}
        print(kind, wins, ties, flush=True)
    obj = {"seed": SEED, "modes": MODES, "actual": results, "null": null, "positive": positive}
    (HERE / "results.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
