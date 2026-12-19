"""26文字を省略せず、13、45、46、78、93、94字目間の経路を数え直す。"""

import json
import os
from itertools import combinations
from pathlib import Path

for var in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[var] = "1"
import numpy as np

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

ROOT = Path(__file__).resolve().parent
M = len(AZ)
BITS = np.array([(AZ.index(c) + i) % 2 for i, c in enumerate(K4_CIPHERTEXT, 1)])


def all_groups(pins):
    one = {x for i, x in pins.items() if BITS[i]}
    free = sorted(set(AZ) - set(pins.values()))
    rows = np.array(
        [[c in one or c in extra for c in AZ] for extra in combinations(free, M // 2 - len(one))]
    )
    assert all((rows[:, AZ.index(c)] == BITS[i]).all() for i, c in pins.items())
    return rows


def paths(pi, transition, pins, groups, with_context):
    def mask(i):
        k = i - 1
        allowed = groups == BITS[k]
        if k in pins:
            allowed = allowed & (np.arange(M) == AZ.index(pins[k]))
        return allowed

    def bridge(start, end, ctx=""):
        # 最初の文字には条件を付けず、最後の文字の条件は含める。
        state = np.broadcast_to(np.eye(M), (len(groups), M, M))
        for i in range(start + 1, end + 1):
            state = state @ transition
            keep = mask(i)
            if ctx and (45 - len(ctx) <= i <= 44):
                keep &= np.arange(M) == AZ.index(ctx[i - 45])
            state *= keep[:, None, :]
        return state

    alpha = pi * mask(1)
    for i in range(2, 14):
        alpha = (alpha @ transition) * mask(i)
    beta = mask(97)
    for i in range(96, 93, -1):
        beta = (beta @ transition.T) * mask(i)
    # 45→46 と 93→94 は同じ文字対のため遷移確率を2回掛ける。
    weight = (beta * mask(46))[:, None, :] * transition**2
    first, second = bridge(46, 78), bridge(78, 93)
    base = (first @ second).swapaxes(1, 2) * weight
    anchored = second.swapaxes(1, 2) * np.diagonal(first, axis1=1, axis2=2)[:, None, :] * weight

    # 13字目を指定した時だけ前向き確率を候補ごとに残す。
    def origin(ctx=""):
        return (alpha[:, :, None] * bridge(13, 45, ctx)).swapaxes(1, 2)

    start = origin()
    x = start.sum(axis=2, keepdims=True)
    out = {
        "baseline": (x * base).sum(axis=0),
        "A": (start * base).sum(axis=0),
        "B": (x * anchored).sum(axis=0),
    }
    if with_context:
        out["A_LANST"] = (origin("LANST") * base).sum(axis=0)
        out["B_NST"] = (origin("NST").sum(axis=2, keepdims=True) * anchored).sum(axis=0)
    return out


def totals(pins, full, pi, t):
    groups = all_groups(pins)
    assert len(groups) == (1716 if full else 43758)
    totals = {}
    for j in range(0, len(groups), 256):
        for name, weights in paths(pi, t, pins, groups[j : j + 256], full).items():
            totals[name] = totals.get(name, 0.0) + weights
    return totals


def main():
    record = json.loads((ROOT / "results.json").read_text("utf-8"))
    with np.load(ROOT.parent / "running_key_followup/identification/lm_bigram.npz") as params:
        pi, t = params["pi"], params["T"]
    full = totals(CRIB_CHARS, True, pi, t)
    first = {i: c for i, c in CRIB_CHARS.items() if i < max(CRIBS)}
    partial = totals(first, False, pi, t)
    errors = []
    for name, weights in full.items():
        p = weights.ravel() / weights.sum()
        saved = record["estimates"][name]
        ref = np.array(saved["AA_to_ZZ"])
        assert np.array_equal(p > 0, ref > 0) and np.count_nonzero(p) == 367
        best = np.argsort(-p, kind="stable")[:10]
        assert [AZ[k // M] + AZ[k % M] for k in best] == saved["top_10"]
        errors.append(abs(p - ref).max())
        test = record["controls"][name]["test"]
        assert test["upper"] == (1 + test["at_least"]) / (1 + test["n"])
        if name in partial:
            log_score = np.log(weights.sum() / partial[name].sum())
            assert abs(log_score - record["holdout"][name]["real"]) < 1.0e-11
            print(name, "保留語の対数確率", log_score, flush=True)
    assert max(errors) < 1.0e-12
    print("全5条件で676組の分布と上位10組が一致。最大絶対差", max(errors))


if __name__ == "__main__":
    main()
