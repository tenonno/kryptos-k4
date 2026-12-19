"""主検査を区間ごとに解き直す。各分割の676組の重みを直接作って照合する。"""

import itertools
import json
import os
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SIZE = len(AZ)
START, TAIL = 44, 92
(A, left), (B, right) = sorted(CRIBS.items())
HIDDEN = {START, START + 1, TAIL, TAIL + 1}


def evidence():
    # 対象位置には偶奇を割り当てない。
    obs = {
        i: (AZ.index(K4_CIPHERTEXT[i]) + i + 1) % 2 for i in range(len(K4_CIPHERTEXT)) if i not in HIDDEN
    }
    odd = {c for i, c in CRIB_CHARS.items() if obs[i]}
    free = sorted(set(AZ) - set(CRIB_CHARS.values()))
    for more in itertools.combinations(free, SIZE // 2 - len(odd)):
        group = np.array([int(c in odd or c in more) for c in AZ])
        assert all(group[AZ.index(x)] == obs[i] for i, x in CRIB_CHARS.items())
        yield {i: group == bit for i, bit in obs.items() if i not in CRIB_CHARS}


def reconstruct(pi, t, masks):
    # 公開語内の遷移確率はすべての分割で同じなので省略できる。
    p = pi
    for i in range(A):
        p = (p * masks[i]) @ t
    prefix = p[AZ.index(left[0])]

    def segment(begin, end, target, preceding, following):
        x = t[AZ.index(preceding)]
        for i in range(begin, target):
            x = (x * masks[i]) @ t
        y = t[:, AZ.index(following)] if following else np.ones(SIZE)
        for i in reversed(range(target + 2, end)):
            y = t @ (y * masks[i])
        return np.outer(x, y) * t

    first = segment(A + len(left), B, START, left[-1], right[0])
    second = segment(B + len(right), len(K4_CIPHERTEXT), TAIL, right[-1], None)
    return prefix * np.array([first * second.sum(), second * first.sum(), first * second])


def verify_held(pi, t, report):
    """最初の公開語までの尤度とその後の区間を別に計算する。"""
    fixed = {i: CRIB_CHARS[i] for i in range(A, A + len(left))}
    bit = {
        i: (i + 1 + AZ.index(K4_CIPHERTEXT[i])) % 2 for i in range(len(K4_CIPHERTEXT)) if i not in HIDDEN
    }
    odd = {x for i, x in fixed.items() if bit[i]}
    free = sorted(set(AZ) - set(fixed.values()))
    groups = np.array(
        [
            [int(c in odd or c in extra) for c in AZ]
            for extra in itertools.combinations(free, SIZE // 2 - len(odd))
        ],
        dtype="u1",
    )
    assert len(groups) == report["partitions"] == 43758
    pairs = sorted(map(int, report["by_first_position"]))
    assert pairs == list(range(B + 1, B + len(right)))
    totals = np.zeros((len(pairs), SIZE, SIZE))
    for begin in range(0, len(groups), 1024):
        rows = groups[begin : begin + 1024]
        prefix = np.broadcast_to(pi, rows.shape)
        for i in range(A):
            prefix = (prefix * (rows == bit[i])) @ t
        # 固定した13字を挟むため、前半区間は分割の重みだけに寄与する。
        weight = prefix[:, AZ.index(left[0])]
        state = t[AZ.index(left[-1])] * weight[:, None]
        for i in range(A + len(left), B):
            if i not in HIDDEN:
                state *= rows == bit[i]
            state = state @ t
        for k, pos in enumerate(pairs):
            start = pos - 1
            x = state
            for i in range(B, start):
                x = (x * (rows == bit[i])) @ t
            y = np.ones_like(x)
            for i in reversed(range(start + 2, len(K4_CIPHERTEXT))):
                if i not in HIDDEN:
                    y *= rows == bit[i]
                y = y @ t.T
            totals[k] += (x.T @ y) * t
    truth = []
    for pos, total in zip(pairs, totals):
        ref = report["by_first_position"][str(pos)]
        prob = (total / total.sum()).ravel()
        index = AZ.index(CRIB_CHARS[pos - 1]) * SIZE + AZ.index(CRIB_CHARS[pos])
        order = np.argsort(-prob, kind="stable")
        assert ref["top"] == AZ[order[0] // SIZE] + AZ[order[0] % SIZE]
        assert ref["true_rank"] == list(order).index(index) + 1
        assert abs(prob[index] - ref["true_probability"]) < 1.0e-12
        truth.append(prob[index])
    assert abs(np.log(truth).mean() - report["real"]["mean_log_true"]) < 1.0e-12
    print("保留10組の首位・正解への確率・順位・平均対数確率が一致")


def main():
    data_file = json.loads((HERE / "results.json").read_text("utf-8"))
    saved = data_file["main"]
    with np.load(HERE.parent / "running_key_followup/identification/lm_bigram.npz") as lm:
        pi, t = lm["pi"], lm["T"]
    sums = np.zeros((3, SIZE, SIZE))
    for n, masks in enumerate(evidence(), 1):
        sums += reconstruct(pi, t, masks)
    assert n == saved["partitions"] == 1716
    key = ["first", "second", "same"]
    uniform = {i: np.ones(SIZE) for i in range(len(K4_CIPHERTEXT))}
    ref = reconstruct(pi, t, uniform)
    errors = []
    for data, group, match in [
        (sums, "estimates", saved["same_pair"]["value"]),
        (ref, "no_bits", saved["no_bits_same"]),
    ]:
        errors.append(abs(data[2].sum() / data[0].sum() - match))
        for k, raw in zip(key, data):
            target = saved[group][k]
            p = (raw / raw.sum()).ravel()
            errors.append(abs(p - target["AA_to_ZZ"]).max())
            best = [AZ[i // SIZE] + AZ[i % SIZE] for i in np.argsort(-p, kind="stable")[:10]]
            assert best == target["top_10"]
    assert max(errors) < 1.0e-12
    print("全分割、周辺分布、同一対の確率と上位10組が一致。最大絶対差", max(errors))
    verify_held(pi, t, data_file["holdout"])


if __name__ == "__main__":
    main()
