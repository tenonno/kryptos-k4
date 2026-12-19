"""H169. 刻字を伏せた二つの位置対を、周辺の偶奇と英語で予測する。"""

import itertools
import json
import os
import random
import time
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

from experiments.crib_parity_english.run import partitions
from experiments.position36_language.run import load_data, positive
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 16945
N, M = len(K4_CIPHERTEXT), len(AZ)
FIRST, LAST = [range(i, i + len(w)) for i, w in sorted(CRIBS.items())]
MAIN = (45 - 1, 93 - 1)
MISSING = tuple(i + d for i in MAIN for d in (0, 1))
FULL = {i: AZ.index(x) for i, x in CRIB_CHARS.items()}
TRAIN = {i: FULL[i] for i in FIRST}
PAIRS = [x + y for x in AZ for y in AZ]


def hide(text, indices):
    return "".join("?" if i in indices else c for i, c in enumerate(text))


def observe(masked):
    """2 は観測なし。対象文字はこの手前で外す。"""
    assert len(masked) == N and all(masked[i] == "?" for i in MISSING)
    return [(i + 1 + AZ.index(x)) % 2 if x != "?" else 2 for i, x in enumerate(masked)]


def rows_for(masked, pins):
    obs = observe(masked)
    labels = {}
    for i, x in pins.items():
        bit = labels.setdefault(AZ[x], obs[i])
        assert bit == obs[i] and bit in (0, 1)
    return partitions(labels)


def shuffled(masked, pins, rng, size):
    free = [i for i, ch in enumerate(masked) if ch != "?" and i not in pins]
    assert len(free) == size
    new = list(masked)
    for i, j in zip(free, rng.permutation(free)):
        new[i] = masked[j]
    assert sorted(new) == sorted(masked)
    return "".join(new)


def messages(pi, trans, obs, pins, rows, starts):
    """各対で最初の文字までの重みと、2字目より先の重みを分割別に返す。"""
    assert all(obs[i] == obs[i + 1] == 2 for i in starts)
    a = len(pi)
    masks = (rows == 0, rows == 1)
    left, right = {}, {}
    state = np.broadcast_to(pi, (len(rows), a)).copy()
    for i in range(starts[-1] + 1):
        if i in starts:
            left[i] = state.copy()
        if i == starts[-1]:
            break
        if i in pins:
            x = pins[i]
            state = state[:, x, None] * trans[x]
        else:
            if obs[i] != 2:
                state *= masks[obs[i]]
            state = state @ trans
    back = np.ones_like(state)
    for i in range(len(obs) - 1, starts[0], -1):
        if i - 1 in starts:
            right[i - 1] = back.copy()
        if i == starts[0] + 1:
            break
        if i in pins:
            x = pins[i]
            back = back[:, x, None] * trans[:, x]
        else:
            if obs[i] != 2:
                back *= masks[obs[i]]
            back = back @ trans.T
    return left, right


def infer(pi, trans, obs, pins, rows, starts):
    """分割で周辺化する前に、同一対の重みを計算する。"""
    double = len(starts) == 2
    if double:
        assert any(starts[0] + 1 < i < starts[1] for i in pins)
    a = len(pi)
    raw = np.zeros((len(starts) + int(double), a, a))
    for j in range(0, len(rows), 2048):
        left, right = messages(pi, trans, obs, pins, rows[j : j + 2048], starts)
        for k, i in enumerate(starts):
            raw[k] += (left[i].T @ right[i]) * trans
        if double:
            u, v = starts
            # 各位置対の未正規化重みはその分割での観測尤度 z を含む。
            # 同一対の重みでは z の二重計上を避けるため1回だけ割る。
            z = np.einsum("ij,ij->i", left[u] @ trans, right[u])
            assert np.all(z > 0)
            part = (left[u] * left[v]) / z[:, None]
            raw[2] += (part.T @ (right[u] * right[v])) * trans**2
    total = raw.sum(axis=(1, 2))
    assert np.all(raw > 0) and np.allclose(total[: len(starts)] / total[0], 1.0, atol=1e-11, rtol=0.0)
    return (raw / total[:, None, None]).reshape(len(raw), -1), float(total[-1] / total[0])


def tiny_test():
    """4文字7位置の全平文と全許容分割を直接数え上げる。"""
    pi = np.array([0.15, 0.3, 0.45, 0.1])
    trans = np.random.default_rng(169).dirichlet(np.ones(4), size=4)
    obs, pins, starts = [0, 2, 2, 1, 2, 2, 1], {3: 2}, (1, 4)
    rows = np.array([r for r in itertools.product([0, 1], repeat=4) if sum(r) == 2 and r[2] == 1])
    raw = np.zeros((3, 16))
    for row in rows:
        for p in itertools.product(range(4), repeat=7):
            if p[3] != 2 or row[p[0]] != 0 or row[p[6]] != 1:
                continue
            w = pi[p[0]]
            for i, j in itertools.pairwise(p):
                w *= trans[i, j]
            a, b = 4 * p[1] + p[2], 4 * p[4] + p[5]
            raw[0, a] += w
            raw[1, b] += w
            if a == b:
                raw[2, a] += w
    probs, equal = infer(pi, trans, obs, pins, rows, starts)
    single, _ = infer(pi, trans, obs, pins, rows, starts[:1])
    diff = max(
        float(np.max(abs(probs - raw / raw.sum(axis=1, keepdims=True)))),
        abs(equal - float(raw[2].sum() / raw[0].sum())),
        float(np.max(abs(single[0] - probs[0]))),
    )
    assert diff < 1.0e-12
    return diff


def ranking(prob):
    order = np.argsort(-prob, kind="stable")
    return {"top_10": [PAIRS[k] for k in order[:10]], "AA_to_ZZ": prob.tolist()}


def comparison(value, null):
    at_least = int(np.count_nonzero(np.asarray(null) >= value))
    return {
        "value": value,
        "at_least": at_least,
        "n": len(null),
        "upper": (at_least + 1) / (len(null) + 1),
        "median": float(np.median(null)),
        "q01": float(np.quantile(null, 0.01)),
        "q99": float(np.quantile(null, 0.99)),
    }


def pair_score(probs, actual):
    probs = np.asarray(probs).reshape(-1, M * M)
    actual = np.asarray(actual).ravel()
    ranks = np.argsort(-probs, axis=1, kind="stable")
    true = probs[np.arange(len(probs)), actual]
    return {
        "n": len(true),
        "top1": int(np.sum(ranks[:, 0] == actual)),
        "top10": int(np.sum(ranks[:, :10] == actual[:, None])),
        "mean_max": float(np.mean(probs.max(axis=1))),
        "mean_log_true": float(np.mean(np.log(true))),
    }


def main_test(model, test, masked):
    arms = rows_for(masked, FULL)
    assert len(arms) == 1716
    rng = np.random.default_rng(SEED)

    def prediction(text):
        return infer(*model, observe(text), FULL, arms, MAIN)

    observed, eq = prediction(masked)
    base, eq0 = infer(*model, [2] * N, FULL, arms[:1], MAIN)
    for c in AZ:
        disguised = "".join(c if i in MISSING else ch for i, ch in enumerate(masked))
        assert observe(hide(disguised, MISSING)) == observe(masked)
    null = [prediction(shuffled(masked, FULL, rng, 69))[1] for _ in range(999)]
    result = {
        "partitions": len(arms),
        "same_pair": comparison(eq, null),
        "no_bits_same": eq0,
        "estimates": {label: ranking(obs) for label, obs in zip(("first", "second", "same"), observed)},
        "no_bits": {label: ranking(obs) for label, obs in zip(("first", "second", "same"), base)},
    }
    print("main", result["same_pair"], "no bits", eq0, flush=True)
    result["calibration"] = calibration(test, arms, prediction, base, rng)
    return result


def passages(test, want_equal, draws):
    """原文中にある前後の連なりを保ったまま、異なる著者の窓を選ぶ。"""
    rng = random.Random(SEED + int(want_equal))
    n, u, v = (21, 29, 23)
    text = [record["plaintext_97"] for record in test]
    author = [record["pt_author"] for record in test]
    windows = []
    attempts = 0
    while len(windows) < draws:
        attempts += 1
        a, b, c = rng.sample(range(len(test)), 3)
        if len({author[a], author[b], author[c]}) < 3:
            continue
        x, y, z = [rng.randrange(N - size + 1) for size in (n, u, v)]
        middle, last = text[b][y : y + u], text[c][z : z + v]
        s = text[a][x : x + n] + CRIBS[FIRST.start] + middle + CRIBS[LAST.start] + last
        assert len(s) == N
        if (s[MAIN[0] : MAIN[0] + 2] == s[MAIN[1] : MAIN[1] + 2]) == want_equal:
            windows.append({"plaintext_97": s})
    return windows, attempts


def calibration(test, arms, predict, base, rng):
    out = {}
    scores = {"synthetic": [], "shuffled": []}
    for flag in (True, False):
        records, attempts = passages(test, flag, 256)
        truth, predictions = [], {"synthetic": [], "shuffled": []}
        for record in records:
            plain, cipher = positive(record, arms, rng)
            masked = hide(cipher, MISSING)
            truth.append([M * int(plain[i]) + int(plain[i + 1]) for i in MAIN])
            for name, text in (("synthetic", masked), ("shuffled", shuffled(masked, FULL, rng, 69))):
                p, equal = predict(text)
                predictions[name].append(p)
                scores[name].append(equal)
        truth = np.array(truth)
        assert np.all((truth[:, 0] == truth[:, 1]) == flag)
        report = {"draws": attempts}
        predictions["no_bits"] = np.broadcast_to(base, (len(truth), *base.shape))
        for label, pred in predictions.items():
            p = np.asarray(pred)
            item = {"both_pairs": pair_score(p[:, :2], truth)}
            if flag:
                item.update(common=pair_score(p[:, 2], truth[:, 0]))
            if label != "no_bits":
                item.update(mean_same_probability=float(np.mean(scores[label][-len(truth) :])))
            report[label] = item
        out["equal" if flag else "different"] = report
    for label, values in scores.items():
        left, right = np.split(np.array(values), 2)
        delta = left[:, None] - right[None, :]
        out[label + "_auc"] = float(np.mean(delta > 0) + 0.5 * np.mean(delta == 0))
    print("matched", out["synthetic_auc"], out["shuffled_auc"], flush=True)
    return out


def holdout(model, test, masked):
    rng = np.random.default_rng(SEED + 2)
    arms = rows_for(masked, TRAIN)
    assert len(arms) == 43758
    texts = [hide(positive(row, arms, rng)[1], MISSING) for row in test]
    estimates = {}
    answers = []
    groups = {name: [] for name in ("real", "no_bits", "positive", "negative", "null")}
    for i in range(LAST.start, LAST.stop - 1):
        start = time.monotonic()

        def predict(text, pos=i):
            assert text[pos : pos + 2] == "??"
            return infer(*model, observe(text), TRAIN, arms, (pos,))[0][0]

        actual = hide(masked, (i, i + 1))
        real = predict(actual)
        base = infer(*model, [2] * N, TRAIN, arms[:1], (i,))[0][0]
        pos = [hide(text, (i, i + 1)) for text in texts]
        orig = [predict(t) for t in pos]
        neg = [predict(shuffled(t, TRAIN, rng, 78)) for t in pos]
        null = [predict(shuffled(actual, TRAIN, rng, 78)) for _ in range(48)]
        for name, x in zip(groups, ([real], [base], orig, neg, null)):
            groups[name].append(x)
        key = M * FULL[i] + FULL[i + 1]
        answers.append(key)
        order = np.argsort(-real, kind="stable")
        estimates[i + 1] = {
            "top": PAIRS[order[0]],
            "true_rank": int(np.flatnonzero(order == key)[0]) + 1,
            "true_probability": float(real[key]),
        }
        print("held", i + 1, estimates[i + 1], round(time.monotonic() - start, 2), flush=True)
    report = {"partitions": len(arms), "by_first_position": estimates}
    for name, rows in groups.items():
        probs = np.array(rows)
        report[name] = pair_score(probs, np.broadcast_to(answers, probs.shape[:2][::-1]).T)
    true_log = np.mean([np.log(np.array(row)[:, k]) for row, k in zip(groups["null"], answers)], axis=0)
    report["comparison"] = comparison(report["real"]["mean_log_true"], true_log)
    return report


def main():
    masked = hide(K4_CIPHERTEXT, MISSING)
    pi, trans, test = load_data()
    model = (pi, trans)
    result = {"seed": SEED, "tiny_max_error": tiny_test(), "hidden_1_based": [i + 1 for i in MISSING]}
    result["main"] = main_test(model, test, masked)
    output = HERE / "results.json"
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["holdout"] = holdout(model, test, masked)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print("holdout", result["holdout"]["comparison"], flush=True)


if __name__ == "__main__":
    main()
