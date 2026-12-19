"""H158. 公開位置と偶奇だけで平文字の周辺分布を計算する。"""

import hashlib
import itertools
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ, check_cribs
from experiments.crib_parity_english.run import encoded_bits, partitions

HERE = Path(__file__).resolve().parent
MODEL = HERE.parent / "running_key_followup/identification"
LENGTH = len(K4_CIPHERTEXT)
TRAIN, HELD = [np.arange(start, start + len(word)) for start, word in sorted(CRIBS.items())]
PUBLIC = np.array(sorted(CRIB_CHARS))
UNKNOWN = np.setdiff1d(np.arange(LENGTH), PUBLIC)
TARGET = np.array([36, *range(39, 47)]) - 1
SEED = 15836


def numbers(text):
    return np.array([AZ.index(c) for c in text], dtype=np.int16)


def letters(vector):
    return "".join(AZ[i] for i in vector)


def load_data():
    protocol = json.loads((MODEL / "protocol_frozen.json").read_text(encoding="utf-8"))
    hashes = protocol["frozen_hashes_sha256"]
    model, truth = MODEL / "lm_bigram.npz", MODEL / "dataset/truth.json"
    for filename, key in [(model, "lm_bigram_npz"), (truth, "truth_json")]:
        assert hashlib.sha256(filename.read_bytes()).hexdigest() == hashes[key]
    with np.load(model) as lm:
        pi, transition = lm["pi"], lm["T"]
    assert np.allclose(pi @ transition, pi) and np.allclose(transition.sum(axis=1), 1)
    test = sorted((r for r in json.loads(truth.read_text(encoding="utf-8"))
                   if r["condition"] == "external_rk"), key=lambda r: r["pair_id"])
    authors = {r["pt_author"] for r in test}
    assert len(test) == 48 and len(authors) == 24
    assert not authors.intersection(protocol["disjoint_training_lm"]["train_authors"])
    return pi, transition, test


def split_tables(cipher, pins):
    bits = encoded_bits(cipher)
    fixed = {}
    for i, x in pins.items():
        previous = fixed.setdefault(AZ[x], int(bits[i]))
        assert previous == bits[i]
    return partitions(fixed), fixed


def posterior(pi, transition, bits, pins, tables, query):
    """位置の集合queryだけを返す。各分割の重みは全位置の尤度を含む。"""
    n, a = len(bits), len(pi)
    indices = {int(i): j for j, i in enumerate(query)}
    mass = np.zeros((len(query), a))
    point = np.eye(a)
    # 一度に処理する分割数を抑える。各分割が事前に等重みのため和の後に割る。
    for start in range(0, len(tables), 2048):
        rows = tables[start:start+2048]
        masks = (rows == 0, rows == 1)
        if tables.shape[1] == 1:  # 偶奇の制限がない基準
            masks = (1.0, 1.0)
        forward = {}
        state = np.broadcast_to(pi, (len(rows), a)).copy()
        for i in range(max(indices)+1):
            if i:
                state = state @ transition
            state *= point[pins[i]] if i in pins else masks[bits[i]]
            if i in indices:
                forward[i] = state
        back = np.ones_like(state)
        for i in range(n-1, min(indices)-1, -1):
            if i in indices:
                mass[indices[i]] += np.einsum("ij,ij->j", forward[i], back)
            if i > min(indices):
                back *= point[pins[i]] if i in pins else masks[bits[i]]
                back = back @ transition.T
    total = mass.sum(axis=1, keepdims=True)
    assert np.all(total > 0) and np.allclose(total / total[0], 1, atol=1e-11, rtol=0)
    return mass / total, float(total[0, 0] / len(tables))


def test_small():
    """4文字・2分類の小さな例で、分割と平文を直接列挙する。"""
    rng = np.random.default_rng(180)
    pi = np.array([.1, .2, .3, .4])
    transition = rng.dirichlet(np.ones(4), size=4)
    pins = {1: 2, 4: 2}
    bits = [0, 1, 0, 1, 1, 0, 1]
    query = [0, 2, 3, 5, 6]
    tables = np.array([r for r in itertools.product([0, 1], repeat=4)
                       if sum(r) == 2 and r[2] == 1])
    worst = 0.
    for mode in (tables, np.zeros((1, 1))):
        got, likelihood = posterior(pi, transition, bits, pins, mode, query)
        truth = np.zeros_like(got)
        for row in mode:
            for seq in itertools.product(range(4), repeat=len(bits)):
                if any(seq[i] != x for i, x in pins.items()):
                    continue
                if len(row) > 1 and any(row[x] != b for x, b in zip(seq, bits)):
                    continue
                weight = pi[seq[0]]
                for prev, cur in zip(seq, seq[1:]):
                    weight *= transition[prev, cur]
                for j, i in enumerate(query):
                    truth[j, seq[i]] += weight
        assert abs(truth[0].sum()/len(mode) / likelihood - 1) < 1e-12
        truth /= truth.sum(axis=1, keepdims=True)
        worst = max(worst, float(abs(got-truth).max()))
    assert worst < 1e-12
    return worst


def positive(record, rows, rng):
    plain = numbers(record["plaintext_97"])
    for i, c in CRIB_CHARS.items():
        plain[i] = AZ.index(c)
    assert check_cribs(letters(plain)) == (len(PUBLIC), len(PUBLIC))
    group = rows[rng.integers(len(rows))]
    rank = np.empty_like(group)
    for b in (0, 1):
        rank[group == b] = np.arange(13)
    shifts = rng.integers(13, size=LENGTH)
    bits = group[plain]
    cipher = 2 * ((rank[plain] + shifts) % 13) + (bits ^ (np.arange(1, LENGTH+1) % 2))
    # 照合は各文字に対応する文字表を列挙して行う。
    alphabet = [[c for c, code in zip(AZ, group) if code == b] for b in (0, 1)]
    for i, value in enumerate(cipher):
        b = (int(value) + i + 1) % 2
        ordered = alphabet[b]
        assert ordered[(value//2 - shifts[i]) % 13] == AZ[plain[i]]
        column = list(range((i+1+b) % 2, 26, 2))
        assert column[(ordered.index(AZ[plain[i]]) + shifts[i]) % 13] == value
    return plain, letters(cipher)


def shuffle(text, free, rng):
    values = numbers(text)
    values[free] = rng.permutation(values[free])
    result = letters(values)
    assert sorted(result) == sorted(text)
    return result


def summarize(probs, answer):
    pred = probs.reshape(-1, 26)
    actual = answer.reshape(-1)
    ordered = np.argsort(-pred, axis=1, kind="stable")
    ref = pred[np.arange(len(pred)), actual]
    return {"n": len(pred), "top1_hits": int(np.sum(ordered[:, 0] == actual)),
            "top3_hits": int(np.sum(ordered[:, :3] == actual[:, None])),
            "mean_max": float(pred.max(axis=1).mean()), "true_mean": float(ref.mean()),
            "true_zeros": int(np.sum(ref == 0))}


def diagnostics(probs, truth, groups):
    scores = {}
    for x, y in itertools.combinations(sorted(groups), 2):
        if groups[x] != groups[y]:
            continue
        left, right = AZ.index(x), AZ.index(y)
        delta = probs[:, :, left] - probs[:, :, right]
        counts = {}
        for i in (left, right):
            z = delta[truth == i]
            counts[AZ[i]] = {"n": len(z), "left_ranked_first": int(np.sum(z >= 0))}
        scores[x+y] = counts
    return scores


def comparison(observed, null):
    count = int(np.sum(np.array(null) >= observed))
    return {"real": observed, "n": len(null), "at_least": count,
            "p_upper": (1 + count) / (1 + len(null)),
            "median": float(np.median(null)), "q99": float(np.quantile(null, .99))}


def run(pi, transition, test, holdout):
    rng = np.random.default_rng(SEED + int(holdout))
    fixed = TRAIN if holdout else PUBLIC
    pins = {int(i): AZ.index(CRIB_CHARS[i]) for i in fixed}
    free = np.setdiff1d(np.arange(LENGTH), fixed)
    query = HELD if holdout else UNKNOWN
    focus = np.arange(len(query)) if holdout else np.searchsorted(query, TARGET)
    arms, labels = split_tables(K4_CIPHERTEXT, pins)
    assert len(arms) == (43758 if holdout else 1716)

    def estimate(cipher):
        bits = encoded_bits(cipher)
        assert all(bits[i] == labels[AZ[c]] for i, c in pins.items())
        return posterior(pi, transition, bits, pins, arms, query)[0]

    real = estimate(K4_CIPHERTEXT)
    base, _ = posterior(pi, transition, np.zeros(LENGTH, dtype=int), pins, np.zeros((1, 1)), query)
    if holdout:
        solution = np.array([AZ.index(CRIB_CHARS[i]) for i in HELD])
        def stat(prob):
            return summarize(prob, solution)["true_mean"]
    else:
        def stat(prob):
            return float(prob[focus].max(axis=1).mean())

    result = {"known_labels": labels, "partition_count": len(arms),
              "positions": {int(i+1): {"order": letters(np.argsort(-p, kind="stable")),
                                        "probs_A_to_Z": p.tolist(), "no_bits_A_to_Z": b.tolist()}
                            for i, p, b in zip(query, real, base)}}
    if holdout:
        result.update(real=summarize(real, solution), no_bits=summarize(base, solution))
    predictions, negatives, answers = [], [], []
    for j, record in enumerate(test):
        plain, synthetic = positive(record, arms, rng)
        predictions.append(estimate(synthetic))
        negatives.append(estimate(shuffle(synthetic, free, rng)))
        answers.append(plain[query])
        if (j+1) % 12 == 0:
            print(len(arms), "paired", j+1, flush=True)
    positives, negatives, answers = map(np.array, (predictions, negatives, answers))
    for tag, data in [("positives", positives), ("shuffled_positives", negatives),
                      ("baseline", np.broadcast_to(base, positives.shape))]:
        result[tag] = {"focus": summarize(data[:, focus], answers[:, focus]),
                       "all_predicted": summarize(data, answers),
                       "by_position": {int(query[j]+1): summarize(data[:, j], answers[:, j])
                                       for j in focus}}
    assert result["positives"]["all_predicted"]["true_zeros"] == 0
    if not holdout:
        result["same_group_pairs"] = diagnostics(positives, answers, labels)
    null = []
    for j in range(48 if holdout else 499):
        null.append(stat(estimate(shuffle(K4_CIPHERTEXT, free, rng))))
        if (j+1) % (12 if holdout else 100) == 0:
            print(len(arms), "shuffled", j+1, flush=True)
    result["comparison"] = comparison(stat(real), null)
    return result


if __name__ == "__main__":
    result = {"seed": SEED, "tiny_max_error": test_small()}
    data = load_data()
    for name, hold in [("main", False), ("held", True)]:
        result[name] = run(*data, hold)
        print(name, result[name]["comparison"], flush=True)
        (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
