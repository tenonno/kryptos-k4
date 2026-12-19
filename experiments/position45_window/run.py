"""H174　許容対ごとに局所英文の尤度を全分割で合計する。"""

import json
import os
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[env] = "1"
import numpy as np

from experiments.crib_parity_english.run import encoded_bits
from experiments.position36_language.run import (
    load_data,
    positive,
    shuffle,
    split_tables,
)
from experiments.position45_language.run import PAIRS, ranking
from k4.data import CRIB_CHARS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
LM = HERE.parent / "running_key_followup/audit/train_lm.npz"
SEED = 17445
N, D = len(CT), len(AZ)
MODES = {"nine": ("A", "A_LANST", 12), "small": ("A", "A_LANST", 12), "latin": ("B", "B_NST", 77)}
ARMS, GROUPS = split_tables(CT, {i: AZ.index(c) for i, c in CRIB_CHARS.items()})
assert len(ARMS) == 1716
Q = tuple((ARMS == i).astype(float) for i in (0, 1))
MATCH = Q[1][:, :, None] * Q[0][:, None, :]


def previous(folder):
    return json.loads((HERE.parent / f"position45_{folder}/results.json").read_text("utf8"))


def prob(raw):
    assert np.isfinite(raw).all() and raw.sum() > 0
    return raw / raw.sum()


def language():
    assert sha256(LM.read_bytes()).hexdigest() == (
        "b6101e4a23546648817dfec8f5635e0386edaf1b76b78055c073ee0b2a2ee746"
    )
    joint = np.array(1.0)
    with np.load(LM) as data:
        for k in range(1, 5):
            transition = np.exp(data[f"ll{k}"].astype(float)) / D
            assert np.allclose(transition.sum(axis=-1), 1)
            joint = joint[..., None] * transition
    return joint, transition


class Local:
    def __init__(self):
        self.joint, self.next = language()
        self.middle = lru_cache(None)(self.middle)
        self.extra = lru_cache(None)(self.extra)
        self.suffix = lru_cache(None)(self.suffix)
        self.score = lru_cache(None)(self.score)

    def middle(self, left, right):
        # 周辺2字の条件を課し、中央の XY を残す。
        if left == 2:
            assert right == 2
            return self.joint.sum(axis=(0, 3))[None, :, :]
        total = (Q[left] @ self.joint.reshape(D, -1)).reshape(len(ARMS), D, D, D)
        return np.einsum("rxyj,rj->rxy", total, Q[right])

    def extra(self, a, b, c):
        # 別区間の2字目に Y が現れる。
        return (
            np.einsum("ryj,rj->ry", self.middle(a, c), Q[b])
            if a != 2
            else (self.joint.sum(axis=(0, 2, 3))[None, :])
        )

    def suffix(self, pattern):
        z, left, right, a, b, c = pattern
        joint = MATCH * self.middle(left, right) * self.extra(a, b, c)[:, None, :]
        if z == 2:
            return joint.sum(axis=0)
        # Z は最初の XY 直後。分割に依存する条件だけをここで処理。
        return (joint.reshape(len(ARMS), -1).T @ Q[z]).reshape(D, D, D)

    def score(self, start, pattern):
        a, b, c = (AZ.index(x) for x in start)
        initial = self.next[a, b, c, :, None] * self.next[b, c]
        after = self.suffix(pattern)
        if after.ndim == 3:
            after = np.einsum("xyz,xyz->xy", after, self.next[c])
        return (initial * after).ravel()


def surroundings(cipher, prefix, anchor):
    b = encoded_bits(cipher)
    assert [b[i] for i in (44, 45, 92, 93, anchor)] == [1, 0, 1, 0, 0]
    assert all(b[41 + i] == GROUPS[c] for i, c in enumerate(prefix))
    return tuple(int(b[i]) for i in (46, 91, 94, anchor - 1, anchor + 1, anchor + 2))


def positives(test, anchor, allowed, rng):
    # 三つの窓と分割を独立に一様に選んで一致を条件にした分布。
    middles, tails, extra = defaultdict(list), defaultdict(list), defaultdict(list)
    for book in test:
        text, author = book["plaintext_97"], book["pt_author"]
        for i in range(N - 3):
            if i + 6 <= N and set(text[i : i + 3]) <= set(GROUPS):
                middles[text[i + 3 : i + 5]].append((author, text[i : i + 6]))
            tails[text[i + 1 : i + 3]].append((author, text[i : i + 4]))
            extra[text[i + 1]].append((author, text[i : i + 4]))
    pairs, weights, rows = [], [], {}
    for k in np.flatnonzero(allowed):
        pair = PAIRS[k]
        x, y = divmod(k, D)
        rows[k] = np.flatnonzero(MATCH[:, x, y])
        count = len(middles[pair]) * len(tails[pair]) * len(extra[pair[1]]) * len(rows[k])
        if count:
            pairs.append(k)
            weights.append(count)
    weights = prob(np.array(weights, dtype=float))

    def pick(items):
        return items[int(rng.integers(len(items)))]

    drawn = 0
    while drawn < 256:
        k = int(rng.choice(pairs, p=weights))
        key = PAIRS[k]
        i, first = pick(middles[key])
        j, second = pick(tails[key])
        l, third = pick(extra[key[1]])
        if len({i, j, l}) < 3:
            continue
        plain = list(pick(test)["plaintext_97"])
        plain[41:47], plain[91:95], plain[anchor - 1 : anchor + 3] = first, second, third
        assert plain[44:46] == plain[92:94] and plain[anchor] == plain[45]
        _, cipher = positive({"plaintext_97": "".join(plain)}, ARMS[[pick(rows[k])]], rng)
        yield cipher, first[:3], k
        drawn += 1


def evaluate(rows):
    return {
        "top1": sum(x[0] == 1 for x in rows),
        "top10": sum(x[0] <= 10 for x in rows),
        "mean_log": float(np.mean([x[1] for x in rows])),
    }


def experiment(name, model, test, context, joint, prefix):
    simple, fixed, anchor = MODES[name]
    allowed = np.isin(PAIRS, joint[name]["pairs"])
    rng = np.random.default_rng(SEED + anchor)
    free = [i for i in range(N) if i not in CRIB_CHARS and i not in (*range(41, 46), 92, 93, anchor)]
    assert len(free) == 65

    def predict(ct, known, blind=False):
        pattern = (2,) * 6 if blind else surroundings(ct, known, anchor)
        return prob(model.score(known, pattern) * allowed)

    actual = predict(CT, prefix)
    projections = {}
    for mode in [simple, fixed]:
        p = np.array(context[mode]["AA_to_ZZ"]) * allowed
        projections[mode] = dict(retained=float(p.sum()), **ranking(prob(p)))
    out = {
        "possible": int(allowed.sum()),
        "context": projections,
        "local": ranking(actual),
        "blind": ranking(predict(CT, prefix, True)),
    }
    null = [predict(shuffle(CT, free, rng), prefix).max() for _ in range(999)]
    above = int(np.count_nonzero(np.array(null) >= actual.max() - 1e-12))
    out["shuffle"] = {
        "n": len(null),
        "at_least": above,
        "upper": (above + 1) / (len(null) + 1),
        "median": float(np.median(null)),
    }
    scores = {k: [] for k in ("positive", "control", "blind")}
    truths = []
    for ct, known, answer in positives(test, anchor, allowed, rng):
        truths.append(PAIRS[answer])
        for mode, source in [("positive", ct), ("control", shuffle(ct, free, rng)), ("blind", ct)]:
            p = predict(source, known, mode == "blind")
            assert p[answer] > 0
            rank = int((p >= p[answer]).sum())
            scores[mode].append([rank, float(np.log(p[answer]))])
    out["test"] = {k: evaluate(v) for k, v in scores.items()}
    out["different_answers"] = len(set(truths))
    out["samples"] = [
        {"truth": pair, **{k: v[i] for k, v in scores.items()}} for i, pair in enumerate(truths)
    ]
    print(name, out["shuffle"], out["test"], out["different_answers"], flush=True)
    for title, row in [("local", out["local"]), ("blind", out["blind"]), *projections.items()]:
        print(
            title,
            [(x, round(row["AA_to_ZZ"][PAIRS.index(x)], 5)) for x in row["top_10"][:5]],
            flush=True,
        )
    return out


def main():
    _, _, test = load_data()
    context, joint = previous("context")["estimates"], previous("joint")["real"]
    model = Local()
    prefix = "NST"
    out = {k: experiment(k, model, test, context, joint, prefix) for k in MODES}
    (HERE / "results.json").write_text(
        json.dumps({"seed": SEED, "prefix": prefix, "modes": out}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
