"""H243 偶奇分割を全て平均した、位置別の許容文字と英語の厳密な前向き後ろ向き計算。"""

import gzip
import json
from collections import Counter
from functools import lru_cache
from random import Random

import numpy as np

from experiments.width_markov.constraints import (
    AZ,
    CT,
    HERE,
    RULES,
    SEED,
    STYLES,
    N,
    U,
    constraints,
    groups,
    material,
    shuffled,
)

TARGETS = [37, 40, 41, 42, 43, 44, 78]
DRAWS = 999


class Chain:
    def __init__(self, model, code):
        self.freq = model[-1]
        self.mat = model[:26]
        self.q, self.labels = groups(code)
        self.masks = lru_cache(256)(self._mask)
        self.n = len(self.labels)
        self.reference = self.score([AZ] * N)

    def _mask(self, bit, alpha):
        x = (self.labels == bit) & np.array([a in alpha for a in AZ])
        n = x.sum(1)
        assert n.min() == n.max() and n.min() > 0
        return x * (26.0 / n[0])

    def score(self, allowed, marginals=False):
        # 位置ごとの選択肢数で割ると独立一様の英字を基準にした倍率になる。
        masks = [self.masks(self.q[i], allowed[i]) for i in U]
        a = None
        forward = []
        for j, i in enumerate(U):
            if j == 0:
                a = self.freq
            elif i > U[j - 1] + 1:
                a = a.sum(axis=1, keepdims=True) * self.freq
            else:
                a = a @ self.mat
            a = a * masks[j]
            if marginals:
                forward.append(a)
        total = float(a.sum())
        if not marginals:
            return total / self.n
        probs = []
        b = np.ones_like(a)
        for j in reversed(range(len(U))):
            subs = (forward[j] * b).sum(axis=0) / total
            assert abs(subs.sum() - 1) < 1e-10
            probs.append(subs)
            if j:
                link = b * masks[j]
                b = link @ self.mat.T if U[j] == U[j - 1] + 1 else link @ self.freq[:, None]
        return total / self.n, np.array(probs[::-1])


def evaluate(code, style, model, rng, count):
    rows, allowed = constraints(code, style)
    obj = Chain(model, code)
    ref = obj.reference
    score, marg = obj.score(allowed, True)
    fixed = [len(allowed[i]) == 1 for i in U]
    negative = {}
    for rule in RULES:
        values = []
        for _ in range(count):
            changed = shuffled(code, rows, allowed, rule, rng)
            values.append(obj.score(changed))
        y = np.array(values) / score
        negative[rule] = {
            "higher": int((y > 1 + 1e-10).sum()),
            "ties": int((abs(y - 1) <= 1e-10).sum()),
            "tail": (1 + int((y >= 1 - 1e-10).sum())) / (1 + len(y)),
            "median": float(np.median(y) * score / ref),
        }
    result = {
        "parts": obj.n,
        "reference": ref,
        "ratio": score / ref,
        "negative": negative,
        "fixed": {i + 1: allowed[i] for i in U if len(allowed[i]) == 1},
    }
    if count > 1:
        masks = [
            allowed,
            [s if len(s) == 1 else AZ for s in allowed],
            [s if len(s) > 1 else AZ for s in allowed],
        ]
        result.update(
            fixed_ratio=obj.score(masks[1]) / ref,
            exclude_ratio=obj.score(masks[2]) / ref,
            masks={i + 1: allowed[i] for i in U},
            marginal={
                i + 1: dict(zip(AZ, p.tolist(), strict=True)) for i, p in zip(U, marg, strict=True)
            },
        )
    obj.masks.cache_clear()
    return result, marg, np.array(fixed)


def positives(bank, model, rng):
    report = {}
    for style in STYLES:
        tally = Counter()
        entries = []
        for rec in bank:
            if rec["style"] != style:
                continue
            row, marg, fixed = evaluate(rec["cipher"], style, model, rng, 1)
            correct = np.array([AZ.index(rec["plain"][i]) for i in U])
            assert np.all(marg[np.arange(len(U)), correct] > 0)
            assert np.all(marg[fixed].argmax(axis=1) == correct[fixed])
            right = marg.argmax(axis=1) == correct
            test_positions = np.array([i + 1 in TARGETS for i in U]) & ~fixed
            tally.update(
                {
                    "tested": 1,
                    "hits": int((right & ~fixed).sum()),
                    "free": int((~fixed).sum()),
                    "target_hits": int((right & test_positions).sum()),
                    "targets": int(test_positions.sum()),
                }
            )
            for rule in RULES:
                neg = row["negative"][rule]
                tally[rule + "_wins"] += int(neg["higher"] + neg["ties"] == 0)
                tally[rule + "_ties"] += neg["ties"]
            entries.append(row)
        report[style] = {"counts": dict(tally), "data": entries}
        print(style, tally, flush=True)
    return report


def main():
    model, _ = material()
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        raw = json.load(f)
    pos = positives(raw["bank"], model, Random(SEED + 1))
    actual = {}
    for idx, style in enumerate(STYLES):
        outcome, p, _ = evaluate(CT, style, model, Random(SEED + 2 + idx), DRAWS)
        actual[style] = outcome
        print(style, outcome["ratio"], outcome["negative"], flush=True)
        print([(k, AZ[p[U.index(k - 1)].argmax()]) for k in TARGETS], flush=True)
    result = {"seed": SEED, "draws": DRAWS, "actual": actual, "controls": pos, "failed": raw["failed"]}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
