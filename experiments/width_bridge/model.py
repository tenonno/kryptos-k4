"""H262　二つの片側条件を課したときの4文字を、外側を固定して積分する。"""

from math import exp, log
from pathlib import Path

import numpy as np

from experiments.width_hidden_four.model import (
    AZ,
    FULL,
    SCOPES,
    Missing,
    N,
    Partial,
    normalize,
    symbols,
)

HERE = Path(__file__).resolve().parent
SEED = 26244
HIDE = SCOPES["41-44"]
X = np.arange(26)


def cipher_mass(whole, known, outputs, key, joined, conflict, cap, other, intersection, edge):
    # 左端について集約した重みから、隠した刻字26種類に割り当てる。右端も左右を入れ替えれば同じ。
    mass = whole.sum(2)
    result = np.bincount(outputs[known], weights=mass[known], minlength=26).astype(float, copy=False)
    for g in range(4):
        n = len(cap[g])
        if not n:
            continue
        choose = (key == g) & ~known
        all_here = mass[choose].sum()
        if not all_here:
            continue
        same = joined[choose].sum()
        diff = conflict[choose].sum()
        result[cap[g]] += (all_here - same - diff) / n
        if same > 0:
            assert intersection[g] == 1
            result[edge] += same
        if diff > 0:
            z = n * other[g] - intersection[g]
            assert z > 0
            result[cap[g]] += diff * other[g] / z
            if intersection[g]:
                result[edge] -= diff / z
    return result


class Window(Partial):
    def __init__(self, eng, spec, start, alternate):
        super().__init__(eng, spec, start, alternate)
        self.transition = eng.matrix / 26
        self.three = np.linalg.matrix_power(self.transition, 3)
        self.five = np.linalg.matrix_power(self.transition, 5)
        self.kernel = np.zeros((26, 26))
        self.separate = np.zeros((26, 26))
        self.repeat_mass = np.zeros((2, 26))
        self.cipher = np.zeros((2, 26))
        self.cross_total = 0.0
        if start:
            assert self.half == [(39, 0), (43, 1)]
            self.a = AZ.index(eng.code[39])
            self.b = AZ.index(eng.code[44])
            taken = set(self.entries.values())
            self.slots = [[], []]
            for g in range(4):
                self.slots[0].append(
                    [k for k in range(26) if 2 * (self.a % 2) + k % 2 == g and (self.a, k) not in taken]
                )
                self.slots[1].append(
                    [k for k in range(26) if 2 * (k % 2) + self.b % 2 == g and (k, self.b) not in taken]
                )
            assert np.array_equal(self.available, np.array([[len(g) for g in v] for v in self.slots]))

    def inner(self, weights, chars, part_ids):
        def values(i):
            return np.broadcast_to(chars[self.labels[i]], len(weights))

        l = values(39)
        r = values(44)
        t = self.transition
        first = t[l, :]
        last = t[:, r].T
        prior = (first[:, :, None] * self.three[None, :, :] * last[:, None, :]) / self.five[
            l, r, None, None
        ]
        assert np.max(abs(prior.sum((1, 2)) - 1)) < 1e-10
        self.separate += (prior * weights[:, None, None]).sum(0)
        if not self.half:
            self.kernel += (prior * weights[:, None, None]).sum(0)
            return weights
        rr = np.arange(len(weights))
        board = np.full((len(rr), 676), -1, np.int16)
        for j, (cx, cy) in self.entries.items():
            board[rr, 26 * values(j) + values(j + 1)] = 26 * cx + cy
        mark_l = l[:, None] * 26 + X[None, :]
        mark_r = X[None, :] * 26 + r[:, None]
        target_l = board[rr[:, None], mark_l]
        target_r = board[rr[:, None], mark_r]
        seen_l = target_l >= 0
        seen_r = target_r >= 0
        bits = self.eng.parts[part_ids]
        group_l = 2 * (self.a % 2) + (1 - bits)
        group_r = 2 * bits + (self.b % 2)
        size_l = self.capacity[group_l]
        size_r = self.capacity[group_r]
        left = np.where(seen_l, target_l // 26 == self.a, self.available[0][group_l] / size_l)
        right = np.where(seen_r, target_r % 26 == self.b, self.available[1][group_r] / size_r)
        joint = left[:, :, None] * right[:, None, :]
        samegroup = (
            (group_l[:, :, None] == group_r[:, None, :]) & ~seen_l[:, :, None] & ~seen_r[:, None, :]
        )
        same = samegroup & (mark_l[:, :, None] == mark_r[:, None, :])
        clash = samegroup & ~same
        total = size_l[:, :, None]
        common = self.both[group_l][:, :, None]
        joint = np.where(
            same,
            common / total,
            np.where(clash, (joint * total * total - common) / (total * (total - 1)), joint),
        )
        weighted = prior * joint * (weights * 169)[:, None, None]
        self.kernel += weighted.sum(0)
        self.repeat_mass[0] += (weighted.sum(2) * seen_l).sum(0)
        self.repeat_mass[1] += (weighted.sum(1) * seen_r).sum(0)
        self.cross_total += weighted[same].sum()
        for side, k, hit, g, ch in [
            (0, target_l % 26, seen_l, group_l, self.b),
            (1, target_r // 26, seen_r, group_r, self.a),
        ]:
            axis = 2 - side
            self.cipher[side] += cipher_mass(
                weighted if not side else weighted.swapaxes(1, 2),
                hit,
                k,
                g,
                (weighted * same).sum(axis),
                (weighted * clash).sum(axis),
                self.slots[side],
                self.available[1 - side],
                self.both,
                ch,
            )
        return weighted.sum((1, 2))

    def adjust(self, weights, chars, part_ids):
        result = np.zeros_like(weights)
        for i in range(0, len(weights), 512):
            sl = slice(i, i + 512)
            arr = [a[sl] if isinstance(a, np.ndarray) else a for a in chars]
            result[sl] = self.inner(weights[sl], arr, part_ids[sl])
        return result

    def summary(self):
        t = self.transition
        z = float(self.kernel.sum())
        term = self.kernel / self.three / z
        # 4文字の同時分布の添字は41,42,43,44の順。
        p = np.einsum("ad,ab,bc,cd->abcd", term, t, t, t)
        assert abs(p.sum() - 1) < 1e-10
        out = {"ends": (self.kernel / z).tolist(), "outside": self.separate.sum() / z}
        for j in range(4):
            q = p.sum(tuple(k for k in range(4) if k != j))
            out[str(41 + j)] = q.tolist()

        def rank(m, word):
            num = m[tuple(AZ.index(x) for x in word)]
            return [float(num), 1 + int(np.count_nonzero(m > num + 1e-14))]

        out["groups"] = {word: rank(p, word) for word in ["ANST", "ANDT", "ASST"]}
        out["groups"]["ST"] = rank(p.sum((0, 1)), "ST")
        out["groups"]["AN"] = rank(p.sum((2, 3)), "AN")
        out["prior"] = [(self.separate.sum(axis) / self.separate.sum()).tolist() for axis in (1, 0)]
        if self.half:
            assert np.max(abs(self.cipher.sum(1) / z - 1)) < 1e-9
            out["cipher"] = (self.cipher / z).tolist()
            out["reuse"] = (self.repeat_mass / z).tolist()
            out["common"] = self.cross_total / z
        return out


def examine(code, model, start, num, seed, alt=False):
    engine = Missing(code, model, HIDE)
    spec = symbols(engine.code, start, HIDE)
    if spec is None:
        return {"status": "impossible"}
    labels, _, counts, _, allowed = spec
    base = engine.compute(FULL, [AZ] * N)["score"]
    d = engine.compute(labels, allowed)
    if not d["done"]:
        return {"status": "width"}
    w = Window(engine, spec, start, alt)
    if w.width > 4:
        return {"status": "width"}
    factor = exp(normalize(counts, base, d["score"], w.n) - (2 + start) * log(169))
    m, s, _, error = w.estimate(d["per_part"], np.random.default_rng(seed), num)
    engine.domain.cache_clear()
    if not m:
        return {"status": "empty"}
    assert abs(w.kernel.sum() / num / m - 1) < 1e-10
    return {
        "status": "ok",
        "ratio": float(factor * m),
        "se": factor * (max(0.0, s - m * m) / (num - 1)) ** 0.5,
        "ess": num * m * m / s,
        "check": error,
        **w.summary(),
    }


if __name__ == "__main__":
    from time import perf_counter

    from experiments.width_markov.constraints import CT, material

    m, _ = material()
    for s in [0, 1]:
        st = perf_counter()
        v = examine(CT, m, s, 4096, SEED + s)
        print(
            s,
            round(perf_counter() - st, 3),
            v["ratio"],
            v["ess"],
            v["41"][7],
            v["44"][19],
            v.get("groups"),
            flush=True,
        )
