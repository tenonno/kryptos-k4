"""別計算。片側が分かる平文対を列挙し、多項式からそのラベルを取り除く。"""

import json
from collections import Counter
from fractions import Fraction
from functools import cache
from itertools import product
from math import factorial, perm, prod
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
PAIRS = ["".join(t) for t in product(AZ, repeat=2)]
FRONT = dict(enumerate(CRIBS[min(CRIBS)], min(CRIBS)))


class Direct:
    def __init__(self, first, fixed, weights):
        self.starts = tuple(range(first, len(CT) - 1, 2))
        self.q = dict(zip(PAIRS, weights, strict=True))
        self.norm = 1
        self.output = {}
        self.edge = []
        self.visible = len(fixed)

        def domain(i, source):
            return [g for g in PAIRS if all(i + j not in fixed or source[i + j] == g[j] for j in (0, 1))]

        for i in self.starts:
            opts = domain(i, fixed)
            self.norm *= sum(self.q[w] for w in opts)
            if len(opts) == 1:
                self.output[CT[i : i + 2]] = opts[0]
            elif len(opts) != len(PAIRS):
                self.edge.append((i, opts, domain(i, CT)))
        self.free = set(PAIRS) - set(self.output.values())
        n = len(self.output) + len(self.edge)
        count = sum(
            len(set(z) | self.output.keys()) == n for z in product(*(g for _, _, g in self.edge))
        )
        self.public = Fraction(count, perm(len(PAIRS), n))
        # 同じ多重度でも公開条件や度数が異なると係数が変わる。
        self.polynomial = cache(self._polynomial)
        self.weighted = cache(self._weighted)

    def _polynomial(self, signature):
        # 各変数の次数の上限まで、次数を混合基数の添字に変換する。
        strides = []
        size = 1
        for power, number in signature:
            strides.append((power, size, number + 1))
            size *= number + 1
        prev = [[(j - step, k) for k, step, base in strides if j // step % base] for j in range(size)]
        coeff = [1] + [0] * (size - 1)
        powers = {w: {k: self.q[w] ** k for k, _, _ in strides} for w in self.free}
        for w in self.free:
            v = powers[w]
            for j in range(size - 1, 0, -1):
                for low, k in prev[j]:
                    coeff[j] += coeff[low] * v[k]

        def remove(arr, w):
            # 単一ラベル分の一次多項式で割る。低次数から順に引くため誤差はない。
            new = arr.copy()
            v = powers[w]
            for j in range(1, size):
                for low, k in prev[j]:
                    new[j] -= new[low] * v[k]
            return new

        def assign(level, arr, labels):
            if level == len(self.edge):
                yield labels, arr[-1]
                return
            for label in self.edge[level][1]:
                assert label in self.free and label not in labels
                yield from assign(level + 1, remove(arr, label), (*labels, label))

        return dict(assign(0, coeff, ()))

    def _weighted(self, signature, multiples):
        labelled = prod(factorial(n) for _, n in signature)
        return {
            labels: v * labelled * prod(self.q[w] ** n for w, n in zip(labels, multiples))
            for labels, v in self.polynomial(signature).items()
        }

    def terms(self, ct):
        freq = Counter(ct[i : i + 2] for i in self.starts)
        n = len(freq)
        reps = [ct[i : i + 2] for i, *_ in self.edge]
        if len(set(reps) | self.output.keys()) != len(reps) + len(self.output):
            return Fraction(0), {}
        known = prod(self.q[x] ** freq.pop(y) for y, x in self.output.items())
        counts = tuple(freq.pop(y) for y in reps)
        signature = tuple(sorted(Counter(freq.values()).items()))
        terms = self.weighted(signature, counts)
        mass = Fraction(sum(terms.values()) * known, self.norm * perm(len(PAIRS), n))
        return mass, terms

    def marginal(self):
        total, terms = self.terms(CT)
        out = []
        for k, (i, opts, _) in enumerate(self.edge):
            freq = Counter()
            for labels, value in terms.items():
                freq[labels[k]] += value
            group = CT[i : i + 2]
            occ = [j + 1 for j in self.starts if CT[j : j + 2] == group]
            norm = sum(self.q[w] for w in opts)
            out.append(
                {
                    "start": i + 1,
                    "same_code": occ,
                    "prior": {w: self.q[w] / norm for w in opts},
                    "posterior": {w: v / sum(freq.values()) for w, v in freq.most_common()},
                }
            )
        assert total > 0
        return out


def main():
    saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    out = {}
    for name, pins in (("front", FRONT), ("full", PUBLIC)):
        tested = {}
        for start in (0, 1):
            check = Direct(start, pins, saved["counts"])
            actual = check.terms(CT)[0]
            masked = sum(check.terms(CT[:42] + g + CT[44:])[0] for g in PAIRS)
            test = saved["design"][name][start]
            assert check.public == Fraction(test["pinned"])
            assert float(actual / masked) == test["observed_probability"]
            f = actual * 26 ** (96 - len(pins)) / check.public
            h = masked * 26 ** (94 - len(pins)) / check.public
            assert float(f) == saved["observed"][name]["relative"][start]
            assert float(h) == saved["masked"][name]["relative"][start]
            tested[start] = {
                "f": f,
                "h": h,
                "joint": actual,
                "censored": masked,
                "marginal": check.marginal(),
            }
            print(
                name,
                start + 1,
                "全補完と一致、係数の種類",
                check.polynomial.cache_info().currsize,
                flush=True,
            )
        for col, tag in (("f", "observed"), ("h", "masked")):
            assert tested[0][col] / tested[1][col] == Fraction(saved[tag][name]["ratio_exact"])
        out[name] = tested
    for j, label in enumerate(("first", "second")):
        for column, tag in (("joint", "observed"), ("censored", "masked")):
            gain = out["full"][j][column] / out["front"][j][column]
            assert float(gain) == saved[tag]["held"][label]["gain"]
    subjects = {j + 1: entry["marginal"] for j, entry in out["full"].items()}
    (HERE / "marginals.json").write_text(json.dumps(subjects, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
