"""縮小全列挙、全合成の独立再暗号化、多項式の係数による順位の独立検算。"""

import gzip
import json
from collections import Counter
from fractions import Fraction
from functools import cache
from hashlib import sha256
from itertools import pairwise, permutations, product
from math import factorial, perm, prod
from random import Random
from statistics import median

from experiments.anchors_words.run import read_books
from k4.data import check_cribs

from .direct import AZ, CT, FRONT, HERE, PAIRS, PUBLIC, Direct
from .likelihood import assignment_sum


def small():
    """文字2種類、複字4種類では、全平文・全4!置換を直接数えられる。"""
    q = [2, 7, 5, 3]
    seen = 0
    for group in ([[0, 1]], [[0, 1], [2, 3]]):
        d = len(group)
        ways = Counter()
        for plain in product(*group, *([range(4)] * (3 - d))):
            mass = prod(q[x] for x in plain)
            for table in permutations(range(4)):
                y = tuple(table[x] for x in plain)
                if all(y[i] // 2 == i for i in range(d)):
                    ways[y] += mass
        calc = assignment_sum(q, list(range(4)), group)
        for y in product(*group, *([range(4)] * (3 - d))):
            counts = Counter(y)
            half = tuple(counts.pop(x) for x in y[:d])
            answer = calc(tuple(sorted(counts.values(), reverse=True)), half)
            assert ways[y] == answer * factorial(4 - len(set(y)))
            seen += 1
    return seen


def validate_sources(saved, recs):
    books = {str(k): "".join(ws) for k, ws in read_books().items()}
    freq = Counter({x: 1 for x in PAIRS})
    for k in saved["trained"]:
        freq.update(a + b for a, b in zip(books[k], books[k][1:]))
    assert [freq[x] for x in PAIRS] == saved["counts"]
    assert list(books) == saved["trained"] + saved["heldout"]
    output = 0
    for name, cases in recs.items():
        assert len(cases) == saved["planted"]
        for case in cases:
            p, c = case["plaintext"], case["cipher"]
            assert len(c) == len(p) == 97 and check_cribs(p) == (24, 24)
            assert all(c[i] == CT[i] for i in PUBLIC)
            assert case["direction"] == "forward"
            if name.endswith("heldout"):
                book, k = case["source"]
                assert book in saved["heldout"]
                assert all(p[i] == books[book][k - 1 + i] for i in range(97) if i not in PUBLIC)
            seq = case["pairs"]
            parts = [seq[i : i + 2] for i in range(0, len(seq), 2)]
            assert sorted(parts) == PAIRS and sorted(case["singleton"]) == list(AZ)
            table = dict(zip(PAIRS, parts))
            table.update(zip(AZ, case["singleton"]))
            first = case["start"] - 1
            assert first == int(name.startswith("second"))
            splits = [0] + list(range(first or 2, len(p), 2)) + [len(p)]
            assert "".join(table[p[i:j]] for i, j in pairwise(splits)) == c
            output += 1
    return output


def repeat_draws(saved, records, masked):
    source = Random(saved["seed"] + (2 if masked else 1))
    moving = sorted(set(range(97)) - PUBLIC.keys() - ({42, 43} if masked else set()))

    def permuted(text):
        order = list(range(97))
        for i, j in zip(moving, source.sample(moving, len(moving))):
            order[i] = j
        assert sorted(order) == list(range(97))
        return "".join(text[i] for i in order)

    result = {"real": [CT], "shuffled": [permuted(CT) for _ in range(saved["randomizations"])]}
    for label, rows in records.items():
        result[label] = [r["cipher"] for r in rows]
        result[label + "_shuffled"] = [permuted(ct) for ct in result[label]]
    return result


class Replay:
    """全割当の整数和を正の多項式で計算する。衝突を引く本体を使わない。"""

    def __init__(self, start, pins, q):
        self.m = Direct(start, pins, q)
        self.start = start
        self.norm = self.m.norm // prod(self.m.q[x] for x in self.m.output.values())
        self.denominator = self.norm * perm(676, 48) * self.m.public
        assert self.denominator.denominator == 1
        self.denominator = self.denominator.numerator
        self.q = sum(q)
        self.fill = [factorial(676 - n) // factorial(676 - 48) for n in range(49)]
        self.coefficient = cache(self._coefficient)

    def _coefficient(self, signature, partial):
        return sum(self.m.weighted(signature, partial).values())

    def once(self, ct, drop):
        m = self.m
        groups = Counter(ct[i : i + 2] for i in m.starts if i != drop)
        p = self.fill[len(groups)] * (self.q if drop >= 0 else 1)
        for y, x in m.output.items():
            p *= m.q[x] ** (groups.pop(y) - 1)
        edge = tuple(groups.pop(ct[j : j + 2], 0) for j, _, _ in m.edge)
        if 0 in edge:
            return 0
        shape = tuple(sorted(Counter(groups.values()).items()))
        return p * self.coefficient(shape, edge)

    def num(self, ct, masked):
        if not masked or self.start == 0:
            return self.once(ct, 42 if masked else -1)
        keep = set(self.m.output) | {ct[i : i + 2] for i, *_ in self.m.edge}
        fixed = Counter(ct[i : i + 2] for i in self.m.starts if i not in (41, 43))
        left = [ct[41] + c for c in AZ]
        right = [c + ct[44] for c in AZ]
        a = [c if c in keep else fixed[c] for c in left]
        b = [c if c in keep else fixed[c] for c in right]
        # 明示的に676候補を分類し、同じ公開対応・多重度になる場合だけ計算を共有。
        count = Counter()
        first = {}
        for i, item in enumerate(a):
            for j, other in enumerate(b):
                category = (item, other, left[i] == right[j])
                count[category] += 1
                if category not in first:
                    first[category] = ct[:42] + AZ[i] + AZ[j] + ct[44:]
        assert sum(count.values()) == len(PAIRS)
        return sum(v * self.once(first[k], -1) for k, v in count.items())

    def clear(self):
        self.m.polynomial.cache_clear()
        self.m.weighted.cache_clear()
        self.coefficient.cache_clear()


def compare(saved, rows):
    baseline = Fraction(saved["ratio_exact"])
    for group, items in rows.items():
        known = saved["tests"][group]
        digest = sha256()
        freq = Counter()
        for a, b in items:
            digest.update(f"{a}/{b}\n".encode())
            if a == b == 0:
                freq["impossible"] += 1
                continue
            freq["compared"] += 1
            freq["tie" if a == b else "first" if a > b else "second"] += 1
            if b == 0:
                freq["at_least"] += 1
                freq["ten_first"] += 1
            else:
                value = Fraction(a, b)
                freq["at_least"] += int(value >= baseline)
                freq["at_most"] += int(value <= baseline)
                freq["ten_first"] += int(value >= 10)
                freq["ten_second"] += int(value <= Fraction(1, 10))
        assert digest.hexdigest() == known["digest"], group
        assert known["total"] == len(items)
        assert all(freq[k] == v for k, v in known.items() if k not in ("digest", "total"))
        if group == "shuffled":
            for direction, edge in [("first", "at_least"), ("second", "at_most")]:
                assert saved["ranks"][direction] == (freq[edge] + 1) / (freq["compared"] + 1)


def check_gains(saved, raw, models):
    for j, side in enumerate(("first", "second")):
        early, late = models["front"][j], models["full"][j]
        prior = Fraction(1)
        for i in late.m.starts:

            def mass(pins, i=i, late=late):
                return sum(
                    q
                    for word, q in late.m.q.items()
                    if all(i + s not in pins or word[s] == pins[i + s] for s in (0, 1))
                )

            prior *= Fraction(mass(PUBLIC), mass(FRONT))
        # 刻字の条件付けを戻し、後半の公開平文そのものの倍率にする。
        correction = (
            late.m.public
            / early.m.public
            * prod(m.denominator for m in models["front"])
            / prod(m.denominator for m in models["full"])
        )
        for key in ("masked", "observed"):
            entry = saved[key]["held"][side]
            assert float(prior) == entry["prior"]
            for label, short in raw["front"][key].items():
                long = raw["full"][key][label]
                factors = [
                    Fraction(b[j], a[j]) * correction for a, b in zip(short, long, strict=True) if a[j]
                ]
                if label == "real":
                    assert float(factors[0]) == entry["gain"]
                    assert float(factors[0] * prior) == entry["after"]
                values = [float(x) for x in factors]
                assert entry["groups"][label] == {
                    "n": len(values),
                    "above": sum(x > 1 for x in values),
                    "median": median(values) if values else None,
                }


def main():
    saved = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    recs = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    examples = validate_sources(saved, recs)
    tiny = small()
    print("合成の再暗号化", examples, "縮小問題", tiny, flush=True)
    trials = {k: repeat_draws(saved, recs, k == "masked") for k in ("observed", "masked")}
    checked, raw, models = {}, {}, {}
    for stage, fixed in [("front", FRONT), ("full", PUBLIC)]:
        present = {}
        models[stage] = []
        for offset in (0, 1):
            model = Replay(offset, fixed, saved["counts"])
            models[stage].append(model)
            for test, groups in trials.items():
                table = present.setdefault(test, {})
                for group, seq in groups.items():
                    values = [model.num(ct, test == "masked") for ct in seq]
                    if not offset:
                        table[group] = values
                    else:
                        first_denominator = models[stage][0].denominator
                        table[group] = [
                            (a * model.denominator, b * first_denominator)
                            for a, b in zip(table[group], values, strict=True)
                        ]
            print(stage, offset + 1, "多項式照合", model.m.polynomial.cache_info().currsize, flush=True)
            model.clear()
        for test in trials:
            compare(saved[test][stage], present[test])
            checked[f"{stage}_{test}"] = sum(map(len, present[test].values()))
        raw[stage] = present
    check_gains(saved, raw, models)
    out = {"small": tiny, "reencrypted": examples, "scores": checked, "heldout": True}
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
