"""H209　公開文字との対応を直に照合する別の判定と、全97字の検算。"""

import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from experiments.anchors_progression_range.verify import unpack
from experiments.anchors_shared_columns.verify import check
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FIRST, SECOND = [dict(enumerate(w, i)) for i, w in sorted(CRIBS.items())]
FREE = set(range(97)) - set(PUBLIC)
STATS = Counter()
SPARE = sorted(set(AZ) - set(PUBLIC.values()))


class Verifier:
    def __init__(self, c, mode, samples):
        self.c = c
        self.samples = samples
        self.parity = mode.startswith(("both", "parity"))
        self.pairs = mode.startswith(("both", "pairs"))
        self.steps = {1, 3, 23, 25} if mode.endswith("small") else set(range(1, 26, 2))
        self.q = [(i + AZ.index(z) + 1) % 2 for i, z in enumerate(c)]
        self.cells = [[None] * 26 for _ in c]
        for i, x in enumerate(c):
            for d in self.steps:
                self.cells[i][d] = (AZ.index(x) - d * (i // 9)) % 26
        self.merging = []
        if self.pairs:
            for i, j in combinations(range(0, 96, 2), 2):
                if c[i : i + 2] == c[j : j + 2]:
                    self.merging.extend([(i, j), (i + 1, j + 1)])

    def match(self, i, d, given=PUBLIC):
        return next(
            (x for j, x in given.items() if i % 9 == j % 9 and self.cells[i][d] == self.cells[j][d]),
            ".",
        )

    def narrow(self, known, domains):
        names = [known.get(i, i) for i in range(97)]
        links = self.merging.copy()
        out = list(domains)
        while True:
            for i, j in links:
                x, y = names[i], names[j]
                if x == y:
                    continue
                if isinstance(x, str):
                    if isinstance(y, str):
                        return None
                    x, y = y, x
                names = [y if u == x else u for u in names]
            if self.parity:
                bits = {}
                for i, x in enumerate(names):
                    if bits.setdefault(x, self.q[i]) != self.q[i]:
                        return None
                if (
                    max(
                        Counter(bits[x] for x in bits if isinstance(x, str)).values(),
                        default=0,
                    )
                    > 13
                ):
                    return None
            diff = set()
            if self.pairs:
                index = defaultdict(dict)
                for i in range(0, 96, 2):
                    for k in [0, 1]:
                        table = index[k, names[i + k]]
                        if table.setdefault(names[i + 1 - k], self.c[i : i + 2]) != self.c[i : i + 2]:
                            return None
                for table in index.values():
                    diff.update(combinations(table, 2))
            links = []
            for j in range(9):
                pos = range(j, 97, 9)
                allowed = set()
                common = None
                for d in out[j]:
                    val = {}
                    for i in pos:
                        y = self.cells[i][d]
                        if val.setdefault(names[i], y) != y:
                            break
                    else:
                        fixed = [v for x, v in val.items() if isinstance(x, str)]
                        if len(set(fixed)) != len(fixed) or any(
                            a in val and b in val and val[a] == val[b] for a, b in diff
                        ):
                            continue
                        allowed.add(d)
                        pairs = {
                            (a, b)
                            for a, b in combinations(pos, 2)
                            if names[a] != names[b] and val[names[a]] == val[names[b]]
                        }
                        common = pairs if common is None else common & pairs
                if not allowed:
                    return None
                links.extend(common)
                out[j] = allowed
            if not links:
                return out

    def reject(self, domains, known=PUBLIC):
        opts = self.narrow(known, domains)
        if opts is None:
            STATS["contradictions"] += 1
            return
        choices = [(len(s), j) for j, s in enumerate(opts) if len(s) > 1]
        assert choices, (known, domains)
        _, j = min(choices)
        for d in opts[j]:
            self.reject([s if k != j else {d} for k, s in enumerate(opts)], known)

    def read(self, idx, domains):
        sample = self.samples[idx]
        shifts = [AZ.index(d) for d in sample["d"]]
        assert len(shifts) == 9 and all(d in domain for d, domain in zip(shifts, domains, strict=True))
        assert not self.pairs or sample["pairs"]
        assert not self.parity or sample["odd"]
        return sample["pt"]

    def audit(self, obj):
        assert not obj["pending"]
        front = self.narrow(FIRST, [self.steps] * 9)
        pred = {}
        if front:
            for i in SECOND:
                result = {self.match(i, d, FIRST) for d in front[i % 9]}
                if len(result) == 1 and "." not in result:
                    pred[str(i + 1)] = result.pop()
        assert pred == obj["holdout"]["pred"]
        assert sum(z == SECOND[int(k) - 1] for k, z in pred.items()) == obj["holdout"]["hits"]
        raw = self.narrow(PUBLIC, [self.steps] * 9)
        if not obj["patterns"]:
            self.reject([self.steps] * 9)
            return
        verified = []
        for j in range(9):
            step = obj["steps"][str(j + 1)]
            verified.append({AZ.index(z) for z in step})
            assert verified[-1] <= raw[j]
            for d in raw[j]:
                domains = list(raw)
                domains[j] = {d}
                if AZ[d] in step:
                    self.read(step[AZ[d]], domains)
                else:
                    self.reject(domains)
        sets = {i: sorted({self.match(i, d) for d in verified[i % 9]}) for i in FREE}
        assert {str(i + 1): "".join(x) for i, x in sets.items()} == obj["sites"]
        actual = set()
        for pattern in product(*(sets[i] for i in range(34, 43))):
            word = "".join(pattern)
            opts = list(verified)
            for i, x in enumerate(pattern, 34):
                opts[i % 9] = {d for d in opts[i % 9] if self.match(i, d) == x}
            if word in obj["patterns"]:
                actual.add(word)
                self.read(obj["patterns"][word], opts)
            else:
                self.reject(opts)
        assert actual == set(obj["patterns"])
        assert max(len(s) for w in actual for s in w[1:8].split(".")) == obj["middle_max"]
        gap = {w[2:5] for w in actual}
        misses = min(w.count(".") for w in gap)
        best = obj["gap"]["best"]
        assert sorted(gap) == obj["gap"]["all"] and misses == obj["gap"]["misses"]
        assert {w for w in gap if w.count(".") == misses} == set(best)
        for w, sites in best.items():
            opts = list(verified)
            for i, x in enumerate(w, 36):
                opts[i % 9] = {d for d in opts[i % 9] if self.match(i, d) == x}
            assert set(sites) == {str(i + 1) for i, x in enumerate(w, 36) if x == "."}
            for site, answers in sites.items():
                i = int(site) - 1
                for z in set(PUBLIC.values()) | {SPARE[0]}:
                    if z in answers:
                        assert self.read(answers[z], opts)[i] == z
                    else:
                        self.reject(opts, PUBLIC | {i: z})
        length = obj["longest"]["length"]
        actual = set()
        for i in FREE:
            opts = list(verified)
            for j in range(i, min(i + length + 1, 97)):
                if j not in FREE:
                    break
                opts[j % 9] = {d for d in opts[j % 9] if self.match(j, d) != "."}
                if not opts[j % 9]:
                    break
                if j - i + 1 == length and str(i + 1) in obj["longest"]["starts"]:
                    self.read(obj["longest"]["starts"][str(i + 1)], opts)
                    actual.add(str(i + 1))
                elif j - i + 1 >= length:
                    self.reject(opts)
                    break
        assert actual == set(obj["longest"]["starts"])


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))["cases"]
    keys = json.loads((HERE / "examples.json").read_text(encoding="utf8"))
    assert data["real"]["cipher"] == CT
    for name, case in data.items():
        c = case["cipher"]
        saved = keys["cases"][name]
        if name.endswith("_shuffle"):
            other = data[name[:-8]]["cipher"]
            assert Counter(other) == Counter(c)
            assert all((AZ.index(x) - AZ.index(y)) % 2 == 0 for x, y in zip(other, c, strict=True))
        if name in keys["truth"]:
            real = keys["truth"][name]
            check(c, real, {"pairs": saved["pair_outputs"], "last": saved["last"]}, True)
            for obj in case["conditions"].values():
                assert real["pt"][36:39] in obj["gap"]["best"]
        for m in saved["samples"]:
            unpack(m, saved, c, 9, {i + 1: z for i, z in PUBLIC.items()})
            STATS["samples"] += 1
        for label, obj in case["conditions"].items():
            Verifier(c, label, saved["samples"]).audit(obj)
            STATS["modes"] += 1
    print(dict(STATS))


if __name__ == "__main__":
    main()
