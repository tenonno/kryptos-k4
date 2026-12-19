"""H260　欠落記号を偶奇にも使用せず、片方だけ見える刻字対を総和する。"""

from math import exp, log
from pathlib import Path

import numpy as np

from experiments.width_parity_pairs.model import (
    AZ,
    FULL,
    TARGETS,
    Joint,
    N,
    Sample,
    U,
    normalize,
    symbols,
)

HERE = Path(__file__).resolve().parent
SEED = 26044
SCOPES = {
    "41-44": tuple(range(40, 44)),
    "43-44": (42, 43),
    "35-46": tuple(range(34, 46)),
    "14-15": (13, 14),
    "two": (13, 14, 42, 43),
}


class Missing(Joint):
    def __init__(self, code, model, hide):
        assert set(hide).issubset(U)
        masked = "".join("-" if i in hide else x for i, x in enumerate(code))
        super().__init__(masked.replace("-", AZ[0]), model)
        self.code = masked
        self.hide = hide
        for i in hide:
            self.q[i] = -1

    def make_domain(self, bit, allowed):
        if bit == -1:
            assert allowed == AZ
            return np.broadcast_to(np.arange(26), (len(self.parts), 26))
        return super().make_domain(bit, allowed)


def partial_multipliers(requests, capacity, both):
    # a,b は平文対番号、ga,gb は対応する刻字対の偶奇の組。
    a, ga, pa, known_a = requests[0]
    if len(requests) == 1:
        return pa
    b, gb, pb, known_b = requests[1]
    m = capacity[ga]
    p = pa * pb
    # どちらも同じ群の未割当ての場合、一対一対応を保って同時に積分する。
    intersection = both[ga]
    return np.where(
        (ga == gb) & ~known_a & ~known_b,
        np.where(a == b, intersection / m, (p * m * m - intersection) / (m * (m - 1))),
        p,
    )


class Partial(Sample):
    def __init__(self, eng, spec, start, alternate):
        super().__init__(eng, spec, alternate)
        self.complete = spec[1]
        self.half = [
            (j, int(j in eng.hide))
            for j in range(start, N - 1, 2)
            if (j in eng.hide) != (j + 1 in eng.hide)
        ]
        assert len(self.half) <= 2
        unused = [
            {(i, j) for i in range(26) for j in range(26) if 2 * (i % 2) + j % 2 == k} for k in range(4)
        ]
        self.entries = {}
        for a, b in self.complete:
            x = AZ.index(eng.code[a])
            y = AZ.index(eng.code[b])
            unused[2 * (x % 2) + y % 2].remove((x, y))
            self.entries[a] = x, y
        self.capacity = np.array([len(z) for z in unused])
        self.available = []
        common = unused
        for j, col in self.half:
            x = AZ.index(eng.code[j + col])
            allowed = [{p for p in z if p[col] == x} for z in unused]
            self.available.append(np.array([len(z) for z in allowed]))
            common = [z & a for z, a in zip(common, allowed, strict=True)]
        self.both = np.array([len(z) for z in common])

    def adjust(self, weights, chars, part_ids):
        if not self.half:
            return weights
        n = len(weights)

        def letter(i):
            return np.broadcast_to(chars[self.labels[i]], n)

        used = np.full((n, 676), -1, np.int16)
        rr = np.arange(n)
        for i, (x, y) in self.entries.items():
            used[rr, 26 * letter(i) + letter(i + 1)] = 26 * x + y
        req = []
        for k, (i, col) in enumerate(self.half):
            a, b = letter(i), letter(i + 1)
            p = 26 * a + b
            assigned = used[rr, p]
            known = assigned >= 0
            match = (assigned % 26 if col else assigned // 26) == AZ.index(self.eng.code[i + col])
            y0 = (self.eng.parts[part_ids, a] + i + 1) % 2
            y1 = (self.eng.parts[part_ids, b] + i + 2) % 2
            key = 2 * y0 + y1
            mass = np.where(known, match, self.available[k][key] / self.capacity[key])
            req.append((p, key, mass, known))
        return weights * partial_multipliers(req, self.capacity, self.both) * 13 ** len(req)


def evaluate(eng, start, base, seed, num, alt):
    spec = symbols(eng.code, start, eng.hide)
    if spec is None:
        return {"status": "impossible", "ratio": 0.0}
    labels, _paired, counts, _fixed, allowed = spec
    score = eng.compute(labels, allowed)
    if not score["done"]:
        return {"status": "width"}
    sampler = Partial(eng, spec, start, alt)
    if sampler.width > 4:
        return {"status": "width"}
    scale = exp(
        normalize(counts, base, score["score"], sampler.n)
        - (48 - len([i for i in range(start, N - 1, 2) if i not in eng.hide and i + 1 not in eng.hide]))
        * log(169)
    )
    m, s, h, error = sampler.estimate(score["per_part"], np.random.default_rng(seed), num)
    if m <= 0:
        return {"status": "empty"}
    return {
        "status": "ok",
        "ratio": m * scale,
        "se": scale * (max(0.0, s - m * m) / (num - 1)) ** 0.5,
        "ess": num * m * m / s,
        "check": error,
        "half": [[i + 1, d] for i, d in sampler.half],
        "marginal": {
            str(i): dict(zip(AZ, (v / m).tolist(), strict=True)) for i, v in zip(TARGETS, h, strict=True)
        },
    }


def compare(code, model, hide, seed, num, alt=False):
    eng = Missing(code, model, hide)
    base = eng.compute(FULL, [AZ] * N)["score"]
    cases = [evaluate(eng, i, base, seed + i, num, alt) for i in (0, 1)]
    eng.domain.cache_clear()
    return cases


if __name__ == "__main__":
    from experiments.width_markov.constraints import CT, material

    m, _ = material()
    for kind, hide in SCOPES.items():
        print(
            kind,
            [
                (r.get("ratio", -1), r.get("se", 0), r.get("half"))
                for r in compare(CT, m, hide, SEED, 4096)
            ],
            flush=True,
        )
