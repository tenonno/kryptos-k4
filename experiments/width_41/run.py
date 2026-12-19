"""H244 41 と隣接刻字を伏せ直した場合の41の分布。"""

import gzip
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from random import Random

import numpy as np

from experiments.crib_parity_english.run import partitions
from experiments.width_markov.constraints import AZ, CT, PUBLIC, STYLES, N, U, material

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "width_markov"
SEED = 24441
HIDDEN = {
    "none": (),
    "41": (40,),
    "42": (41,),
    "41-42": (40, 41),
    "40-41": (39, 40),
    "40-42": (39, 40, 41),
    "40-44": tuple(range(39, 44)),
}
METHODS = ("parity", "plus42", "all")
IDX = U.index(40)
IDS = list(range(N))


def shuffle(code, rng):
    same = defaultdict(list)
    for i in U:
        same[i % 2, AZ.index(code[i]) % 2].append(i)
    order = IDS.copy()
    for each in same.values():
        for i, j in zip(each, rng.sample(each, len(each)), strict=True):
            order[i] = j
    return order


def reduce_rows(ct, order, style):
    w, starts = STYLES[style]
    groups = [j % w for j in order]

    def join(i, j):
        a, b = groups[i], groups[j]
        if a != b:
            groups[:] = [a if g == b else g for g in groups]

    c = {}
    for i, x in PUBLIC.items():
        join(i, c.setdefault((x, ct[i]), i))
    for s in starts:
        seen = {}
        for i in range(s, N - 1, 2):
            if ct[i] is None or ct[i + 1] is None:
                continue
            j = seen.setdefault((ct[i], ct[i + 1]), i)
            join(i, j)
            join(i + 1, j + 1)
    rows = defaultdict(dict)
    for i, x in PUBLIC.items():
        row = rows[groups[i]]
        if row.setdefault(ct[i], x) != x or len(row) != len(set(row.values())):
            return None
    alpha = [AZ] * N
    for i in U:
        if ct[i] is None:
            continue
        row = rows[groups[i]]
        alpha[i] = row.get(ct[i], "".join(x for x in AZ if x not in row.values()))
    return alpha


class Local:
    def __init__(self, model, code):
        fixed = {x: (i + 1 + AZ.index(code[i])) % 2 for i, x in PUBLIC.items()}
        self.labels = partitions(fixed)
        self.pi, self.t = model[-1], model[:26]
        self.mask = lru_cache(384)(self.make_mask)
        self.saved = {}

    def make_mask(self, side, allow):
        if side < 0:
            assert allow == AZ
            return np.ones((len(self.labels), 26), bool)
        return (self.labels == side) & np.array([x in allow for x in AZ])

    def probability(self, bits, allow, save):
        key = tuple((bits[i], allow[i]) for i in U)
        if key in self.saved:
            return self.saved[key]
        masks = [self.mask(b, a) for b, a in key]
        f = None
        for j in range(IDX + 1):
            if j == 0:
                f = self.pi
            elif U[j] == U[j - 1] + 1:
                f = f @ self.t
            else:
                f = f.sum(1, keepdims=True) * self.pi
            f = f * masks[j]
        g = 1.0
        for j in range(len(U) - 1, IDX, -1):
            z = g * masks[j]
            if U[j] == U[j - 1] + 1:
                g = z @ self.t.T
            else:
                g = z @ self.pi[:, None]
        r = (f * g).sum(axis=0)
        if not r.sum():
            return None
        p = r / r.sum()
        if save:
            self.saved[key] = p
        return p


def evaluate(code, style, order, hidden, model):
    # ここで刻字を消してから、行の統合と偶奇を計算する。
    ct = [None if i in hidden else code[j] for i, j in enumerate(order)]
    bits = [-1 if x is None else (i + 1 + AZ.index(x)) % 2 for i, x in enumerate(ct)]
    allowed = reduce_rows(ct, order, style)
    if allowed is None:
        return None
    extra = [AZ] * N
    if len(allowed[41]) == 1:
        extra[41] = allowed[41]
    out = {}
    for name, mask in zip(METHODS, ([AZ] * N, extra, allowed), strict=True):
        p = model.probability(bits, mask, name != "all")
        if p is None:
            return None
        out[name] = {
            "letters": dict(zip(AZ, p.tolist(), strict=True)),
            "best": AZ[int(p.argmax())],
            "rankA": int(np.count_nonzero(p > p[0] + 1e-12)) + 1,
            "fixed": len(mask[40]) == 1,
        }
    return out


def controls(model):
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    rng = Random(SEED)
    result = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    for n, s in enumerate(bank):
        code = s["cipher"]
        style = s["style"]
        truth = s["plain"][40]
        other = shuffle(code, rng)
        local = Local(model, code)
        for name, hide in HIDDEN.items():
            real = evaluate(code, style, IDS, hide, local)
            assert real and real["all"]["letters"][truth] > 0
            neg = evaluate(code, style, other, hide, local)
            for method in METHODS:
                counter = result[style][name][method]
                if neg is None:
                    counter["invalid"] += 1
                    continue
                counter["pairs"] += 1
                counter["truthA"] += int(truth == "A")
                counter["truthN"] += int(truth == "N")
                for r, tag in ((real[method], "actual"), (neg[method], "shuffle")):
                    x = r["best"]
                    counter[tag + "_correct"] += int(x == truth)
                    counter[tag + "_A"] += int(x == "A")
                    counter[tag + "_N"] += int(x == "N")
                    counter[tag + "_fixed"] += int(r["fixed"])
                    counter[tag + "_free_correct"] += int(x == truth and not r["fixed"])
        local.mask.cache_clear()
        if n % 48 == 47:
            print(style, n + 1, flush=True)
    return result


def main():
    lm, _ = material()
    real = Local(lm, CT)
    out = {}
    for style in STYLES:
        out[style] = {name: evaluate(CT, style, IDS, hidden, real) for name, hidden in HIDDEN.items()}
        for name, r in out[style].items():
            print(
                style, name, [(v["best"], round(v["letters"]["A"], 4)) for v in r.values()], flush=True
            )
    real.mask.cache_clear()
    data = {"actual": out, "controls": controls(lm)}
    (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
