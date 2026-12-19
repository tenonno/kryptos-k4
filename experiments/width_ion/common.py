"""H242　開示位置、合成・陰性の作成、偶奇分割の割合。"""

import os
from collections import Counter
from pathlib import Path
from random import Random

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from experiments.width_linked_digraph.model import Problem, valid
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 24238
P = 24
STATE = Problem(CT, P, True, True, "both", PUBLIC).prepare()
KNOWN = {i: STATE.fixed[t] for i, t in enumerate(STATE.roots) if t in STATE.fixed}
assert {k + 1 for k in KNOWN.keys() - PUBLIC.keys()} == {14, 38, 39, 43, 44, 47, 79}
assert STATE.roots[36] == STATE.roots[74] and STATE.roots[45] == STATE.roots[77]
FRONT, BACK = sorted(CRIBS)
AREAS = {"io": (34, 40, FRONT), "last": (74, 79, BACK), "long": (34, 47, FRONT)}
BLANKS = {
    k: tuple(i for i in range(a, b) if i not in KNOWN) for k, (a, b, _) in AREAS.items()
}
I = {x: j for j, x in enumerate(AZ)}
GRID = np.indices((26,) * 4, dtype=np.int8).reshape(4, -1)
LENGTH = GRID.shape[1]


def bit(c, i):
    return (i + 1 + I[c[i]]) % 2


def tags(c, pins):
    known = {}
    for i, x in pins.items():
        assert known.setdefault(x, bit(c, i)) == bit(c, i)
    return known


def mask(c, pins, slots):
    tag = tags(c, pins)
    possible = np.array([tag.get(ch, -1) for ch in AZ], dtype=np.int8)
    counts = Counter(tag.values())
    used = np.zeros((2, LENGTH), dtype=np.int8)
    result = np.ones(LENGTH)
    for j, i in enumerate(slots):
        b = bit(c, i)
        a = possible[GRID[j]]
        for k in range(j):
            a[GRID[k] == GRID[j]] = bit(c, slots[k])
        new = a < 0
        result[(~new) & (a != b)] = 0
        result[new] *= (13 - counts[b] - used[b, new]).astype(float) / np.maximum(
            1, 26 - len(tag) - used[0, new] - used[1, new]
        )
        used[b, new] += 1
    assert result.min() >= 0
    return result


def unpack(index, area, pins=KNOWN):
    a, b, _ = AREAS[area]
    chars = dict(pins)
    for i in reversed(BLANKS[area]):
        index, y = divmod(index, 26)
        chars[i] = AZ[y]
    return "".join(chars[i] for i in range(a, b))


def encode(t, area):
    v = 0
    for i in BLANKS[area]:
        v = 26 * v + I[t[i]]
    return v


def shuffle(c, rng):
    mobile = sorted(set(range(len(c))) - KNOWN.keys())
    t = list(c)
    for a, b in zip(mobile, rng.sample(mobile, len(mobile)), strict=True):
        t[a] = c[b]
    return "".join(t)


def planted(rng):
    # H234の行の一致を保ったまま新しい英字順、行ごとの送りと未開示の平文を選ぶ。
    for trial in range(1, 20001):
        legend = STATE.fixed.copy()
        t = "".join(legend.setdefault(r, rng.choice(AZ)) for r in STATE.roots)
        alpha = rng.sample(AZ, 26)
        rows = ["".join(AZ[(alpha.index(x) + s) % 26] for x in AZ) for s in range(26)]
        shifts = {}
        key = [
            shifts.setdefault(j, rng.randrange(i % 2, 26, 2))
            for i, j in enumerate(STATE.key)
        ]
        assert all((i - x) % 2 == 0 for i, x in enumerate(key))
        c = "".join(rows[key[i % P]][I[x]] for i, x in enumerate(t))
        if all(valid(c, t, s) for s in (0, 1)):
            return c, {
                "pt": t,
                "key": "".join(AZ[j] for j in key),
                "rows": rows,
                "odd": "".join(alpha[::2]),
                "mode": "both",
                "trial": trial,
            }
    raise ValueError("no synthetic")


def tests():
    rng = Random(SEED)
    out = {"actual": (CT, None)}
    for j in range(2):
        out[f"positive{j + 1}"] = planted(rng)
    for j in range(3):
        out[f"shuffle{j + 1}"] = (shuffle(CT, rng), None)
    for j in range(2):
        out[f"positive{j + 1}_shuffle"] = (
            shuffle(out[f"positive{j + 1}"][0], rng),
            None,
        )
    return out


def artificial(t, rng):
    order = "".join(rng.sample(AZ, len(AZ)))
    shift = [rng.randrange(13) for _ in t]
    code = []
    for i, x in enumerate(t):
        g, j = divmod(order.index(x), 13)
        code.append(AZ[2 * ((j + shift[i]) % 13) + (g + i + 1) % 2])
    c = "".join(code)
    return {
        "pt": t,
        "alphabet": order,
        "shift": "".join(AZ[j] for j in shift),
        "cipher": c,
        "shuffle": shuffle(c, rng),
    }
