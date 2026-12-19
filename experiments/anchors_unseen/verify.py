"""H202　文字を一つずつ使うか飛ばすかの計算で、異なる文字の積を合計する。"""

import os

for v in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import json
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import perm
from pathlib import Path

import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
Q = [(i + AZ.index(x)) % 2 for i, x in enumerate(CT, 1)]
FIXED = {x: Q[i] for i, x in PUBLIC.items()}
FREE = sorted(set(AZ) - set(FIXED))
KNOWN = {x for x, b in FIXED.items() if b}
ALTS = [KNOWN | set(p) for p in combinations(FREE, 13 - len(KNOWN))]
BELONG = {x: np.array([x in row for row in ALTS]) for x in AZ}
FILE = json.loads((HERE / "results.json").read_text())
P = {x: n / sum(FILE["weights"]) for x, n in zip(AZ, FILE["weights"], strict=True)}


@lru_cache(None)
def average(bit, banned, counts):
    if not counts:
        return 1.0
    perms = 1 << len(counts)
    ways = np.zeros((perms, len(ALTS)))
    ways[0] = 1.0
    for x in AZ:
        if x in banned:
            continue
        usable = BELONG[x] == bit
        for mask in range(perms - 1, 0, -1):
            for h, e in enumerate(counts):
                if (mask >> h) & 1:
                    ways[mask] += ways[mask ^ (1 << h)] * (P[x] ** e) * usable
    return ways[-1] / perm(13 - len(banned), len(counts))


def check(keep, width, scope):
    full = np.ones(len(ALTS))
    conditional = np.ones(len(ALTS))
    for j in range(width):
        rows = []
        for d in scope:
            cells = {}
            hits = Counter()
            pins = []
            for i in range(j, len(CT), width):
                v = (AZ.index(CT[i]) - (i // width) * d) % 26
                if i in PUBLIC:
                    pins.append((v, PUBLIC[i]))
                    cells[v] = PUBLIC[i]
                if i in keep:
                    hits[v] += 1
            if len(set(pins)) != len(cells) or len(set(cells.values())) != len(cells):
                continue
            value = np.ones(len(ALTS))
            for y, x in cells.items():
                value *= P[x] ** hits.pop(y, 0)
            for bit in (0, 1):
                blocked = tuple(sorted(x for x in cells.values() if FIXED[x] == bit))
                powers = tuple(sorted(n for y, n in hits.items() if (j + 1 + y) % 2 == bit))
                value *= average(bit, blocked, powers)
            rows.append((d, value))
        step = sum(v for d, v in rows) / len(rows)
        if j == 1 and 13 in scope:
            conditional *= sum(v for d, v in rows if d == 13) / len(rows)
        else:
            conditional *= step
        full *= step
    odds = sum(P[x] * BELONG[x] for x in AZ)
    n = sum(Q[i] for i in keep)
    ref = (odds**n) * ((1 - odds) ** (len(keep) - n))
    return full.sum() * 13 ** len(keep) / ref.sum(), conditional.sum() / full.sum()


def main():
    for key in ("main", "reduced"):
        part = FILE[key]
        keep = [i - 1 for i in part["keep"]]
        x, _ = check(keep, 9, [-3, -1, 1, 3])
        y, s = check(keep, 9, range(-11, 14, 2))
        z, _ = check(keep, 16, [0])
        seen = np.array([x, y, z, s])
        err = np.max(np.abs(seen / part["actual"] - 1))
        assert err < 1e-11
        assert ((1 + (np.array(part["null"]) >= seen - 1e-12).sum(axis=0)) / 1000).tolist() == part[
            "upper"
        ]
        print(key, seen, err)


if __name__ == "__main__":
    main()
