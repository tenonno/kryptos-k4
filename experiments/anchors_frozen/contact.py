"""9列の公開対応を前半と後半に分け、未知位置のマスの一致を数える。"""

import os
from functools import cache
from itertools import permutations
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from experiments.anchors_clusters.run import ranges
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, SIZE, W = 21041, len(CT), 9
CODE = np.array(list(map(AZ.index, CT)), dtype=np.int16)
FRONT, BACK = [dict(enumerate(text, start)) for start, text in sorted(CRIBS.items())]
MOVE = {
    "free84": [i for i in range(SIZE) if i not in FRONT],
    "frozen41": [i for i in range(SIZE) if i not in FRONT and i != 40],
    "held": list(BACK),
}


def columns(w, allowed):
    out = []
    for j in range(w):
        pins = [(i, x) for i, x in FRONT.items() if i % w == j]
        choices = []
        for d in allowed:
            mapping = {(x, (int(CODE[i]) - i // w * d) % 26) for i, x in pins}
            if len(mapping) == len(dict(mapping)) == len({v for _, v in mapping}):
                choices.append((d, dict(mapping)))
        assert choices
        out.append(choices)
    return out


def design():
    cols = columns(W, range(1, 26, 2))
    shifts = {j: opts[0][0] for j, opts in enumerate(cols) if len(opts) == 1}
    early = [i for i in MOVE["free84"] if i % W in shifts]
    cells = {}
    for i in early:
        j = i % W
        d, mapping = cols[j][0]
        ((x, y),) = mapping.items()
        cells[i] = ((y + i // W * d) % 26, x)
    unseen = [i for i in early if i not in BACK]
    relatives = {i: next(k for k in BACK if k % W == i % W) for i in unseen}
    same = [(i, k) for i, x in FRONT.items() for k, y in BACK.items() if i % W == k % W and x == y]
    ((a, b),) = same
    extra = [i for i in range(SIZE) if i not in PUBLIC and i % W == a % W]
    full = sorted(unseen + extra)
    # 送りが一意にならない残りの列は、1対につき多くても奇数送り1個が不許可。
    for j in set(range(W)) - set(shifts) - {a % W}:
        pins = [x for i, x in PUBLIC.items() if i % W == j]
        assert len(set(pins)) == len(pins) <= 3
    return shifts, cells, early, unseen, relatives, a, b, extra, full


D, CELLS, EARLY, UNSEEN, REL, ORIGIN, LINK, EXTRA, FULL = design()
HOLD = [i for i in EARLY if i in BACK]
assert (len(EARLY), len(UNSEEN), len(FULL)) == (36, 32, 40)
assert all(CELLS[i][1] != BACK[i] for i in HOLD)
TRACK = {
    "front": EARLY,
    "front_unknown": UNSEEN,
    "labels_hidden": UNSEEN,
    "full": FULL,
    "gain": FULL,
    "omit41": [i for i in FULL if i != 40],
}
PRE = ("front", "front_unknown", "labels_hidden")
GROUPS = dict.fromkeys(FULL)
for i in UNSEEN:
    GROUPS[i] = ("early", UNSEEN.index(i))
for i in EXTRA:
    GROUPS[i] = ("link", EXTRA.index(i))


def classify(rows):
    n = len(rows)
    assert np.all(rows[:, list(FRONT)] == CODE[list(FRONT)])
    f = rows[:, EARLY] == np.array([CELLS[i][0] for i in EARLY])
    direct = f[:, [EARLY.index(i) for i in UNSEEN]]
    held = f[:, [EARLY.index(i) for i in HOLD]]
    # 保留平文を使わず、保留刻字との平文字の同一性を判定する。
    offset = np.array([((REL[i] - i) // W) * D[i % W] for i in UNSEEN])
    paired = (rows[:, UNSEEN] + offset) % 26 == rows[:, list(REL.values())]
    # 前半と保留で同じ O が5行離れる列。差5は法26で可逆。
    gap = (LINK - ORIGIN) // W
    d9 = (rows[:, LINK] - rows[:, ORIGIN]) * pow(gap, -1, 26) % 26
    assert np.all(d9 % 2 == 1)
    old = rows[:, [ORIGIN]]
    new = (old + d9[:, None] * np.array([(i - ORIGIN) // W for i in EXTRA])) % 26
    contacts = rows[:, EXTRA] == new
    valid = ~held.any(axis=1)
    full = np.zeros((n, len(FULL)), dtype=bool)
    gain = full.copy()
    for t, (kind, j) in enumerate(GROUPS.values()):
        gain[:, t] = contacts[:, j] if kind == "link" else paired[:, j]
        full[:, t] = gain[:, t] if kind == "link" else gain[:, t] | direct[:, j]
    masks = {
        "front": f,
        "front_unknown": direct,
        "labels_hidden": paired | direct,
        "full": full,
        "gain": gain,
        "omit41": np.delete(full, FULL.index(40), axis=1),
    }
    return masks, valid, paired, held, d9


@cache
def table(n):
    return ranges(n)


def stats(mask):
    n = mask.shape[1]
    h = mask.sum(axis=1)
    s = n - mask.argmax(axis=1) - mask[:, ::-1].argmax(axis=1)
    s[h == 0] = 0
    return h, s, table(n)[h, s]


def observed():
    masks, valid, paired, held, d = classify(CODE[None, :])
    assert valid[0]
    out = {
        "columns": {j + 1: v if v <= 13 else v - 26 for j, v in D.items()},
        "new_column": ORIGIN % W + 1,
        "new_step": int(d[0]),
        "held_count": int(held.sum()),
        "equal_pairs": [[i + 1, REL[i] + 1] for i, flag in zip(UNSEEN, paired[0]) if flag],
        "levels": {},
    }
    for name, mask in masks.items():
        h, s, score = stats(mask)
        positions = TRACK[name]
        ids = [i for i, hit in zip(positions, mask[0]) if hit]
        calls = {}
        for i in ids:
            if i in EXTRA:
                x = FRONT[ORIGIN]
            elif CODE[i] == CELLS[i][0]:
                x = CELLS[i][1]
            elif name == "labels_hidden":
                x = f"={REL[i] + 1}"
            else:
                x = BACK[REL[i]]
            calls[i + 1] = x
        out["levels"][name] = {
            "eligible": [i + 1 for i in positions],
            "n": len(positions),
            "h": int(h[0]),
            "s": int(s[0]),
            "score": float(score[0]),
            "calls": calls,
        }
    return out


def held_permutations():
    parts = [[i for i in BACK if CODE[i] % 2 == b] for b in (0, 1)]
    a, b = [np.array(sorted(set(permutations(CODE[ids]))), dtype=np.int16) for ids in parts]
    rows = np.tile(CODE, (len(a) * len(b), 1))
    rows[:, parts[0]] = np.repeat(a, len(b), axis=0)
    rows[:, parts[1]] = np.tile(b, (len(a), 1))
    return rows


def real_shuffle(size, ids, rng):
    arr = np.tile(CODE, (size, 1))
    for parity in (0, 1):
        slots = [i for i in ids if CODE[i] % 2 == parity]
        arr[:, slots] = rng.permuted(arr[:, slots], axis=1)
    return arr


def synthetic_shuffle(arr, ids, rng):
    out = arr.copy()
    pos = np.array(ids)
    for bit in (0, 1):
        mask = arr[:, pos] % 2 == bit
        ri, ci = np.nonzero(mask)
        order = np.where(mask, rng.random(mask.shape), 2.0).argsort(axis=1)
        source = order[ri, (mask.cumsum(axis=1) - 1)[ri, ci]]
        out[ri, pos[ci]] = arr[ri, pos[source]]
    assert np.all(out % 2 == arr % 2) and np.array_equal(np.sort(out, axis=1), np.sort(arr, axis=1))
    return out
