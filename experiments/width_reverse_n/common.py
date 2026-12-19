"""H258　公開前半と38〜44の可視刻字だけを取り出す。"""

import gzip
import json
import os
from functools import lru_cache
from math import comb
from pathlib import Path
from random import Random

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 25842
SIZE = 128
START, PRE = min(CRIBS.items())
FRONT = dict(enumerate(PRE, START))
LEFT, TARGET = 40, 41
FOCUS = (37, 38, 39, 42, 43)
N = PUBLIC[25]
D = AZ[3]
NUM = {x: i for i, x in enumerate(AZ)}


def visible(raw, with_left):
    # 欠損位置は添字で読む操作もしない。後半公開語も含めない。
    ids = (*FRONT, *FOCUS, LEFT) if with_left else (*FRONT, *FOCUS)
    return {j: raw[j] for j in ids}


CT = visible(K4_CIPHERTEXT, True)
NO_LEFT = visible(K4_CIPHERTEXT, False)


def tags(code, pins):
    sides = {}
    for i, x in pins.items():
        q = (i + 1 + NUM[code[i]]) % 2
        assert sides.setdefault(x, q) == q
    return sides


def candidates(code, pins, col):
    # 平文の標準順で第1行の刻字を向き付け、奇数送り全てを調べる。
    for d in range(1, 26, 2):
        row = {}
        for i, x in pins.items():
            if i % 9 != col:
                continue
            y = (NUM[code[i]] - (i // 9) * d) % 26
            if row.setdefault(x, y) != y:
                break
        else:
            if len(row) == len(set(row.values())):
                yield d, row


def read_left(code):
    if LEFT not in code:
        return None
    readings = []
    for d, row in candidates(code, FRONT, LEFT % 9):
        needed = (NUM[code[LEFT]] - d * (LEFT // 9)) % 26
        readings.append(next((x for x, y in row.items() if y == needed), None))
    assert len(set(readings)) == 1 and readings[0]
    return readings[0]


def read_suffix(code):
    known = {
        (code[i], code[i + 1]): FRONT[i] + FRONT[i + 1]
        for i in FRONT
        if i % 2 == 0 and i + 1 in FRONT
    }
    return known[(code[42], code[43])]


def pattern(code):
    return sum(((i + 1 + NUM[code[i]]) % 2) << k for k, i in enumerate(FOCUS))


A = read_left(CT)
ST = read_suffix(NO_LEFT)
S, T = ST
Q = tags(NO_LEFT, FRONT)
FREE = "".join(x for x in AZ if x not in Q)
NEED = 13 - sum(Q.values())
TOTAL = comb(len(FREE), NEED)
LEFT_Q = (LEFT + 1 + NUM[CT[LEFT]]) % 2
ACTUAL = pattern(NO_LEFT)
assert Q[A] == LEFT_Q
PROFILES = {
    prefix + "_" + tag: (left, suffix)
    for prefix, left in (("hidden", False), ("A", True))
    for tag, suffix in (("none", ""), ("T", T), ("ST", ST), ("DT", D + T))
}


def exposure(suffix, with_l=False):
    pins = FRONT | dict(enumerate(suffix, 44 - len(suffix)))
    if with_l:
        pins[39] = PUBLIC[66]
    return pins


@lru_cache
def choices(suffix, with_l=False):
    pins = exposure(suffix, with_l)
    bits = tags(NO_LEFT, pins)
    rows = [list(candidates(NO_LEFT, pins, j)) for j in range(9)]
    assert all(rows)
    return bits, rows


def key(seed, suffix, with_l=False):
    rng = Random(seed)
    fixed, choices_by_col = choices(suffix, with_l)
    free = [x for x in AZ if x not in fixed]
    odd = set(rng.sample(free, 13 - sum(fixed.values()))) | {
        x for x in fixed if fixed[x]
    }
    output = []
    for col, options in enumerate(choices_by_col):
        d, row = rng.choice(options)
        mapping = row.copy()
        available = [[], []]
        used = set(row.values())
        for i in range(26):
            if i not in used:
                available[(i + col + 1) % 2].append(i)
        for pool in available:
            rng.shuffle(pool)
        for x in AZ:
            if x not in mapping:
                mapping[x] = available[int(x in odd)].pop()
        output.append((d, "".join(AZ[mapping[x]] for x in AZ)))
    return output


def encrypt(plain, rows):
    result = []
    for i, x in enumerate(plain):
        d, row = rows[i % 9]
        result.append(AZ[(NUM[row[NUM[x]]] + d * (i // 9)) % 26])
    return "".join(result)


def mix(raw, suffix, rng, with_l=False):
    slots = [i for i in FOCUS if i not in exposure(suffix, with_l)]
    code = list(raw)
    for i, j in zip(slots, rng.sample(slots, len(slots)), strict=True):
        code[i] = raw[j]
    return "".join(code)


def save(name, data):
    if name.endswith(".gz"):
        text = json.dumps(data, separators=(",", ":"), allow_nan=False)
        (HERE / name).write_bytes(gzip.compress(text.encode(), mtime=0))
    else:
        (HERE / name).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
