"""H268　標的位置ごとに使える刻字だけを取り出しH263の集計を引く。"""

import gzip
import json
import os
from dataclasses import dataclass
from functools import lru_cache
from itertools import groupby
from pathlib import Path

for key in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as RAW
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "width_blind_t"
SEED = 26844
N_SHUFFLES = 9999
PER_BOOK = 256
T = PUBLIC[24]
TI = AZ.index(T)
TARGET = 43
HIDDEN = frozenset(range(TARGET - 3, TARGET + 1))
BLOCKS = [
    tuple(ids)
    for unknown, ids in groupby(range(len(RAW)), key=lambda i: i not in PUBLIC)
    if unknown
]
ALL = tuple(i for b in BLOCKS for i in b)
OTHER = tuple(i for i in ALL if i not in HIDDEN)
OFFSETS = tuple(range(-9, -3)) + tuple(range(1, 7))
SIZES = {"short": 3, "long": 6}
COL = ALL.index(TARGET)
assert len(ALL) == 73 and len(OTHER) == 69


def load(path):
    body = path.read_bytes()
    return json.loads(gzip.decompress(body) if path.suffix == ".gz" else body)


def save(name, obj):
    path = HERE / name
    if path.suffix == ".gz":
        body = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
        path.write_bytes(gzip.compress(body, mtime=0))
    else:
        path.write_text(
            json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


TABLES = {
    key: np.array(values, dtype=np.int64)
    for key, values in load(BASE / "tables.json.gz").items()
}
GROUPS = tuple(TABLES)


@dataclass(frozen=True)
class Site:
    t: int
    hide: tuple[int, ...]
    offsets: tuple[int, ...]
    slots: tuple[int, ...]
    full: bool
    end: bool


def sites(k):
    ret = []
    req = OFFSETS[6 - k : 6 + k]
    for block in BLOCKS:
        for t in block:
            a = max(t - 3, block[0])
            hide = tuple(range(a, a + 4))
            offsets = tuple(i for i in req if i + t in block and i + t not in hide)
            slots = tuple(t + i for i in offsets)
            assert t in hide and set(slots).isdisjoint(hide)
            ret.append(Site(t, hide, offsets, slots, len(slots) == k * 2, t == a + 3))
    return ret


def cohorts(points):
    ret = {
        "full": [j for j, p in enumerate(points) if p.full],
        "strict": [
            j for j, p in enumerate(points) if p.full and HIDDEN.isdisjoint(p.slots)
        ],
        "end": [j for j, p in enumerate(points) if p.end],
        "all": list(range(len(points))),
    }
    assert len(ret["end"]) == 64 and all(COL in ids for ids in ret.values())
    return ret


def qbits(cipher, slots):
    return "".join(str((i + 1 + AZ.index(cipher[i])) % 2) for i in slots)


@lru_cache(None)
def reduced(group, offsets):
    # H263の12位置のうち、見せない位置を和で消す。
    table = TABLES[group]
    ans = np.zeros((1 << len(offsets), 26), dtype=np.int64)
    all_codes = np.arange(len(table))
    reduced_code = np.zeros_like(all_codes)
    for j, d in enumerate(offsets):
        reduced_code |= ((all_codes >> OFFSETS.index(d)) & 1) << j
    np.add.at(ans, reduced_code, table)
    assert np.all(ans.sum(1) > 0)
    return ans


def distribution(cipher, t, offsets, group):
    bits = qbits(cipher, tuple(t + i for i in offsets))
    row = reduced(group, offsets)[int(bits[::-1] or "0", 2)]
    return row


def facts(row):
    total = int(row.sum())
    first = int(row.argmax())
    rival = max((i for i in range(26) if i != TI), key=lambda i: row[i])
    return {
        "T": int(row[TI]) / total,
        "margin": int(row[TI] - row[rival]) / total,
        "first": AZ[first],
        "rival": AZ[rival],
        "rank_T": int((row > row[TI]).sum()) + 1,
    }


def detail(points, cipher=RAW):
    out = []
    for p in points:
        left = tuple(i for i in p.offsets if i < 0)
        right = tuple(i for i in p.offsets if i > 0)
        d = {
            "position": p.t + 1,
            "hidden": [i + 1 for i in p.hide],
            "shown": [i + 1 for i in p.slots],
            "left": qbits(cipher, tuple(p.t + i for i in left)),
            "right": qbits(cipher, tuple(p.t + i for i in right)),
        }
        for group in GROUPS:
            row = distribution(cipher, p.t, p.offsets, group)
            d[group] = facts(row) | {"weights": row.tolist()}
            for side, offsets in (("left", left), ("right", right)):
                d[group][side] = facts(distribution(cipher, p.t, offsets, group))
        out.append(d)
    return out


def scores(ciphers, points, group, strict_only=False):
    # 索引を決めてから刻字を読む。制限ありの対照は41〜44を参照する窓を計算しない。
    shape = len(ciphers), len(points)
    mass = np.full(shape, np.nan)
    gap = np.full(shape, np.nan)
    winner = np.full(shape, -1, dtype=np.int8)
    for j, p in enumerate(points):
        if strict_only and not (p.full and HIDDEN.isdisjoint(p.slots)):
            continue
        code = np.zeros(len(ciphers), dtype=np.int32)
        for k, i in enumerate(p.slots):
            code |= ((ciphers[:, i].astype(np.int32) + i + 1) % 2) << k
        weights = reduced(group, p.offsets)
        total = weights.sum(1)
        t = weights[:, TI]
        rival = np.delete(weights, TI, axis=1).max(1)
        mass[:, j] = (t / total)[code]
        gap[:, j] = ((t - rival) / total)[code]
        winner[:, j] = weights.argmax(1)[code]
    return mass, gap, winner


def encode(texts):
    return np.frombuffer("".join(texts).encode(), np.uint8).reshape(-1, 97) - ord(AZ[0])
