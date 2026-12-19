"""H247　H240の刻字表・周期鍵を並べ、未割当13文字の仮名だけをそろえる。"""

import gzip
import json
import subprocess
from collections import Counter
from math import factorial
from pathlib import Path
from random import Random

import numpy as np

from experiments.anchors_near_english.model import PARTS, bounds, compile_rust
from experiments.position36_completion.optimize import coefficients, score, terms
from experiments.position36_sculpture.run import boundary
from experiments.width_double_add.keys import packet
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "width_double_add"
SEED = 24741
LIMIT = 150
HIDDEN = [i for i in range(len(CT)) if i not in PUBLIC]
OTHER = "".join(a for a in AZ if a not in PUBLIC.values())
PERMS = factorial(len(OTHER))
EVENTS = ((36,), (40,), (41, 42), (45, 46), (78,))
VIEWS = ("all", "outside", "omit")


def bank():
    orders = json.loads((SOURCE / "swaps.json").read_text("utf8"))["actual"]["all"]["STD"]["orders"]
    saved = json.loads(gzip.decompress((SOURCE / "swap_keys.json.gz").read_bytes()))["actual"]
    keys = []
    for y, info in orders.items():
        for ref in info["refs"]:
            w = saved[ref - 1]
            assert y == w["y"]
            unknown = iter(OTHER)
            x = "".join(next(unknown) if a in OTHER else a for a in w["x"])
            keys.append({"x": x, "y": y, "k": w["k"], "reference": ref})
    assert len(keys) == 302 and len(orders) == 22
    return keys


def encrypt(key, text):
    return "".join(key["y"][(key["x"].index(a) + key["k"][i % 24]) % 26] for i, a in enumerate(text))


def decode(key, c):
    text = "".join(key["x"][(key["y"].index(z) - key["k"][i % 24]) % 26] for i, z in enumerate(c))
    assert check_cribs(text) == (24, 24)
    return text


def samples(keys, w):
    rng = Random(SEED)
    j = rng.randrange(len(keys))
    order = "".join(rng.sample(OTHER, len(OTHER)))
    key = keys[j]
    start, text = boundary(w)
    planted = key | {
        "x": key["x"].translate(str.maketrans(OTHER, order)),
        "pt": text,
        "direction": "forward",
        "first_phase": 1,
    }
    positive = encrypt(planted, text)
    assert decode(planted, positive) == text
    seq = list(CT)
    for i, k in zip(HIDDEN, rng.sample(HIDDEN, len(HIDDEN)), strict=True):
        seq[i] = CT[k]
    truth = {"index": j + 1, "order": order, "example": planted, "source_start": start + 1}
    return {"actual": CT, "planted": positive, "mixed": "".join(seq)}, truth


def segments(pt, w):
    v = list(map(AZ.index, pt))
    return [int(score(v, positions, w)[0]) for positions in PARTS]


def sample(key, c, order, w):
    assert sorted(order) == list(OTHER)
    x = key["x"].translate(str.maketrans(OTHER, order))
    if c == CT:
        proof = packet(c, x, key["y"], key["k"])
        assert proof
    else:
        proof = key | {"x": x, "first_phase": 1, "direction": "forward"}
        proof["pt"] = decode(proof, c)
    assert encrypt(proof, proof["pt"]) == c
    return {"example": proof, "segments": segments(proof["pt"], w)}


def mask(pt, view):
    # 外側だけで予測するときは、中央を変数のない一定の文字列に置換し定数点を引く。
    if view == "all":
        return pt
    assert view == "outside" and AZ[0] not in OTHER
    return pt[:34] + AZ[0] * 29 + pt[63:]


def constant(w, view):
    return segments(AZ[0] * 97, w)[1] if view == "outside" else 0


def excluded(pt, w):
    return [int(w[3][tuple(AZ.index(a) for a in pt[i - 3 : i + 1])]) for i in range(40, 45)]


def pack(pt, view, w):
    if view != "omit":
        return bounds(mask(pt, view), w)
    # 41〜45終端の5個の4文字項を元の配列から引く。残る前後の窓はそのまま。
    factors = terms(pt, HIDDEN, w)
    for i in range(40, 45):
        word = pt[i - 3 : i + 1]
        axes = tuple(sorted({OTHER.index(a) for a in word if a in OTHER}))
        ix = np.ix_(*([list(map(AZ.index, OTHER))] * len(axes)))
        loc = tuple(ix[axes.index(OTHER.index(a))] if a in OTHER else AZ.index(a) for a in word)
        factors[axes] = factors[axes] - w[3][loc]
    factors = {a: t for a, t in factors.items() if np.any(t)}
    influence = Counter()
    for axes, t in factors.items():
        for j, a in enumerate(axes):
            influence[a] += float(np.ptp(t, axis=j).mean()) / len(axes)
    order = [j for j, _ in influence.most_common()]
    deltas = {j: {} for j in order}
    high = 0
    for axes, t in factors.items():
        active = tuple(sorted(axes, key=order.index))
        costs = np.array(t).transpose(tuple(axes.index(j) for j in active)).copy()
        idx = np.indices(costs.shape, sparse=True)
        for j, b in enumerate(idx):
            for a in idx[:j]:
                np.copyto(costs, -(10**12), where=a == b)
        while active:
            nxt = costs.max(axis=-1)
            delta = costs - nxt[..., None]
            row = deltas[active[-1]]
            active = active[:-1]
            row[active] = row.get(active, 0) + delta
            costs = nxt
        high += int(costs)
    stream = bytearray()

    def emit(row):
        stream.extend(np.asarray(row, dtype="<i8").tobytes())

    emit([high, len(order)])
    for var, blocks in deltas.items():
        emit([var, len(blocks)])
        for axes, delta in blocks.items():
            emit([len(axes), *axes])
            emit(delta)
    return stream, high


def maximum(solver, pt, view, w, offset, time_left):
    stream, upper = pack(pt, view, w)
    out = subprocess.check_output([solver], input=stream, timeout=max(0.001, time_left))
    value, ties, nodes, checked, *indices = map(int, out.split())
    assert checked == PERMS and value <= upper and sorted(indices) == list(range(13))
    order = "".join(OTHER[i] for i in indices)
    return {
        "value": value - offset,
        "order": order,
        "ties": ties,
        "nodes": nodes,
        "upper": upper - offset,
    }


__all__ = ["bank", "coefficients", "compile_rust"]
