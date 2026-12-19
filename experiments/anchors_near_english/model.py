"""H194の刻字表と列の鍵を固定し、H161の整数得点を最大化する。"""

import json
import os
import subprocess
from collections import Counter
from math import factorial
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"
import functools
import operator

import numpy as np

from experiments.anchors_near_order.run import HERE as SOURCE
from experiments.anchors_near_order.run import encode_words, group, recover
from experiments.anchors_near_order.sensitivity import layers
from experiments.position36_completion.optimize import OTHER, score, terms
from experiments.position36_relax.run import HIDDEN
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
FOCUS = [36, *range(40, 47), 78, 93, 94]
PARTS = [list(range(i, j)) for i, j in ((0, 21), (34, 63), (74, 97))]
assert functools.reduce(operator.iadd, PARTS, []) == list(HIDDEN)


def compile_rust(src, out):
    subprocess.run(
        ["rustc", "--edition=2021", "-O", "-C", "target-cpu=native", str(src), "-o", str(out)],
        check=True,
    )
    return out


def shifts(key):
    a, d = key["initial"], key["step"]
    return [(a[i % 9] + (i // 9) * d[i % 9]) % 26 for i in range(len(CT))]


def banks(tmp):
    exe = compile_rust(SOURCE / "engine.rs", tmp / "bank.exe")
    old = json.loads((SOURCE / "examples.json").read_text(encoding="utf-8"))["cases"]["real"]["standard"]
    joint = json.loads((SOURCE / "four.json").read_text(encoding="utf-8"))["cases"]["real"]["joint"][
        "examples"
    ]
    gens = [b for a, b in layers(exe, CT, AZ, "through3")]
    kp = next(b for a, b in layers(exe, CT, KP, "repair") if a["distance"] == 5)

    def unwrap(ex):
        return ex["cipher_table"], ex["initial"] + ex["step"]

    assert gens[1] == list(map(unwrap, old["any"]))
    sets = {
        "single": gens[1],
        "adjacent": [unwrap(e) for e in old["adjacent"] if unwrap(e) not in gens[1]],
        "joint": list(map(unwrap, joint)),
        "kryptos": kp,
        "double": gens[2],
        "triple": gens[3],
    }
    assert list(map(len, sets.values())) == [2, 4, 4, 2, 102, 4124]
    result = {}
    for name, pairs in sets.items():
        result[name] = []
        for order, offsets in pairs:
            key = {"cipher_table": order, "initial": offsets[:9], "step": offsets[9:]}
            chosen = {
                (order.index(CT[i]) - s) % 26: PUBLIC[i]
                for i, s in enumerate(shifts(key))
                if i in PUBLIC
            }
            assert len(chosen) == len(set(chosen.values())) == 13
            free = iter(OTHER)
            key["plain_table"] = "".join(chosen[i] if i in chosen else next(free) for i in range(26))
            result[name].append(key)
    return result


def encrypt(key, pt):
    x, y = key["plain_table"], key["cipher_table"]
    return "".join(y[(x.index(p) + k) % 26] for p, k in zip(pt, shifts(key), strict=True))


def raw(key, ct):
    x, y = key["plain_table"], key["cipher_table"]
    text = "".join(x[(y.index(c) - k) % 26] for c, k in zip(ct, shifts(key), strict=True))
    assert check_cribs(text) == (24, 24)
    return text


def fill(key, ct, order):
    assert sorted(order) == list(OTHER)
    tr = str.maketrans(OTHER, order)
    pt = raw(key, ct).translate(tr)
    ex = key | {"plaintext": pt, "plain_table": key["plain_table"].translate(tr)}
    assert encrypt(ex, pt) == ct
    if ct == CT:
        before = recover(ct, key["cipher_table"], key["initial"] + key["step"])
        assert before["plain_table"] == key["plain_table"]
        ex.update(odd=before["odd"].translate(tr), words=encode_words(group(ct), pt))
        assert ex["words"]
    return ex


def measure(example, w):
    pt = example["plaintext"]
    values = list(map(AZ.index, pt))
    parts = [int(score(values, part, w)[0]) for part in PARTS]
    return {
        "best": example,
        "value": sum(parts),
        "parts": parts,
        "focus": "".join(pt[i - 1] for i in FOCUS),
    }


def bounds(pt, w):
    factors = terms(pt, HIDDEN, w)
    influence = Counter()
    for variables, table in factors.items():
        for i, v in enumerate(variables):
            influence[v] += float(np.ptp(table, axis=i).mean()) / len(variables)
    order = [v for v, _ in influence.most_common()]
    costs = {v: {} for v in order}
    top = 0
    for variables, table in factors.items():
        seq = sorted(variables, key=order.index)
        block = np.asarray(table).transpose(tuple(variables.index(i) for i in seq)).copy()
        # 同じ項内の異なる文字に同じ割当はできない。
        if len(seq) > 1:
            index = np.indices(block.shape, sparse=True)
            for j, a in enumerate(index):
                for b in index[:j]:
                    np.copyto(block, -(10**12), where=a == b)
        while seq:
            v = seq.pop()
            prior = block.max(axis=-1)
            diff = block - prior[..., None]
            costs[v][tuple(seq)] = costs[v].get(tuple(seq), 0) + diff
            block = prior
        top += int(block)
    data = bytearray()

    def push(values):
        data.extend(np.asarray(values, dtype="<i8").tobytes())

    push([top, len(order)])
    for v, blocks in costs.items():
        push([v, len(blocks)])
        for prev, diff in blocks.items():
            push([len(prev), *prev])
            push(diff)
    return data, top


def maximum(exe, key, ct, w, limit):
    stream, upper = bounds(raw(key, ct), w)
    out = subprocess.check_output([exe], input=stream, timeout=limit)
    value, ties, nodes, checked, *indices = map(int, out.split())
    assert checked == factorial(len(OTHER)) and value <= upper
    item = measure(fill(key, ct, "".join(OTHER[i] for i in indices)), w)
    assert item["value"] == value
    return item | {"ties": ties, "nodes": nodes, "bound": upper}


def serialize(keys, ct):
    # H162が（刻字番号−移動量）を取るため、0列と各位置の−qで同じ番号を読ませる。
    rows = []
    for key in keys:
        table = [26 + OTHER.index(c) if c in OTHER else AZ.index(c) for c in key["plain_table"]]
        col = key["cipher_table"]
        neg = [(s - col.index(c)) % 26 for c, s in zip(ct, shifts(key), strict=True)]
        rows.append(table + neg)
    return np.asarray(rows, dtype="u1")
