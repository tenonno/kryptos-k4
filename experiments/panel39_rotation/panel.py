"""H278　銅板の列ごとの表を行が変わるたびに回す。"""

import gzip
import json
import os
from collections import defaultdict
from math import perm
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KA
from k4.data import STD_ALPHABET as AZ
from k4.k123 import K1_KEY, K2_KEY
from k4.sculpture_layout import build_sculpture_layout_payload

HERE = Path(__file__).resolve().parent
N = len(CT)
SEED = 27839
DROP = {i - 1 for i in [24, 25, 33, 34, 40, 66, 67]}
T = 39 - 1
B = 28 - 1
A, H = [{j: x for j, x in enumerate(s, i) if j not in DROP} for i, s in sorted(CRIBS.items())]
assert len(A) == len(H) == 9 and PUBLIC[B] == A[B]
CELLS = [
    c for r in build_sculpture_layout_payload()["rows"] for c in r["cells"] if c["k4_index"] is not None
]
assert "".join(c["char"] for c in CELLS) == CT
ROW = [v["row"] - CELLS[0]["row"] for v in CELLS]
COL = [v["col"] - 1 for v in CELLS]
ALPH = {"AZ": AZ, "KA": KA}
PATTERNS = {f"P{w}": [j % w for j in COL] for w in range(1, max(COL) + 2)}
for label, key in (("K1", K1_KEY), ("K2", K2_KEY)):
    PATTERNS[label] = [key.index(key[j % len(key)]) for j in COL]
FOCUS = f"P{len(K1_KEY)}.AZ.1"
ORDERS = [(label, d) for label in ALPH for d in range(26)]
MODES = [f"{name}.{alpha}.{d}" for name in PATTERNS for alpha, d in ORDERS]
BLOCKS = {"front": A, "back": H, "reduced": A | H, "all": PUBLIC}
assert len(MODES) == 1716


def spec(mode):
    name, alpha, d = mode.split(".")
    return PATTERNS[name], ALPH[alpha], int(d)


def unroll(code, mode):
    phase, ab, d = spec(mode)
    return [(phase[i], (ab.index(x) - d * ROW[i]) % 26) for i, x in enumerate(code)]


def lookup(code, mode, known):
    cells = unroll(code, mode)
    filled = defaultdict(dict)
    for i, x in known.items():
        a, v = cells[i]
        if filled[a].setdefault(v, x) != x:
            return None
    if any(len(set(t.values())) != len(t) for t in filled.values()):
        return None
    return cells, filled


def column(state, i):
    cells, filled = state
    a, v = cells[i]
    row = filled[a]
    if v in row:
        return row[v]
    return "".join(x for x in AZ if x not in row.values())


def forced(state, known):
    return {i + 1: col for i in range(N) if i not in known and len(col := column(state, i)) == 1}


def complete(code, mode, known):
    cells, tables = lookup(code, mode, known)
    inverse = {}
    for phase in sorted({p for p, _ in cells}):
        tab = tables[phase]
        free = iter(c for c in AZ if c not in tab.values())
        inverse[str(phase)] = "".join(tab[j] if j in tab else next(free) for j in range(26))
    pt = "".join(inverse[str(a)][v] for a, v in cells)
    return {"mode": mode, "pt": pt, "inverse": inverse}


def grade(values, phase, given):
    # 置換表ごとに、平文字の一致と送りを引いた刻字の一致が同値なら実現できる。
    groups = defaultdict(list)
    for i in given:
        groups[phase[i]].append(i)
    ok = np.ones(values.shape[:2], dtype=bool)
    den = 1
    for ids in groups.values():
        den *= perm(26, len({given[i] for i in ids}))
        for k, i in enumerate(ids):
            for j in ids[:k]:
                ok &= (values[:, :, i] == values[:, :, j]) == (given[i] == given[j])
    return ok, 26 ** len(given) / den


def calculate(codes):
    # 各入力 × 表記順と送り × 位置。下流の各計算は指定位置だけを参照。
    values = np.stack(
        [np.array([[ALPH[a].index(x) for x in code] for code in codes], dtype=np.int16) for a in ALPH],
        axis=1,
    )
    values = (
        (
            values[:, :, None, :]
            - np.arange(26, dtype=np.int16)[None, None, :, None] * np.array(ROW, dtype=np.int16)
        )
        % 26
    ).reshape(len(codes), 52, N)
    scores = {name: np.zeros(len(codes)) for name in BLOCKS}
    votes = {name: np.zeros((len(codes), 26)) for name in BLOCKS}
    lock = {name: np.zeros((len(codes), 26), dtype=np.int32) for name in BLOCKS}
    count = {name: np.zeros(len(codes), np.int32) for name in BLOCKS}
    for phase in PATTERNS.values():
        for name, given in BLOCKS.items():
            ok, weight = grade(values, phase, given)
            m = ok.sum(axis=1)
            scores[name] += weight * m
            count[name] += m
            seen = set()
            remaining = m.copy()
            for i, x in given.items():
                if phase[i] != phase[T] or x in seen:
                    continue
                seen.add(x)
                hits = (ok & (values[:, :, T] == values[:, :, i])).sum(axis=1)
                lock[name][:, AZ.index(x)] += hits.astype(np.int32)
                votes[name][:, AZ.index(x)] += hits * weight
                remaining -= hits
            assert (remaining >= 0).all()
            free = [AZ.index(x) for x in AZ if x not in seen]
            votes[name][:, free] += (remaining * weight / len(free))[:, None]
    for name in BLOCKS:
        assert np.allclose(votes[name].sum(1), scores[name])
    records = []
    for j in range(len(codes)):
        obj = {}
        for name in BLOCKS:
            mass = scores[name][j]
            obj[name] = {
                "R": float(mass / len(MODES)),
                "n": int(count[name][j]),
                "locks": {x: int(k) for x, k in zip(AZ, lock[name][j], strict=True) if k},
                "dist": dict(zip(AZ, (votes[name][j] / mass).tolist(), strict=True)) if mass else {},
            }
        obj["test"] = {
            n: float(scores["reduced"][j] / scores[n][j]) if scores[n][j] else 0.0
            for n in ("front", "back")
        }
        records.append(obj)
    return records


def store_json(file, obj):
    if file.endswith(".gz"):
        with gzip.GzipFile(filename=str(HERE / file), mode="wb", mtime=0) as f:
            f.write(json.dumps(obj, separators=(",", ":")).encode())
    else:
        (HERE / file).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
