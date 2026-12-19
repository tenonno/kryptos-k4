"""Exact tests of the K1-K3 'instructions' left after the coverage audit (SPEC.md, notes/k123_instructions.md).

R1  LAYER TWO: K1 and K2 Quagmire III layers stacked, c = s*p + a*PALIMPSEST[.] + b*ABSCISSA[.] (mod 26) in the
    KRYPTOS (or standard) alphabet, all 10x8 key phases, s,a,b in {+1,-1}, each layer's key indexed by plaintext or
    ciphertext position, under the transposition set T.
R2  keywords from the instructions as periodic keys (all phases) in STD, KRYPTOS or a keyword-mixed alphabet
    (Quagmire III, any keyword as alphabet x any keyword as key), Vig/Beau/Var, under T.
R3  upper-left diagonal routes (grid 2..48, row/column fill, 4 diagonal orders, both directions) and keyword
    columnar routes x any periodic key p = 1..12, STD/KRYPTOS, Vig/Beau/Var.
T = identity, the 92 fixed maps (gutenberg_rk/maps_92_full.tsv), the K3-type double rotations of H43, and keyword
    columnar transpositions (both directions).

Usage: python run_experiment.py [controls]
Writes results.json (K4) or controls.json (planted positives and shuffled-K4 negatives).
"""

from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT  # noqa: E402

STD = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KA = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
N = 97
CRIB_POS = np.array(sorted(CRIB_CHARS), dtype=np.int64)
CRIB_PT = "".join(CRIB_CHARS[int(i)] for i in CRIB_POS)
KEYWORDS = ["WEBSTER", "WILLIAMWEBSTER", "WW", "YESWONDERFULTHINGS", "WONDERFULTHINGS", "EQUAL", "LAYERTWO",
            "IQLUSION", "UNDERGRUUND", "DESPARATLY", "CANDLE", "BREACH", "UPPERLEFTHANDCORNER", "LANGLEY",
            "INVISIBLE", "MAGNETICFIELD", "KRYPTOS", "PALIMPSEST", "ABSCISSA"]
MODES = {"vig": (1, 1), "beau": (-1, 1), "var": (1, -1)}  # c = s*p + a*k


def keyed(word: str) -> str:
    seen = []
    for ch in word + STD:
        if ch not in seen:
            seen.append(ch)
    return "".join(seen)


ALPHABETS = {"STD": STD, "KA": KA, **{f"kw:{w}": keyed(w) for w in KEYWORDS}}


# ---------------------------------------------------------------- transpositions
# Each entry: (label, c_pos, k_variants) where c_pos[i] is the ciphertext position of plaintext position i (-1 = none)
# and k_variants maps a name to the key-index array (plaintext or ciphertext position).

def columnar_read_order(word: str) -> list[int]:
    w = len(word)
    ranks = sorted(range(w), key=lambda j: (word[j], j))
    return [r * w + c for c in ranks for r in range(math.ceil(N / w)) if r * w + c < N]


def diag_orders(size: int, fill: str) -> dict[str, list[int]]:
    if fill == "row":
        rows, cols = math.ceil(N / size), size
        cell = lambda r, c: r * cols + c if r * cols + c < N else None  # noqa: E731
    else:
        rows, cols = size, math.ceil(N / size)
        cell = lambda r, c: c * rows + r if c * rows + r < N else None  # noqa: E731
    out = {}
    for name in ("dl", "ur", "zig_dl", "zig_ur"):
        order = []
        for d in range(rows + cols - 1):
            rs = list(range(max(0, d - cols + 1), min(rows, d + 1)))
            down = name == "dl" or (name == "zig_dl" and d % 2 == 0) or (name == "zig_ur" and d % 2 == 1)
            for r in (rs if down else rs[::-1]):
                v = cell(r, d - r)
                if v is not None:
                    order.append(v)
        assert sorted(order) == list(range(N))
        out[name] = order
    return out


def from_order(order: list[int]) -> tuple[np.ndarray, np.ndarray]:
    """Reading order (C[j] = P[order[j]]) -> c_pos for that direction and for the inverse direction."""
    fwd = np.empty(N, dtype=np.int64)
    fwd[np.array(order)] = np.arange(N)
    return fwd, np.array(order, dtype=np.int64)


def with_k(label: str, c_pos: np.ndarray) -> tuple[str, np.ndarray, dict[str, np.ndarray]]:
    return label, c_pos, {"k=pt": np.arange(N), "k=ct": c_pos}


def transpositions() -> list[tuple[str, np.ndarray, dict[str, np.ndarray]]]:
    out = [("identity", np.arange(N), {"k=pt": np.arange(N)})]
    for line in (ROOT / "experiments" / "gutenberg_rk" / "maps_92_full.tsv").read_text().splitlines():
        if line.startswith("#") or line.startswith("id"):
            continue
        mid, label, c, k = line.split("\t")
        out.append((f"map{mid}:{label}", np.array([int(x) for x in c.split(",")]),
                    {"k=map": np.array([int(x) for x in k.split(",")])}))
    for kw in KEYWORDS:
        if len(kw) < 2:
            continue
        fwd, inv = from_order(columnar_read_order(kw))
        out.append(with_k(f"col:{kw}:fwd", fwd))
        out.append(with_k(f"col:{kw}:inv", inv))
    import h43_k123_lineage_compass as h43  # noqa: E402
    maps, labels, _ = h43.build_double_rot_mappings()
    for m, lab in zip(maps, labels):
        c_pos = m.astype(np.int64)  # intermediate position i <- K4 index (H43 convention)
        out.append((f"k3rot:{lab}", c_pos, {"k=pt": np.arange(N), "k=ct": c_pos}))
    return out


def diag_transpositions() -> list[tuple[str, np.ndarray, dict[str, np.ndarray]]]:
    out = []
    for size in range(2, 49):
        for fill in ("row", "col"):
            for name, order in diag_orders(size, fill).items():
                fwd, inv = from_order(order)
                out.append(with_k(f"diag:{fill}{size}:{name}:fwd", fwd))
                out.append(with_k(f"diag:{fill}{size}:{name}:inv", inv))
    for kw in KEYWORDS:
        fwd, inv = from_order(columnar_read_order(kw))
        out.append(with_k(f"col:{kw}:fwd", fwd))
        out.append(with_k(f"col:{kw}:inv", inv))
    return out


# ---------------------------------------------------------------- checks

def crib_arrays(ct: str, alph: str, c_pos: np.ndarray):
    idx = {ch: i for i, ch in enumerate(alph)}
    cp = c_pos[CRIB_POS]
    valid = cp >= 0
    c = np.array([idx[ct[j]] if j >= 0 else 0 for j in cp])
    p = np.array([idx[ch] for ch in CRIB_PT])
    return c, p, valid


def run_r1(ct: str, trans) -> dict:
    pal = {a: np.array([ALPHABETS[a].index(ch) for ch in "PALIMPSEST"]) for a in ("KA", "STD")}
    absc = {a: np.array([ALPHABETS[a].index(ch) for ch in "ABSCISSA"]) for a in ("KA", "STD")}
    o1 = np.arange(10)[:, None]
    o2 = np.arange(8)[:, None]
    configs, best, hits = 0, 0, []
    for label, c_pos, kv in trans:
        for a_name in ("KA", "STD"):
            c, p, valid = crib_arrays(ct, ALPHABETS[a_name], c_pos)
            if not valid.all():
                continue
            for n1, i1 in kv.items():
                for n2, i2 in kv.items():
                    k1 = pal[a_name][(i1[CRIB_POS][None, :] + o1) % 10]  # (10, 24)
                    k2 = absc[a_name][(i2[CRIB_POS][None, :] + o2) % 8]  # (8, 24)
                    for s in (1, -1):
                        lhs = (c - s * p) % 26
                        for a in (1, -1):
                            for b in (1, -1):
                                rhs = (a * k1[:, None, :] + b * k2[None, :, :]) % 26  # (10, 8, 24)
                                score = (rhs == lhs).sum(axis=2)
                                configs += 80
                                m = int(score.max())
                                best = max(best, m)
                                if m == 24:
                                    for x, y in zip(*np.nonzero(score == 24)):
                                        hits.append({"trans": label, "alph": a_name, "k1": n1, "k2": n2, "s": s,
                                                     "a": a, "b": b, "o1": int(x), "o2": int(y)})
    return {"configs": configs, "best": best, "hits": hits}


def run_r2(ct: str, trans) -> dict:
    configs, best, hits = 0, 0, []
    for label, c_pos, kv in trans:
        for a_name, alph in ALPHABETS.items():
            c, p, valid = crib_arrays(ct, alph, c_pos)
            if not valid.all():
                continue
            for kw in KEYWORDS:
                key = np.array([alph.index(ch) for ch in kw])
                L = len(kw)
                offs = np.arange(L)[:, None]
                for kn, ki in kv.items():
                    k = key[(ki[CRIB_POS][None, :] + offs) % L]  # (L, 24)
                    for mode, (s, a) in MODES.items():
                        score = ((s * p + a * k) % 26 == c).sum(axis=1)
                        configs += L
                        m = int(score.max())
                        best = max(best, m)
                        if m == 24:
                            for o in np.nonzero(score == 24)[0]:
                                hits.append({"trans": label, "alph": a_name, "key": kw, "k": kn, "mode": mode,
                                             "offset": int(o)})
    return {"configs": configs, "best": best, "hits": hits}


def run_r3(ct: str, trans) -> dict:
    configs, hits = 0, []
    for label, c_pos, kv in trans:
        for a_name in ("STD", "KA"):
            c, p, _ = crib_arrays(ct, ALPHABETS[a_name], c_pos)
            for kn, ki in kv.items():
                kidx = ki[CRIB_POS]
                for mode, (s, a) in MODES.items():
                    v = ((c - s * p) * a) % 26  # key value at each crib
                    for per in range(1, 13):
                        configs += 1
                        r = kidx % per
                        ok = all(len(set(v[r == x].tolist())) <= 1 for x in range(per))
                        if ok:
                            hits.append({"trans": label, "alph": a_name, "k": kn, "mode": mode, "p": per})
    return {"configs": configs, "hits": hits}


def run_all(ct: str, trans, dtrans) -> dict:
    return {"R1": run_r1(ct, trans), "R2": run_r2(ct, trans), "R3": run_r3(ct, dtrans)}


# ---------------------------------------------------------------- controls

def plant(rng: random.Random, family: str, trans, dtrans) -> tuple[str, dict]:
    """Ciphertext whose 24 crib letters follow a random configuration of the family; other letters random."""
    ct = [rng.choice(STD) for _ in range(N)]
    if family == "R3":
        label, c_pos, kv = rng.choice(dtrans)
        a_name, mode, per = rng.choice(["STD", "KA"]), rng.choice(list(MODES)), rng.randint(1, 12)
        kn = rng.choice(list(kv))
        key = [rng.randrange(26) for _ in range(per)]
        kfun = lambda i: key[int(kv[kn][i]) % per]  # noqa: E731
        s, a = MODES[mode]
        truth = {"trans": label, "alph": a_name, "k": kn, "mode": mode, "p": per}
    else:
        while True:
            label, c_pos, kv = rng.choice(trans)
            if (c_pos[CRIB_POS] >= 0).all():
                break
        if family == "R1":
            a_name = rng.choice(["KA", "STD"])
            alph = ALPHABETS[a_name]
            n1, n2 = rng.choice(list(kv)), rng.choice(list(kv))
            s, sa, sb = rng.choice([1, -1]), rng.choice([1, -1]), rng.choice([1, -1])
            o1, o2 = rng.randrange(10), rng.randrange(8)
            kfun = lambda i, sa=sa, sb=sb: (sa * alph.index("PALIMPSEST"[(int(kv[n1][i]) + o1) % 10])  # noqa: E731
                                            + sb * alph.index("ABSCISSA"[(int(kv[n2][i]) + o2) % 8]))
            a = 1
            truth = {"trans": label, "alph": a_name, "k1": n1, "k2": n2, "s": s, "o1": o1, "o2": o2}
        else:
            a_name = rng.choice(list(ALPHABETS))
            alph = ALPHABETS[a_name]
            kw, kn, mode = rng.choice(KEYWORDS), rng.choice(list(kv)), rng.choice(list(MODES))
            off = rng.randrange(len(kw))
            s, a = MODES[mode]
            kfun = lambda i: alph.index(kw[(int(kv[kn][i]) + off) % len(kw)])  # noqa: E731
            truth = {"trans": label, "alph": a_name, "key": kw, "k": kn, "mode": mode, "offset": off}
    alph = ALPHABETS[a_name]
    for i in CRIB_POS:
        ct[int(c_pos[i])] = alph[(s * alph.index(CRIB_CHARS[int(i)]) + a * kfun(i)) % 26]
    return "".join(ct), truth


def found(res: dict, truth: dict) -> bool:
    return any(all(h.get(k) == v for k, v in truth.items() if k in h) for h in res["hits"])


def main() -> None:
    t0 = time.time()
    trans, dtrans = transpositions(), diag_transpositions()
    print(f"transpositions {len(trans)}, diagonal/columnar routes {len(dtrans)}", flush=True)
    if len(sys.argv) > 1 and sys.argv[1] == "controls":
        rng = random.Random(20261210)
        pos = []
        for fam, runner in (("R1", run_r1), ("R2", run_r2), ("R3", run_r3)):
            for _ in range(5):
                ct, truth = plant(rng, fam, trans, dtrans)
                res = runner(ct, dtrans if fam == "R3" else trans)
                pos.append({"family": fam, "truth": truth, "recovered": found(res, truth), "hits": len(res["hits"])})
                print(pos[-1], flush=True)
        neg = []
        for sd in range(3):
            c = list(K4_CIPHERTEXT)
            random.Random(7000 + sd).shuffle(c)
            ct = "".join(c)
            res = run_all(ct, trans, dtrans)
            neg.append({"ct": ct, **{f: {"hits": len(r["hits"]), "best": r.get("best")} for f, r in res.items()}})
            print(neg[-1], flush=True)
        out = {"positive": pos, "positive_passed": sum(p["recovered"] for p in pos), "negative": neg}
        (HERE / "controls.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    else:
        res = run_all(K4_CIPHERTEXT, trans, dtrans)
        res["counts"] = {"transpositions": len(trans), "routes_R3": len(dtrans), "seconds": round(time.time() - t0, 1)}
        (HERE / "results.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
        print({f: {k: (len(v) if k == "hits" else v) for k, v in r.items()} for f, r in res.items() if f != "counts"},
              res["counts"])


if __name__ == "__main__":
    main()
