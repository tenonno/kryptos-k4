"""Literary & Paper-and-Pencil Techniques Lab — Round 5 (Exp 21–25).

Tests 5 more distinct structural, musical, cryptographic-history, and fractionation ideas:

  Exp 21: Origami / Paper-Folding Grid Transpositions (quadrant swaps across all 24
          4-quadrant permutations, horizontal/vertical flips, diagonal transpose) x Sub
  Exp 22: Double Rail-Fence (r1 x r2) & Helical Scytale (skewed-pitch cylinder) x Sub
  Exp 23: Polyrhythmic Two-Keyword Canon Keys (sum/diff of two coprime/long Sanborn
          keywords, effective periods 30..150+ beyond short-period bounds) x Trans
  Exp 24: Sliding Fractionation (2x13, 3x3x3, and 5x5+1 coordinate decomposition
          where one coordinate plane slides by lag s=1..96 relative to the other)
  Exp 25: Wheatstone 27/26-Gear Paper Disk Cipher (classic 19th-century non-periodic
          two-ring mechanical/paper cipher across 25+ keyword inner disks & offsets)
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
E_MASK = CRIB_POS < 40
B_MASK = CRIB_POS >= 40

ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


def eval_perm_periodic(perm: list[int], periods: range, order: str = "both") -> dict:
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}
    pos_ct = np.array(perm, dtype=np.int32)
    crib_ct_pos = pos_ct[CRIB_POS]
    eval_count = 0

    key_pos_options = []
    if order in ("trans_sub", "both"):
        key_pos_options.append(("T->S", crib_ct_pos))
    if order in ("sub_trans", "both"):
        key_pos_options.append(("S->T", CRIB_POS))

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_at_crib = ct_all[crib_ct_pos]
        pt_at_crib = PT_CRIB_NUM[alpha_name]
        for mode in MODES:
            req_k = (ct_at_crib - pt_at_crib) % 26 if mode == "vig" else ((ct_at_crib + pt_at_crib) % 26 if mode == "beau" else (pt_at_crib - ct_at_crib) % 26)
            for tag, kpos_crib in key_pos_options:
                for p in periods:
                    eval_count += 1
                    residues = kpos_crib % p
                    total_match = 0
                    key = np.zeros(p, dtype=np.int16)
                    for r in range(p):
                        mask = residues == r
                        if np.any(mask):
                            bc = np.bincount(req_k[mask], minlength=26)
                            kv = int(np.argmax(bc))
                            key[r] = kv
                            total_match += int(bc[kv])
                    if total_match >= best["matches"]:
                        cv_key = np.full(p, -1, dtype=np.int16)
                        for r in range(p):
                            m_e = (residues == r) & E_MASK
                            if np.any(m_e):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[m_e], minlength=26)))
                        cv_hits = sum(
                            1 for idx_c in range(24)
                            if B_MASK[idx_c] and cv_key[residues[idx_c]] == req_k[idx_c]
                        )
                        if (total_match, cv_hits) > (best["matches"], best["cv"]):
                            if tag == "T->S":
                                mid = decrypt_array(ct_all, key, mode)
                                pt_arr = mid[pos_ct]
                            else:
                                ks = key[np.arange(N) % p]
                                ct_re = ct_all[pos_ct]
                                pt_arr = (ct_re - ks) % 26 if mode == "vig" else ((ks - ct_re) % 26 if mode == "beau" else (ct_re + ks) % 26)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": total_match,
                                "cv": cv_hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "ll": round(monogram_log_likelihood(pt_str), 4),
                                "meta": f"{alpha_name}/{mode}/{tag}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }
    best["evals"] = eval_count
    return best


# ---------------------------------------------------------------------------
# Exp 21: Origami / Paper-Folding Grid Transpositions (Quadrants & Flips)
# ---------------------------------------------------------------------------

def run_exp21() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    perms: list[tuple[str, list[int]]] = []
    grids = [(10, 10), (7, 14), (14, 7), (9, 11), (11, 9), (8, 13), (13, 8), (4, 25), (6, 17)]

    for rows, cols in grids:
        g = [[-1] * cols for _ in range(rows)]
        for i in range(N):
            g[i // cols][i % cols] = i

        # Basic flips & diagonal transposes
        flips = [
            ("flipH", [list(reversed(row)) for row in g]),
            ("flipV", list(reversed(g))),
            ("flipHV", [list(reversed(row)) for row in reversed(g)]),
            ("diagT", [[g[r][c] for r in range(rows)] for c in range(cols)]),
            ("antiDiagT", [[g[rows - 1 - r][cols - 1 - c] for r in range(rows)] for c in range(cols)]),
        ]
        for fname, fg in flips:
            p = [cell for row in fg for cell in row if cell != -1]
            perms.append((f"{rows}x{cols}_{fname}", p))
            perms.append((f"{rows}x{cols}_{fname}_inv", invert_perm(p)))

        # 4-Quadrant paper-fold swaps (all 24 permutations of the 4 quadrants)
        mr, mc = rows // 2, cols // 2
        quads = [
            [row[:mc] for row in g[:mr]],   # Q0: top-left
            [row[mc:] for row in g[:mr]],   # Q1: top-right
            [row[:mc] for row in g[mr:]],   # Q2: bottom-left
            [row[mc:] for row in g[mr:]],   # Q3: bottom-right
        ]
        for qord in itertools.permutations(range(4)):
            if qord == (0, 1, 2, 3):
                continue
            p = [cell for qi in qord for row in quads[qi] for cell in row if cell != -1]
            perms.append((f"{rows}x{cols}_Q{''.join(map(str, qord))}", p))

    seen = set()
    uniq = []
    for name, p in perms:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq.append((name, p))

    for name, p in uniq:
        res = eval_perm_periodic(p, range(1, 12), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best["matches"], best["cv"], best["ioc"]):
            best = {**res, "fold": name}

    return {
        "name": "Exp 21: Origami / Paper-Folding (Quadrant Swaps & Flips) x Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_folds": len(uniq),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 22: Double Rail-Fence & Helical Scytale Cylinder x Periodic Sub
# ---------------------------------------------------------------------------

def rail_fence_perm(n: int, rails: int, offset: int = 0) -> list[int]:
    buckets: list[list[int]] = [[] for _ in range(rails)]
    cycle = 2 * (rails - 1)
    for i in range(n):
        pos = (i + offset) % cycle
        r = pos if pos < rails else cycle - pos
        buckets[r].append(i)
    return [i for b in buckets for i in b]


def run_exp22() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    perms: list[tuple[str, list[int]]] = []

    # 22A: Double Rail-Fence (r1 in 2..9, r2 in 2..9, plus offset on first rail)
    for r1 in range(2, 10):
        p1 = rail_fence_perm(N, r1, 0)
        for r2 in range(2, 10):
            p2 = rail_fence_perm(N, r2, 0)
            comp = [p1[i] for i in p2]
            perms.append((f"dbl_rail_{r1}x{r2}", comp))
            perms.append((f"dbl_rail_{r1}x{r2}_inv", invert_perm(comp)))

    # 22B: Helical Scytale (write on cylinder of circumference C with skew pitch s per turn)
    for C in range(3, 25):
        rows = (N + C - 1) // C
        for skew in range(1, min(C, 6)):
            out: list[int] = []
            for start_c in range(C):
                for r in range(rows):
                    c = (start_c + r * skew) % C
                    idx = r * C + c
                    if idx < N:
                        out.append(idx)
            perms.append((f"scytale_C{C}_skew{skew}", out))
            perms.append((f"scytale_C{C}_skew{skew}_inv", invert_perm(out)))

    seen = set()
    uniq = []
    for name, p in perms:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq.append((name, p))

    for name, p in uniq:
        res = eval_perm_periodic(p, range(1, 12), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best["matches"], best["cv"], best["ioc"]):
            best = {**res, "route": name}

    return {
        "name": "Exp 22: Double Rail-Fence & Helical Scytale Cylinder x Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_routes": len(uniq),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 23: Polyrhythmic Two-Keyword Canon Keys (Effective Periods 30..150+)
# ---------------------------------------------------------------------------

def run_exp23() -> dict:
    """Sum or difference of two Sanborn/Berlin keywords of different lengths (e.g.
    PALIMPSEST (10) + ABSCISSA (8) -> lcm 40; KRYPTOS (7) + WELTZEITUHR (11) -> lcm 77),
    giving a fully non-repeating key over 97 chars using only two simple paper keywords.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}

    words = [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
        "WELTZEITUHR", "ALEXANDERPLATZ", "EASTNORTHEAST", "POINT", "COMPASS",
        "SHADOW", "LIGHT", "IQLUSION", "LAYERTWO", "LODESTONE", "ANTIPODES",
        "SANBORN", "SCHEIDT", "CARTER", "MAUERFALL", "OSTNORDOST",
    ]
    i_arr = np.arange(N, dtype=np.int32)

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]

        w_full = [
            (w, np.array([amap[w[i % len(w)]] for i in range(N)], dtype=np.int16))
            for w in words
        ]
        # All pairs (w1, w2) with w1 != w2, combined by + or - (mod 26), plus all 26 constant shifts
        for idx1, (n1, a1) in enumerate(w_full):
            c1 = a1[CRIB_POS]
            for idx2 in range(idx1 + 1, len(w_full)):
                n2, a2 = w_full[idx2]
                c2 = a2[CRIB_POS]
                for op_name, kc, kfull in [
                    ("plus", (c1 + c2) % 26, (a1 + a2) % 26),
                    ("minus", (c1 - c2) % 26, (a1 - a2) % 26),
                    ("rminus", (c2 - c1) % 26, (a2 - a1) % 26),
                ]:
                    for mode in MODES:
                        total_evals += 26
                        if mode == "vig":
                            diffs = (ct_c - pt_c - kc) % 26
                        elif mode == "beau":
                            diffs = (ct_c + pt_c - kc) % 26
                        else:
                            diffs = (pt_c - ct_c - kc) % 26
                        bc = np.bincount(diffs, minlength=26)
                        sh = int(np.argmax(bc))
                        hits = int(bc[sh])
                        if hits > best["matches"]:
                            ks = (kfull + sh) % 26
                            pt_arr = decrypt_array(ct_all, ks, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "ll": round(monogram_log_likelihood(pt_str), 4),
                                "meta": f"{alpha_name}/{mode}/{n1}_{op_name}_{n2}/sh={sh}",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 23: Polyrhythmic Two-Keyword Canon Keys (231 Pairs x 3 Ops x 26 Shifts)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 24: Sliding Fractionation (2x13, 5x5+1, 3x3x3 Coordinate-Plane Slide)
# ---------------------------------------------------------------------------

def run_exp24() -> dict:
    """Paper-and-pencil sliding fractionation:
    Decompose each letter into (row, col) on a 2x13 or 13x2 or 5x5(+1) grid,
    slide ONE coordinate plane cyclically by `lag` (1..96) relative to the other,
    then recombine into letters (optionally after/before a Caesar/Vigenere shift).
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    keyed_list = [
        ("STD", STD_ALPHABET),
        ("KRY", KRYPTOS_ALPHABET),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
        ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
        ("WELTZEITUHR", make_keyed_alphabet("WELTZEITUHR")),
        ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
    ]

    for aname, alpha in keyed_list:
        amap = {ch: i for i, ch in enumerate(alpha)}
        ct_all = np.array([amap[c] for c in K4_CIPHERTEXT], dtype=np.int16)
        pt_c = np.array([amap[c] for c in CRIB_LIST], dtype=np.int16)

        # Model A: 2x13 and 13x2 sliding fractionation (row in 0..R-1, col in 0..C-1)
        for R, C in ((2, 13), (13, 2)):
            ct_r = ct_all // C
            ct_c = ct_all % C
            for lag in range(1, N):
                # Slide row plane by +lag (and also test XOR/flip on row plane)
                slid_r = np.roll(ct_r, lag)
                for flip_r in (0, 1):
                    r_use = (slid_r + flip_r) % R if R == 2 else slid_r
                    recomb = r_use * C + ct_c
                    # Test with all 26 Caesar shifts & Vig/Beau/VBeau against cribs
                    rc_c = recomb[CRIB_POS]
                    for mode in MODES:
                        total_evals += 26
                        diffs = (rc_c - pt_c) % 26 if mode == "vig" else ((rc_c + pt_c) % 26 if mode == "beau" else (pt_c - rc_c) % 26)
                        bc = np.bincount(diffs, minlength=26)
                        sh = int(np.argmax(bc))
                        hits = int(bc[sh])
                        if hits > best["matches"]:
                            pt_arr = decrypt_array(recomb, np.array([sh], dtype=np.int16), mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"slide_{R}x{C}/{aname}/lag={lag}/flip={flip_r}/{mode}/sh={sh}",
                                "sample": pt_str,
                            }

        # Model B: 3x3x3 (27-symbol) 3-plane sliding fractionation (lag1, lag2 in 0..12)
        c0 = ct_all // 9
        c1 = (ct_all // 3) % 3
        c2 = ct_all % 3
        for l1 in range(1, 15):
            s1 = np.roll(c1, l1)
            for l2 in range(1, 15):
                s2 = np.roll(c2, l2)
                recomb = (c0 * 9 + s1 * 3 + s2) % 26
                rc_c = recomb[CRIB_POS]
                total_evals += 26
                diffs = (rc_c - pt_c) % 26
                bc = np.bincount(diffs, minlength=26)
                sh = int(np.argmax(bc))
                hits = int(bc[sh])
                if hits > best["matches"]:
                    pt_arr = (recomb - sh) % 26
                    pt_str = "".join(alpha[v] for v in pt_arr)
                    best = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"slide_3x3x3/{aname}/l1={l1}/l2={l2}/sh={sh}",
                        "sample": pt_str,
                    }

    return {
        "name": "Exp 24: Sliding Fractionation (2x13 / 13x2 / 3x3x3 Plane Slides)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 25: Wheatstone 27/26-Gear Paper Disk Cipher
# ---------------------------------------------------------------------------

def wheatstone_decrypt(ciphertext: str, outer27: str, inner26: str, init_outer_pos: int = 0, init_inner_pos: int = 0) -> str:
    """Decrypt Wheatstone cipher (outer 27-char ring with '+' space, inner 26-char ring).
    During encryption, moving the outer pointer clockwise from prev_outer to pt_char takes `step`
    clicks (1..27); the inner pointer advances by the same `step` mod 26 to emit ct_char.
    During decryption, from prev_inner to ct_char takes `step` clicks (1..26); outer advances `step` mod 27.
    """
    in_map = {ch: i for i, ch in enumerate(inner26)}
    o_pos = init_outer_pos % 27
    i_pos = init_inner_pos % 26
    out: list[str] = []
    for ch in ciphertext:
        target_i = in_map[ch]
        step = (target_i - i_pos) % 26
        if step == 0:
            step = 26
        i_pos = target_i
        o_pos = (o_pos + step) % 27
        out.append(outer27[o_pos])
    return "".join(out)


def run_exp25() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    outer_rings = [
        ("STD+", "+" + STD_ALPHABET),
        ("STD_end+", STD_ALPHABET + "+"),
        ("KRY+", "+" + KRYPTOS_ALPHABET),
        ("KRY_end+", KRYPTOS_ALPHABET + "+"),
    ]
    inner_seeds = [
        "", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
        "WELTZEITUHR", "ALEXANDERPLATZ", "EASTNORTHEAST", "POINT", "COMPASS",
        "SHADOW", "LIGHT", "IQLUSION", "LAYERTWO", "LODESTONE", "ANTIPODES",
        "SANBORN", "SCHEIDT", "CARTER", "MAUERFALL", "OSTNORDOST", "WHEATSTONE", "ENIGMA",
    ]
    inner_rings = [(s or "STD", make_keyed_alphabet(s) if s else STD_ALPHABET) for s in inner_seeds]
    inner_rings.extend([(f"{n}_rev", a[::-1]) for n, a in inner_rings[:10]])

    for oname, o27 in outer_rings:
        for iname, i26 in inner_rings:
            # Note: init_outer_pos only shifts every decoded char on the 27-ring? No, it shifts o_pos globally!
            # So we only need to test init_inner_pos (0..25) and init_outer_pos (0..26) — super fast!
            # Actually init_outer_pos is purely additive mod 27 to every output index!
            in_map = {ch: i for i, ch in enumerate(i26)}
            ct_idx = [in_map[c] for c in K4_CIPHERTEXT]
            for i0 in range(26):
                # Compute cumulative outer offsets (mod 27)
                o_offs = []
                i_pos = i0
                acc = 0
                for target_i in ct_idx:
                    step = (target_i - i_pos) % 26
                    if step == 0:
                        step = 26
                    i_pos = target_i
                    acc = (acc + step) % 27
                    o_offs.append(acc)
                o_offs_arr = np.array(o_offs, dtype=np.int16)
                for o0 in range(27):
                    total_evals += 1
                    # Fast crib check
                    hits = 0
                    for idx_c, pos in enumerate(CRIB_POS):
                        if o27[(o0 + int(o_offs_arr[pos])) % 27] == CRIB_LIST[idx_c]:
                            hits += 1
                    if hits > best["matches"]:
                        pt_str = "".join(o27[(o0 + int(x)) % 27] for x in o_offs_arr)
                        alpha_only = pt_str.replace("+", "")
                        best = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(alpha_only), 5),
                            "meta": f"wheatstone/{oname}/{iname}/i0={i0}/o0={o0}",
                            "sample": pt_str,
                        }

    return {
        "name": "Exp 25: Wheatstone 27/26-Gear Paper Disk Cipher (140 Ring Pairs x 702 Starts)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp21, run_exp22, run_exp23, run_exp24, run_exp25):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 ROUND-5 EXPERIMENTS (EXP 21-25) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results5.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
