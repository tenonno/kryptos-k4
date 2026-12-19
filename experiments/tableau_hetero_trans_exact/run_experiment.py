"""Exact Verification of Sculpture Right-Tableau Heterogeneous Substitution
(Outer STD Header x Inner KRYPTOS Body: Quagmire I / II) combined with:
  - Part A1: Single ragged columnar transposition (w = 2..15 all w! orders, p = 2..12) + BC->ENE holdout (p = 2..4)
  - Part A2: AMSCO transposition (w = 3..14 all w! orders, p = 2..12)
  - Part A3: 20,860 transposition bank + all W = 7..32 row/col linear shear shifts (p = 2..12) + BC->ENE holdout (p = 2..4)
  - Part B:  1-character ciphertext error tolerance (sub/del/ins = 609 variants) x Columnar (w = 2..12) & AMSCO (w = 3..11)
  - Part C:  Heterogeneous PT/CT-Autokey (A_K in {STD, KRY}, 4 sign pairs = 128 settings per (w, L)) x Columnar (w = 2..14, L = 1..12)

Reads all constants from `k4/data.py`, builds Rust binary in OS temp directory (leaving zero build artifacts
in the repository), verifies 16 blind planted positive controls (with independent Python 97-char re-encryption)
and composition-preserving K4 shuffles, and writes `results.json`.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOLVER_DIR = HERE / "solver_rs"
TRANS_BANK_TSV = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"

sys.path.insert(0, str(ROOT))
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs  # noqa: E402

THREADS = 4
NODE_CAP = 300_000_000
SEED_PLANTED = 2026120831
SEED_SHUFFLE = 2026120832

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}


# ============================================================================
# Independent Pure-Python Cipher Reference Implementations
# ============================================================================

def py_build_columns(length: int, w: int, trans: str, start: int = 0, seq: bool = False) -> list[list[int]]:
    cols: list[list[int]] = [[] for _ in range(w)]
    if trans == "col":
        for g in range(length):
            cols[g % w].append(g)
        return cols
    pos = 0
    cell = 0
    row = 0
    while pos < length:
        for c in range(w):
            if pos >= length:
                break
            parity = (cell % 2) if seq else ((row + c) % 2)
            cap = start if parity == 0 else (3 - start)
            take = min(cap, length - pos)
            for _ in range(take):
                cols[c].append(pos)
                pos += 1
            cell += 1
        row += 1
    return cols


def py_pt2ct_from_cols(cols: list[list[int]], length: int, col_order: list[int], inv: bool) -> list[int]:
    pt2ct = [0] * length
    off = 0
    for c in col_order:
        col = cols[c]
        for r, g in enumerate(col):
            s = off + r
            if not inv:
                pt2ct[g] = s
            else:
                pt2ct[s] = g
        off += len(col)
    assert off == length and sorted(pt2ct) == list(range(length))
    return pt2ct


def py_encrypt_hetero_periodic(
    pt: str,
    pt2ct: list[int],
    key: list[int],
    q2: bool,
    beau: bool,
    trans_sub: bool,
) -> str:
    n = len(pt)
    p = len(key)
    p_map = STD_MAP if q2 else KRY_MAP
    c_alph = KRYPTOS_ALPHABET if q2 else STD_ALPHABET

    def sub_one(ch: str, kv: int) -> str:
        pi = p_map[ch]
        ci = (kv - pi) % 26 if beau else (pi + kv) % 26
        return c_alph[ci]

    ct = [""] * n
    if not trans_sub:
        for i in range(n):
            ct[pt2ct[i]] = sub_one(pt[i], key[i % p])
    else:
        mid = [""] * n
        for i in range(n):
            mid[pt2ct[i]] = pt[i]
        for j in range(n):
            ct[j] = sub_one(mid[j], key[j % p])
    return "".join(ct)


def py_decrypt_hetero_periodic(
    ct: str,
    pt2ct: list[int],
    key: list[int],
    q2: bool,
    beau: bool,
    trans_sub: bool,
) -> str:
    n = len(ct)
    p = len(key)
    c_map = KRY_MAP if q2 else STD_MAP
    p_alph = STD_ALPHABET if q2 else KRYPTOS_ALPHABET
    eff_key = [0 if kv < 0 else kv for kv in key]

    def dec_one(ch: str, kv: int) -> str:
        ci = c_map[ch]
        pi = (kv - ci) % 26 if beau else (ci - kv) % 26
        return p_alph[pi]

    pt = [""] * n
    for i in range(n):
        j = pt2ct[i]
        kv = eff_key[j % p] if trans_sub else eff_key[i % p]
        pt[i] = dec_one(ct[j], kv)
    return "".join(pt)


def py_encrypt_hetero_autokey(
    pt: str,
    pt2ct: list[int],
    primer: list[int],
    q2: bool,
    ak_kry: bool,
    sp: int,
    sk: int,
    ct_ak: bool,
    sub_on_ct: bool,
) -> str:
    n = len(pt)
    lag = len(primer)
    p_map = STD_MAP if q2 else KRY_MAP
    c_alph = KRYPTOS_ALPHABET if q2 else STD_ALPHABET
    k_map = KRY_MAP if ak_kry else STD_MAP

    if not sub_on_ct:
        mid = [""] * n
        for i in range(n):
            if i < lag:
                ci = (sp * p_map[pt[i]] + primer[i]) % 26
            else:
                f_ch = mid[i - lag] if ct_ak else pt[i - lag]
                ci = (sp * p_map[pt[i]] + sk * k_map[f_ch]) % 26
            mid[i] = c_alph[ci]
        ct = [""] * n
        for i in range(n):
            ct[pt2ct[i]] = mid[i]
        return "".join(ct)
    else:
        mid = [""] * n
        for i in range(n):
            mid[pt2ct[i]] = pt[i]
        ct = [""] * n
        for j in range(n):
            if j < lag:
                ci = (sp * p_map[mid[j]] + primer[j]) % 26
            else:
                f_ch = ct[j - lag] if ct_ak else mid[j - lag]
                ci = (sp * p_map[mid[j]] + sk * k_map[f_ch]) % 26
            ct[j] = c_alph[ci]
        return "".join(ct)


def py_decrypt_hetero_autokey(
    ct: str,
    pt2ct: list[int],
    primer: list[int],
    q2: bool,
    ak_kry: bool,
    sp: int,
    sk: int,
    ct_ak: bool,
    sub_on_ct: bool,
) -> str:
    n = len(ct)
    lag = len(primer)
    c_map = KRY_MAP if q2 else STD_MAP
    p_alph = STD_ALPHABET if q2 else KRYPTOS_ALPHABET
    k_map = KRY_MAP if ak_kry else STD_MAP

    if not sub_on_ct:
        mid = [ct[pt2ct[i]] for i in range(n)]
        pt = [""] * n
        for i in range(n):
            if i < lag:
                pi = (sp * (c_map[mid[i]] - primer[i])) % 26
            else:
                f_ch = mid[i - lag] if ct_ak else pt[i - lag]
                pi = (sp * (c_map[mid[i]] - sk * k_map[f_ch])) % 26
            pt[i] = p_alph[pi]
        return "".join(pt)
    else:
        mid = [""] * n
        for j in range(n):
            if j < lag:
                pi = (sp * (c_map[ct[j]] - primer[j])) % 26
            else:
                f_ch = ct[j - lag] if ct_ak else mid[j - lag]
                pi = (sp * (c_map[ct[j]] - sk * k_map[f_ch])) % 26
            mid[j] = p_alph[pi]
        return "".join(mid[pt2ct[i]] for i in range(n))


# ============================================================================
# Build General Permutation Bank (20,860 bank + W = 7..32 linear shear shifts)
# ============================================================================

def build_combined_perm_bank() -> tuple[list[str], list[tuple[int, ...]], np.ndarray]:
    seen: set[tuple[int, ...]] = set()
    names: list[str] = []
    perms: list[tuple[int, ...]] = []

    def add_perm(name: str, perm: tuple[int, ...]) -> None:
        if perm not in seen:
            assert len(perm) == 97 and sorted(perm) == list(range(97))
            seen.add(perm)
            names.append(name)
            perms.append(perm)

    # 1. Load 20,860 deduplicated transposition bank
    for line in TRANS_BANK_TSV.read_text(encoding="utf-8").splitlines():
        nm, p_str = line.split("\t")
        perm = tuple(int(x) for x in p_str.split(","))
        add_perm(nm, perm)
    n_base_bank = len(perms)
    assert n_base_bank == 20860

    # 2. Add all W = 7..32 row and column linear shear shifts (plus inverses)
    for w in range(7, 33):
        n_rows = (97 + w - 1) // w
        rows = [list(range(r * w, min(97, (r + 1) * w))) for r in range(n_rows)]
        # Row linear shear: shift row r by (a*r + b) % len(row), then read by rows or by cols
        for a in range(w):
            for b in range(w):
                shifted = []
                for r, row in enumerate(rows):
                    rl = len(row)
                    sh = (a * r + b) % rl
                    shifted.append(row[sh:] + row[:sh])
                p_row = tuple(x for row in shifted for x in row)
                p_col = tuple(shifted[r][c] for c in range(w) for r in range(n_rows) if c < len(shifted[r]))
                for tag, p in ((f"shear_row_w{w}_{a}_{b}", p_row), (f"shear_rc_w{w}_{a}_{b}", p_col)):
                    add_perm(tag, p)
                    inv = [0] * 97
                    for j, src in enumerate(p):
                        inv[src] = j
                    add_perm(tag + "_inv", tuple(inv))

        # Column linear shear: shift col c by (a*c + b) % len(col)
        cols = [[r * w + c for r in range(n_rows) if r * w + c < 97] for c in range(w)]
        max_h = len(cols[0])
        for a in range(max_h):
            for b in range(max_h):
                scols = []
                for c, col in enumerate(cols):
                    cl = len(col)
                    sh = (a * c + b) % cl
                    scols.append(col[sh:] + col[:sh])
                p_cr = tuple(scols[c][r] for r in range(max_h) for c in range(w) if r < len(scols[c]))
                p_cc = tuple(x for col in scols for x in col)
                for tag, p in ((f"shear_col_w{w}_{a}_{b}", p_cr), (f"shear_cc_w{w}_{a}_{b}", p_cc)):
                    add_perm(tag, p)
                    inv = [0] * 97
                    for j, src in enumerate(p):
                        inv[src] = j
                    add_perm(tag + "_inv", tuple(inv))

    # Note: T(text)[j] = text[perm[j]] => pt2ct[perm[j]] = j, i.e., inv_perm[ipt] = ict = pt2ct[ipt]!
    inv_arr = np.empty((len(perms), 97), dtype=np.uint8)
    for idx, perm in enumerate(perms):
        for j, src in enumerate(perm):
            inv_arr[idx, src] = j

    return names, perms, inv_arr


def random_pt_with_cribs(rng: random.Random, length: int = 97, shifts: tuple[int, int] = (0, 0)) -> str:
    arr = [rng.choice(STD_ALPHABET) for _ in range(length)]
    for (start, word), sh in zip(sorted(CRIBS.items()), shifts):
        for o, ch in enumerate(word):
            arr[start + sh + o] = ch
    return "".join(arr)


def main() -> None:
    t0 = time.perf_counter()
    assert len(K4_CIPHERTEXT) == 97 and len(CRIB_CHARS) == 24

    print("=== [1/4] Building Combined Transposition + Linear-Shear Bank ===", flush=True)
    bank_names, bank_perms, inv_arr = build_combined_perm_bank()
    print(f"  Deduplicated bank size: {len(bank_names):,d} permutations", flush=True)

    rng = random.Random(SEED_PLANTED)

    # ------------------------------------------------------------------------
    # Build 16 Blind Planted Positive Controls across A1, A2, A3, B, C
    # ------------------------------------------------------------------------
    # A1: 3 columnar positives (w=14 p=10 Q2 Vig Sub->Trans fwd; w=11 p=8 Q1 Beau Trans->Sub inv; w=8 p=3 holdout)
    planted_a1 = []
    for idx, (w, p, q2, beau, tsub, inv) in enumerate([
        (14, 10, True, False, False, False),
        (11, 8, False, True, True, True),
        (8, 3, True, True, False, True),  # w=8, p=3 tests BC-only -> ENE 13/13 holdout!
    ]):
        col_ord = list(range(w))
        rng.shuffle(col_ord)
        key = [rng.randrange(26) for _ in range(p)]
        pt = random_pt_with_cribs(rng, 97)
        cols = py_build_columns(97, w, "col")
        pt2ct = py_pt2ct_from_cols(cols, 97, col_ord, inv)
        ct = py_encrypt_hetero_periodic(pt, pt2ct, key, q2, beau, tsub)
        assert py_decrypt_hetero_periodic(ct, pt2ct, key, q2, beau, tsub) == pt
        planted_a1.append({
            "label": f"pos_a1_{idx+1}", "w": w, "p": p, "q2": q2, "beau": beau,
            "trans_sub": tsub, "inv": inv, "col_order": col_ord, "key": key, "pt": pt, "ct": ct,
        })

    # A2: 2 AMSCO positives (w=11 p=10 chk2 Q2 Vig; w=10 p=8 seq1 Q1 Beau)
    planted_a2 = []
    for idx, (w, p, gstart, gseq, q2, beau, tsub, inv) in enumerate([
        (11, 10, 2, False, True, False, False, False),
        (10, 8, 1, True, False, True, True, True),
    ]):
        col_ord = list(range(w))
        rng.shuffle(col_ord)
        key = [rng.randrange(26) for _ in range(p)]
        pt = random_pt_with_cribs(rng, 97)
        cols = py_build_columns(97, w, "amsco", gstart, gseq)
        pt2ct = py_pt2ct_from_cols(cols, 97, col_ord, inv)
        ct = py_encrypt_hetero_periodic(pt, pt2ct, key, q2, beau, tsub)
        assert py_decrypt_hetero_periodic(ct, pt2ct, key, q2, beau, tsub) == pt
        planted_a2.append({
            "label": f"pos_a2_{idx+1}", "w": w, "p": p, "gstart": gstart, "gseq": gseq,
            "q2": q2, "beau": beau, "trans_sub": tsub, "inv": inv, "col_order": col_ord,
            "key": key, "pt": pt, "ct": ct,
        })

    # A3: 3 Bank+Shear positives (1 from 20,860 bank p=10, 1 from shear p=8, 1 from shear p=4 holdout)
    planted_a3 = []
    for idx, (ti, p, q2, beau, tsub) in enumerate([
        (rng.randrange(20860), 10, True, False, False),
        (20860 + rng.randrange(len(bank_names) - 20860), 8, False, True, True),
        (20860 + rng.randrange(len(bank_names) - 20860), 4, True, False, True),  # p=4 holdout!
    ]):
        key = [rng.randrange(26) for _ in range(p)]
        pt = random_pt_with_cribs(rng, 97)
        pt2ct = [int(x) for x in inv_arr[ti]]
        ct = py_encrypt_hetero_periodic(pt, pt2ct, key, q2, beau, tsub)
        assert py_decrypt_hetero_periodic(ct, pt2ct, key, q2, beau, tsub) == pt
        planted_a3.append({
            "label": f"pos_a3_{idx+1}", "trans_idx": ti, "trans_name": bank_names[ti],
            "p": p, "q2": q2, "beau": beau, "trans_sub": tsub, "key": key, "pt": pt, "ct": ct,
        })

    # B: 4 1-error positives (3 columnar: sub, del, ins at w=9..10, p=8..10; 1 AMSCO: del at w=8, p=8)
    planted_b = []
    # B1: sub (1 ciphertext char corrupted at crib position -> recovered by `sub`)
    w, p = 10, 10
    col_ord = list(range(w)); rng.shuffle(col_ord)
    key = [rng.randrange(26) for _ in range(p)]
    pt = random_pt_with_cribs(rng, 97)
    pt2ct = py_pt2ct_from_cols(py_build_columns(97, w, "col"), 97, col_ord, False)
    true_ct = py_encrypt_hetero_periodic(pt, pt2ct, key, True, False, False)
    corrupt_pos = pt2ct[25]
    bad_ch = "A" if true_ct[corrupt_pos] != "A" else "B"
    carved_ct = true_ct[:corrupt_pos] + bad_ch + true_ct[corrupt_pos + 1:]
    planted_b.append({"label": "pos_b_col_sub", "target": "col", "kind": "sub", "w": w, "p": p, "ct": carved_ct})

    # B2: del (originally 98 chars with shifts=(0,+1), 1 char deleted at index 40 -> 97 chars carved)
    w, p = 9, 8
    col_ord = list(range(w)); rng.shuffle(col_ord)
    key = [rng.randrange(26) for _ in range(p)]
    pt98 = random_pt_with_cribs(rng, 98, shifts=(0, 1))
    pt2ct98 = py_pt2ct_from_cols(py_build_columns(98, w, "col"), 98, col_ord, True)
    true_ct98 = py_encrypt_hetero_periodic(pt98, pt2ct98, key, True, True, True)
    carved_ct = true_ct98[:40] + true_ct98[41:]
    assert len(carved_ct) == 97
    planted_b.append({"label": "pos_b_col_del", "target": "col", "kind": "del", "w": w, "p": p, "ct": carved_ct})

    # B3: ins (originally 96 chars with shifts=(0,-1), 1 extra char inserted at index 50 -> 97 chars carved)
    w, p = 10, 8
    col_ord = list(range(w)); rng.shuffle(col_ord)
    key = [rng.randrange(26) for _ in range(p)]
    pt96 = random_pt_with_cribs(rng, 96, shifts=(0, -1))
    pt2ct96 = py_pt2ct_from_cols(py_build_columns(96, w, "col"), 96, col_ord, False)
    true_ct96 = py_encrypt_hetero_periodic(pt96, pt2ct96, key, False, False, True)
    carved_ct = true_ct96[:50] + "Q" + true_ct96[50:]
    assert len(carved_ct) == 97
    planted_b.append({"label": "pos_b_col_ins", "target": "col", "kind": "ins", "w": w, "p": p, "ct": carved_ct})

    # B4: AMSCO del (originally 98 chars, w=8, p=8, chk1, 1 char deleted at index 15 -> 97 chars)
    w, p = 8, 8
    col_ord = list(range(w)); rng.shuffle(col_ord)
    key = [rng.randrange(26) for _ in range(p)]
    pt98 = random_pt_with_cribs(rng, 98, shifts=(0, 1))
    pt2ct98 = py_pt2ct_from_cols(py_build_columns(98, w, "amsco", 1, False), 98, col_ord, False)
    true_ct98 = py_encrypt_hetero_periodic(pt98, pt2ct98, key, True, False, False)
    carved_ct = true_ct98[:15] + true_ct98[16:]
    assert len(carved_ct) == 97
    planted_b.append({"label": "pos_b_ams_del", "target": "amsco", "kind": "del", "w": w, "p": p, "ct": carved_ct})

    # C: 4 Heterogeneous Autokey positives (PT/CT x Sub->Trans / Trans->Sub x STD/KRY feedback)
    planted_c = []
    for idx, (w, lag, q2, ak_kry, sp, sk, ct_ak, sub_on_ct, is_inv) in enumerate([
        (11, 8, True, False, 1, 1, False, False, False),   # Q2 PT-AK (STD feedback) Sub->Trans fwd
        (12, 10, True, True, 1, -1, False, True, True),    # Q2 PT-AK (KRY feedback) Trans->Sub inv
        (13, 7, False, True, -1, 1, True, False, True),    # Q1 CT-AK (KRY feedback) Sub->Trans inv
        (10, 9, True, False, -1, -1, True, True, False),   # Q2 CT-AK (STD feedback) Trans->Sub fwd
    ]):
        col_ord = list(range(w)); rng.shuffle(col_ord)
        primer = [rng.randrange(26) for _ in range(lag)]
        pt = random_pt_with_cribs(rng, 97)
        pt2ct = py_pt2ct_from_cols(py_build_columns(97, w, "col"), 97, col_ord, is_inv)
        ct = py_encrypt_hetero_autokey(pt, pt2ct, primer, q2, ak_kry, sp, sk, ct_ak, sub_on_ct)
        assert py_decrypt_hetero_autokey(ct, pt2ct, primer, q2, ak_kry, sp, sk, ct_ak, sub_on_ct) == pt
        planted_c.append({
            "label": f"pos_c_{idx+1}", "w": w, "lag": lag, "q2": q2, "ak_kry": ak_kry,
            "sp": sp, "sk": sk, "ct_ak": ct_ak, "sub_on_ct": sub_on_ct, "is_inv": is_inv,
            "col_order": col_ord, "primer": primer, "pt": pt, "ct": ct,
        })

    # Composition-preserving K4 shuffles (5 shuffles; first 3 also run on expensive Part B)
    rng_s = np.random.default_rng(SEED_SHUFFLE)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(5)]

    # ------------------------------------------------------------------------
    # Compile Rust solver into OS Temp Directory (zero repo binary artifacts)
    # ------------------------------------------------------------------------
    with tempfile.TemporaryDirectory(prefix="k4_tab_hetero_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        target_dir = tmpdir / "target"
        print("\n=== [2/4] Building Rust Solver in OS Temp Directory ===", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "--target-dir", str(target_dir)],
            cwd=str(SOLVER_DIR),
            check=True,
        )
        exe = target_dir / "release" / ("tableau_hetero_solver.exe" if os.name == "nt" else "tableau_hetero_solver")
        bank_bin = tmpdir / "inv_perms.bin"
        task_txt = tmpdir / "tasks.txt"
        out_json = tmpdir / "raw_out.json"

        inv_arr.tofile(bank_bin)

        ene_str = ",".join(f"{21 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[21]))
        bc_str = ",".join(f"{63 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[63]))

        lines = [
            f"THREADS {THREADS}",
            f"CAP {NODE_CAP}",
            f"STD_ALPHA {STD_ALPHABET}",
            f"KRY_ALPHA {KRYPTOS_ALPHABET}",
            f"BANK_FILE {bank_bin}",
            f"ENE_CRIBS {ene_str}",
            f"BC_CRIBS {bc_str}",
            # Real K4 across all parts
            f"A1_CT K4 {K4_CIPHERTEXT} 15",
            f"A2_CT K4 {K4_CIPHERTEXT} 14",
            f"A3_CT K4 {K4_CIPHERTEXT}",
            f"B_COL_CT K4 {K4_CIPHERTEXT} 12",
            f"B_AMS_CT K4 {K4_CIPHERTEXT} 11",
            f"C_AK_CT K4 {K4_CIPHERTEXT} 14",
        ]

        # Planted positives (evaluated up to their respective widths/banks)
        for p_item in planted_a1:
            lines.append(f"A1_CT {p_item['label']} {p_item['ct']} {max(14, p_item['w'])}")
        for p_item in planted_a2:
            lines.append(f"A2_CT {p_item['label']} {p_item['ct']} {max(12, p_item['w'])}")
        for p_item in planted_a3:
            lines.append(f"A3_CT {p_item['label']} {p_item['ct']}")
        for p_item in planted_b:
            if p_item["target"] == "col":
                lines.append(f"B_COL_CT {p_item['label']} {p_item['ct']} 10")
            else:
                lines.append(f"B_AMS_CT {p_item['label']} {p_item['ct']} 9")
        for p_item in planted_c:
            lines.append(f"C_AK_CT {p_item['label']} {p_item['ct']} 14")

        # Negative controls (shuffles)
        for si, sh_ct in enumerate(shuffles):
            a1_w = 15 if si < 2 else 14
            lines.append(f"A1_CT shuf_{si+1} {sh_ct} {a1_w}")
            lines.append(f"A2_CT shuf_{si+1} {sh_ct} 14")
            lines.append(f"A3_CT shuf_{si+1} {sh_ct}")
            lines.append(f"C_AK_CT shuf_{si+1} {sh_ct} 14")
            if si < 2:
                lines.append(f"B_COL_CT shuf_{si+1} {sh_ct} 12")
                lines.append(f"B_AMS_CT shuf_{si+1} {sh_ct} 11")

        task_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print(f"\n=== [3/4] Running 4-Thread Exact Heterogeneous Tableau Solver ===", flush=True)
        subprocess.run([str(exe), str(task_txt), str(out_json)], check=True)
        raw = json.loads(out_json.read_text(encoding="utf-8"))

    # ------------------------------------------------------------------------
    # Verify All 16 Positive Controls + Independently Re-encrypt Witnesses
    # ------------------------------------------------------------------------
    print("\n=== [4/4] Independent Python Verification of All Controls & K4 Results ===", flush=True)
    assert raw["oracle_m5_128configs_passed"] is True

    by_lbl_a1 = {r["label"]: r for r in raw["part_a1"]}
    by_lbl_a2 = {r["label"]: r for r in raw["part_a2"]}
    by_lbl_a3 = {r["label"]: r for r in raw["part_a3"]}
    by_lbl_bc = {r["label"]: r for r in raw["part_b_col"]}
    by_lbl_ba = {r["label"]: r for r in raw["part_b_ams"]}
    by_lbl_c = {r["label"]: r for r in raw["part_c_ak"]}

    pos_checks: list[dict[str, Any]] = []

    for pa in planted_a1:
        res = by_lbl_a1[pa["label"]]
        assert res["capped"] == 0 and res["solutions"] >= 1, f"Failed A1 {pa['label']}: {res}"
        # Independently re-encrypt stored witness
        verified_exact = False
        for wit in res["witnesses"]:
            cols = py_build_columns(97, wit["w"], "col")
            pt2ct = py_pt2ct_from_cols(cols, 97, wit["col_order"], wit["inv"])
            pt_dec = py_decrypt_hetero_periodic(pa["ct"], pt2ct, wit["key"], wit["q2"], wit["beau"], wit["trans_sub"])
            re_ct = py_encrypt_hetero_periodic(pt_dec, pt2ct, [0 if k < 0 else k for k in wit["key"]], wit["q2"], wit["beau"], wit["trans_sub"])
            assert re_ct == pa["ct"] and check_cribs(pt_dec) == (24, 24)
            verified_exact = True
        assert verified_exact
        if pa["p"] <= 4:
            assert res["holdout_ene13"] >= 1, f"Holdout failed on {pa['label']}"
        pos_checks.append({"label": pa["label"], "part": "A1", "solutions": res["solutions"], "holdout_ene13": res["holdout_ene13"], "reencrypted_97": True})

    for pa in planted_a2:
        res = by_lbl_a2[pa["label"]]
        assert res["capped"] == 0 and res["solutions"] >= 1, f"Failed A2 {pa['label']}: {res}"
        for wit in res["witnesses"]:
            gmap = {"chk1": (1, False), "chk2": (2, False), "seq1": (1, True), "seq2": (2, True)}
            gs, gq = gmap[wit["grid"]]
            cols = py_build_columns(97, wit["w"], "amsco", gs, gq)
            pt2ct = py_pt2ct_from_cols(cols, 97, wit["col_order"], wit["inv"])
            pt_dec = py_decrypt_hetero_periodic(pa["ct"], pt2ct, wit["key"], wit["q2"], wit["beau"], wit["trans_sub"])
            re_ct = py_encrypt_hetero_periodic(pt_dec, pt2ct, [0 if k < 0 else k for k in wit["key"]], wit["q2"], wit["beau"], wit["trans_sub"])
            assert re_ct == pa["ct"] and check_cribs(pt_dec) == (24, 24)
        pos_checks.append({"label": pa["label"], "part": "A2", "solutions": res["solutions"], "reencrypted_97": True})

    for pa in planted_a3:
        res = by_lbl_a3[pa["label"]]
        assert res["full24_total"] >= 1, f"Failed A3 {pa['label']}: {res}"
        for wit in res["witnesses"]:
            pt2ct = [int(x) for x in inv_arr[wit["trans_idx"]]]
            pt_dec = py_decrypt_hetero_periodic(pa["ct"], pt2ct, wit["key"], wit["q2"], wit["beau"], wit["trans_sub"])
            re_ct = py_encrypt_hetero_periodic(pt_dec, pt2ct, [0 if k < 0 else k for k in wit["key"]], wit["q2"], wit["beau"], wit["trans_sub"])
            assert re_ct == pa["ct"] and check_cribs(pt_dec) == (24, 24)
        if pa["p"] <= 4:
            assert res["holdout_ene13"] >= 1
        pos_checks.append({"label": pa["label"], "part": "A3", "solutions": res["full24_total"], "holdout_ene13": res["holdout_ene13"], "reencrypted_97": True})

    for pb in planted_b:
        res = by_lbl_bc[pb["label"]] if pb["target"] == "col" else by_lbl_ba[pb["label"]]
        assert res["capped"] == 0 and res["solutions"] >= 1 and res["by_kind"].get(pb["kind"], 0) >= 1, f"Failed B {pb['label']}: {res}"
        pos_checks.append({"label": pb["label"], "part": f"B_{pb['target']}_{pb['kind']}", "solutions": res["solutions"], "kind_hits": res["by_kind"].get(pb["kind"], 0)})

    for pc in planted_c:
        res = by_lbl_c[pc["label"]]
        assert res["capped"] == 0 and res["route_solutions"] >= 1, f"Failed C {pc['label']}: {res}"
        for wit in res["witnesses"]:
            cols = py_build_columns(97, wit["w"], "col")
            pt2ct = py_pt2ct_from_cols(cols, 97, wit["col_order"], wit["is_inv"])
            pt_dec = py_decrypt_hetero_autokey(
                pc["ct"], pt2ct, wit["primer"], wit["q2"], wit["ak_kry"],
                wit["sp"], wit["sk"], wit["ct_ak"], wit["sub_on_ct"],
            )
            re_ct = py_encrypt_hetero_autokey(
                pt_dec, pt2ct, wit["primer"], wit["q2"], wit["ak_kry"],
                wit["sp"], wit["sk"], wit["ct_ak"], wit["sub_on_ct"],
            )
            assert re_ct == pc["ct"] and check_cribs(pt_dec) == (24, 24)
        pos_checks.append({"label": pc["label"], "part": "C_AK", "solutions": res["route_solutions"], "reencrypted_97": True})

    assert len(pos_checks) == 16

    summary = {
        "experiment": "tableau_hetero_trans_exact",
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "rust_timings_sec": {
            "total": raw["total_elapsed_sec"],
            "a1_col_w2_15": raw["a1_elapsed_sec"],
            "a2_amsco_w3_14": raw["a2_elapsed_sec"],
            "a3_bank_shear": raw["a3_elapsed_sec"],
            "b_col_1err_w2_12": raw["b_col_elapsed_sec"],
            "b_ams_1err_w3_11": raw["b_ams_elapsed_sec"],
            "c_autokey_w2_14": raw["c_ak_elapsed_sec"],
        },
        "oracle_m5_128configs_passed": True,
        "combined_bank_size": len(bank_names),
        "positive_controls_passed": f"{len(pos_checks)}/16",
        "positive_controls": pos_checks,
        "k4": {
            "a1_col_w2_15": by_lbl_a1["K4"],
            "a2_amsco_w3_14": by_lbl_a2["K4"],
            "a3_bank_shear": by_lbl_a3["K4"],
            "b_col_1err_w2_12": by_lbl_bc["K4"],
            "b_ams_1err_w3_11": by_lbl_ba["K4"],
            "c_autokey_w2_14": by_lbl_c["K4"],
        },
        "shuffles": {
            "a1_col_w2_15": [by_lbl_a1[f"shuf_{i+1}"] for i in range(5)],
            "a2_amsco_w3_14": [by_lbl_a2[f"shuf_{i+1}"] for i in range(5)],
            "a3_bank_shear": [by_lbl_a3[f"shuf_{i+1}"] for i in range(5)],
            "b_col_1err_w2_12": [by_lbl_bc[f"shuf_{i+1}"] for i in range(2)],
            "b_ams_1err_w3_11": [by_lbl_ba[f"shuf_{i+1}"] for i in range(2)],
            "c_autokey_w2_14": [by_lbl_c[f"shuf_{i+1}"] for i in range(5)],
        },
    }

    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("  Positive controls: 16/16 PASS")
    for k, v in summary["k4"].items():
        sol_key = "full24_total" if "full24_total" in v else ("route_solutions" if "route_solutions" in v else "solutions")
        cap_val = v.get("capped", 0)
        print(f"  K4 {k:20s}: solutions={v[sol_key]}, capped={cap_val}")
    print(f"Saved {out_file} in {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
