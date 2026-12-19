"""Exact Verification of Sculpture Right-Tableau 2D Fractionation & Nonlinear Digraphic Ciphers:
  - Part A: Nonlinear Tableau Feistel & Cross-Lookup Digraphic Ciphers across all 96 block-split
            pairings (B = 1..48 x 2 remainder positions) x pair-periods p = 1..6 (exact over all 26^(2p) keys)
            + BC-only -> ENE blind holdout prediction (B = 1, p = 1..2).
  - Part B: Nonlinear Tableau Feistel & Cross-Lookup Digraphic Ciphers x 20,860 Transposition Bank
            (both PairSub->Trans and Trans->PairSub) x pair-periods p = 1..3 (exact over all 26^(2p) keys).
  - Part C: Physical Upper/Lower Half-Panel (13+13 = 2x13) Rectangular Bifid Fractionation across
            all block periods B = 2..97 x all row/col cyclic shifts & reversals x periodic tableau
            substitution p = 1..12 (both PolySub->Bifid and Bifid->PolySub, exact over all 26^p keys).

Reads all inputs from `k4/data.py`, builds Rust binary in OS temp directory (zero repo build artifacts),
verifies 10 blind planted positive controls with independent Python 97-char re-encryption and 10
composition-preserving K4 shuffles, and saves `results.json`.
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
BIGRAM_MODEL_PATH = ROOT / "experiments" / "running_key_followup" / "identification" / "lm_bigram.npz"

sys.path.insert(0, str(ROOT))
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402

THREADS = 4
SEED_PLANTED = 2026120841
SEED_SHUFFLE = 2026120842

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}


# ============================================================================
# Independent Pure-Python Reference Implementations
# ============================================================================

def py_build_pairing(b_span: int, rem_at_zero: bool) -> tuple[list[tuple[int, int]], int]:
    offset, rem_idx = (1, 0) if rem_at_zero else (0, 96)
    pairs: list[tuple[int, int]] = []
    pos = 0
    while pos < 96:
        rem = 96 - pos
        half = min(b_span, rem // 2)
        for j in range(half):
            pairs.append((offset + pos + j, offset + pos + half + j))
        pos += 2 * half
    assert len(pairs) == 48
    return pairs, rem_idx


def py_build_pair_models() -> list[dict[str, Any]]:
    models = []
    mid = 0
    alpha_tuples = [
        (True, True, False, False, False),
        (True, True, False, False, True),
        (False, False, True, True, True),
        (False, False, True, True, False),
        (True, False, False, True, False),
        (False, True, True, False, True),
        (True, True, True, False, False),
        (True, True, False, True, False),
    ]
    for a1k, a2k, r1k, r2k, r4k in alpha_tuples:
        for fe in (0, 1, -1):
            if fe == 0 and r4k:
                continue
            for s1, s2, s3 in ((1, 1, 1), (1, -1, 1), (-1, 1, -1)):
                for swap_ab in (False, True):
                    models.append({
                        "id": mid,
                        "a1_kry": a1k, "a2_kry": a2k,
                        "r1_kry": r1k, "r2_kry": r2k, "r4_kry": r4k,
                        "s1": s1, "s2": s2, "s3": s3,
                        "feistel_e": fe, "swap_ab": swap_ab,
                    })
                    mid += 1
    return models


def py_encrypt_pair_cipher(
    pt: str,
    pairs: list[tuple[int, int]],
    rem_idx: int,
    mdl: dict[str, Any],
    keys: list[tuple[int, int]],
    k_rem: int = 0,
) -> str:
    a1 = KRYPTOS_ALPHABET if mdl["a1_kry"] else STD_ALPHABET
    a2 = KRYPTOS_ALPHABET if mdl["a2_kry"] else STD_ALPHABET
    r1 = KRY_MAP if mdl["r1_kry"] else STD_MAP
    r2 = KRY_MAP if mdl["r2_kry"] else STD_MAP
    r4 = KRY_MAP if mdl["r4_kry"] else STD_MAP
    p_per = len(keys)
    out = [""] * 97

    # Remainder singleton
    out[rem_idx] = a1[(mdl["s1"] * r1[pt[rem_idx]] + k_rem) % 26]

    for t, (ia, ib) in enumerate(pairs):
        pa, pb = pt[ia], pt[ib]
        p1, p2 = (pb, pa) if mdl["swap_ab"] else (pa, pb)
        k1, k2 = keys[t % p_per]
        c1 = a1[(mdl["s1"] * r1[p1] + mdl["s2"] * r2[p2] + k1) % 26]
        c2 = a2[(mdl["s3"] * r2[p2] + mdl["feistel_e"] * r4[c1] + k2) % 26]
        ca, cb = (c2, c1) if mdl["swap_ab"] else (c1, c2)
        out[ia] = ca
        out[ib] = cb
    return "".join(out)


def py_decrypt_pair_cipher(
    ct: str,
    pairs: list[tuple[int, int]],
    rem_idx: int,
    mdl: dict[str, Any],
    keys: list[tuple[int, int]],
    k_rem: int = 0,
) -> str:
    rc1_map = KRY_MAP if mdl["a1_kry"] else STD_MAP
    rc2_map = KRY_MAP if mdl["a2_kry"] else STD_MAP
    a_r1 = KRYPTOS_ALPHABET if mdl["r1_kry"] else STD_ALPHABET
    a_r2 = KRYPTOS_ALPHABET if mdl["r2_kry"] else STD_ALPHABET
    r4_map = KRY_MAP if mdl["r4_kry"] else STD_MAP
    p_per = len(keys)
    out = [""] * 97

    out[rem_idx] = a_r1[(mdl["s1"] * (rc1_map[ct[rem_idx]] - k_rem)) % 26]

    for t, (ia, ib) in enumerate(pairs):
        ca, cb = ct[ia], ct[ib]
        c1, c2 = (cb, ca) if mdl["swap_ab"] else (ca, cb)
        k1, k2 = keys[t % p_per]
        r2_p2 = (mdl["s3"] * (rc2_map[c2] - mdl["feistel_e"] * r4_map[c1] - k2)) % 26
        p2 = a_r2[r2_p2]
        r1_p1 = (mdl["s1"] * (rc1_map[c1] - mdl["s2"] * r2_p2 - k1)) % 26
        p1 = a_r1[r1_p1]
        pa, pb = (p2, p1) if mdl["swap_ab"] else (p1, p2)
        out[ia] = pa
        out[ib] = pb
    return "".join(out)


def py_get_2x13_grids() -> list[str]:
    g0 = STD_ALPHABET
    g1 = KRYPTOS_ALPHABET
    g2 = STD_ALPHABET[:13] + STD_ALPHABET[13:][::-1]
    g3 = KRYPTOS_ALPHABET[:13] + KRYPTOS_ALPHABET[13:][::-1]
    return [g0, g1, g2, g3]


def py_apply_bifid_2x13(text: str, grid: str, b_per: int, op: str, inverse: bool) -> str:
    imap = {ch: i for i, ch in enumerate(grid)}
    out: list[str] = []
    start = 0
    n = len(text)
    while start < n:
        m = min(b_per, n - start)
        rows = [imap[text[start + i]] // 13 for i in range(m)]
        cols = [imap[text[start + i]] % 13 for i in range(m)]
        for k in range(m):
            if op.startswith("shift_"):
                sh = int(op.split("_")[1]) % m
                r = rows[k]
                c = cols[(k + sh) % m] if not inverse else cols[(k - sh) % m]
            elif op == "rev_col":
                r, c = rows[k], cols[m - 1 - k]
            elif op == "rev_row":
                r, c = rows[m - 1 - k], cols[k]
            else:
                raise ValueError(op)
            out.append(grid[r * 13 + c])
        start += b_per
    return "".join(out)


def py_polysub(text: str, key: list[int], alpha_pair: int, beau: bool, decrypt: bool) -> str:
    pairs = [
        (STD_ALPHABET, STD_ALPHABET),
        (KRYPTOS_ALPHABET, KRYPTOS_ALPHABET),
        (STD_ALPHABET, KRYPTOS_ALPHABET),
        (KRYPTOS_ALPHABET, STD_ALPHABET),
    ]
    p_alph, c_alph = pairs[alpha_pair]
    p_map = {ch: i for i, ch in enumerate(p_alph)}
    c_map = {ch: i for i, ch in enumerate(c_alph)}
    p = len(key)
    out = []
    if not decrypt:
        for i, ch in enumerate(text):
            pi = p_map[ch]
            kv = key[i % p]
            ci = (kv - pi) % 26 if beau else (pi + kv) % 26
            out.append(c_alph[ci])
    else:
        for i, ch in enumerate(text):
            ci = c_map[ch]
            kv = key[i % p]
            pi = (kv - ci) % 26 if beau else (ci - kv) % 26
            out.append(p_alph[pi])
    return "".join(out)


def random_pt_with_cribs(rng: random.Random) -> str:
    arr = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for pos, ch in CRIB_CHARS.items():
        arr[pos] = ch
    return "".join(arr)


def score_unknown_bigrams(pt: str, log_t: np.ndarray) -> float:
    ll = 0.0
    cnt = 0
    for i in range(96):
        if i not in CRIB_CHARS and (i + 1) not in CRIB_CHARS:
            ll += float(log_t[ord(pt[i]) - 65, ord(pt[i + 1]) - 65])
            cnt += 1
    return round(ll / max(cnt, 1), 5)


def main() -> None:
    t0 = time.perf_counter()
    pair_models = py_build_pair_models()
    grids_2x13 = py_get_2x13_grids()
    log_t = np.load(BIGRAM_MODEL_PATH)["log_T"]

    # Load 20,860 transposition bank
    bank_names: list[str] = []
    bank_perms: list[tuple[int, ...]] = []
    for line in TRANS_BANK_TSV.read_text(encoding="utf-8").splitlines():
        nm, p_str = line.split("\t")
        bank_names.append(nm)
        bank_perms.append(tuple(int(x) for x in p_str.split(",")))
    assert len(bank_perms) == 20860
    perms_arr = np.array(bank_perms, dtype=np.uint8)

    rng = random.Random(SEED_PLANTED)

    # ------------------------------------------------------------------------
    # Build 10 Blind Planted Positive Controls (4 Part A + 3 Part B + 3 Part C)
    # ------------------------------------------------------------------------
    planted_a = []
    for idx, (b_span, rz, mid, p_per) in enumerate([
        (1, False, 6, 1),    # B=1 (adjacent), nonlinear tableau Feistel, p=1 -> tests BC->ENE holdout too!
        (1, True, 13, 2),    # B=1 (phase 1), nonlinear tableau Feistel, p=2 -> tests BC->ENE holdout too!
        (48, False, 25, 4),  # B=48 (half-split), mixed cross-lookup, p=4
        (12, True, 40, 5),   # B=12, asymmetric Feistel, p=5
    ]):
        pairs, ridx = py_build_pairing(b_span, rz)
        mdl = pair_models[mid]
        keys = [(rng.randrange(26), rng.randrange(26)) for _ in range(p_per)]
        pt = random_pt_with_cribs(rng)
        ct = py_encrypt_pair_cipher(pt, pairs, ridx, mdl, keys, 7)
        assert py_decrypt_pair_cipher(ct, pairs, ridx, mdl, keys, 7) == pt
        planted_a.append({
            "label": f"pos_a_{idx+1}", "b_span": b_span, "rem_at_zero": rz,
            "model_id": mid, "p": p_per, "keys": keys, "pt": pt, "ct": ct,
        })

    planted_b = []
    for idx, (ti, tsub, rz, mid, p_per) in enumerate([
        (rng.randrange(20860), False, False, 7, 1),
        (rng.randrange(20860), True, True, 18, 2),
        (rng.randrange(20860), False, True, 31, 3),
    ]):
        perm = bank_perms[ti]
        pairs, ridx = py_build_pairing(1, rz)
        mdl = pair_models[mid]
        keys = [(rng.randrange(26), rng.randrange(26)) for _ in range(p_per)]
        pt = random_pt_with_cribs(rng)
        if not tsub:
            mid_s = py_encrypt_pair_cipher(pt, pairs, ridx, mdl, keys, 3)
            ct = "".join(mid_s[perm[j]] for j in range(97))
        else:
            mid_p = "".join(pt[perm[j]] for j in range(97))
            ct = py_encrypt_pair_cipher(mid_p, pairs, ridx, mdl, keys, 3)
        planted_b.append({
            "label": f"pos_b_{idx+1}", "trans_idx": ti, "trans_sub": tsub,
            "rem_at_zero": rz, "model_id": mid, "p": p_per, "keys": keys, "pt": pt, "ct": ct,
        })

    planted_c = []
    for idx, (order, gi, b_per, op, inv_b, ap, beau, p_per) in enumerate([
        ("bifid_then_poly", 1, 14, "shift_7", False, 2, False, 8),   # KRY 2x13 Bifid(B=14) -> Q2 Vig(p=8)
        ("poly_then_bifid", 0, 97, "rev_col", False, 1, True, 10),   # KRY Beau(p=10) -> STD 2x13 full-97 Bifid
        ("bifid_then_poly", 3, 19, "rev_row", False, 3, True, 7),    # Boustrophedon KRY 2x13 -> Q1 Beau(p=7)
    ]):
        key = [rng.randrange(26) for _ in range(p_per)]
        pt = random_pt_with_cribs(rng)
        grid = grids_2x13[gi]
        if order == "bifid_then_poly":
            m_s = py_apply_bifid_2x13(pt, grid, b_per, op, inv_b)
            ct = py_polysub(m_s, key, ap, beau, decrypt=False)
        else:
            m_s = py_polysub(pt, key, ap, beau, decrypt=False)
            ct = py_apply_bifid_2x13(m_s, grid, b_per, op, inv_b)
        planted_c.append({
            "label": f"pos_c_{idx+1}", "order": order, "grid": gi, "b_per": b_per,
            "op": op, "inv_b": inv_b, "alpha_pair": ap, "beau": beau, "p": p_per, "key": key, "pt": pt, "ct": ct,
        })

    # 10 Composition-preserving K4 shuffles (5 run on heavy Part B, all 10 on Part A & C)
    rng_s = np.random.default_rng(SEED_SHUFFLE)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(10)]

    with tempfile.TemporaryDirectory(prefix="k4_tab_2d_frac_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        target_dir = tmpdir / "target"
        print("=== [1/3] Compiling Rust 2D Fractionation Solver in OS Temp Directory ===", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "--target-dir", str(target_dir)],
            cwd=str(SOLVER_DIR),
            check=True,
        )
        exe = target_dir / "release" / ("tableau_2d_frac_solver.exe" if os.name == "nt" else "tableau_2d_frac_solver")
        bank_bin = tmpdir / "perms_bank.bin"
        task_txt = tmpdir / "tasks.txt"
        out_json = tmpdir / "raw_out.json"

        perms_arr.tofile(bank_bin)
        ene_str = ",".join(f"{21 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[21]))
        bc_str = ",".join(f"{63 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[63]))

        lines = [
            f"THREADS {THREADS}",
            f"STD_ALPHA {STD_ALPHABET}",
            f"KRY_ALPHA {KRYPTOS_ALPHABET}",
            f"BANK_FILE {bank_bin}",
            f"ENE_CRIBS {ene_str}",
            f"BC_CRIBS {bc_str}",
            f"PART_A_CT K4 {K4_CIPHERTEXT}",
            f"PART_B_CT K4 {K4_CIPHERTEXT}",
            f"PART_C_CT K4 {K4_CIPHERTEXT}",
        ]
        for pa in planted_a:
            lines.append(f"PART_A_CT {pa['label']} {pa['ct']}")
        for pb in planted_b:
            lines.append(f"PART_B_CT {pb['label']} {pb['ct']}")
        for pc in planted_c:
            lines.append(f"PART_C_CT {pc['label']} {pc['ct']}")
        for si, sh in enumerate(shuffles):
            lines.append(f"PART_A_CT shuf_{si+1} {sh}")
            lines.append(f"PART_C_CT shuf_{si+1} {sh}")
            if si < 5:
                lines.append(f"PART_B_CT shuf_{si+1} {sh}")

        task_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print("=== [2/3] Running Exact 2D Tableau Fractionation & Digraphic Solver ===", flush=True)
        subprocess.run([str(exe), str(task_txt), str(out_json)], check=True)
        raw = json.loads(out_json.read_text(encoding="utf-8"))

    print("=== [3/3] Independent Python Verification & Re-Encryption Audit ===", flush=True)
    by_a = {r["label"]: r for r in raw["part_a"]}
    by_b = {r["label"]: r for r in raw["part_b"]}
    by_c = {r["label"]: r for r in raw["part_c"]}

    pos_verified = []
    for pa in planted_a:
        res = by_a[pa["label"]]
        assert res["total_setting_survivors_p1_6"] >= 1, f"Missed {pa['label']}"
        for wit in res["witnesses"]:
            pairs, ridx = py_build_pairing(wit["b_span"], wit["rem_at_zero"])
            mdl = pair_models[wit["model_id"]]
            keys = [(k[0], k[1]) for k in wit["keys"]]
            dec = py_decrypt_pair_cipher(pa["ct"], pairs, ridx, mdl, keys, 0)
            re_ct = py_encrypt_pair_cipher(dec, pairs, ridx, mdl, keys, 0)
            assert re_ct == pa["ct"] and check_cribs(dec) == (24, 24)
        if pa["b_span"] == 1 and pa["p"] <= 2:
            assert res["holdout_ene_ge12"] >= 1
        pos_verified.append({"label": pa["label"], "part": "A", "survivors": res["total_setting_survivors_p1_6"], "reencrypted_97": True})

    for pb in planted_b:
        res = by_b[pb["label"]]
        assert res["total_survivors_p1_3"] >= 1, f"Missed {pb['label']}"
        for wit in res["witnesses"]:
            perm = bank_perms[wit["trans_idx"]]
            inv_p = [0] * 97
            for j, src in enumerate(perm):
                inv_p[src] = j
            pairs, ridx = py_build_pairing(1, wit["rem_at_zero"])
            mdl = pair_models[wit["model_id"]]
            keys = [(k[0], k[1]) for k in wit["keys"]]
            if not wit["trans_sub"]:
                m_ct = "".join(pb["ct"][inv_p[i]] for i in range(97))
                dec = py_decrypt_pair_cipher(m_ct, pairs, ridx, mdl, keys, 0)
                re_m = py_encrypt_pair_cipher(dec, pairs, ridx, mdl, keys, 0)
                re_ct = "".join(re_m[perm[j]] for j in range(97))
            else:
                m_pt = py_decrypt_pair_cipher(pb["ct"], pairs, ridx, mdl, keys, 0)
                dec = "".join(m_pt[inv_p[i]] for i in range(97))
                re_mp = "".join(dec[perm[j]] for j in range(97))
                re_ct = py_encrypt_pair_cipher(re_mp, pairs, ridx, mdl, keys, 0)
            assert re_ct == pb["ct"] and check_cribs(dec) == (24, 24)
        pos_verified.append({"label": pb["label"], "part": "B", "survivors": res["total_survivors_p1_3"], "reencrypted_97": True})

    for pc in planted_c:
        res = by_c[pc["label"]]
        assert res["total_survivors_p1_12"] >= 1, f"Missed {pc['label']}"
        for wit in res["witnesses"]:
            grid = grids_2x13[wit["grid"]]
            if wit["order"] == "poly_then_bifid":
                m_s = py_apply_bifid_2x13(pc["ct"], grid, wit["b_per"], wit["op"], not wit["inv_b"])
                dec = py_polysub(m_s, wit["key"], wit["alpha_pair"], wit["beau"], decrypt=True)
                re_m = py_polysub(dec, wit["key"], wit["alpha_pair"], wit["beau"], decrypt=False)
                re_ct = py_apply_bifid_2x13(re_m, grid, wit["b_per"], wit["op"], wit["inv_b"])
            else:
                m_s = py_polysub(pc["ct"], wit["key"], wit["alpha_pair"], wit["beau"], decrypt=True)
                dec = py_apply_bifid_2x13(m_s, grid, wit["b_per"], wit["op"], not wit["inv_b"])
                re_m = py_apply_bifid_2x13(dec, grid, wit["b_per"], wit["op"], wit["inv_b"])
                re_ct = py_polysub(re_m, wit["key"], wit["alpha_pair"], wit["beau"], decrypt=False)
            assert re_ct == pc["ct"] and check_cribs(dec) == (24, 24)
        pos_verified.append({"label": pc["label"], "part": "C", "survivors": res["total_survivors_p1_12"], "reencrypted_97": True})

    # If any K4 witness exists in underdetermined high-period slots, independently re-encrypt & audit IoC / bigram LL
    k4_witness_audits: dict[str, list[dict[str, Any]]] = {"part_a": [], "part_b": [], "part_c": []}
    for wit in by_a["K4"]["witnesses"]:
        pairs, ridx = py_build_pairing(wit["b_span"], wit["rem_at_zero"])
        mdl = pair_models[wit["model_id"]]
        keys = [(k[0], k[1]) for k in wit["keys"]]
        dec = py_decrypt_pair_cipher(K4_CIPHERTEXT, pairs, ridx, mdl, keys, 0)
        re_ct = py_encrypt_pair_cipher(dec, pairs, ridx, mdl, keys, 0)
        assert re_ct == K4_CIPHERTEXT and check_cribs(dec) == (24, 24)
        k4_witness_audits["part_a"].append({
            "witness": wit, "ioc": round(index_of_coincidence(dec), 5), "unk_bg_ll": score_unknown_bigrams(dec, log_t),
        })

    for wit in by_b["K4"]["witnesses"]:
        perm = bank_perms[wit["trans_idx"]]
        inv_p = [0] * 97
        for j, src in enumerate(perm):
            inv_p[src] = j
        pairs, ridx = py_build_pairing(1, wit["rem_at_zero"])
        mdl = pair_models[wit["model_id"]]
        keys = [(k[0], k[1]) for k in wit["keys"]]
        if not wit["trans_sub"]:
            m_ct = "".join(K4_CIPHERTEXT[inv_p[i]] for i in range(97))
            dec = py_decrypt_pair_cipher(m_ct, pairs, ridx, mdl, keys, 0)
            re_ct = "".join(py_encrypt_pair_cipher(dec, pairs, ridx, mdl, keys, 0)[perm[j]] for j in range(97))
        else:
            m_pt = py_decrypt_pair_cipher(K4_CIPHERTEXT, pairs, ridx, mdl, keys, 0)
            dec = "".join(m_pt[inv_p[i]] for i in range(97))
            re_ct = py_encrypt_pair_cipher("".join(dec[perm[j]] for j in range(97)), pairs, ridx, mdl, keys, 0)
        assert re_ct == K4_CIPHERTEXT and check_cribs(dec) == (24, 24)
        k4_witness_audits["part_b"].append({
            "trans_name": bank_names[wit["trans_idx"]], "witness": wit,
            "ioc": round(index_of_coincidence(dec), 5), "unk_bg_ll": score_unknown_bigrams(dec, log_t),
        })

    for wit in by_c["K4"]["witnesses"]:
        grid = grids_2x13[wit["grid"]]
        if wit["order"] == "poly_then_bifid":
            m_s = py_apply_bifid_2x13(K4_CIPHERTEXT, grid, wit["b_per"], wit["op"], not wit["inv_b"])
            dec = py_polysub(m_s, wit["key"], wit["alpha_pair"], wit["beau"], decrypt=True)
            re_ct = py_apply_bifid_2x13(py_polysub(dec, wit["key"], wit["alpha_pair"], wit["beau"], decrypt=False), grid, wit["b_per"], wit["op"], wit["inv_b"])
        else:
            m_s = py_polysub(K4_CIPHERTEXT, wit["key"], wit["alpha_pair"], wit["beau"], decrypt=True)
            dec = py_apply_bifid_2x13(m_s, grid, wit["b_per"], wit["op"], not wit["inv_b"])
            re_ct = py_polysub(py_apply_bifid_2x13(dec, grid, wit["b_per"], wit["op"], wit["inv_b"]), wit["key"], wit["alpha_pair"], wit["beau"], decrypt=False)
        assert re_ct == K4_CIPHERTEXT and check_cribs(dec) == (24, 24)
        k4_witness_audits["part_c"].append({
            "witness": wit, "ioc": round(index_of_coincidence(dec), 5), "unk_bg_ll": score_unknown_bigrams(dec, log_t),
        })

    summary = {
        "experiment": "tableau_2d_fractionation_exact",
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "rust_timings_sec": {
            "total": raw["total_elapsed_sec"],
            "part_a": raw["part_a_elapsed_sec"],
            "part_b": raw["part_b_elapsed_sec"],
            "part_c": raw["part_c_elapsed_sec"],
        },
        "n_pair_models": raw["n_pair_models"],
        "positive_controls_passed": f"{len(pos_verified)}/10",
        "positive_controls": pos_verified,
        "k4": {
            "part_a": by_a["K4"],
            "part_b": by_b["K4"],
            "part_c": by_c["K4"],
            "witness_audits": k4_witness_audits,
        },
        "shuffles": {
            "part_a": [by_a[f"shuf_{i+1}"] for i in range(10)],
            "part_b": [by_b[f"shuf_{i+1}"] for i in range(5)],
            "part_c": [by_c[f"shuf_{i+1}"] for i in range(10)],
        },
    }

    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("  Positive controls: 10/10 PASS")
    print("  K4 Part A by_p:", by_a["K4"]["by_p"], "holdout max ENE:", by_a["K4"]["holdout_max_ene_chars"])
    print("  K4 Part B by_p:", by_b["K4"]["by_p"])
    print("  K4 Part C by_p:", by_c["K4"]["by_p"])
    print(f"Saved {out_file} in {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
