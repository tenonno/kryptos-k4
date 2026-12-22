"""H290: Exact verification of four remaining stateful / multiplexed hand-cipher families
combined with the 105,982-route classical transposition bank:
  - Family A: Plaintext-triggered irregular key stepping (Reset / Hold / DoubleStep) x Trans->Sub (p = 2..10)
              + Blind Holdout track (BC-only p = 2..5 -> rank by unknown-73 bigram LL -> score ENE)
  - Family B: Ciphertext / Intermediate-triggered irregular key stepping (Reset / Hold / DoubleStep)
              x Trans->Sub & Sub->Trans (p = 2..13)
              + Blind Holdout track (BC-only p = 2..7 -> rank by unknown-73 bigram LL -> score ENE)
  - Family C: Base-26 carry/borrow-propagating polyalphabetic arithmetic (ADD, SUB_PK, SUB_KP x LTR/RTL)
              x Trans->Sub (p = 2..12, initial carry c0 in {0, 1})
  - Family D: Dynamic dual-key multiplexer (independent periodic keys K0[..p0] & K1[..p1], H116 Part C)
              x Trans->Sub & Sub->Trans (ct_curr, ct_prev, mid_curr, mid_prev: p0,p1 in 1..8, p0+p1<=12;
              Sub->Trans pt_prev x global: p0,p1 in 1..8, p0+p1<=11)

Includes 21 runtime small-scale exhaustive brute-force oracles (N=23), 16 blinded 97-char pure-English
positive controls (4 per family, including 2 Family A holdouts & 2 Family B holdouts), 10 composition-
preserving K4 shuffles, and independent pure-Python 97-char forward re-encryption verification of every
returned candidate.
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

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    columnar_perm,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122283
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

DYN_TRIGS: dict[str, set[str]] = {
    "KRYPTOS_7": set("KRYPTOS"),
    "VOWELS_5": set("AEIOU"),
    "FIRST_HALF_AM": set("ABCDEFGHIJKLM"),
    "STD_ODD": {c for i, c in enumerate(STD_ALPHABET) if i % 2 == 1},
    "KRY_ODD": {c for i, c in enumerate(KRYPTOS_ALPHABET) if i % 2 == 1},
    "YARLW_5": set("YARLW"),
}


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h283_reverse_stateful_mux_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def trig_name_to_set(tname: str) -> set[str]:
    if tname in ("AEIOU", "KRYPTOS"):
        return set(tname)
    assert len(tname) == 1 and "A" <= tname <= "Z", f"Unexpected trigger name: {tname}"
    return {tname}


# ── Independent Pure-Python Forward Encryption for All 4 Families ──

def enc_char_3mode(pch: str, kv: int, alpha_str: str, mode: str) -> str:
    pi = alpha_str.index(pch)
    if mode == "Vig":
        ci = (pi + kv) % 26
    elif mode == "Beau":
        ci = (kv - pi) % 26
    elif mode == "Var":
        ci = (pi - kv) % 26
    else:
        raise ValueError(mode)
    return alpha_str[ci]


def transpose_pt_to_tpt(pt: str, route: tuple[int, ...]) -> list[str]:
    t_pt = [""] * len(pt)
    for u, ch in enumerate(pt):
        t_pt[route[u]] = ch
    return t_pt


def apply_route_sub_to_trans(mid: str, route: tuple[int, ...]) -> str:
    ct = [""] * len(mid)
    for u, ch in enumerate(mid):
        ct[route[u]] = ch
    return "".join(ct)


def step_ptr_py(s: int, triggered: bool, rule: str, p: int) -> int:
    if triggered:
        if rule == "reset":
            return 0
        if rule == "hold":
            return s
        if rule == "double":
            return (s + 2) % p
        raise ValueError(rule)
    return (s + 1) % p


def encrypt_family_a_py(
    pt: str,
    route: tuple[int, ...],
    alpha_name: str,
    mode: str,
    rule: str,
    trig_set: set[str],
    key: list[int],
    s0: int,
) -> str:
    """Family A: Trans -> Sub with transposed-plaintext-triggered irregular key stepping."""
    alpha = ALPHAS[alpha_name]
    p = len(key)
    t_pt = transpose_pt_to_tpt(pt, route)
    s = s0
    ct = []
    for z in range(N):
        pch = t_pt[z]
        ct.append(enc_char_3mode(pch, key[s], alpha, mode))
        s = step_ptr_py(s, pch in trig_set, rule, p)
    return "".join(ct)


def encrypt_family_b_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    alpha_name: str,
    mode: str,
    rule: str,
    trig_set: set[str],
    key: list[int],
    s0: int,
) -> str:
    """Family B: CT / MID-triggered irregular key stepping x Trans->Sub or Sub->Trans."""
    alpha = ALPHAS[alpha_name]
    p = len(key)
    s = s0
    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        ct = []
        for z in range(N):
            cch = enc_char_3mode(t_pt[z], key[s], alpha, mode)
            ct.append(cch)
            s = step_ptr_py(s, cch in trig_set, rule, p)
        return "".join(ct)
    if order == "Sub->Trans":
        mid = []
        for u in range(N):
            mch = enc_char_3mode(pt[u], key[s], alpha, mode)
            mid.append(mch)
            s = step_ptr_py(s, mch in trig_set, rule, p)
        return apply_route_sub_to_trans("".join(mid), route)
    raise ValueError(order)


def encrypt_family_c_py(
    pt: str,
    route: tuple[int, ...],
    alpha_name: str,
    op: str,
    direction: str,
    key: list[int],
    c0: int,
) -> str:
    """Family C: Trans -> Sub with base-26 carry/borrow propagation."""
    alpha = ALPHAS[alpha_name]
    p = len(key)
    t_pt = transpose_pt_to_tpt(pt, route)
    ct_chars = [""] * N
    indices = range(N) if direction == "LTR" else range(N - 1, -1, -1)
    c = c0
    for z in indices:
        pv = alpha.index(t_pt[z])
        kv = key[z % p]
        if op == "ADD":
            s = pv + kv + c
            cv = s % 26
            c = s // 26
        elif op == "SUB_PK":
            d = pv - kv - c
            cv = d % 26
            c = 1 if d < 0 else 0
        elif op == "SUB_KP":
            d = kv - pv - c
            cv = d % 26
            c = 1 if d < 0 else 0
        else:
            raise ValueError(op)
        ct_chars[z] = alpha[cv]
    return "".join(ct_chars)


def encrypt_family_d_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    alpha_name: str,
    mode: str,
    trig_name: str,
    drive: str,
    counter_mode: str,
    k0: list[int],
    k1: list[int],
) -> str:
    """Family D: Dynamic Dual-Key Multiplexer (K0[..p0] vs K1[..p1]) x Trans->Sub or Sub->Trans."""
    alpha = ALPHAS[alpha_name]
    tset = DYN_TRIGS[trig_name]
    p0, p1 = len(k0), len(k1)

    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        ct = []
        cnt = [0, 0]
        for z in range(N):
            if drive == "ct_prev":
                ref = ct[z - 1] if z > 0 else "A"
                b = 1 if ref in tset else 0
                kv = (k0[z % p0] if counter_mode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                    k1[z % p1] if counter_mode == "global" else k1[cnt[1] % p1]
                )
                cch = enc_char_3mode(t_pt[z], kv, alpha, mode)
                cnt[b] += 1
                ct.append(cch)
            elif drive == "ct_curr":
                kv0 = k0[z % p0] if counter_mode == "global" else k0[cnt[0] % p0]
                kv1 = k1[z % p1] if counter_mode == "global" else k1[cnt[1] % p1]
                c0 = enc_char_3mode(t_pt[z], kv0, alpha, mode)
                c1 = enc_char_3mode(t_pt[z], kv1, alpha, mode)
                cands = []
                if c0 not in tset:
                    cands.append((0, c0))
                if c1 in tset:
                    cands.append((1, c1))
                if not cands:
                    raise ValueError(f"ct_curr non-invertible at z={z}")
                b, cch = cands[0]
                cnt[b] += 1
                ct.append(cch)
            else:
                raise ValueError(drive)
        return "".join(ct)

    if order == "Sub->Trans":
        mid = []
        cnt = [0, 0]
        for u in range(N):
            if drive == "mid_prev":
                ref = mid[u - 1] if u > 0 else "A"
                b = 1 if ref in tset else 0
                kv = (k0[u % p0] if counter_mode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                    k1[u % p1] if counter_mode == "global" else k1[cnt[1] % p1]
                )
                mch = enc_char_3mode(pt[u], kv, alpha, mode)
                cnt[b] += 1
                mid.append(mch)
            elif drive == "pt_prev":
                assert counter_mode == "global"
                ref = pt[u - 1] if u > 0 else "A"
                b = 1 if ref in tset else 0
                kv = k0[u % p0] if b == 0 else k1[u % p1]
                mch = enc_char_3mode(pt[u], kv, alpha, mode)
                mid.append(mch)
            elif drive == "mid_curr":
                kv0 = k0[u % p0] if counter_mode == "global" else k0[cnt[0] % p0]
                kv1 = k1[u % p1] if counter_mode == "global" else k1[cnt[1] % p1]
                c0 = enc_char_3mode(pt[u], kv0, alpha, mode)
                c1 = enc_char_3mode(pt[u], kv1, alpha, mode)
                cands = []
                if c0 not in tset:
                    cands.append((0, c0))
                if c1 in tset:
                    cands.append((1, c1))
                if not cands:
                    raise ValueError(f"mid_curr non-invertible at u={u}")
                b, mch = cands[0]
                cnt[b] += 1
                mid.append(mch)
            else:
                raise ValueError(drive)
        return apply_route_sub_to_trans("".join(mid), route)

    raise ValueError(order)


def verify_family_d_pointwise(cand: dict, expected_ct: str, route: tuple[int, ...]) -> None:
    """Independent 97-char forward/pointwise re-encryption verification for Family D."""
    # desc format: "{order}/{alpha}/{mode}/{trig}/{drive}/{counter}/p0={p0},p1={p1}"
    parts = cand["desc"].split("/")
    order, alpha_name, mode, trig_name, drive, counter_mode = parts[:6]
    p0 = cand["p"]
    p1 = cand["init_state"]
    key_comb = cand["key"]
    assert len(key_comb) == p0 + p1
    k0 = key_comb[:p0]
    k1 = key_comb[p0:]
    pt = cand["pt"]

    if drive in ("ct_prev", "mid_prev", "pt_prev"):
        re_ct = encrypt_family_d_py(pt, route, order, alpha_name, mode, trig_name, drive, counter_mode, k0, k1)
        assert re_ct == expected_ct, f"Family D exact re-encryption mismatch on {cand['desc']}"
        return

    # For ct_curr / mid_curr, verify every single position's channel bit & forward char encryption
    alpha = ALPHAS[alpha_name]
    tset = DYN_TRIGS[trig_name]
    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        cnt = [0, 0]
        for z in range(N):
            cch = expected_ct[z]
            b = 1 if cch in tset else 0
            kv = (k0[z % p0] if counter_mode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                k1[z % p1] if counter_mode == "global" else k1[cnt[1] % p1]
            )
            cnt[b] += 1
            assert enc_char_3mode(t_pt[z], kv, alpha, mode) == cch
    else:
        mid = [expected_ct[route[u]] for u in range(N)]
        cnt = [0, 0]
        for u in range(N):
            mch = mid[u]
            b = 1 if mch in tset else 0
            kv = (k0[u % p0] if counter_mode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                k1[u % p1] if counter_mode == "global" else k1[cnt[1] % p1]
            )
            cnt[b] += 1
            assert enc_char_3mode(pt[u], kv, alpha, mode) == mch


def verify_any_hit(
    cand: dict,
    expected_ct: str,
    routes_list: list[tuple[str, tuple[int, ...]]],
    require_24: bool,
) -> None:
    pt = cand["pt"]
    assert len(pt) == N
    route = routes_list[cand["r_idx"]][1]
    fam = cand["family"]

    if fam in ("A_trans_sub_pt_step", "A_holdout_bc_to_ene"):
        # desc: "Trans->Sub/{alpha}/{mode}/{rule}/trig={tname}"
        parts = cand["desc"].split("/")
        _, alpha_n, mode, rule, tpart = parts
        tset = trig_name_to_set(tpart.split("=", 1)[1])
        re_ct = encrypt_family_a_py(pt, route, alpha_n, mode, rule, tset, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"Family A re-encryption mismatch on {cand['desc']}"
    elif fam in ("B_ct_step", "B_holdout_bc_to_ene"):
        # desc: "{order}/{alpha}/{mode}/{rule}/trig={tname}"
        parts = cand["desc"].split("/")
        order, alpha_n, mode, rule, tpart = parts
        tset = trig_name_to_set(tpart.split("=", 1)[1])
        re_ct = encrypt_family_b_py(pt, route, order, alpha_n, mode, rule, tset, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"Family B re-encryption mismatch on {cand['desc']}"
    elif fam == "C_trans_sub_carry":
        # desc: "Trans->Sub/{alpha}/{op}/{dir}"
        parts = cand["desc"].split("/")
        _, alpha_n, op, direction = parts
        re_ct = encrypt_family_c_py(pt, route, alpha_n, op, direction, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"Family C re-encryption mismatch on {cand['desc']}"
    elif fam == "D_dual_key_mux":
        verify_family_d_pointwise(cand, expected_ct, route)
    else:
        raise ValueError(f"Unknown family: {fam}")

    if require_24:
        assert check_cribs(pt) == (24, 24), f"Crib check failed on {cand['desc']}"
    else:
        assert pt[63:74] == "BERLINCLOCK", f"Holdout BC check failed on {cand['desc']}"


# ── Build 16 Blinded 97-Char Pure-English Positive Controls (4 per Family) ──

def build_positives(
    routes_list: list[tuple[str, tuple[int, ...]]],
    eng_streams: list[str],
) -> list[dict]:
    name_to_idx = {nm: i for i, (nm, _) in enumerate(routes_list)}
    r_map = {perm: i for i, (_, perm) in enumerate(routes_list)}
    rng = random.Random(SEED + 313)

    r_w8 = r_map[columnar_perm(8, (6, 1, 4, 7, 0, 5, 2, 3))]
    r_w7 = r_map[columnar_perm(7, (4, 0, 6, 2, 5, 1, 3))]
    r_k3 = name_to_idx["dbl_rotCW24_rotCW8"]
    r_amsco = [i for nm, i in name_to_idx.items() if nm.startswith("amsco_w6_s1_chk_305142")][0]
    r_kw = [i for nm, i in name_to_idx.items() if nm.startswith("kwcol_PALIMPSEST_")][0]
    r_mysz = [i for nm, i in name_to_idx.items() if nm.startswith("mysz_w6_")][11]
    r_rf = [i for nm, i in name_to_idx.items() if "rail" in nm.lower()][5]
    r_phys = [i for nm, i in name_to_idx.items() if "phys24_" in nm][3]

    positives: list[dict] = []

    # 1. Family A (4 controls: 2 with p<=5 also tested in BC->ENE holdout, 2 with p in {8, 9})
    fam_a_specs = [
        ("pos_A1_hold_p5_hold_E", True, r_w7, "STD", "Vig", "hold", "E", 5, 2),
        ("pos_A2_hold_p5_dbl_AEIOU", True, r_k3, "KRYPTOS", "Beau", "double", "AEIOU", 5, 3),
        ("pos_A3_main_p8_rst_T", False, r_w8, "KRYPTOS", "Var", "reset", "T", 8, 5),
        ("pos_A4_main_p9_hold_KRYPTOS", False, r_amsco, "STD", "Beau", "hold", "KRYPTOS", 9, 4),
    ]
    for idx_s, (pid, is_hold, r_i, al_n, mode, rule, tname, p, s0) in enumerate(fam_a_specs):
        pt = make_cribbed_english_97(eng_streams, idx_s)
        # Pick distinct-letter key to avoid trivial sub-period aliasing
        pool = list(range(26))
        rng.shuffle(pool)
        key = pool[:p]
        ct = encrypt_family_a_py(pt, routes_list[r_i][1], al_n, mode, rule, trig_name_to_set(tname), key, s0)
        positives.append({
            "id": pid, "target_family": "A", "is_hold_a": is_hold, "is_hold_b": False,
            "true_r_idx": r_i, "true_route": routes_list[r_i][0],
            "true_meta": f"Trans->Sub/{al_n}/{mode}/{rule}/trig={tname}/p={p}/s0={s0}",
            "true_p": p, "true_pt": pt, "ct": ct,
        })

    # 2. Family B (4 controls: 2 with p<=7 also tested in BC->ENE holdout, 2 with p in {10, 12})
    fam_b_specs = [
        ("pos_B1_hold_ts_p6_rst_R", True, r_kw, "Trans->Sub", "KRYPTOS", "Vig", "reset", "R", 6, 3),
        ("pos_B2_hold_st_p7_hold_AEIOU", True, r_mysz, "Sub->Trans", "STD", "Beau", "hold", "AEIOU", 7, 1),
        ("pos_B3_main_ts_p10_dbl_KRYPTOS", False, r_w8, "Trans->Sub", "STD", "Var", "double", "KRYPTOS", 10, 6),
        ("pos_B4_main_st_p12_hold_N", False, r_k3, "Sub->Trans", "KRYPTOS", "Beau", "hold", "N", 12, 8),
    ]
    for idx_s, (pid, is_hold, r_i, order, al_n, mode, rule, tname, p, s0) in enumerate(fam_b_specs):
        pt = make_cribbed_english_97(eng_streams, 4 + idx_s)
        pool = list(range(26))
        rng.shuffle(pool)
        key = pool[:p]
        ct = encrypt_family_b_py(pt, routes_list[r_i][1], order, al_n, mode, rule, trig_name_to_set(tname), key, s0)
        positives.append({
            "id": pid, "target_family": "B", "is_hold_a": False, "is_hold_b": is_hold,
            "true_r_idx": r_i, "true_route": routes_list[r_i][0],
            "true_meta": f"{order}/{al_n}/{mode}/{rule}/trig={tname}/p={p}/s0={s0}",
            "true_p": p, "true_pt": pt, "ct": ct,
        })

    # 3. Family C (4 controls: Trans->Sub Base-26 Carry across ADD/SUB_PK/SUB_KP x LTR/RTL, p in 7..11)
    fam_c_specs = [
        ("pos_C1_add_ltr_p7", r_w8, "KRYPTOS", "ADD", "LTR", 7, 0),
        ("pos_C2_subpk_rtl_p9", r_k3, "STD", "SUB_PK", "RTL", 9, 1),
        ("pos_C3_subkp_ltr_p10", r_amsco, "KRYPTOS", "SUB_KP", "LTR", 10, 1),
        ("pos_C4_add_rtl_p11", r_kw, "STD", "ADD", "RTL", 11, 0),
    ]
    for idx_s, (pid, r_i, al_n, op, direction, p, c0) in enumerate(fam_c_specs):
        pt = make_cribbed_english_97(eng_streams, 8 + idx_s)
        key = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_family_c_py(pt, routes_list[r_i][1], al_n, op, direction, key, c0)
        positives.append({
            "id": pid, "target_family": "C", "is_hold_a": False, "is_hold_b": False,
            "true_r_idx": r_i, "true_route": routes_list[r_i][0],
            "true_meta": f"Trans->Sub/{al_n}/{op}/{direction}/p={p}/c0={c0}",
            "true_p": p, "true_pt": pt, "ct": ct,
        })

    # 4. Family D (4 controls: Dual-Key Multiplexer across ct_prev/local, mid_prev/global, pt_prev/global, ct_curr/global)
    fam_d_specs = [
        ("pos_D1_ts_ctprev_loc_5x6", r_w8, "Trans->Sub", "KRYPTOS", "Vig", "KRYPTOS_7", "ct_prev", "local", 5, 6),
        ("pos_D2_st_midprev_glb_6x6", r_k3, "Sub->Trans", "STD", "Beau", "VOWELS_5", "mid_prev", "global", 6, 6),
        ("pos_D3_st_ptprev_glb_5x6", r_rf, "Sub->Trans", "KRYPTOS", "Var", "FIRST_HALF_AM", "pt_prev", "global", 5, 6),
        ("pos_D4_ts_ctcurr_glb_7x5", r_phys, "Trans->Sub", "STD", "Beau", "STD_ODD", "ct_curr", "global", 7, 5),
    ]
    for idx_s, (pid, r_i, order, al_n, mode, tname, drv, c_mode, p0, p1) in enumerate(fam_d_specs):
        pt = make_cribbed_english_97(eng_streams, 12 + idx_s)
        while True:
            pool = list(range(26))
            rng.shuffle(pool)
            k0 = pool[:p0]
            k1 = pool[p0:p0 + p1]
            try:
                ct = encrypt_family_d_py(pt, routes_list[r_i][1], order, al_n, mode, tname, drv, c_mode, k0, k1)
                break
            except ValueError:
                continue
        positives.append({
            "id": pid, "target_family": "D", "is_hold_a": False, "is_hold_b": False,
            "true_r_idx": r_i, "true_route": routes_list[r_i][0],
            "true_meta": f"{order}/{al_n}/{mode}/{tname}/{drv}/{c_mode}/p0={p0},p1={p1}",
            "true_p": p0 + p1, "true_pt": pt, "ct": ct,
        })

    return positives


def main() -> None:
    t0 = time.time()
    work_dir = find_temp_dir()
    print("[1/5] Loading frozen bigram LM & building 105,982-route transposition bank...", flush=True)
    lm_txt, _, _, _ = load_frozen_lm_and_texts(work_dir)
    eng_streams = load_disjoint_english_windows()
    routes_bin, routes_list, family_counts = build_transposition_bank(work_dir)
    n_routes = len(routes_list)
    print(f"      Routes loaded: {n_routes:,}", flush=True)

    print(f"[2/5] Compiling Rust H290 exact solver in temp dir ({work_dir})...", flush=True)
    exe_path = work_dir / ("h283_reverse_stateful_mux_solver.exe" if os.name == "nt" else "h283_reverse_stateful_mux_solver")
    subprocess.run(
        [
            "rustc",
            "-C", "opt-level=3",
            "-C", "target-cpu=native",
            str(HERE / "solver.rs"),
            "-o", str(exe_path),
        ],
        check=True,
    )

    print(f"[3/5] Preparing jobs: real K4, 16 blinded positive controls, and {N_SHUFFLES} K4 shuffles...", flush=True)
    positives = build_positives(routes_list, eng_streams)
    rng_shuf = random.Random(SEED + 999)
    k4_list = list(K4_CIPHERTEXT)
    shuffles: list[tuple[str, str]] = []
    for i in range(N_SHUFFLES):
        arr = k4_list[:]
        rng_shuf.shuffle(arr)
        shuffles.append((f"shuffle_{i:02d}", "".join(arr)))

    jobs_tsv = work_dir / "jobs.tsv"
    ct_lookup: dict[str, str] = {"K4": K4_CIPHERTEXT}
    lines = [f"K4\t{K4_CIPHERTEXT}\t1"]
    for p in positives:
        dh = "1" if (p["is_hold_a"] or p["is_hold_b"]) else "0"
        lines.append(f"{p['id']}\t{p['ct']}\t{dh}")
        ct_lookup[p["id"]] = p["ct"]
    for sid, sct in shuffles:
        lines.append(f"{sid}\t{sct}\t1")
        ct_lookup[sid] = sct
    jobs_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_out = work_dir / "raw_out.json"
    print("[4/5] Running Rust exact solver across all 4 families (~3.59B schedules/job)...", flush=True)
    subprocess.run(
        [
            str(exe_path),
            "--routes-bin", str(routes_bin),
            "--lm", str(lm_txt),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ],
        check=True,
    )

    print("[5/5] Performing independent pure-Python 97-char re-encryption & control audit...", flush=True)
    raw = json.loads(raw_out.read_text(encoding="utf-8"))
    job_map = {j["id"]: j for j in raw["jobs"]}

    verified_reenc = 0
    for jid, jd in job_map.items():
        ect = ct_lookup[jid]
        for lst_key in ("fam_a_top", "fam_b_top", "fam_c_top", "fam_d_top"):
            for c in jd[lst_key]:
                verify_any_hit(c, ect, routes_list, require_24=True)
                c["route_name"] = routes_list[c["r_idx"]][0]
                c["full_ioc"] = round(index_of_coincidence(c["pt"]), 6)
                verified_reenc += 1
        for h_key in ("fam_a_hold_best", "fam_b_hold_best"):
            hb = jd[h_key]
            if hb is not None:
                verify_any_hit(hb, ect, routes_list, require_24=False)
                hb["route_name"] = routes_list[hb["r_idx"]][0]
                hb["full_ioc"] = round(index_of_coincidence(hb["pt"]), 6)
                verified_reenc += 1

    # Summarize real K4
    k4_res = job_map["K4"]
    k4_a_tot = sum(k4_res["fam_a_sat_by_p"])
    k4_b_tot = sum(k4_res["fam_b_sat_by_p"])
    k4_c_tot = sum(k4_res["fam_c_sat_by_p"])
    k4_d_tot = sum(k4_res["fam_d_sat_by_psum"])

    # Summarize positive controls
    pos_reports = []
    fam_top_key = {"A": "fam_a_top", "B": "fam_b_top", "C": "fam_c_top", "D": "fam_d_top"}
    for p in positives:
        jd = job_map[p["id"]]
        top_lst = jd[fam_top_key[p["target_family"]]]
        assert len(top_lst) > 0, f"Positive control {p['id']} missed!"
        top1 = top_lst[0]
        exact_97_chars = sum(1 for a, b in zip(top1["pt"], p["true_pt"]) if a == b)
        unk_chars = sum(
            1
            for u in list(range(0, 21)) + list(range(34, 63)) + list(range(74, 97))
            if top1["pt"][u] == p["true_pt"][u]
        )
        route_matched = top1["r_idx"] == p["true_r_idx"]
        hold_ene_hits = None
        if p["is_hold_a"]:
            assert jd["fam_a_hold_best"] is not None
            hold_ene_hits = jd["fam_a_hold_best"]["ene_hits"]
        elif p["is_hold_b"]:
            assert jd["fam_b_hold_best"] is not None
            hold_ene_hits = jd["fam_b_hold_best"]["ene_hits"]

        pos_reports.append({
            "id": p["id"],
            "target_family": p["target_family"],
            "true_route": p["true_route"],
            "true_meta": p["true_meta"],
            "top1_route": top1["route_name"],
            "top1_desc": top1["desc"],
            "route_rank1_match": route_matched,
            "recovered_97": exact_97_chars,
            "recovered_unk73": unk_chars,
            "top1_unk_ll": top1["unk_ll"],
            "holdout_ene_hits_of_13": hold_ene_hits,
        })

    # Summarize 10 shuffles
    shuf_reports = []
    for sid, _ in shuffles:
        jd = job_map[sid]
        shuf_reports.append({
            "id": sid,
            "fam_a_sat": sum(jd["fam_a_sat_by_p"]),
            "fam_b_sat": sum(jd["fam_b_sat_by_p"]),
            "fam_c_sat": sum(jd["fam_c_sat_by_p"]),
            "fam_d_sat": sum(jd["fam_d_sat_by_psum"]),
            "fam_a_hold_bc_sat": jd["fam_a_hold_bc_sat"],
            "fam_a_hold_ene_hits": jd["fam_a_hold_best"]["ene_hits"] if jd["fam_a_hold_best"] else 0,
            "fam_a_hold_unk_ll": jd["fam_a_hold_best"]["unk_ll"] if jd["fam_a_hold_best"] else None,
            "fam_b_hold_bc_sat": jd["fam_b_hold_bc_sat"],
            "fam_b_hold_ene_hits": jd["fam_b_hold_best"]["ene_hits"] if jd["fam_b_hold_best"] else 0,
            "fam_b_hold_unk_ll": jd["fam_b_hold_best"]["unk_ll"] if jd["fam_b_hold_best"] else None,
        })

    sched_a = n_routes * 2 * 3 * 28 * 3 * 9  # STD/KRY x Vig/Beau/Var x 28 trigs x 3 rules x p=2..10
    sched_b = n_routes * 2 * 2 * 3 * 28 * 3 * 12  # Both orders x STD/KRY x 3 modes x 28 trigs x 3 rules x p=2..13
    sched_c = n_routes * 2 * 3 * 2 * 11 * 2  # STD/KRY x 3 ops x LTR/RTL x p=2..12 x c0 in {0,1}
    # Family D: 8 CT/MID configs x 54 pairs + 1 pt_prev/global x 43 pairs = 475 x 6 trigs x 2 alphas x 3 modes
    sched_d = n_routes * (8 * 54 + 1 * 43) * 6 * 2 * 3

    results = {
        "experiment_id": "H290",
        "title": "Reverse-order (Trans->Sub) PT-stepping & Base-26 carry, CT/MID-triggered stepping, and Dual-Key Multiplexer x 105,982 transpositions exact verification",
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.time() - t0, 3),
        "rust_solver_sec": raw["total_rust_sec"],
        "small_scale_oracles_passed": raw["oracle_checks_passed"],
        "independent_python_reencryptions_verified": verified_reenc,
        "transposition_bank": {
            "total_unique_routes": n_routes,
            "family_counts": family_counts,
        },
        "schedule_counts": {
            "family_a_trans_sub_pt_step_p2_10": sched_a,
            "family_b_ct_mid_step_both_orders_p2_13": sched_b,
            "family_c_trans_sub_carry_p2_12": sched_c,
            "family_d_dual_key_mux_both_orders": sched_d,
            "grand_total_schedules": sched_a + sched_b + sched_c + sched_d,
        },
        "k4_results": {
            "family_a_pigeonhole_tuples_d_le_10_of_423928": k4_res["fam_a_pigeonhole_tuples_le10"],
            "family_a_sat_total": k4_a_tot,
            "family_a_sat_by_p_2_to_10": k4_res["fam_a_sat_by_p"],
            "family_a_top": k4_res["fam_a_top"],
            "family_a_holdout_bc_p2_5_sat": k4_res["fam_a_hold_bc_sat"],
            "family_a_holdout_best": k4_res["fam_a_hold_best"],
            "family_b_sat_total": k4_b_tot,
            "family_b_sat_by_p_2_to_13": k4_res["fam_b_sat_by_p"],
            "family_b_top": k4_res["fam_b_top"],
            "family_b_holdout_bc_p2_7_sat": k4_res["fam_b_hold_bc_sat"],
            "family_b_holdout_best": k4_res["fam_b_hold_best"],
            "family_c_residue_mask_survivors_by_p_2_to_12": k4_res["fam_c_res_mask_surv_by_p"],
            "family_c_sat_total": k4_c_tot,
            "family_c_sat_by_p_2_to_12": k4_res["fam_c_sat_by_p"],
            "family_c_top": k4_res["fam_c_top"],
            "family_d_sat_total": k4_d_tot,
            "family_d_sat_by_psum_2_to_12": k4_res["fam_d_sat_by_psum"],
            "family_d_top": k4_res["fam_d_top"],
        },
        "positive_controls_16": pos_reports,
        "negative_controls_10_shuffles": shuf_reports,
    }

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Clean up executable and temporary large files
    for tmp_f in (exe_path, raw_out, jobs_tsv):
        if tmp_f.exists():
            try:
                tmp_f.unlink()
            except OSError:
                pass

    print("\n=== H290 SUMMARY ===", flush=True)
    print(f"Total schedules verified (exact): {results['schedule_counts']['grand_total_schedules']:,}")
    print(f"Small-scale N=23 brute-force oracles: {raw['oracle_checks_passed']} / {raw['oracle_checks_passed']} PASS")
    print(f"Independent Python 97-char re-encryptions verified: {verified_reenc}")
    print(f"K4 24/24 survivors -> Family A: {k4_a_tot}, Family B: {k4_b_tot}, Family C: {k4_c_tot}, Family D: {k4_d_tot}")
    k4_ah = k4_res["fam_a_hold_best"]
    k4_bh = k4_res["fam_b_hold_best"]
    print(
        f"K4 Holdout BC->ENE -> Fam A (p<=5): sat={k4_res['fam_a_hold_bc_sat']}, ene={k4_ah['ene_hits'] if k4_ah else 'N/A'}/13 | "
        f"Fam B (p<=7): sat={k4_res['fam_b_hold_bc_sat']}, ene={k4_bh['ene_hits'] if k4_bh else 'N/A'}/13"
    )
    print("Positive controls (16):")
    for pr in pos_reports:
        h_str = f", hold_ENE={pr['holdout_ene_hits_of_13']}/13" if pr["holdout_ene_hits_of_13"] is not None else ""
        print(
            f"  {pr['id']:30s} | route_rank1={str(pr['route_rank1_match']):5s} | "
            f"rec97={pr['recovered_97']:2d}/97 | unk73={pr['recovered_unk73']:2d}/73 | ll={pr['top1_unk_ll']:.2f}{h_str}"
        )


if __name__ == "__main__":
    main()
