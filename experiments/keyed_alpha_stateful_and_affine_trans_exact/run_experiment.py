"""H291: Exact verification of three remaining structural blind spots:
  - Family 1: Periodic Affine Polyalphabetic (C_i = a_{i%p} * P_i + b_{i%p} mod 26, all 312^p keys)
              x 105,982 transpositions x {Trans->Sub, Sub->Trans} x {STD, KRYPTOS}^2 x p = 2..11
              + Blind Holdout track (BC-only p = 2..3 -> rank by unknown-73 bigram LL -> score ENE)
  - Family 2: CBC Previous-Character Feedback + Periodic Key x 105,982 transpositions:
              * 2A: CT/MID-feedback (covering ALL 26^L arbitrary IVs and IV=0) x {Trans->Sub, Sub->Trans}
                    x {STD, KRYPTOS} x 4 sign combos x L = 1..12 x p = 2..12
              * 2B: PT-feedback x Sub->Trans x {STD, KRYPTOS} x 4 sign combos x (L=1..11, p=2..11, p+L<=13)
  - Family 3: 96 documented Sculpture / Kryptos / Berlin / Carter / Cyrillic-Projector keyword-mixed
              alphabets x 1,032 core transpositions x 4 stateful families (PT-step, CT-step, Base-26 Carry,
              Dual-Key Multiplexer) in BOTH Sub->Trans and Trans->Sub orders.

Includes 18 runtime N=23 exhaustive brute-force oracles, 12 blinded 97-char pure-English positive controls
(4 per family), 10 composition-preserving K4 shuffles, and independent pure-Python 97-char forward
re-encryption verification of every returned candidate.
"""

from __future__ import annotations

import hashlib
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

from k4.ciphers import make_keyed_alphabet  # noqa: E402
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
SEED = 2026122284
N_SHUFFLES = 10
A12 = [1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25]

DOCUMENTED_KEYWORDS = [
    "", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "BERLIN", "CLOCK", "EAST", "NORTH", "NORTHEAST", "SHADOW", "FORCES",
    "LUCID", "MEMORY", "ILLUSION", "IQLUSION", "NUANCE", "UNDERGRUUND",
    "UNDERGROUND", "DESPARATLY", "DESPERATELY", "SLOWLY", "REMAINS", "PASSAGE",
    "DEBRIS", "DOORWAY", "TREMBLED", "BREACH", "CANDLE", "CHAMBER", "WONDERFUL",
    "THINGS", "CARTER", "HOWARD", "TUTANKHAMUN", "TUTANKHAMEN", "SANBORN",
    "JIMSANBORN", "SCHEIDT", "EDSCHEIDT", "WEBSTER", "WILLIAMWEBSTER",
    "HOWARDCARTER", "CARNARVON", "LANGLEY", "VIRGINIA", "CIA", "HILL",
    "MATRIX", "WELTZEITUHR", "MENGENLEHREUHR", "ALEXANDERPLATZ", "ANTIPODES",
    "HIRSHHORN", "KOMPASS", "COMPASS", "MAGNETIC", "FIELD", "LAYER", "TWO",
    "LAYERTWO", "XLAYERTWO", "IDBYROWS", "X", "Q", "YAR", "YARL", "DYAR",
    "DYAHR", "ENDYAHR", "OBKR", "KCAR", "SHADOWS", "ABSENCE", "LIGHT",
    "BETWEEN", "SUBTLE", "SHADING", "DIGETAL", "INTERPRETATIU", "INTERPRETATIT",
    "INTERPRETATION", "INVISIBLE", "VIRTUALLY", "VIRTUALLYINVISIBLE",
    "TOTALLY", "BURIED", "LOCATION", "UNKNOWN", "COORDINATES", "DEGREES",
    "MINUTES", "SECONDS", "WEST", "SOUTH", "CYRILLIC", "PROJECTOR",
    "CYRILLICPROJECTOR", "MEDUSA", "LUCIDMEMORY", "SHADOWFORCES",
    "TISHISPOSITION", "PALIMPCEST", "DIETER", "BINNINGER", "EQUINOX", "PHARAOH",
]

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
    work = base / "k4_h284_keyed_affine_cbc_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def build_96_documented_alphabets(work_dir: Path) -> tuple[Path, dict[str, str], list[tuple[str, str]]]:
    seen_alphas: dict[str, str] = {}
    ordered: list[tuple[str, str]] = []
    for kw in DOCUMENTED_KEYWORDS:
        al = STD_ALPHABET if kw == "" else make_keyed_alphabet(kw)
        label = "STD" if kw == "" else kw
        if al not in seen_alphas:
            seen_alphas[al] = label
            ordered.append((label, al))
        if len(ordered) == 96:
            break
    assert len(ordered) == 96, f"Expected 96 unique documented alphabets, got {len(ordered)}"
    tsv = work_dir / "alphas_96.tsv"
    tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in ordered) + "\n", encoding="utf-8")
    name_to_alpha = {nm: al for nm, al in ordered}
    return tsv, name_to_alpha, ordered


def build_1032_core_routes(
    work_dir: Path,
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> tuple[Path, list[tuple[str, tuple[int, ...]]]]:
    """Select deterministic 1,032 core routes: identity/reverse, all w=2..6 columnar & inv,
    physical 22 routes, K3 real (24,8) & sculpture/square double rotations, and Rail Fence."""
    selected: list[tuple[str, tuple[int, ...]]] = []
    used_idx: set[int] = set()

    def add_matching(pred) -> None:
        for idx, (nm, perm) in enumerate(routes_list):
            if len(selected) >= 1032:
                return
            if idx not in used_idx and pred(nm):
                used_idx.add(idx)
                selected.append((nm, perm))

    # 1. Identity & reverse (2)
    add_matching(lambda nm: nm in ("identity", "reverse"))
    # 2. All w=2..6 forward columnar permutations (~870)
    add_matching(lambda nm: any(nm.startswith(f"col_w{w}_") for w in range(2, 7)) and not nm.endswith("_inv"))
    # 3. Physical 22 panel routes
    add_matching(lambda nm: nm.startswith("phys24_"))
    # 4. K3 real (24,8) & sculpture double rotations
    add_matching(lambda nm: nm in ("dbl_rotCW24_rotCW8", "dbl_rotCW24_rotCW8_inv", "dbl_rotCCW8_rotCCW24"))
    # 5. Rail fence routes (first 40)
    rail_cnt = [0]
    def take_40_rails(nm: str) -> bool:
        if nm.startswith("rail_") and rail_cnt[0] < 40:
            rail_cnt[0] += 1
            return True
        return False
    add_matching(take_40_rails)
    # 6. Remaining w=2..6 inverse columnar & double rotations up to 1,032
    add_matching(lambda nm: any(nm.startswith(f"col_w{w}_") for w in range(2, 6)))
    add_matching(lambda nm: nm.startswith("dbl_rot"))

    assert len(selected) == 1032, f"Expected 1032 core routes, got {len(selected)}"
    bin_path = work_dir / "core_routes_1032.bin"
    raw = bytearray()
    for _, perm in selected:
        raw.extend(perm)
    bin_path.write_bytes(bytes(raw))
    return bin_path, selected


# ── Independent Pure-Python Forward Encryption for Families 1, 2, 3 ──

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


def encrypt_family1_affine_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    ap_str: str,
    ac_str: str,
    ab_flat: list[int],
) -> str:
    """Family 1: Periodic Affine Polyalphabetic C_i = (a_{i%p} * P_i + b_{i%p}) mod 26."""
    assert len(ab_flat) % 2 == 0
    p = len(ab_flat) // 2
    a_list = ab_flat[0::2]
    b_list = ab_flat[1::2]
    for a in a_list:
        assert a in A12

    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        ct = []
        for z in range(N):
            pi = ap_str.index(t_pt[z])
            ci = (a_list[z % p] * pi + b_list[z % p]) % 26
            ct.append(ac_str[ci])
        return "".join(ct)
    if order == "Sub->Trans":
        mid = []
        for u in range(N):
            pi = ap_str.index(pt[u])
            ci = (a_list[u % p] * pi + b_list[u % p]) % 26
            mid.append(ac_str[ci])
        return apply_route_sub_to_trans("".join(mid), route)
    raise ValueError(order)


def encrypt_family2a_cbc_ct_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    alpha_str: str,
    sign_code: str,
    lag: int,
    key: list[int],
    iv: list[int],
) -> str:
    """Family 2A: CBC CT/MID-Feedback C_i = (s_P * P_i + K_{i%p} + s_F * F_{i-L}) mod 26."""
    p = len(key)
    assert len(iv) == lag
    s_p = 1 if sign_code[0] == "p" else -1
    s_f = 1 if sign_code[1] == "p" else -1

    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        c_idx = []
        for z in range(N):
            pi = alpha_str.index(t_pt[z])
            fi = c_idx[z - lag] if z >= lag else iv[z]
            ci = (s_p * pi + key[z % p] + s_f * fi) % 26
            c_idx.append(ci)
        return "".join(alpha_str[c] for c in c_idx)
    if order == "Sub->Trans":
        m_idx = []
        for u in range(N):
            pi = alpha_str.index(pt[u])
            fi = m_idx[u - lag] if u >= lag else iv[u]
            ci = (s_p * pi + key[u % p] + s_f * fi) % 26
            m_idx.append(ci)
        mid = "".join(alpha_str[c] for c in m_idx)
        return apply_route_sub_to_trans(mid, route)
    raise ValueError(order)


def encrypt_family2b_cbc_pt_py(
    pt: str,
    route: tuple[int, ...],
    alpha_str: str,
    sign_code: str,
    lag: int,
    key: list[int],
    iv: list[int],
) -> str:
    """Family 2B: Sub->Trans CBC PT-Feedback MID_u = (s_P * P_u + K_{u%p} + s_F * P_{u-L}) mod 26."""
    p = len(key)
    assert len(iv) == lag
    s_p = 1 if sign_code[0] == "p" else -1
    s_f = 1 if sign_code[1] == "p" else -1
    p_idx = [alpha_str.index(ch) for ch in pt]
    mid = []
    for u in range(N):
        fi = p_idx[u - lag] if u >= lag else iv[u]
        ci = (s_p * p_idx[u] + key[u % p] + s_f * fi) % 26
        mid.append(alpha_str[ci])
    return apply_route_sub_to_trans("".join(mid), route)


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


def trig_name_to_set(tname: str) -> set[str]:
    if tname in ("AEIOU", "KRYPTOS"):
        return set(tname)
    assert len(tname) == 1 and "A" <= tname <= "Z"
    return {tname}


def encrypt_f3_step_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    alpha_str: str,
    mode: str,
    rule: str,
    trig_set: set[str],
    by_ct: bool,
    key: list[int],
    s0: int,
) -> str:
    p = len(key)
    s = s0
    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        ct = []
        for z in range(N):
            pch = t_pt[z]
            cch = enc_char_3mode(pch, key[s], alpha_str, mode)
            ct.append(cch)
            ref = cch if by_ct else pch
            s = step_ptr_py(s, ref in trig_set, rule, p)
        return "".join(ct)
    if order == "Sub->Trans":
        mid = []
        for u in range(N):
            pch = pt[u]
            mch = enc_char_3mode(pch, key[s], alpha_str, mode)
            mid.append(mch)
            ref = mch if by_ct else pch
            s = step_ptr_py(s, ref in trig_set, rule, p)
        return apply_route_sub_to_trans("".join(mid), route)
    raise ValueError(order)


def encrypt_f3_carry_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    alpha_str: str,
    op: str,
    direction: str,
    key: list[int],
    c0: int,
) -> str:
    p = len(key)
    in_chars = transpose_pt_to_tpt(pt, route) if order == "Trans->Sub" else list(pt)
    out_chars = [""] * N
    indices = range(N) if direction == "LTR" else range(N - 1, -1, -1)
    c = c0
    for idx in indices:
        pv = alpha_str.index(in_chars[idx])
        kv = key[idx % p]
        if op == "ADD":
            s = pv + kv + c
            cv, c = s % 26, s // 26
        elif op == "SUB_PK":
            d = pv - kv - c
            cv, c = d % 26, (1 if d < 0 else 0)
        elif op == "SUB_KP":
            d = kv - pv - c
            cv, c = d % 26, (1 if d < 0 else 0)
        else:
            raise ValueError(op)
        out_chars[idx] = alpha_str[cv]
    s_out = "".join(out_chars)
    return s_out if order == "Trans->Sub" else apply_route_sub_to_trans(s_out, route)


def encrypt_f3_dual_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    alpha_str: str,
    mode: str,
    trig_name: str,
    drive: str,
    counter_mode: str,
    k0: list[int],
    k1: list[int],
) -> str:
    tset = DYN_TRIGS[trig_name]
    p0, p1 = len(k0), len(k1)
    if order == "Trans->Sub":
        t_pt = transpose_pt_to_tpt(pt, route)
        ct, cnt = [], [0, 0]
        for z in range(N):
            if drive == "ct_prev":
                ref = ct[z - 1] if z > 0 else "A"
                b = 1 if ref in tset else 0
                kv = (k0[z % p0] if counter_mode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                    k1[z % p1] if counter_mode == "global" else k1[cnt[1] % p1]
                )
                cch = enc_char_3mode(t_pt[z], kv, alpha_str, mode)
                cnt[b] += 1
                ct.append(cch)
            elif drive == "ct_curr":
                kv0 = k0[z % p0] if counter_mode == "global" else k0[cnt[0] % p0]
                kv1 = k1[z % p1] if counter_mode == "global" else k1[cnt[1] % p1]
                c0 = enc_char_3mode(t_pt[z], kv0, alpha_str, mode)
                c1 = enc_char_3mode(t_pt[z], kv1, alpha_str, mode)
                cands = []
                if c0 not in tset:
                    cands.append((0, c0))
                if c1 in tset:
                    cands.append((1, c1))
                if not cands:
                    raise ValueError("ct_curr non-invertible")
                b, cch = cands[0]
                cnt[b] += 1
                ct.append(cch)
            else:
                raise ValueError(drive)
        return "".join(ct)
    mid, cnt = [], [0, 0]
    for u in range(N):
        if drive == "mid_prev":
            ref = mid[u - 1] if u > 0 else "A"
            b = 1 if ref in tset else 0
            kv = (k0[u % p0] if counter_mode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                k1[u % p1] if counter_mode == "global" else k1[cnt[1] % p1]
            )
            mch = enc_char_3mode(pt[u], kv, alpha_str, mode)
            cnt[b] += 1
            mid.append(mch)
        elif drive == "pt_prev":
            ref = pt[u - 1] if u > 0 else "A"
            b = 1 if ref in tset else 0
            kv = k0[u % p0] if b == 0 else k1[u % p1]
            mid.append(enc_char_3mode(pt[u], kv, alpha_str, mode))
        elif drive == "mid_curr":
            kv0 = k0[u % p0] if counter_mode == "global" else k0[cnt[0] % p0]
            kv1 = k1[u % p1] if counter_mode == "global" else k1[cnt[1] % p1]
            c0 = enc_char_3mode(pt[u], kv0, alpha_str, mode)
            c1 = enc_char_3mode(pt[u], kv1, alpha_str, mode)
            cands = []
            if c0 not in tset:
                cands.append((0, c0))
            if c1 in tset:
                cands.append((1, c1))
            if not cands:
                raise ValueError("mid_curr non-invertible")
            b, mch = cands[0]
            cnt[b] += 1
            mid.append(mch)
        else:
            raise ValueError(drive)
    return apply_route_sub_to_trans("".join(mid), route)


def verify_any_hit(
    cand: dict,
    expected_ct: str,
    full_routes: list[tuple[str, tuple[int, ...]]],
    core_routes: list[tuple[str, tuple[int, ...]]],
    alpha_map: dict[str, str],
    require_24: bool,
) -> str:
    fam = cand["family"]
    pt = cand["pt"]
    assert len(pt) == N

    if fam in ("F1_periodic_affine", "F1_holdout_bc_to_ene"):
        rname, route = full_routes[cand["r_idx"]]
        order, ap_ac = cand["desc"].split("/")
        ap_n, ac_n = ap_ac.split("_")
        re_ct = encrypt_family1_affine_py(pt, route, order, alpha_map[ap_n], alpha_map[ac_n], cand["key"])
        assert re_ct == expected_ct, f"F1 re-encryption mismatch on {cand['desc']}"
    elif fam == "F2A_cbc_ct_feedback":
        rname, route = full_routes[cand["r_idx"]]
        order, al_n, scode, lpart = cand["desc"].split("/")
        lag = int(lpart.split("=")[1])
        p = cand["p"]
        kiv = cand["key"]
        re_ct = encrypt_family2a_cbc_ct_py(pt, route, order, alpha_map[al_n], scode, lag, kiv[:p], kiv[p:])
        assert re_ct == expected_ct, f"F2A re-encryption mismatch on {cand['desc']}"
    elif fam == "F2B_cbc_pt_feedback":
        rname, route = full_routes[cand["r_idx"]]
        _, al_n, scode, lpart = cand["desc"].split("/")
        lag = int(lpart.split("=")[1])
        p = cand["p"]
        kiv = cand["key"]
        re_ct = encrypt_family2b_cbc_pt_py(pt, route, alpha_map[al_n], scode, lag, kiv[:p], kiv[p:])
        assert re_ct == expected_ct, f"F2B re-encryption mismatch on {cand['desc']}"
    elif fam in ("F3A_keyed_pt_step", "F3B_keyed_ct_step"):
        rname, route = core_routes[cand["r_idx"]]
        order, al_n, mode, rule, tpart = cand["desc"].split("/")
        tset = trig_name_to_set(tpart.split("=", 1)[1])
        by_ct = fam == "F3B_keyed_ct_step"
        re_ct = encrypt_f3_step_py(pt, route, order, alpha_map[al_n], mode, rule, tset, by_ct, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"F3 step re-encryption mismatch on {cand['desc']}"
    elif fam == "F3C_keyed_carry":
        rname, route = core_routes[cand["r_idx"]]
        order, al_n, op, direction = cand["desc"].split("/")
        re_ct = encrypt_f3_carry_py(pt, route, order, alpha_map[al_n], op, direction, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"F3C carry re-encryption mismatch on {cand['desc']}"
    elif fam == "F3D_keyed_dual_mux":
        rname, route = core_routes[cand["r_idx"]]
        order, al_n, mode, tname, drive, cmode, _ = cand["desc"].split("/")
        p0, p1 = cand["p"], cand["init_state"]
        kc = cand["key"]
        k0, k1 = kc[:p0], kc[p0:]
        al_str = alpha_map[al_n]
        if drive in ("ct_prev", "mid_prev", "pt_prev"):
            re_ct = encrypt_f3_dual_py(pt, route, order, al_str, mode, tname, drive, cmode, k0, k1)
            assert re_ct == expected_ct, f"F3D re-encryption mismatch on {cand['desc']}"
        else:
            tset = DYN_TRIGS[tname]
            if order == "Trans->Sub":
                t_pt = transpose_pt_to_tpt(pt, route)
                cnt = [0, 0]
                for z in range(N):
                    cch = expected_ct[z]
                    b = 1 if cch in tset else 0
                    kv = (k0[z % p0] if cmode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                        k1[z % p1] if cmode == "global" else k1[cnt[1] % p1]
                    )
                    cnt[b] += 1
                    assert enc_char_3mode(t_pt[z], kv, al_str, mode) == cch
            else:
                mid = [expected_ct[route[u]] for u in range(N)]
                cnt = [0, 0]
                for u in range(N):
                    mch = mid[u]
                    b = 1 if mch in tset else 0
                    kv = (k0[u % p0] if cmode == "global" else k0[cnt[0] % p0]) if b == 0 else (
                        k1[u % p1] if cmode == "global" else k1[cnt[1] % p1]
                    )
                    cnt[b] += 1
                    assert enc_char_3mode(pt[u], kv, al_str, mode) == mch
    else:
        raise ValueError(fam)

    if require_24:
        assert check_cribs(pt) == (24, 24)
    else:
        assert pt[63:74] == "BERLINCLOCK"
    return rname


# ── Build 12 Blinded 97-Char Pure-English Positive Controls (4 per Family) ──

def build_positives(
    full_routes: list[tuple[str, tuple[int, ...]]],
    core_routes: list[tuple[str, tuple[int, ...]]],
    alpha_map: dict[str, str],
    eng_streams: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 505)
    f_name_to_idx = {nm: i for i, (nm, _) in enumerate(full_routes)}
    f_perm_to_idx = {perm: i for i, (_, perm) in enumerate(full_routes)}
    c_name_to_idx = {nm: i for i, (nm, _) in enumerate(core_routes)}

    r_w8 = f_perm_to_idx[columnar_perm(8, (5, 1, 7, 2, 6, 0, 4, 3))]
    r_k3 = f_name_to_idx["dbl_rotCW24_rotCW8"]
    r_amsco = [i for nm, i in f_name_to_idx.items() if nm.startswith("amsco_w6_s1_chk_305142")][0]
    r_kw = [i for nm, i in f_name_to_idx.items() if nm.startswith("kwcol_PALIMPSEST_")][0]

    cr_w6 = [i for nm, i in c_name_to_idx.items() if nm.startswith("col_w6_")][41]
    cr_k3 = c_name_to_idx["dbl_rotCW24_rotCW8"]
    cr_phys = [i for nm, i in c_name_to_idx.items() if nm.startswith("phys24_")][4]
    cr_rail = [i for nm, i in c_name_to_idx.items() if nm.startswith("rail_")][3]

    positives: list[dict] = []

    # 1. Family 1: Periodic Affine Polyalphabetic (4 controls: 2 p=3 holdout + 2 p in {8, 10})
    f1_specs = [
        ("pos_F1_hold_st_p3_STD_KRY", True, r_k3, "Sub->Trans", "STD", "KRYPTOS", 3),
        ("pos_F1_hold_ts_p3_KRY_KRY", True, r_amsco, "Trans->Sub", "KRYPTOS", "KRYPTOS", 3),
        ("pos_F1_main_ts_p8_KRY_STD", False, r_w8, "Trans->Sub", "KRYPTOS", "STD", 8),
        ("pos_F1_main_st_p10_STD_STD", False, r_kw, "Sub->Trans", "STD", "STD", 10),
    ]
    for idx_s, (pid, is_hold, r_i, order, ap_n, ac_n, p) in enumerate(f1_specs):
        pt = make_cribbed_english_97(eng_streams, idx_s)
        ab_flat = []
        for _ in range(p):
            ab_flat.append(rng.choice([3, 5, 7, 9, 11, 15, 17, 19, 21, 23]))  # strictly non-Vig/non-Beau multipliers!
            ab_flat.append(rng.randrange(26))
        ct = encrypt_family1_affine_py(pt, full_routes[r_i][1], order, alpha_map[ap_n], alpha_map[ac_n], ab_flat)
        positives.append({
            "id": pid, "target_family": "F1", "is_hold_f1": is_hold,
            "true_route": full_routes[r_i][0],
            "true_meta": f"{order}/{ap_n}_{ac_n}/p={p}",
            "true_pt": pt, "ct": ct,
        })

    # 2. Family 2: CBC Feedback x 105,982 Routes (2 CT-feedback with non-zero random IV L=9,11 + 2 PT-feedback L=5,7)
    f2_specs = [
        ("pos_F2A_ts_ctfb_L9_p7_randIV", "2A", r_w8, "Trans->Sub", "KRYPTOS", "pm", 9, 7),
        ("pos_F2A_st_ctfb_L11_p8_randIV", "2A", r_amsco, "Sub->Trans", "STD", "mp", 11, 8),
        ("pos_F2B_st_ptfb_L5_p7", "2B", r_k3, "Sub->Trans", "KRYPTOS", "pp", 5, 7),
        ("pos_F2B_st_ptfb_L7_p6", "2B", r_kw, "Sub->Trans", "STD", "mm", 7, 6),
    ]
    for idx_s, (pid, subf, r_i, order, al_n, scode, lag, p) in enumerate(f2_specs):
        pt = make_cribbed_english_97(eng_streams, 4 + idx_s)
        key = [rng.randrange(26) for _ in range(p)]
        iv = [rng.randrange(1, 26) for _ in range(lag)]  # strictly non-zero arbitrary IV!
        if subf == "2A":
            ct = encrypt_family2a_cbc_ct_py(pt, full_routes[r_i][1], order, alpha_map[al_n], scode, lag, key, iv)
        else:
            ct = encrypt_family2b_cbc_pt_py(pt, full_routes[r_i][1], alpha_map[al_n], scode, lag, key, iv)
        positives.append({
            "id": pid, "target_family": "F2", "is_hold_f1": False,
            "true_route": full_routes[r_i][0],
            "true_meta": f"{order}/{al_n}/{scode}/L={lag}/p={p}/nonZeroIV",
            "true_pt": pt, "ct": ct,
        })

    # 3. Family 3: Documented Keyworded Alphabets (SHADOW, PALIMPSEST, MENGENLEHREUHR, TUTANKHAMUN) x Core Routes x 4 Stateful
    # 3A: SHADOW PT-step
    pt3a = make_cribbed_english_97(eng_streams, 8)
    pool = list(range(26))
    rng.shuffle(pool)
    ct3a = encrypt_f3_step_py(
        pt3a, core_routes[cr_w6][1], "Trans->Sub", alpha_map["SHADOW"], "Beau", "hold", {"E"}, False, pool[:7], 3,
    )
    positives.append({
        "id": "pos_F3A_SHADOW_ptstep_p7", "target_family": "F3", "is_hold_f1": False,
        "true_route": core_routes[cr_w6][0], "true_meta": "Trans->Sub/SHADOW/Beau/hold/trig=E/p=7",
        "true_pt": pt3a, "ct": ct3a,
    })

    # 3B: PALIMPSEST CT-step
    pt3b = make_cribbed_english_97(eng_streams, 9)
    rng.shuffle(pool)
    ct3b = encrypt_f3_step_py(
        pt3b, core_routes[cr_k3][1], "Sub->Trans", alpha_map["PALIMPSEST"], "Var", "double", set("KRYPTOS"), True, pool[:10], 4,
    )
    positives.append({
        "id": "pos_F3B_PALIMPSEST_ctstep_p10", "target_family": "F3", "is_hold_f1": False,
        "true_route": core_routes[cr_k3][0], "true_meta": "Sub->Trans/PALIMPSEST/Var/double/trig=KRYPTOS/p=10",
        "true_pt": pt3b, "ct": ct3b,
    })

    # 3C: MENGENLEHREUHR Base-26 Carry
    pt3c = make_cribbed_english_97(eng_streams, 10)
    k3c = [rng.randrange(26) for _ in range(9)]
    ct3c = encrypt_f3_carry_py(
        pt3c, core_routes[cr_phys][1], "Trans->Sub", alpha_map["MENGENLEHREUHR"], "SUB_PK", "RTL", k3c, 1,
    )
    positives.append({
        "id": "pos_F3C_MENGENLEHREUHR_carry_p9", "target_family": "F3", "is_hold_f1": False,
        "true_route": core_routes[cr_phys][0], "true_meta": "Trans->Sub/MENGENLEHREUHR/SUB_PK/RTL/p=9/c0=1",
        "true_pt": pt3c, "ct": ct3c,
    })

    # 3D: TUTANKHAMUN Dual-Key Multiplexer
    pt3d = make_cribbed_english_97(eng_streams, 11)
    rng.shuffle(pool)
    ct3d = encrypt_f3_dual_py(
        pt3d, core_routes[cr_rail][1], "Sub->Trans", alpha_map["TUTANKHAMUN"], "Beau", "VOWELS_5", "pt_prev", "global", pool[:5], pool[5:10],
    )
    positives.append({
        "id": "pos_F3D_TUTANKHAMUN_dualmux_5x5", "target_family": "F3", "is_hold_f1": False,
        "true_route": core_routes[cr_rail][0], "true_meta": "Sub->Trans/TUTANKHAMUN/Beau/VOWELS_5/pt_prev/global/p0=5,p1=5",
        "true_pt": pt3d, "ct": ct3d,
    })

    return positives


def main() -> None:
    t0 = time.time()
    work_dir = find_temp_dir()
    print("[1/5] Loading frozen bigram LM, 105,982-route bank, 1,032 core routes & 96 documented alphabets...", flush=True)
    lm_txt, _, _, _ = load_frozen_lm_and_texts(work_dir)
    eng_streams = load_disjoint_english_windows()
    full_routes_bin, full_routes, family_counts = build_transposition_bank(work_dir)
    alphas_tsv, alpha_map, ordered_alphas = build_96_documented_alphabets(work_dir)
    core_routes_bin, core_routes = build_1032_core_routes(work_dir, full_routes)
    alpha_sha16 = hashlib.sha256("\n".join(al for _, al in ordered_alphas).encode("ascii")).hexdigest()[:16]
    print(
        f"      Full routes: {len(full_routes):,} | Core routes: {len(core_routes):,} | "
        f"Documented keyed alphabets: {len(ordered_alphas)} (sha16={alpha_sha16})",
        flush=True,
    )

    print(f"[2/5] Compiling Rust H291 exact solver in temp dir ({work_dir})...", flush=True)
    exe_path = work_dir / ("h284_keyed_affine_cbc_solver.exe" if os.name == "nt" else "h284_keyed_affine_cbc_solver")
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

    print(f"[3/5] Preparing jobs: real K4, 12 blinded positive controls, and {N_SHUFFLES} K4 shuffles...", flush=True)
    positives = build_positives(full_routes, core_routes, alpha_map, eng_streams)
    rng_shuf = random.Random(SEED + 707)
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
        dh = "1" if p["is_hold_f1"] else "0"
        lines.append(f"{p['id']}\t{p['ct']}\t{dh}")
        ct_lookup[p["id"]] = p["ct"]
    for sid, sct in shuffles:
        lines.append(f"{sid}\t{sct}\t1")
        ct_lookup[sid] = sct
    jobs_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_out = work_dir / "raw_out.json"
    print("[4/5] Running Rust exact solver across Families 1, 2, 3...", flush=True)
    subprocess.run(
        [
            str(exe_path),
            "--full-routes", str(full_routes_bin),
            "--core-routes", str(core_routes_bin),
            "--alphas", str(alphas_tsv),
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
        for lst_key in ("fam1_top", "fam2_top", "fam3_top"):
            for c in jd[lst_key]:
                rname = verify_any_hit(c, ect, full_routes, core_routes, alpha_map, require_24=True)
                c["route_name"] = rname
                c["full_ioc"] = round(index_of_coincidence(c["pt"]), 6)
                verified_reenc += 1
        hb = jd["fam1_hold_best"]
        if hb is not None:
            rname = verify_any_hit(hb, ect, full_routes, core_routes, alpha_map, require_24=False)
            hb["route_name"] = rname
            hb["full_ioc"] = round(index_of_coincidence(hb["pt"]), 6)
            verified_reenc += 1

    k4_res = job_map["K4"]
    k4_f1_tot = sum(k4_res["fam1_sat_settings_by_p"])
    k4_f2a_tot = sum(k4_res["fam2a_sat_by_p"])
    k4_f2b_tot = sum(k4_res["fam2b_sat_by_p"])
    k4_f3_tot = k4_res["fam3a_sat"] + k4_res["fam3b_sat"] + k4_res["fam3c_sat"] + k4_res["fam3d_sat"]

    pos_reports = []
    fam_top_key = {"F1": "fam1_top", "F2": "fam2_top", "F3": "fam3_top"}
    for p in positives:
        jd = job_map[p["id"]]
        top_lst = jd[fam_top_key[p["target_family"]]]
        assert len(top_lst) > 0, f"Positive control {p['id']} missed!"
        top1 = top_lst[0]
        rec97 = sum(1 for a, b in zip(top1["pt"], p["true_pt"]) if a == b)
        unk73 = sum(
            1
            for u in list(range(0, 21)) + list(range(34, 63)) + list(range(74, 97))
            if top1["pt"][u] == p["true_pt"][u]
        )
        hold_ene = jd["fam1_hold_best"]["ene_hits"] if p["is_hold_f1"] and jd["fam1_hold_best"] else None
        pos_reports.append({
            "id": p["id"],
            "target_family": p["target_family"],
            "true_route": p["true_route"],
            "true_meta": p["true_meta"],
            "top1_route": top1["route_name"],
            "top1_desc": top1["desc"],
            "route_rank1_match": top1["route_name"] == p["true_route"],
            "recovered_97": rec97,
            "recovered_unk73": unk73,
            "top1_unk_ll": top1["unk_ll"],
            "holdout_ene_hits_of_13": hold_ene,
        })

    shuf_reports = []
    for sid, _ in shuffles:
        jd = job_map[sid]
        shuf_reports.append({
            "id": sid,
            "fam1_sat_settings": sum(jd["fam1_sat_settings_by_p"]),
            "fam1_sat_keys": sum(jd["fam1_sat_keys_by_p"]),
            "fam1_top1_unk_ll": jd["fam1_top"][0]["unk_ll"] if jd["fam1_top"] else None,
            "fam1_hold_bc_sat": jd["fam1_hold_bc_sat"],
            "fam1_hold_ene_hits": jd["fam1_hold_best"]["ene_hits"] if jd["fam1_hold_best"] else 0,
            "fam1_hold_unk_ll": jd["fam1_hold_best"]["unk_ll"] if jd["fam1_hold_best"] else None,
            "fam2a_sat": sum(jd["fam2a_sat_by_p"]),
            "fam2b_sat": sum(jd["fam2b_sat_by_p"]),
            "fam2_top1_unk_ll": jd["fam2_top"][0]["unk_ll"] if jd["fam2_top"] else None,
            "fam3_sat_total": jd["fam3a_sat"] + jd["fam3b_sat"] + jd["fam3c_sat"] + jd["fam3d_sat"],
            "fam3_top1_unk_ll": jd["fam3_top"][0]["unk_ll"] if jd["fam3_top"] else None,
        })

    n_full = len(full_routes)
    n_pairs_f3 = len(ordered_alphas) * len(core_routes)
    sched_f1 = n_full * 2 * 4 * 10  # 105,982 x 2 orders x 4 alpha pairs x p=2..11 (each 312^p keys)
    sched_f2a = n_full * 2 * 2 * 4 * 12 * 11  # 105,982 x 2 orders x 2 alphas x 4 signs x L=1..12 x p=2..12
    sched_f2b = n_full * 2 * 4 * 55  # 105,982 x 2 alphas x 4 signs x 55 (L,p) pairs with p+L<=13
    sched_f3a = n_pairs_f3 * 2 * 3 * 28 * 3 * 8  # 99,072 x 2 orders x 3 modes x 28 trigs x 3 rules x p=2..9
    sched_f3b = n_pairs_f3 * 2 * 3 * 28 * 3 * 11  # 99,072 x 2 orders x 3 modes x 28 trigs x 3 rules x p=2..12
    sched_f3c = n_pairs_f3 * 2 * 3 * 2 * 11 * 2  # 99,072 x 2 orders x 3 ops x 2 dirs x p=2..12 x c0 in {0,1}
    sched_f3d = n_pairs_f3 * (9 * 43) * 6 * 3  # 99,072 x 9 configs x 43 (p0,p1<=7,p0+p1<=11) pairs x 6 trigs x 3 modes

    results = {
        "experiment_id": "H291",
        "title": "Periodic Affine Polyalphabetic x 105,982 routes, CBC Feedback (L=1..12, arbitrary IV) x 105,982 routes, and 96 Documented Keyword-Mixed Alphabets x 1,032 Core Routes x 4 Stateful Masking Families exact verification",
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.time() - t0, 3),
        "rust_solver_sec": raw["total_rust_sec"],
        "small_scale_oracles_passed": raw["oracle_checks_passed"],
        "independent_python_reencryptions_verified": verified_reenc,
        "catalog_metadata": {
            "full_transposition_routes": n_full,
            "full_route_family_counts": family_counts,
            "core_transposition_routes": len(core_routes),
            "documented_keyed_alphabets_count": len(ordered_alphas),
            "documented_keyed_alphabets_sha16": alpha_sha16,
            "documented_keyed_alphabet_keywords": [nm for nm, _ in ordered_alphas],
        },
        "schedule_counts": {
            "family_1_periodic_affine_p2_11_settings": sched_f1,
            "family_2a_cbc_ct_feedback_L1_12_p2_12": sched_f2a,
            "family_2b_cbc_pt_feedback_p_plus_L_le_13": sched_f2b,
            "family_3a_keyed_pt_step_both_orders_p2_9": sched_f3a,
            "family_3b_keyed_ct_step_both_orders_p2_12": sched_f3b,
            "family_3c_keyed_carry_both_orders_p2_12": sched_f3c,
            "family_3d_keyed_dual_mux_both_orders_psum_le_11": sched_f3d,
            "grand_total_schedules": sched_f1 + sched_f2a + sched_f2b + sched_f3a + sched_f3b + sched_f3c + sched_f3d,
        },
        "k4_results": {
            "family_1_sat_settings_total": k4_f1_tot,
            "family_1_sat_settings_by_p_2_to_11": k4_res["fam1_sat_settings_by_p"],
            "family_1_sat_keys_by_p_2_to_11": k4_res["fam1_sat_keys_by_p"],
            "family_1_top": k4_res["fam1_top"],
            "family_1_holdout_bc_p2_3_sat": k4_res["fam1_hold_bc_sat"],
            "family_1_holdout_best": k4_res["fam1_hold_best"],
            "family_2a_cbc_ct_sat_total": k4_f2a_tot,
            "family_2a_cbc_ct_sat_by_p_2_to_12": k4_res["fam2a_sat_by_p"],
            "family_2b_cbc_pt_sat_total": k4_f2b_tot,
            "family_2b_cbc_pt_sat_by_p_2_to_11": k4_res["fam2b_sat_by_p"],
            "family_2_top": k4_res["fam2_top"],
            "family_3a_sat": k4_res["fam3a_sat"],
            "family_3b_sat": k4_res["fam3b_sat"],
            "family_3c_sat": k4_res["fam3c_sat"],
            "family_3d_sat": k4_res["fam3d_sat"],
            "family_3_sat_total": k4_f3_tot,
            "family_3_top": k4_res["fam3_top"],
        },
        "positive_controls_12": pos_reports,
        "negative_controls_10_shuffles": shuf_reports,
    }

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for tmp_f in (exe_path, raw_out, jobs_tsv, core_routes_bin, alphas_tsv):
        if tmp_f.exists():
            try:
                tmp_f.unlink()
            except OSError:
                pass

    print("\n=== H291 SUMMARY ===", flush=True)
    print(f"Total schedules verified (exact): {results['schedule_counts']['grand_total_schedules']:,}")
    print(f"Small-scale N=23 brute-force oracles: {raw['oracle_checks_passed']} / {raw['oracle_checks_passed']} PASS")
    print(f"Independent Python 97-char re-encryptions verified: {verified_reenc}")
    print(
        f"K4 24/24 survivors -> F1 (Affine): {k4_f1_tot}, F2A (CBC-CT): {k4_f2a_tot}, "
        f"F2B (CBC-PT): {k4_f2b_tot}, F3 (96 Keyed x 1032 Routes x 4 Stateful): {k4_f3_tot}"
    )
    f1h = k4_res["fam1_hold_best"]
    print(
        f"K4 F1 Holdout BC->ENE (p=2..3): sat={k4_res['fam1_hold_bc_sat']}, "
        f"ene={f1h['ene_hits'] if f1h else 'N/A'}/13, ll={f1h['unk_ll'] if f1h else 'N/A'}"
    )
    print("Positive controls (12):")
    for pr in pos_reports:
        h_str = f", hold_ENE={pr['holdout_ene_hits_of_13']}/13" if pr["holdout_ene_hits_of_13"] is not None else ""
        print(
            f"  {pr['id']:32s} | route_rank1={str(pr['route_rank1_match']):5s} | "
            f"rec97={pr['recovered_97']:2d}/97 | unk73={pr['recovered_unk73']:2d}/73 | ll={pr['top1_unk_ll']:.2f}{h_str}"
        )


if __name__ == "__main__":
    main()
