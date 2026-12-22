"""H288: Exact verification of three stateful / nonlinear hand-masking families
combined with the 105,982-route classical transposition bank:
  - Family A: Plaintext-triggered irregular key stepping (Reset / Hold / DoubleStep) x Sub->Trans (p = 2..10)
              + Blind Holdout track (BC-only p = 2..7 -> rank by unknown-73 bigram LL -> score ENE)
  - Family B: Dynamic 2-channel switching (2-alphabet STD<->KRY & 2-op Vig/Beau/Var)
              x Trans->Sub & Sub->Trans (ct_curr, ct_prev, mid_curr, mid_prev p=2..12; pt_prev p=2..11)
  - Family C: Base-26 carry/borrow-propagating polyalphabetic arithmetic (ADD, SUB_PK, SUB_KP x LTR/RTL)
              x Sub->Trans (p = 2..12, initial carry c0 in {0, 1})

Includes small-scale exhaustive brute-force oracles (N=23, p=3), 12 blinded 97-char pure-English
positive controls (4 per family), 10 composition-preserving K4 shuffles, and independent pure-Python
97-char forward re-encryption verification of every returned candidate.
"""

from __future__ import annotations

import json
import math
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
    CRIBS,
    CRIB_CHARS,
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
SEED = 2026122281
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h281_stateful_mask_trans_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


# ── Independent Pure-Python Forward Encryption for All 3 Families ──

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


def apply_route_sub_to_trans(mid: str, route: tuple[int, ...]) -> str:
    ct = [""] * len(mid)
    for u, ch in enumerate(mid):
        ct[route[u]] = ch
    return "".join(ct)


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
    alpha = ALPHAS[alpha_name]
    p = len(key)
    s = s0
    mid = []
    for pch in pt:
        mid.append(enc_char_3mode(pch, key[s], alpha, mode))
        if pch in trig_set:
            if rule == "reset":
                s = 0
            elif rule == "hold":
                pass
            elif rule == "double":
                s = (s + 2) % p
            else:
                raise ValueError(rule)
        else:
            s = (s + 1) % p
    return apply_route_sub_to_trans("".join(mid), route)


DYN_TRIGS: dict[str, set[str]] = {
    "KRYPTOS_7": set("KRYPTOS"),
    "VOWELS_5": set("AEIOU"),
    "FIRST_HALF_AM": set("ABCDEFGHIJKLM"),
    "STD_ODD": {c for i, c in enumerate(STD_ALPHABET) if i % 2 == 1},
    "KRY_ODD": {c for i, c in enumerate(KRYPTOS_ALPHABET) if i % 2 == 1},
    "YARLW_5": set("YARLW"),
}

SWITCH_META: dict[str, tuple[str, str, str, str]] = {
    "2Alpha_STD_KRY_Vig": ("STD", "Vig", "KRYPTOS", "Vig"),
    "2Alpha_KRY_STD_Vig": ("KRYPTOS", "Vig", "STD", "Vig"),
    "2Alpha_STD_KRY_Beau": ("STD", "Beau", "KRYPTOS", "Beau"),
    "2Alpha_KRY_STD_Beau": ("KRYPTOS", "Beau", "STD", "Beau"),
    "2Alpha_STD_KRY_Var": ("STD", "Var", "KRYPTOS", "Var"),
    "2Alpha_KRY_STD_Var": ("KRYPTOS", "Var", "STD", "Var"),
    "2Op_STD_Vig_Beau": ("STD", "Vig", "STD", "Beau"),
    "2Op_STD_Beau_Vig": ("STD", "Beau", "STD", "Vig"),
    "2Op_STD_Vig_Var": ("STD", "Vig", "STD", "Var"),
    "2Op_STD_Var_Vig": ("STD", "Var", "STD", "Vig"),
    "2Op_STD_Beau_Var": ("STD", "Beau", "STD", "Var"),
    "2Op_STD_Var_Beau": ("STD", "Var", "STD", "Beau"),
    "2Op_KRY_Vig_Beau": ("KRYPTOS", "Vig", "KRYPTOS", "Beau"),
    "2Op_KRY_Beau_Vig": ("KRYPTOS", "Beau", "KRYPTOS", "Vig"),
    "2Op_KRY_Vig_Var": ("KRYPTOS", "Vig", "KRYPTOS", "Var"),
    "2Op_KRY_Var_Vig": ("KRYPTOS", "Var", "KRYPTOS", "Vig"),
    "2Op_KRY_Beau_Var": ("KRYPTOS", "Beau", "KRYPTOS", "Var"),
    "2Op_KRY_Var_Beau": ("KRYPTOS", "Var", "KRYPTOS", "Beau"),
}


def encrypt_family_b_py(
    pt: str,
    route: tuple[int, ...],
    order: str,
    sw_name: str,
    trig_name: str,
    drive: str,
    counter_mode: str,
    key: list[int],
) -> str:
    a0_n, m0, a1_n, m1 = SWITCH_META[sw_name]
    a0, a1 = ALPHAS[a0_n], ALPHAS[a1_n]
    tset = DYN_TRIGS[trig_name]
    p = len(key)

    if order == "Trans->Sub":
        trans_pt = [""] * N
        for u, ch in enumerate(pt):
            trans_pt[route[u]] = ch
        ct = []
        cnt = [0, 0]
        for z in range(N):
            if drive == "ct_prev":
                ref = ct[z - 1] if z > 0 else "A"
                b = 1 if ref in tset else 0
                sl = (z % p) if counter_mode == "global" else (cnt[b] % p)
                cch = enc_char_3mode(trans_pt[z], key[sl], a1 if b else a0, m1 if b else m0)
                cnt[b] += 1
                ct.append(cch)
            elif drive == "ct_curr":
                # Note: for ct_curr, channel bit b depends on C[z] itself.
                # Try b=0 and b=1 (in Planted generation we pick one valid self-consistent branch;
                # in re-encryption verification we verify the exact produced ciphertext).
                sl0 = (z % p) if counter_mode == "global" else (cnt[0] % p)
                c0 = enc_char_3mode(trans_pt[z], key[sl0], a0, m0)
                sl1 = (z % p) if counter_mode == "global" else (cnt[1] % p)
                c1 = enc_char_3mode(trans_pt[z], key[sl1], a1, m1)
                cands = []
                if (c0 in tset) is False:
                    cands.append((0, c0))
                if (c1 in tset) is True:
                    cands.append((1, c1))
                if not cands:
                    raise ValueError("ct_curr non-invertible at position")
                b, cch = cands[0]
                cnt[b] += 1
                ct.append(cch)
            else:
                raise ValueError(drive)
        return "".join(ct)
    else:  # Sub->Trans
        mid = []
        cnt = [0, 0]
        for u in range(N):
            if drive == "mid_prev":
                ref = mid[u - 1] if u > 0 else "A"
                b = 1 if ref in tset else 0
                sl = (u % p) if counter_mode == "global" else (cnt[b] % p)
                mch = enc_char_3mode(pt[u], key[sl], a1 if b else a0, m1 if b else m0)
                cnt[b] += 1
                mid.append(mch)
            elif drive == "pt_prev":
                ref = pt[u - 1] if u > 0 else "A"
                b = 1 if ref in tset else 0
                sl = u % p
                mch = enc_char_3mode(pt[u], key[sl], a1 if b else a0, m1 if b else m0)
                mid.append(mch)
            elif drive == "mid_curr":
                sl0 = (u % p) if counter_mode == "global" else (cnt[0] % p)
                c0 = enc_char_3mode(pt[u], key[sl0], a0, m0)
                sl1 = (u % p) if counter_mode == "global" else (cnt[1] % p)
                c1 = enc_char_3mode(pt[u], key[sl1], a1, m1)
                cands = []
                if (c0 in tset) is False:
                    cands.append((0, c0))
                if (c1 in tset) is True:
                    cands.append((1, c1))
                if not cands:
                    raise ValueError("mid_curr non-invertible")
                b, mch = cands[0]
                cnt[b] += 1
                mid.append(mch)
            else:
                raise ValueError(drive)
        return apply_route_sub_to_trans("".join(mid), route)


def verify_family_b_decryption_matches_ct(
    cand: dict,
    expected_ct: str,
    route: tuple[int, ...],
) -> None:
    """Verify forward/pointwise consistency of Family B candidate against expected_ct.
    Note: for ct_curr / mid_curr, two plaintexts can occasionally collide into the same ciphertext
    when ch0 & ch1 map different plaintexts onto the trigger boundary, whereas decryption from CT is
    always deterministic and causal; so we verify that every single position u in 0..96 satisfies
    enc_channel(pt[u], key[slot], channel_determined_by_stream) == ct_at_u!
    """
    parts = cand["desc"].split("/")
    order, sw_name, trig_name, drive, counter_mode = parts[0], parts[1], parts[2], parts[3], parts[4]
    a0_n, m0, a1_n, m1 = SWITCH_META[sw_name]
    a0, a1 = ALPHAS[a0_n], ALPHAS[a1_n]
    tset = DYN_TRIGS[trig_name]
    key = cand["key"]
    p = len(key)
    pt = cand["pt"]

    if order == "Trans->Sub":
        cnt = [0, 0]
        trans_pt = [""] * N
        for u, ch in enumerate(pt):
            trans_pt[route[u]] = ch
        for z in range(N):
            ref = expected_ct[z] if drive == "ct_curr" else (expected_ct[z - 1] if z > 0 else "A")
            b = 1 if ref in tset else 0
            sl = (z % p) if counter_mode == "global" else (cnt[b] % p)
            cnt[b] += 1
            c_re = enc_char_3mode(trans_pt[z], key[sl], a1 if b else a0, m1 if b else m0)
            assert c_re == expected_ct[z], f"Family B Trans->Sub mismatch at z={z}"
    else:
        mid = [expected_ct[route[u]] for u in range(N)]
        cnt = [0, 0]
        for u in range(N):
            if drive == "mid_curr":
                ref = mid[u]
            elif drive == "mid_prev":
                ref = mid[u - 1] if u > 0 else "A"
            else:
                ref = pt[u - 1] if u > 0 else "A"
            b = 1 if ref in tset else 0
            sl = (u % p) if counter_mode == "global" else (cnt[b] % p)
            cnt[b] += 1
            m_re = enc_char_3mode(pt[u], key[sl], a1 if b else a0, m1 if b else m0)
            assert m_re == mid[u], f"Family B Sub->Trans mismatch at u={u}"


def encrypt_family_c_py(
    pt: str,
    route: tuple[int, ...],
    alpha_name: str,
    op: str,
    direction: str,
    key: list[int],
    c0: int,
) -> str:
    alpha = ALPHAS[alpha_name]
    p = len(key)
    p_vals = [alpha.index(ch) for ch in pt]
    m_vals = [0] * N
    idxs = range(N) if direction == "LTR" else range(N - 1, -1, -1)
    carry = c0
    for u in idxs:
        pv = p_vals[u]
        kv = key[u % p]
        if op == "ADD":
            s = pv + kv + carry
            m_vals[u] = s % 26
            carry = s // 26
        elif op == "SUB_PK":
            d = pv - kv - carry
            if d < 0:
                m_vals[u] = d + 26
                carry = 1
            else:
                m_vals[u] = d
                carry = 0
        elif op == "SUB_KP":
            d = kv - pv - carry
            if d < 0:
                m_vals[u] = d + 26
                carry = 1
            else:
                m_vals[u] = d
                carry = 0
        else:
            raise ValueError(op)
    mid = "".join(alpha[v] for v in m_vals)
    return apply_route_sub_to_trans(mid, route)


def verify_any_hit(
    cand: dict,
    expected_ct: str,
    routes_list: list[tuple[str, tuple[int, ...]]],
    require_24: bool,
) -> None:
    route = routes_list[cand["r_idx"]][1]
    fam = cand["family"]
    if fam.startswith("A_"):
        # desc = "{alpha}/{Vig|Beau}/{reset|hold|double}/trig={tname}"
        al, mode, rule, tpart = cand["desc"].split("/")
        tname = tpart.split("=", 1)[1]
        tset = set(tname)
        re_ct = encrypt_family_a_py(cand["pt"], route, al, mode, rule, tset, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"Family A re-encryption mismatch: {cand['desc']}"
    elif fam == "B_dyn_switch":
        verify_family_b_decryption_matches_ct(cand, expected_ct, route)
    elif fam == "C_base26_carry":
        # desc = "{alpha}/{op}/{LTR|RTL}/c0={c0}"
        al, op, direc, _ = cand["desc"].split("/")
        re_ct = encrypt_family_c_py(cand["pt"], route, al, op, direc, cand["key"], cand["init_state"])
        assert re_ct == expected_ct, f"Family C re-encryption mismatch: {cand['desc']}"
    else:
        raise ValueError(fam)
    if require_24:
        assert check_cribs(cand["pt"]) == (24, 24), f"24-crib failure in {fam}"


def build_positives(
    routes_list: list[tuple[str, tuple[int, ...]]],
    eng_streams: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 55)
    name_to_idx = {nm: i for i, (nm, _) in enumerate(routes_list)}
    r_map = {perm: i for i, (_, perm) in enumerate(routes_list)}

    r_w8 = r_map[columnar_perm(8, (6, 1, 7, 3, 0, 5, 2, 4))]
    r_k3 = name_to_idx["dbl_rotCW24_rotCW8"]
    r_amsco = [i for nm, i in name_to_idx.items() if nm.startswith("amsco_w6_s2_chk_415032")][0]
    r_kw = [i for nm, i in name_to_idx.items() if nm.startswith("kwcol_ABSCISSA") or nm.startswith("kwcol_PALIMPSEST_")][0]

    positives: list[dict] = []

    # 4 Family A positives (2 holdout p<=7 + 2 main p=9,10; includes Var)
    a_specs = [
        ("pos_A1_hold_p6", True, r_w8, "KRYPTOS", "Vig", "double", "AEIOU", 6, 3),
        ("pos_A2_hold_p7", True, r_k3, "STD", "Var", "hold", "E", 7, 5),
        ("pos_A3_main_p9", False, r_amsco, "KRYPTOS", "Beau", "reset", "T", 9, 2),
        ("pos_A4_main_p10", False, r_kw, "STD", "Vig", "double", "KRYPTOS", 10, 4),
    ]
    for idx, (pid, is_hold, r_idx, al, mode, rule, tstr, p, s0) in enumerate(a_specs):
        pt = make_cribbed_english_97(eng_streams, idx)
        key = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_family_a_py(pt, routes_list[r_idx][1], al, mode, rule, set(tstr), key, s0)
        positives.append({
            "id": pid, "family": "A", "is_hold": is_hold, "true_p": p,
            "true_route": routes_list[r_idx][0], "true_pt": pt, "ct": ct,
        })

    # 4 Family B positives (note: avoid non-invertible ct_curr/mid_curr collisions by using exact invertible modes:
    # 2Op_STD_Vig_Beau/ct_prev, 2Alpha_STD_KRY_Vig/ct_prev, 2Alpha_KRY_STD_Beau/mid_prev, 2Op_KRY_Vig_Var/pt_prev)
    b_specs = [
        ("pos_B1_ts_ctprev_loc", r_w8, "Trans->Sub", "2Alpha_STD_KRY_Vig", "KRYPTOS_7", "ct_prev", "local", 8),
        ("pos_B2_ts_ctprev_glb", r_k3, "Trans->Sub", "2Op_STD_Vig_Beau", "VOWELS_5", "ct_prev", "global", 9),
        ("pos_B3_st_midprev_loc", r_amsco, "Sub->Trans", "2Alpha_KRY_STD_Beau", "FIRST_HALF_AM", "mid_prev", "local", 10),
        ("pos_B4_st_ptprev_glb", r_kw, "Sub->Trans", "2Op_KRY_Vig_Var", "YARLW_5", "pt_prev", "global", 9),
    ]
    for idx, (pid, r_idx, order, sw, trig, drv, cmode, p) in enumerate(b_specs):
        pt = make_cribbed_english_97(eng_streams, 4 + idx)
        key = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_family_b_py(pt, routes_list[r_idx][1], order, sw, trig, drv, cmode, key)
        positives.append({
            "id": pid, "family": "B", "is_hold": False, "true_p": p,
            "true_route": routes_list[r_idx][0], "true_pt": pt, "ct": ct,
        })

    # 4 Family C positives (base-26 carry LTR & RTL, ADD / SUB_PK / SUB_KP, c0 in {0,1})
    c_specs = [
        ("pos_C1_ltr_add_p8", r_w8, "KRYPTOS", "ADD", "LTR", 8, 1),
        ("pos_C2_rtl_subpk_p9", r_k3, "STD", "SUB_PK", "RTL", 9, 0),
        ("pos_C3_ltr_subkp_p10", r_amsco, "KRYPTOS", "SUB_KP", "LTR", 10, 1),
        ("pos_C4_rtl_add_p11", r_kw, "STD", "ADD", "RTL", 11, 1),
    ]
    for idx, (pid, r_idx, al, op, direc, p, c0) in enumerate(c_specs):
        pt = make_cribbed_english_97(eng_streams, 8 + idx)
        key = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_family_c_py(pt, routes_list[r_idx][1], al, op, direc, key, c0)
        positives.append({
            "id": pid, "family": "C", "is_hold": False, "true_p": p,
            "true_route": routes_list[r_idx][0], "true_pt": pt, "ct": ct,
        })

    return positives


def main() -> None:
    t0 = time.time()
    work_dir = find_temp_dir()
    print("[1/5] Loading frozen bigram LM & building 105,982-route transposition bank...", flush=True)
    lm_txt, _, log_pi, log_t = load_frozen_lm_and_texts(work_dir)
    eng_streams = load_disjoint_english_windows()
    routes_bin, routes_list, family_counts = build_transposition_bank(work_dir)
    print(f"      Routes loaded: {len(routes_list):,}", flush=True)

    print(f"[2/5] Compiling Rust stateful-masking solver in temp dir ({work_dir})...", flush=True)
    exe_path = work_dir / ("h281_stateful_solver.exe" if os.name == "nt" else "h281_stateful_solver")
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
    positives = build_positives(routes_list, eng_streams)
    rng_shuf = random.Random(SEED + 900)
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
        dh = "1" if p["is_hold"] else "0"
        lines.append(f"{p['id']}\t{p['ct']}\t{dh}")
        ct_lookup[p["id"]] = p["ct"]
    for sid, sct in shuffles:
        lines.append(f"{sid}\t{sct}\t1")
        ct_lookup[sid] = sct
    jobs_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_out = work_dir / "raw_out.json"
    print("[4/5] Running Rust exact solver (with N=23 p=3 brute-force oracles across Families A & C)...", flush=True)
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
        for lst_key in ("fam_a_top", "fam_b_top", "fam_c_top"):
            for c in jd[lst_key]:
                verify_any_hit(c, ect, routes_list, require_24=True)
                c["route_name"] = routes_list[c["r_idx"]][0]
                c["full_ioc"] = round(index_of_coincidence(c["pt"]), 6)
                verified_reenc += 1
        hb = jd["fam_a_hold_best"]
        if hb is not None:
            verify_any_hit(hb, ect, routes_list, require_24=False)
            hb["route_name"] = routes_list[hb["r_idx"]][0]
            hb["full_ioc"] = round(index_of_coincidence(hb["pt"]), 6)
            verified_reenc += 1

    pos_audit = []
    pos_recovered_count = 0
    hold_recovered_count = 0
    for p in positives:
        jr = job_map[p["id"]]
        t_key = {"A": "fam_a_top", "B": "fam_b_top", "C": "fam_c_top"}[p["family"]]
        top1 = jr[t_key][0] if jr[t_key] else None
        unk_match = sum(
            1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
            if top1 and top1["pt"][u] == p["true_pt"][u]
        )
        ok_joint = top1 is not None and unk_match >= 70
        if ok_joint:
            pos_recovered_count += 1
        entry = {
            "id": p["id"],
            "family": p["family"],
            "true_p": p["true_p"],
            "true_route": p["true_route"],
            "joint_rank1_route": top1["route_name"] if top1 else None,
            "joint_rank1_p": top1["p"] if top1 else None,
            "joint_unk_73_matched": unk_match,
            "joint_rank1_unk_ll": top1["unk_ll"] if top1 else None,
            "joint_exact_97": top1 is not None and top1["pt"] == p["true_pt"],
        }
        if p["is_hold"]:
            hb = jr["fam_a_hold_best"]
            eh = hb["ene_hits"] if hb else 0
            hu = sum(
                1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
                if hb and hb["pt"][u] == p["true_pt"][u]
            )
            if eh == 13:
                hold_recovered_count += 1
            entry["holdout_ene_hits"] = eh
            entry["holdout_unk_73_matched"] = hu
        pos_audit.append(entry)

    k4 = job_map["K4"]
    shufs = [job_map[f"shuffle_{i:02d}"] for i in range(N_SHUFFLES)]

    def best_ll(j: dict, k: str) -> float:
        return j[k][0]["unk_ll"] if j[k] else float("-inf")

    summary = {
        "experiment": "H281_stateful_mask_trans_exact",
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t0, 3),
        "oracle_checks_passed": raw["oracle_checks"],
        "n_routes": len(routes_list),
        "route_families": family_counts,
        "independent_python_reencryptions_verified": verified_reenc,
        "positive_controls": {
            "joint_recovered": f"{pos_recovered_count}/12",
            "holdout_bc_to_ene_13_of_13": f"{hold_recovered_count}/2",
            "details": pos_audit,
        },
        "k4_results": k4,
        "shuffle_comparison_10": {
            "fam_a_total_k4": sum(k4["fam_a_sat_by_p"]),
            "fam_a_by_p_k4": k4["fam_a_sat_by_p"],
            "fam_a_shuf_mean": round(sum(sum(s["fam_a_sat_by_p"]) for s in shufs) / N_SHUFFLES, 2),
            "fam_a_best_ll_k4": best_ll(k4, "fam_a_top") if k4["fam_a_top"] else None,
            "fam_a_shuffles_ge_k4": sum(1 for s in shufs if best_ll(s, "fam_a_top") >= best_ll(k4, "fam_a_top")),
            "fam_a_hold_ene_hits_k4": k4["fam_a_hold_best"]["ene_hits"] if k4["fam_a_hold_best"] else None,
            "fam_a_hold_bc_sat_k4": k4["fam_a_hold_bc_sat"],
            "fam_a_hold_shuffles_ge_k4": sum(
                1 for s in shufs
                if (s["fam_a_hold_best"]["ene_hits"] if s["fam_a_hold_best"] else -1)
                >= (k4["fam_a_hold_best"]["ene_hits"] if k4["fam_a_hold_best"] else -1)
            ),
            "fam_b_total_k4": sum(k4["fam_b_sat_by_p"]),
            "fam_b_by_p_k4": k4["fam_b_sat_by_p"],
            "fam_b_shuf_mean": round(sum(sum(s["fam_b_sat_by_p"]) for s in shufs) / N_SHUFFLES, 2),
            "fam_b_best_ll_k4": best_ll(k4, "fam_b_top") if k4["fam_b_top"] else None,
            "fam_b_shuffles_ge_k4": sum(1 for s in shufs if best_ll(s, "fam_b_top") >= best_ll(k4, "fam_b_top")),
            "fam_c_total_k4": sum(k4["fam_c_sat_by_p"]),
            "fam_c_by_p_k4": k4["fam_c_sat_by_p"],
            "fam_c_shuf_mean": round(sum(sum(s["fam_c_sat_by_p"]) for s in shufs) / N_SHUFFLES, 2),
            "fam_c_best_ll_k4": best_ll(k4, "fam_c_top") if k4["fam_c_top"] else None,
            "fam_c_shuffles_ge_k4": sum(1 for s in shufs if best_ll(s, "fam_c_top") >= best_ll(k4, "fam_c_top")),
        },
    }

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {summary['total_wall_sec']}s! Wrote {out_path}", flush=True)
    print("Positive summary:", summary["positive_controls"]["joint_recovered"], "holdout:", summary["positive_controls"]["holdout_bc_to_ene_13_of_13"])
    print("K4 vs Shuffles:", json.dumps(summary["shuffle_comparison_10"], indent=2))


if __name__ == "__main__":
    main()
