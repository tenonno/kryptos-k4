"""H295: Exact verification of Transposition (105,982-route classical bank + Wide Single Columnar
w = 9..14 all w! up to 14! = 87.18B in both fwd & inv) x Non-Periodic Substitution (Progressive Key
& Plaintext/Ciphertext Autokey), closing H38 (heuristic SA) and complementing H106:
  - Part A: 105,982-route bank x Progressive Key (p = 1..15, delta = 1..25, all 26^p initial keys):
            * A1 BlockProg (H38): K_i = (K_{i % p} + delta * floor(i / p)) mod 26
              + Blind Holdout track (BC-only p = 1..4, delta = 1..25 -> rank by unk_ll -> score ENE)
            * A2 LinearProg: K_i = (K_{i % p} + delta * i) mod 26
            across {Sub->Trans, Trans->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var}
  - Part B: 105,982-route bank x Autokey (L = 1..15, all 26^L primers up to 26^15 = 1.68e21):
            * B1 PT-Autokey (substitution-input feedback)
            * B2 CT-Autokey (substitution-output feedback)
            across {Sub->Trans, Trans->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var}
  - Part C: Wide Single Columnar w = 9..14 (all w! up to 14! = 87,178,291,200) x {fwd, inv}
            x {STD, KRYPTOS} x {Vig, Beau, Var}:
            * C1 (closing H38 Family B): BlockProg (p = 1..12, delta = 1..25) x {Sub->Trans, Trans->Sub}
            * C2: Trans->Sub x {PT-Autokey, CT-Autokey} (L = 1..12, all 26^L primers)

Includes 48 runtime miniature N=19 w=5 (120 perms x 676 keys) brute-force oracles, 12 blinded
97-char pure-English positive controls, 10 composition-preserving K4 shuffles, and independent
pure-Python 97-char forward re-encryption verification of every returned candidate.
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
    invert_perm,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122288
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h288_nonper_exact_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


# ── Independent Pure-Python Forward Encryption for Progressive Key & Autokey ──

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


def build_wide_columnar_route_py(w: int, col_order: list[int] | tuple[int, ...], direction: str) -> tuple[int, ...]:
    """Return route[u] = z matching columnar_perm convention:
    - direction == 'fwd': write PT row-by-row, read CT col-by-col in col_order => route = invert_perm(columnar_perm)
    - direction == 'inv': inverse bijection => route = columnar_perm(w, col_order)
    """
    cp = columnar_perm(w, tuple(col_order), N)
    if direction == "fwd":
        return invert_perm(cp)
    if direction == "inv":
        return cp
    raise ValueError(direction)


def encrypt_progressive_py(
    pt: str,
    route: tuple[int, ...] | list[int],
    order: str,
    prog_kind: str,
    alpha_name: str,
    mode: str,
    key: list[int],
    delta: int,
) -> str:
    assert len(pt) == N and len(route) == N and 1 <= delta <= 25
    alpha = ALPHAS[alpha_name]
    p = len(key)
    if order == "Sub->Trans":
        mid = []
        for u in range(N):
            mult = u if prog_kind == "LinearProg" else (u // p)
            kv = (key[u % p] + delta * mult) % 26
            mid.append(enc_char_3mode(pt[u], kv, alpha, mode))
        ct = [""] * N
        for u in range(N):
            ct[route[u]] = mid[u]
        return "".join(ct)
    if order == "Trans->Sub":
        t_pt = [""] * N
        for u in range(N):
            t_pt[route[u]] = pt[u]
        ct = []
        for z in range(N):
            mult = z if prog_kind == "LinearProg" else (z // p)
            kv = (key[z % p] + delta * mult) % 26
            ct.append(enc_char_3mode(t_pt[z], kv, alpha, mode))
        return "".join(ct)
    raise ValueError(order)


def encrypt_autokey_py(
    pt: str,
    route: tuple[int, ...] | list[int],
    order: str,
    ak_kind: str,
    alpha_name: str,
    mode: str,
    primer: list[int],
) -> str:
    assert len(pt) == N and len(route) == N
    alpha = ALPHAS[alpha_name]
    l = len(primer)
    if order == "Sub->Trans":
        mid_chars: list[str] = []
        for u in range(N):
            if u < l:
                kv = primer[u]
            elif ak_kind == "PT-AK":
                kv = alpha.index(pt[u - l])
            elif ak_kind == "CT-AK":
                kv = alpha.index(mid_chars[u - l])
            else:
                raise ValueError(ak_kind)
            mid_chars.append(enc_char_3mode(pt[u], kv, alpha, mode))
        ct = [""] * N
        for u in range(N):
            ct[route[u]] = mid_chars[u]
        return "".join(ct)
    if order == "Trans->Sub":
        t_pt = [""] * N
        for u in range(N):
            t_pt[route[u]] = pt[u]
        ct_chars: list[str] = []
        for z in range(N):
            if z < l:
                kv = primer[z]
            elif ak_kind == "PT-AK":
                kv = alpha.index(t_pt[z - l])
            elif ak_kind == "CT-AK":
                kv = alpha.index(ct_chars[z - l])
            else:
                raise ValueError(ak_kind)
            ct_chars.append(enc_char_3mode(t_pt[z], kv, alpha, mode))
        return "".join(ct_chars)
    raise ValueError(order)


def verify_hit_reencryption_py(
    hit: dict,
    routes_list: list[tuple[str, tuple[int, ...]]],
    target_ct: str,
) -> bool:
    parts = hit["desc"].split("/")
    trans_tag = parts[0]
    if trans_tag == "bank":
        r_id = hit["route_id"]
        assert 0 <= r_id < len(routes_list)
        route = routes_list[r_id][1]
    elif trans_tag.startswith("col_w"):
        # e.g. col_w12_fwd or col_w14_inv
        _, w_s, dtag = trans_tag.split("_")
        w = int(w_s[1:])
        route = build_wide_columnar_route_py(w, hit["col_perm"], dtag)
    else:
        raise ValueError(f"Unexpected trans_tag in {hit['desc']}")

    mech = parts[1]
    alpha_name = parts[2]
    mode = parts[3]
    order = parts[4]
    if mech in ("BlockProg", "LinearProg"):
        re_ct = encrypt_progressive_py(
            hit["pt"],
            route=route,
            order=order,
            prog_kind=mech,
            alpha_name=alpha_name,
            mode=mode,
            key=hit["key"],
            delta=hit["delta"],
        )
    elif mech in ("PT-AK", "CT-AK"):
        re_ct = encrypt_autokey_py(
            hit["pt"],
            route=route,
            order=order,
            ak_kind=mech,
            alpha_name=alpha_name,
            mode=mode,
            primer=hit["key"],
        )
    else:
        raise ValueError(f"Unexpected mech in {hit['desc']}")
    return re_ct == target_ct


# ── Build 12 Blinded 97-Char Pure-English Positive Controls (4 per Part) ──

def pick_route_by_prefix(routes_list: list[tuple[str, tuple[int, ...]]], prefix: str, rng: random.Random) -> int:
    matches = [i for i, (nm, _) in enumerate(routes_list) if nm.startswith(prefix)]
    assert matches, f"No routes found with prefix {prefix}"
    return rng.choice(matches)


def build_positive_controls(
    routes_list: list[tuple[str, tuple[int, ...]]],
    windows: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 515)
    r_amsco = pick_route_by_prefix(routes_list, "amsco_", rng)
    r_mysz = pick_route_by_prefix(routes_list, "mysz_", rng)
    r_k3 = pick_route_by_prefix(routes_list, "dbl_rot", rng)
    r_phys = pick_route_by_prefix(routes_list, "phys24_", rng)
    r_rail = pick_route_by_prefix(routes_list, "rail_", rng)
    r_col8 = pick_route_by_prefix(routes_list, "col_w8_", rng)

    positives: list[dict] = []

    # Part A: 4 Progressive-Key controls on 105,982-route bank (first 2 have p<=4 for BC->ENE holdout!)
    part_a_specs = [
        ("pos_A1_hold_blkprog_st_p3_d7", "A1", True, r_amsco, "Sub->Trans", "BlockProg", "STD", "Vig", [5, 19, 11], 7),
        ("pos_A2_hold_blkprog_ts_p4_d11", "A1", True, r_mysz, "Trans->Sub", "BlockProg", "KRYPTOS", "Beau", [14, 3, 21, 8], 11),
        ("pos_A3_blkprog_var_st_p12_d19", "A1", False, r_k3, "Sub->Trans", "BlockProg", "STD", "Var",
         [4, 17, 9, 22, 1, 15, 6, 24, 10, 3, 18, 12], 19),
        ("pos_A4_linprog_ts_p11_d5", "A2", False, r_phys, "Trans->Sub", "LinearProg", "KRYPTOS", "Vig",
         [8, 20, 2, 16, 11, 25, 7, 13, 0, 19, 4], 5),
    ]
    for idx, (cid, sp, do_h, r_id, order, pkind, al_n, mode, key, delta) in enumerate(part_a_specs):
        pt = make_cribbed_english_97(windows, idx)
        assert check_cribs(pt) == (24, 24)
        ct = encrypt_progressive_py(pt, routes_list[r_id][1], order, pkind, al_n, mode, key, delta)
        positives.append({
            "id": cid, "sub_part": sp, "do_holdout": do_h, "param": len(key), "delta": delta,
            "order": order, "mech": pkind, "alpha": al_n, "mode": mode,
            "route_desc": routes_list[r_id][0], "pt": pt, "ct": ct,
        })

    # Part B: 4 Autokey controls on 105,982-route bank (PT-AK & CT-AK across L = 9..14)
    part_b_specs = [
        ("pos_B1_ptak_st_vig_L9", "B1", r_amsco, "Sub->Trans", "PT-AK", "STD", "Vig", [12, 4, 19, 7, 23, 1, 15, 8, 20]),
        ("pos_B2_ptak_ts_var_L13", "B1", r_rail, "Trans->Sub", "PT-AK", "KRYPTOS", "Var",
         [3, 18, 11, 24, 6, 14, 0, 21, 9, 5, 17, 2, 10]),
        ("pos_B3_ctak_st_beau_L11", "B2", r_mysz, "Sub->Trans", "CT-AK", "KRYPTOS", "Beau",
         [7, 22, 5, 13, 19, 2, 16, 10, 25, 4, 18]),
        ("pos_B4_ctak_ts_vig_L14", "B2", r_col8, "Trans->Sub", "CT-AK", "STD", "Vig",
         [9, 1, 14, 20, 6, 17, 23, 3, 11, 8, 24, 15, 2, 19]),
    ]
    for idx, (cid, sp, r_id, order, akind, al_n, mode, primer) in enumerate(part_b_specs):
        pt = make_cribbed_english_97(windows, 4 + idx)
        assert check_cribs(pt) == (24, 24)
        ct = encrypt_autokey_py(pt, routes_list[r_id][1], order, akind, al_n, mode, primer)
        positives.append({
            "id": cid, "sub_part": sp, "do_holdout": False, "param": len(primer), "delta": 0,
            "order": order, "mech": akind, "alpha": al_n, "mode": mode,
            "route_desc": routes_list[r_id][0], "pt": pt, "ct": ct,
        })

    # Part C: 4 Wide Single Columnar controls (w = 11..14 up to 14! = 87.2B, fwd & inv)
    part_c_specs = [
        ("pos_C1_w12_fwd_blkprog_st_p9_d3", "C1", 12, "fwd", "Sub->Trans", "BlockProg", "KRYPTOS", "Beau",
         [6, 18, 2, 21, 11, 4, 15, 9, 23], 3),
        ("pos_C2_w14_inv_blkprog_ts_var_p10_d17", "C1", 14, "inv", "Trans->Sub", "BlockProg", "STD", "Var",
         [13, 5, 20, 8, 1, 17, 24, 10, 3, 16], 17),
        ("pos_C3_w11_inv_ptak_ts_vig_L9", "C2_PT", 11, "inv", "Trans->Sub", "PT-AK", "STD", "Vig",
         [4, 15, 22, 7, 19, 0, 12, 25, 9], 0),
        ("pos_C4_w13_inv_ctak_ts_beau_L10", "C2_CT", 13, "inv", "Trans->Sub", "CT-AK", "KRYPTOS", "Beau",
         [10, 2, 18, 6, 23, 14, 1, 19, 8, 21], 0),
    ]
    for idx, (cid, sp, w, dtag, order, mech, al_n, mode, key, delta) in enumerate(part_c_specs):
        pt = make_cribbed_english_97(windows, 8 + idx)
        assert check_cribs(pt) == (24, 24)
        col_order = list(range(w))
        rng.shuffle(col_order)
        rt = build_wide_columnar_route_py(w, col_order, dtag)
        if mech == "BlockProg":
            ct = encrypt_progressive_py(pt, rt, order, mech, al_n, mode, key, delta)
        else:
            ct = encrypt_autokey_py(pt, rt, order, mech, al_n, mode, key)
        positives.append({
            "id": cid, "sub_part": sp, "do_holdout": False, "param": len(key), "delta": delta,
            "order": order, "mech": mech, "alpha": al_n, "mode": mode,
            "route_desc": f"col_w{w}_{dtag}:{col_order}", "pt": pt, "ct": ct,
        })

    return positives


def build_negative_shuffles() -> list[dict]:
    rng = random.Random(SEED + 909)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("nonper_exact_solver.exe" if os.name == "nt" else "nonper_exact_solver")
    src = HERE / "solver.rs"
    cmd = [
        "rustc",
        "-C", "opt-level=3",
        "-C", "target-cpu=native",
        str(src),
        "-o", str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H295: Transposition (105,982-Route Bank + Wide Col w=9..14) x Progressive Key & Autokey Exact Solver ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, fam_counts = build_transposition_bank(work_dir)
        print(f"[1/4] Built classical transposition bank: {len(routes_list)} unique routes")

        positives = build_positive_controls(routes_list, windows)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        job_lines = [f"K4\t{K4_CIPHERTEXT}\t1"]
        ct_by_id: dict[str, str] = {"K4": K4_CIPHERTEXT}
        for pos in positives:
            job_lines.append(f"{pos['id']}\t{pos['ct']}\t{'1' if pos['do_holdout'] else '0'}")
            ct_by_id[pos["id"]] = pos["ct"]
        for sh in shuffles:
            job_lines.append(f"{sh['id']}\t{sh['ct']}\t1")
            ct_by_id[sh["id"]] = sh["ct"]
        jobs_tsv.write_text("\n".join(job_lines) + "\n", encoding="utf-8")

        print("[2/4] Compiling Rust exact non-periodic solver in temporary directory...")
        exe_path = compile_rust_solver(work_dir)

        raw_out = work_dir / "raw_out.json"
        print(f"[3/4] Running exact solver across {len(job_lines)} jobs (K4 + 12 positives + 10 shuffles)...")
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--lm", str(lm_path),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        jobs_map = {j["id"]: j for j in raw["jobs"]}

        print("[4/4] Independently re-encrypting every returned candidate in pure Python...")
        reenc_checked = 0
        for jid, jres in jobs_map.items():
            t_ct = ct_by_id[jid]
            cands = list(jres["part_a_top"]) + list(jres["part_b_top"]) + list(jres["part_c_top"])
            if jres["a1_hold_best"] is not None:
                cands.append(jres["a1_hold_best"])
            for h in cands:
                ok = verify_hit_reencryption_py(h, routes_list, t_ct)
                assert ok, f"Independent Python re-encryption FAILED on {jid}: {h['desc']}"
                if h["part"] != "PartA1_Holdout_BC_to_ENE":
                    assert check_cribs(h["pt"]) == (24, 24), f"Crib mismatch on {jid}: {h}"
                else:
                    assert h["pt"][63:74] == "BERLINCLOCK", f"Holdout BC mismatch on {jid}: {h}"
                reenc_checked += 1
        print(f"  -> Independent 97-char Python forward re-encryption PASS ({reenc_checked}/{reenc_checked})")

        pos_reports = []
        for pos in positives:
            jr = jobs_map[pos["id"]]
            sp = pos["sub_part"]
            idx_p = pos["param"] - 1
            if sp == "A1":
                sat_p = jr["a1_block_prog_by_p"][idx_p]
                top_list = jr["part_a_top"]
            elif sp == "A2":
                sat_p = jr["a2_lin_prog_by_p"][idx_p]
                top_list = jr["part_a_top"]
            elif sp == "B1":
                sat_p = jr["b1_pt_ak_by_l"][idx_p]
                top_list = jr["part_b_top"]
            elif sp == "B2":
                sat_p = jr["b2_ct_ak_by_l"][idx_p]
                top_list = jr["part_b_top"]
            elif sp == "C1":
                sat_p = jr["c1_wide_prog_by_p"][idx_p]
                top_list = jr["part_c_top"]
            elif sp == "C2_PT":
                sat_p = jr["c2_wide_ptak_by_l"][idx_p]
                top_list = jr["part_c_top"]
            elif sp == "C2_CT":
                sat_p = jr["c2_wide_ctak_by_l"][idx_p]
                top_list = jr["part_c_top"]
            else:
                raise ValueError(sp)

            detected = sat_p > 0
            exact_pt_top1 = bool(top_list and top_list[0]["pt"] == pos["pt"])
            exact_pt_in_top = any(h["pt"] == pos["pt"] for h in top_list)
            hold_ene = jr["a1_hold_best"]["ene_hits"] if jr["a1_hold_best"] is not None else None
            assert detected, f"Positive control NOT detected: {pos['id']}"
            pos_reports.append({
                "id": pos["id"],
                "sub_part": sp,
                "param": pos["param"],
                "delta": pos["delta"],
                "order": pos["order"],
                "mech": pos["mech"],
                "alpha": pos["alpha"],
                "mode": pos["mode"],
                "sat_count_at_planted_param": sat_p,
                "detected": detected,
                "exact_pt_top1": exact_pt_top1,
                "exact_pt_in_top": exact_pt_in_top,
                "holdout_ene_hits": hold_ene,
                "top1_unk_ll": top_list[0]["unk_ll"] if top_list else None,
            })

        k4_res = jobs_map["K4"]
        sh_res = [jobs_map[s["id"]] for s in shuffles]

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H295",
            "title": "Transposition (105,982-Route Bank + Wide Columnar w=9..14) x Progressive Key & Autokey Exact Verification",
            "elapsed_sec": round(elapsed, 3),
            "rust_solver_sec": raw["total_rust_sec"],
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "reencryption_candidates_verified": reenc_checked,
            "route_bank": {
                "total_routes": len(routes_list),
                "family_counts": fam_counts,
            },
            "k4": {
                "a1_block_prog_by_p_1_to_15": k4_res["a1_block_prog_by_p"],
                "a1_block_prog_total": sum(k4_res["a1_block_prog_by_p"]),
                "a1_holdout_bc_p1_to_4_sat": k4_res["a1_hold_sat"],
                "a1_holdout_best": k4_res["a1_hold_best"],
                "a2_linear_prog_by_p_1_to_15": k4_res["a2_lin_prog_by_p"],
                "a2_linear_prog_total": sum(k4_res["a2_lin_prog_by_p"]),
                "part_a_top": k4_res["part_a_top"],
                "b1_pt_autokey_by_l_1_to_15": k4_res["b1_pt_ak_by_l"],
                "b1_pt_autokey_total": sum(k4_res["b1_pt_ak_by_l"]),
                "b2_ct_autokey_by_l_1_to_15": k4_res["b2_ct_ak_by_l"],
                "b2_ct_autokey_total": sum(k4_res["b2_ct_ak_by_l"]),
                "part_b_top": k4_res["part_b_top"],
                "c1_wide_col_w9_14_block_prog_by_p_1_to_12": k4_res["c1_wide_prog_by_p"],
                "c1_wide_col_w9_14_block_prog_total": sum(k4_res["c1_wide_prog_by_p"]),
                "c2_wide_col_w9_14_ts_pt_autokey_by_l_1_to_12": k4_res["c2_wide_ptak_by_l"],
                "c2_wide_col_w9_14_ts_pt_autokey_total": sum(k4_res["c2_wide_ptak_by_l"]),
                "c2_wide_col_w9_14_ts_ct_autokey_by_l_1_to_12": k4_res["c2_wide_ctak_by_l"],
                "c2_wide_col_w9_14_ts_ct_autokey_total": sum(k4_res["c2_wide_ctak_by_l"]),
                "part_c_top": k4_res["part_c_top"],
            },
            "positive_controls": {
                "total": len(pos_reports),
                "detected": sum(1 for r in pos_reports if r["detected"]),
                "exact_pt_top1": sum(1 for r in pos_reports if r["exact_pt_top1"]),
                "records": pos_reports,
            },
            "negative_shuffles": {
                "count": len(sh_res),
                "a1_block_prog_totals": [sum(s["a1_block_prog_by_p"]) for s in sh_res],
                "a1_holdout_ene_hits": [
                    s["a1_hold_best"]["ene_hits"] if s["a1_hold_best"] is not None else 0
                    for s in sh_res
                ],
                "a1_holdout_unk_lls": [
                    s["a1_hold_best"]["unk_ll"] if s["a1_hold_best"] is not None else None
                    for s in sh_res
                ],
                "a2_linear_prog_totals": [sum(s["a2_lin_prog_by_p"]) for s in sh_res],
                "part_a_best_unk_lls": [
                    s["part_a_top"][0]["unk_ll"] if s["part_a_top"] else None
                    for s in sh_res
                ],
                "b1_pt_autokey_totals": [sum(s["b1_pt_ak_by_l"]) for s in sh_res],
                "b2_ct_autokey_totals": [sum(s["b2_ct_ak_by_l"]) for s in sh_res],
                "part_b_best_unk_lls": [
                    s["part_b_top"][0]["unk_ll"] if s["part_b_top"] else None
                    for s in sh_res
                ],
                "c1_wide_prog_totals": [sum(s["c1_wide_prog_by_p"]) for s in sh_res],
                "c2_wide_ptak_totals": [sum(s["c2_wide_ptak_by_l"]) for s in sh_res],
                "c2_wide_ctak_totals": [sum(s["c2_wide_ctak_by_l"]) for s in sh_res],
                "part_c_best_unk_lls": [
                    s["part_c_top"][0]["unk_ll"] if s["part_c_top"] else None
                    for s in sh_res
                ],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H295 K4 Summary ===")
        print(f"  A1 Bank BlockProg (p=1..15):        {k4_res['a1_block_prog_by_p']} (total={sum(k4_res['a1_block_prog_by_p'])})")
        print(f"  A1 Holdout (BC p=1..4 -> ENE):      sat={k4_res['a1_hold_sat']}, best={k4_res['a1_hold_best']}")
        print(f"  A2 Bank LinearProg (p=1..15):       {k4_res['a2_lin_prog_by_p']} (total={sum(k4_res['a2_lin_prog_by_p'])})")
        print(f"  B1 Bank PT-Autokey (L=1..15):       {k4_res['b1_pt_ak_by_l']} (total={sum(k4_res['b1_pt_ak_by_l'])})")
        print(f"  B2 Bank CT-Autokey (L=1..15):       {k4_res['b2_ct_ak_by_l']} (total={sum(k4_res['b2_ct_ak_by_l'])})")
        print(f"  C1 WideCol w=9..14 BlockProg(1..12):{k4_res['c1_wide_prog_by_p']} (total={sum(k4_res['c1_wide_prog_by_p'])})")
        print(f"  C2 WideCol w=9..14 TS PT-AK(1..12): {k4_res['c2_wide_ptak_by_l']} (total={sum(k4_res['c2_wide_ptak_by_l'])})")
        print(f"  C2 WideCol w=9..14 TS CT-AK(1..12): {k4_res['c2_wide_ctak_by_l']} (total={sum(k4_res['c2_wide_ctak_by_l'])})")
        print(f"  Positives detected: {summary['positive_controls']['detected']}/{len(pos_reports)} (top1 exact PT: {summary['positive_controls']['exact_pt_top1']}/{len(pos_reports)})")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in ("nonper_exact_solver.exe", "nonper_exact_solver", "nonper_exact_solver.pdb",
                   "raw_out.json", "jobs.tsv", "routes.bin"):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
