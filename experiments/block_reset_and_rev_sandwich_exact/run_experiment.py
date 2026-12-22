"""H297: Exact zero-false-negative verification closing:
  1. Stage 5A Model 4 ("Arbitrary Independent Per-Block Value Shift", unimplemented in
     experiments/goal_lab/stage5_block_boundary_reset.py) & Model 5 (Per-Block {Vig, Beau, Var}
     Mode Switch) across all 1,144 block partitions (B=7..48 x s=0..B-1 + 10 physical partitions)
     for p = 2..12, AND Stage 5A Models 1..5 combined with ALL 105,982 classical transposition routes
     ({Sub->Trans, Trans->Sub}).
  2. H48 Non-Columnar & Mixed-Family Reverse 3-Layer Sandwich (`PT -> Trans1 -> PolySub(p=2..12) -> Trans2 -> CT`)
     across ALL M_core x M_core (~15,262^2 = ~232.9M) classical & physical route pairs (+ BC->ENE blind
     holdout track for p = 2..5) via L1-pinned u64 bit-parallel residue-class intersection.

Includes 20 runtime N=19 exhaustive brute-force assertions, 12 blinded 97-char pure-English positive
controls, 10 composition-preserving K4 shuffles, and independent pure-Python 97-char forward
re-encryption verification of every returned candidate.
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
    collect_corpus_words,
    columnar_perm,
    invert_perm,
    keyword_col_order,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122290
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODE_ID_TO_STR = {0: "Vig", 1: "Beau", 2: "Var"}

# 10 physical sculpture & Weltzeituhr partitions (9 of which have M <= 5)
PHYSICAL_PARTITIONS_10: list[tuple[str, list[int]]] = [
    ("sculp_rows_4_31_31_31", [0, 4, 35, 66, 97]),
    ("sculp_rows_rev_31_31_31_4", [0, 31, 62, 93, 97]),
    ("welt24_tail_24x4_1", [0, 24, 48, 72, 96, 97]),
    ("welt24_lead_1_24x4", [0, 1, 25, 49, 73, 97]),
    ("quarters_25_24_24_24", [0, 25, 49, 73, 97]),
    ("half_48_49", [0, 48, 97]),
    ("half_49_48", [0, 49, 97]),
    ("third_32_32_33", [0, 32, 64, 97]),
    ("third_33_32_32", [0, 33, 65, 97]),
    ("mat_7x14", [0, 14, 28, 42, 56, 70, 84, 97]),
]

EQUAL_B_A2 = [8, 9, 10, 12, 13, 14, 16, 18, 20, 24, 32, 48]


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h290_block_revsand_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def cuts_to_blk_loc(cuts: list[int]) -> tuple[int, list[int], list[int]]:
    assert cuts[0] == 0 and cuts[-1] == N
    blk = [0] * N
    loc = [0] * N
    m = len(cuts) - 1
    for b in range(m):
        st, en = cuts[b], cuts[b + 1]
        assert st < en
        for i in range(st, en):
            blk[i] = b
            loc[i] = i - st
    return m, blk, loc


def shifted_grid_to_blk_loc(B: int, s: int) -> tuple[int, list[int], list[int]]:
    """Exact shifted block grid matching stage5_block_boundary_reset.py (rel = i - s, blk = rel // B normalized to 0..M-1, loc = rel % B)."""
    raw_b = [(i - s) // B for i in range(N)]
    min_b = raw_b[0]
    blk = [rb - min_b for rb in raw_b]
    loc = [(i - s) % B for i in range(N)]
    n_blocks = max(blk) + 1
    return n_blocks, blk, loc


def build_partition_catalogs(work_dir: Path) -> tuple[Path, Path, dict[str, tuple[int, list[int], list[int]]]]:
    part_map: dict[str, tuple[int, list[int], list[int]]] = {}
    a1_rows: list[str] = []
    a2_rows: list[str] = []

    for nm, cuts in PHYSICAL_PARTITIONS_10:
        nb, blk, loc = cuts_to_blk_loc(cuts)
        part_map[nm] = (nb, blk, loc)
        row = f"{nm}\t{nb}\t{','.join(map(str, blk))}\t{','.join(map(str, loc))}"
        a1_rows.append(row)
        a2_rows.append(row)

    for B in range(7, 49):
        for s in range(B):
            nm = f"eq_B{B}_s{s}"
            nb, blk, loc = shifted_grid_to_blk_loc(B, s)
            part_map[nm] = (nb, blk, loc)
            row = f"{nm}\t{nb}\t{','.join(map(str, blk))}\t{','.join(map(str, loc))}"
            a1_rows.append(row)
            if s == 0 and B in EQUAL_B_A2:
                a2_rows.append(row)

    p1 = work_dir / "parts_a1.tsv"
    p2 = work_dir / "parts_a2.tsv"
    p1.write_text("\n".join(a1_rows) + "\n", encoding="utf-8")
    p2.write_text("\n".join(a2_rows) + "\n", encoding="utf-8")
    return p1, p2, part_map


def build_core_route_indices(
    work_dir: Path,
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> tuple[Path, list[int]]:
    """Include 100% of classical & physical non-exhaustive-w7/w8 routes:
       all identity/rev, all col w=2..6, keyworded col w=7..20, all AMSCO,
       all Myszkowski, all Rail Fence, all Grid/Spiral/Boustrophedon (including w=7,8 rr1),
       all Physical 24, and all K3 Double Matrix Rotations."""
    kw_w78_perms: set[tuple[int, ...]] = set()
    for kw in collect_corpus_words():
        if len(kw) in (7, 8):
            cp = columnar_perm(len(kw), keyword_col_order(kw))
            kw_w78_perms.add(cp)
            kw_w78_perms.add(invert_perm(cp))

    def is_exhaustive_non_kw_w78(nm: str, perm: tuple[int, ...]) -> bool:
        if not (nm.startswith("col_w7_") or nm.startswith("col_w8_")):
            return False
        if "_rc" in nm:  # grid_routes w=7,8 bottom-to-top variants
            return False
        if perm in kw_w78_perms:  # keyworded w=7,8 columnar routes!
            return False
        return True

    core_ids = [
        idx for idx, (nm, perm) in enumerate(routes_list)
        if not is_exhaustive_non_kw_w78(nm, perm)
    ]
    p = work_dir / "routes_core_ids.txt"
    p.write_text("\n".join(map(str, core_ids)) + "\n", encoding="utf-8")
    return p, core_ids


# ── Independent Pure-Python 97-Char Forward Encryption & Verification ──

def enc_char_py(alpha_name: str, mode: str, pt_ch: str, k_eff: int) -> str:
    alpha = ALPHAS[alpha_name]
    pi = alpha.index(pt_ch)
    if mode == "Vig":
        ci = (pi + k_eff) % 26
    elif mode == "Beau":
        ci = (k_eff - pi) % 26
    elif mode == "Var":
        ci = (pi - k_eff) % 26
    else:
        raise ValueError(mode)
    return alpha[ci]


def encrypt_block_model_py(
    pt: str,
    route: tuple[int, ...] | list[int] | None,
    order: str,  # "Untrans" | "Sub->Trans" | "Trans->Sub"
    model: str,  # "Reset" | "PhaseProg" | "ValProg" | "ArbShiftGlobal" | "ArbShiftLocal" | "ArbModeSwitch"
    alpha_name: str,
    mode_name: str,
    blk: list[int],
    loc: list[int],
    key: list[int],
    aux: int = 0,
    blk_vec: list[int] | None = None,
) -> str:
    assert len(pt) == N
    p = len(key)

    def enc_at(idx: int, ch: str) -> str:
        b = blk[idx]
        if model == "Reset":
            ke = key[loc[idx] % p]
            return enc_char_py(alpha_name, mode_name, ch, ke)
        if model == "PhaseProg":
            ke = key[(idx + b * aux) % p]
            return enc_char_py(alpha_name, mode_name, ch, ke)
        if model == "ValProg":
            ke = (key[idx % p] + b * aux) % 26
            return enc_char_py(alpha_name, mode_name, ch, ke)
        if model == "ArbShiftGlobal":
            assert blk_vec is not None
            ke = (key[idx % p] + blk_vec[b]) % 26
            return enc_char_py(alpha_name, mode_name, ch, ke)
        if model == "ArbShiftLocal":
            assert blk_vec is not None
            ke = (key[loc[idx] % p] + blk_vec[b]) % 26
            return enc_char_py(alpha_name, mode_name, ch, ke)
        if model == "ArbModeSwitch":
            assert blk_vec is not None
            m_str = MODE_ID_TO_STR[blk_vec[b]]
            return enc_char_py(alpha_name, m_str, ch, key[idx % p])
        raise ValueError(model)

    if order == "Untrans":
        return "".join(enc_at(u, pt[u]) for u in range(N))
    assert route is not None
    if order == "Sub->Trans":
        mid = [enc_at(u, pt[u]) for u in range(N)]
        ct = [""] * N
        for u in range(N):
            ct[route[u]] = mid[u]
        return "".join(ct)
    if order == "Trans->Sub":
        t_pt = [""] * N
        for u in range(N):
            t_pt[route[u]] = pt[u]
        return "".join(enc_at(z, t_pt[z]) for z in range(N))
    raise ValueError(order)


def encrypt_rev_sandwich_py(
    pt: str,
    r1: tuple[int, ...] | list[int],
    r2: tuple[int, ...] | list[int],
    alpha_name: str,
    mode_name: str,
    key: list[int],
) -> str:
    p = len(key)
    mid1 = [""] * N
    for u in range(N):
        mid1[r1[u]] = pt[u]
    mid2 = [enc_char_py(alpha_name, mode_name, mid1[m], key[m % p]) for m in range(N)]
    ct = [""] * N
    for m in range(N):
        ct[r2[m]] = mid2[m]
    return "".join(ct)


def verify_hit_reencryption_py(
    hit: dict,
    part_map: dict[str, tuple[int, list[int], list[int]]],
    routes_list: list[tuple[str, tuple[int, ...]]],
    target_ct: str,
) -> bool:
    desc = hit["desc"]
    toks = desc.split("/")
    if toks[0] == "A":
        # A/{A1|A2}/{order}/{model}/{alpha}/{mode}/part={part_nm}/p={p}/aux={aux}
        _, _sub, order, model, alpha_nm, mode_nm, part_s, _p_s, aux_s = toks
        part_nm = part_s.split("=", 1)[1]
        aux = int(aux_s.split("=", 1)[1])
        _, blk, loc = part_map[part_nm]
        rt = None if hit["route_id"] < 0 else routes_list[hit["route_id"]][1]
        re_ct = encrypt_block_model_py(
            hit["pt"], rt, order, model, alpha_nm, mode_nm, blk, loc, hit["key"], aux, hit["blk_vec"],
        )
        return re_ct == target_ct
    if toks[0] == "B":
        # B/{Full24|HoldBC}/{alpha}/{mode}/p={p}
        _, _tag, alpha_nm, mode_nm, _p_s = toks
        r1 = routes_list[hit["route_id"]][1]
        r2 = routes_list[hit["route2_id"]][1]
        re_ct = encrypt_rev_sandwich_py(hit["pt"], r1, r2, alpha_nm, mode_nm, hit["key"])
        return re_ct == target_ct
    raise ValueError(desc)


# ── Build 12 Blinded Pure-English 97-Char Positive Controls ──

def pick_route_by_prefix(routes_list: list[tuple[str, tuple[int, ...]]], prefix: str, rng: random.Random) -> int:
    matches = [i for i, (nm, _) in enumerate(routes_list) if nm.startswith(prefix)]
    assert matches, f"No routes with prefix {prefix}"
    return rng.choice(matches)


def build_positive_controls(
    part_map: dict[str, tuple[int, list[int], list[int]]],
    routes_list: list[tuple[str, tuple[int, ...]]],
    windows: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 290)
    r_amsco = pick_route_by_prefix(routes_list, "amsco_", rng)
    r_k3 = pick_route_by_prefix(routes_list, "dbl_rot", rng)
    r_mysz = pick_route_by_prefix(routes_list, "mysz_", rng)
    r_phys = pick_route_by_prefix(routes_list, "phys24_", rng)
    r_rail = pick_route_by_prefix(routes_list, "rail_", rng)
    r_grid = pick_route_by_prefix(routes_list, "spiral_", rng)
    r_col8 = pick_route_by_prefix(routes_list, "col_w8_", rng)
    r_kwcol = pick_route_by_prefix(routes_list, "kwcol_", rng)

    positives: list[dict] = []

    # 1. Part A1 (3 controls: Model 4a Global, Model 4b Local, Model 5 ModeSwitch)
    a1_specs = [
        ("pos_A1_m4glob_welt24_kry_vig_p6", "A1_M4G", "ArbShiftGlobal", "KRYPTOS", "Vig", "welt24_tail_24x4_1", [4, 17, 9, 22, 11, 3], [0, 7, 19, 12, 23]),
        ("pos_A2_m4loc_B15s4_std_var_p5", "A1_M4L", "ArbShiftLocal", "STD", "Var", "eq_B15_s4", [8, 21, 5, 14, 19], [3, 11, 24, 6, 17, 9, 2, 15]),
        ("pos_A3_m5switch_sculp_kry_p7", "A1_M5", "ArbModeSwitch", "KRYPTOS", "Vig", "sculp_rows_4_31_31_31", [12, 5, 20, 8, 16, 25, 3], [0, 1, 2, 1]),
    ]
    for idx, (cid, sp, model, al_n, md_n, p_nm, key, bvec) in enumerate(a1_specs):
        pt = make_cribbed_english_97(windows, idx)
        nb, blk, loc = part_map[p_nm]
        ct = encrypt_block_model_py(pt, None, "Untrans", model, al_n, md_n, blk, loc, key, 0, bvec[:nb])
        positives.append({"id": cid, "sub_part": sp, "p": len(key), "do_holdout": False, "pt": pt, "ct": ct})

    # 2. Part A2 (5 controls: Models 1, 2, 3, 4, 5 x 105,982-route bank across Sub->Trans & Trans->Sub)
    a2_specs = [
        ("pos_A4_m1reset_st_amsco_B12_p6", "A2_M1", r_amsco, "Sub->Trans", "Reset", "STD", "Beau", "eq_B12_s0", [6, 18, 11, 24, 3, 15], 0, []),
        ("pos_A5_m2phase_ts_col8_welt_p7", "A2_M2", r_col8, "Trans->Sub", "PhaseProg", "KRYPTOS", "Vig", "welt24_lead_1_24x4", [9, 2, 17, 23, 8, 14, 5], 3, []),
        ("pos_A6_m3val_st_k3_sculp_p8", "A2_M3", r_k3, "Sub->Trans", "ValProg", "STD", "Var", "sculp_rows_4_31_31_31", [11, 4, 19, 7, 22, 13, 1, 16], 17, []),
        ("pos_A7_m4arb_ts_mysz_third_p6", "A2_M4", r_mysz, "Trans->Sub", "ArbShiftGlobal", "KRYPTOS", "Beau", "third_32_32_33", [5, 19, 12, 24, 8, 16], 0, [0, 11, 21]),
        ("pos_A8_m5mode_st_rail_welt_p7", "A2_M5", r_rail, "Sub->Trans", "ArbModeSwitch", "STD", "Vig", "welt24_tail_24x4_1", [14, 3, 21, 9, 17, 6, 25], 0, [1, 0, 2, 1, 0]),
    ]
    for idx, (cid, sp, rid, order, model, al_n, md_n, p_nm, key, aux, bvec) in enumerate(a2_specs):
        pt = make_cribbed_english_97(windows, 3 + idx)
        nb, blk, loc = part_map[p_nm]
        ct = encrypt_block_model_py(
            pt, routes_list[rid][1], order, model, al_n, md_n, blk, loc, key, aux, bvec[:nb] if bvec else None,
        )
        positives.append({"id": cid, "sub_part": sp, "p": len(key), "do_holdout": False, "pt": pt, "ct": ct})

    # 3. Part B (4 Reverse 3-Layer Sandwich controls: Trans1 -> PolySub -> Trans2, 2 with BC->ENE blind holdout!)
    b_specs = [
        ("pos_B1_revsand_amsco_kry_vig_p3_k3", True, r_amsco, r_k3, "KRYPTOS", "Vig", [7, 19, 12]),
        ("pos_B2_revsand_phys_std_beau_p4_mysz", True, r_phys, r_mysz, "STD", "Beau", [15, 4, 22, 9]),
        ("pos_B3_revsand_rail_kry_var_p8_grid", False, r_rail, r_grid, "KRYPTOS", "Var", [5, 18, 11, 24, 3, 16, 9, 21]),
        ("pos_B4_revsand_kwcol_std_vig_p11_amsco", False, r_kwcol, r_amsco, "STD", "Vig", [13, 6, 20, 2, 17, 25, 8, 14, 4, 19, 10]),
    ]
    for idx, (cid, do_h, r1_id, r2_id, al_n, md_n, key) in enumerate(b_specs):
        pt = make_cribbed_english_97(windows, 8 + idx)
        ct = encrypt_rev_sandwich_py(pt, routes_list[r1_id][1], routes_list[r2_id][1], al_n, md_n, key)
        positives.append({"id": cid, "sub_part": "B", "p": len(key), "do_holdout": do_h, "pt": pt, "ct": ct})

    return positives


def build_negative_shuffles() -> list[dict]:
    rng = random.Random(SEED + 404)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("block_revsand_solver.exe" if os.name == "nt" else "block_revsand_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H297: Block-Boundary Arbitrary Shift/Mode (Stage 5A + 105,982 Routes) & Reverse 3-Layer Sandwich Exact Solver ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        p1_tsv, p2_tsv, part_map = build_partition_catalogs(work_dir)
        routes_bin, routes_list, fam_counts = build_transposition_bank(work_dir)
        core_path, core_ids = build_core_route_indices(work_dir, routes_list)
        print(
            f"[1/4] Built {len(part_map)} block partitions (A2={len(EQUAL_B_A2)+len(PHYSICAL_PARTITIONS_10)}), "
            f"{len(routes_list)} full routes, and {len(core_ids)} core classical/physical routes ({len(core_ids)**2:,} pairs)"
        )

        positives = build_positive_controls(part_map, routes_list, windows)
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

        print("[2/4] Compiling Rust exact solver in temporary directory...")
        exe_path = compile_rust_solver(work_dir)

        raw_out = work_dir / "raw_out.json"
        print(f"[3/4] Running exact solver across {len(job_lines)} jobs (K4 + 12 positives + 10 shuffles)...")
        cmd = [
            str(exe_path),
            "--routes_full", str(routes_bin),
            "--routes_core", str(core_path),
            "--parts_a1", str(p1_tsv),
            "--parts_a2", str(p2_tsv),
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
            cands = list(jres["part_a_top"]) + list(jres["part_b_top"])
            if jres["b_hold_best"] is not None:
                cands.append(jres["b_hold_best"])
            for h in cands:
                ok = verify_hit_reencryption_py(h, part_map, routes_list, t_ct)
                assert ok, f"Independent Python re-encryption FAILED on {jid}: {h['desc']}"
                if h["part"] == "PartB_Holdout_BC_to_ENE":
                    assert h["pt"][63:74] == "BERLINCLOCK", f"Holdout BC mismatch on {jid}"
                else:
                    assert check_cribs(h["pt"]) == (24, 24), f"Crib mismatch on {jid}"
                reenc_checked += 1
        print(f"  -> Independent 97-char Python forward re-encryption PASS ({reenc_checked}/{reenc_checked})")

        pos_reports = []
        for pos in positives:
            jr = jobs_map[pos["id"]]
            sp = pos["sub_part"]
            if sp == "A1_M4G":
                sat_c = jr["a1_m4_global_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A1_M4L":
                sat_c = jr["a1_m4_local_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A1_M5":
                sat_c = jr["a1_m5_modeswitch_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A2_M1":
                sat_c = jr["a2_m1_reset_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A2_M2":
                sat_c = jr["a2_m2_phaseprog_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A2_M3":
                sat_c = jr["a2_m3_valprog_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A2_M4":
                sat_c = jr["a2_m4_arbshift_sat"]
                top_l = jr["part_a_top"]
            elif sp == "A2_M5":
                sat_c = jr["a2_m5_modeswitch_sat"]
                top_l = jr["part_a_top"]
            elif sp == "B":
                sat_c = jr["b_revsand_p2_12"][pos["p"] - 2]
                top_l = jr["part_b_top"]
            else:
                raise ValueError(sp)

            detected = sat_c > 0
            assert detected, f"Positive control NOT detected: {pos['id']}"
            exact_top1 = bool(top_l and top_l[0]["pt"] == pos["pt"])
            exact_in_top = any(h["pt"] == pos["pt"] for h in top_l)
            hold_ene = jr["b_hold_best"]["ene_hits"] if jr["b_hold_best"] is not None else None
            pos_reports.append({
                "id": pos["id"],
                "sub_part": sp,
                "p": pos["p"],
                "sat_count_at_planted_family": sat_c,
                "detected": detected,
                "exact_pt_top1": exact_top1,
                "exact_pt_in_top": exact_in_top,
                "holdout_ene_hits": hold_ene,
                "top1_unk_ll": top_l[0]["unk_ll"] if top_l else None,
            })

        k4_res = jobs_map["K4"]
        sh_res = [jobs_map[s["id"]] for s in shuffles]
        elapsed = time.time() - t0

        summary = {
            "experiment_id": "H297",
            "title": "Block-Boundary Arbitrary Shift/Mode (Stage 5A + 105,982 Routes) & Non-Columnar Reverse 3-Layer Sandwich Exact Verification",
            "elapsed_sec": round(elapsed, 3),
            "rust_solver_sec": raw["total_rust_sec"],
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "reencryption_candidates_verified": reenc_checked,
            "catalog_sizes": {
                "n_parts_a1": raw["n_parts_a1"],
                "n_parts_a2": raw["n_parts_a2"],
                "n_routes_full": raw["n_routes_full"],
                "n_routes_core": raw["n_routes_core"],
                "n_core_pairs": raw["n_routes_core"] ** 2,
                "route_family_counts": fam_counts,
            },
            "k4": {
                "a1_m4_global_sat": k4_res["a1_m4_global_sat"],
                "a1_m4_local_sat": k4_res["a1_m4_local_sat"],
                "a1_m5_modeswitch_sat": k4_res["a1_m5_modeswitch_sat"],
                "a2_m1_reset_sat": k4_res["a2_m1_reset_sat"],
                "a2_m2_phaseprog_sat": k4_res["a2_m2_phaseprog_sat"],
                "a2_m3_valprog_sat": k4_res["a2_m3_valprog_sat"],
                "a2_m4_arbshift_sat": k4_res["a2_m4_arbshift_sat"],
                "a2_m5_modeswitch_sat": k4_res["a2_m5_modeswitch_sat"],
                "part_a_top": k4_res["part_a_top"],
                "b_revsand_p2_to_12": k4_res["b_revsand_p2_12"],
                "b_revsand_total": sum(k4_res["b_revsand_p2_12"]),
                "b_holdout_bc_p2_to_5": k4_res["b_hold_p2_5"],
                "b_holdout_bc_total": sum(k4_res["b_hold_p2_5"]),
                "b_holdout_best": k4_res["b_hold_best"],
                "part_b_top": k4_res["part_b_top"],
            },
            "positive_controls": {
                "total": len(pos_reports),
                "detected": sum(1 for r in pos_reports if r["detected"]),
                "exact_pt_top1": sum(1 for r in pos_reports if r["exact_pt_top1"]),
                "records": pos_reports,
            },
            "negative_shuffles": {
                "count": len(sh_res),
                "a1_totals": [
                    s["a1_m4_global_sat"] + s["a1_m4_local_sat"] + s["a1_m5_modeswitch_sat"]
                    for s in sh_res
                ],
                "a2_totals": [
                    s["a2_m1_reset_sat"] + s["a2_m2_phaseprog_sat"] + s["a2_m3_valprog_sat"]
                    + s["a2_m4_arbshift_sat"] + s["a2_m5_modeswitch_sat"]
                    for s in sh_res
                ],
                "part_a_best_unk_lls": [
                    s["part_a_top"][0]["unk_ll"] if s["part_a_top"] else None
                    for s in sh_res
                ],
                "b_revsand_p2_12_per_shuffle": [s["b_revsand_p2_12"] for s in sh_res],
                "b_revsand_totals": [sum(s["b_revsand_p2_12"]) for s in sh_res],
                "part_b_best_unk_lls": [
                    s["part_b_top"][0]["unk_ll"] if s["part_b_top"] else None
                    for s in sh_res
                ],
                "b_holdout_totals": [sum(s["b_hold_p2_5"]) for s in sh_res],
                "b_holdout_ene_hits": [
                    s["b_hold_best"]["ene_hits"] if s["b_hold_best"] is not None else 0
                    for s in sh_res
                ],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H297 K4 Summary ===")
        print(
            f"  A1 Untransposed (1,144 parts, p=2..12): m4_glob={k4_res['a1_m4_global_sat']} "
            f"m4_loc={k4_res['a1_m4_local_sat']} m5_mode={k4_res['a1_m5_modeswitch_sat']}"
        )
        print(
            f"  A2 x 105,982 routes: m1={k4_res['a2_m1_reset_sat']} m2={k4_res['a2_m2_phaseprog_sat']} "
            f"m3={k4_res['a2_m3_valprog_sat']} m4={k4_res['a2_m4_arbshift_sat']} m5={k4_res['a2_m5_modeswitch_sat']}"
        )
        print(
            f"  B  Reverse Sandwich ({raw['n_routes_core']:,}^2={raw['n_routes_core']**2:,} pairs, p=2..12): "
            f"{k4_res['b_revsand_p2_12']} (total={sum(k4_res['b_revsand_p2_12'])})"
        )
        print(
            f"  B  Holdout BC->ENE (p=2..5): {k4_res['b_hold_p2_5']} "
            f"(best ene_hits={k4_res['b_hold_best']['ene_hits'] if k4_res['b_hold_best'] else 0})"
        )
        print(
            f"  Positives detected: {summary['positive_controls']['detected']}/{len(pos_reports)} "
            f"(top1 exact PT: {summary['positive_controls']['exact_pt_top1']}/{len(pos_reports)})"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "block_revsand_solver.exe", "block_revsand_solver", "block_revsand_solver.pdb",
            "raw_out.json", "jobs.tsv", "parts_a1.tsv", "parts_a2.tsv",
            "routes_core_ids.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
