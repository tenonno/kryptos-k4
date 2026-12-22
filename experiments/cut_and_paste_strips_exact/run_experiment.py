"""H294: Exact verification of Cut-and-Paste Paper Strip Transpositions x Periodic Polyalphabetic
Substitution, closing H55 (which was exhaustive only for EqualFwd k<=6 and EqualRev k=4 in `fwd`
direction, ran 40k-100k step SA on k=7..14 and all VarFwd/VarRev, and never tested `inv` direction):
  - Part A1 (EqualFwd, no reversal): k = 4..16 (all k! up to 16! = 2.092e13) x {fwd, inv}
            x {Sub->Strips, Strips->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var} x p = 1..14
            + Blind Holdout track (BC-only p = 2..5 -> rank by unknown-73 bigram LL -> score ENE)
  - Part A2 (EqualRev, per-strip reversal): k = 4..14 (all 2^k * k! up to 2^14 * 14! = 1.428e15)
            x {fwd, inv} x both orders x {STD, KRYPTOS} x 3 modes x p = 1..12
  - Part B1 (Arbitrary Variable-Length Cuts):
            * k = 4, min_len >= 2: ALL C(92,3) = 125,580 cuts x 384 = 48,222,720 signed orders
              (100% of H55 k=4 VarFwd/VarRev in both fwd & inv) x VarFwd p=1..12 & VarRev p=1..10
            * k = 5, min_len >= 6: ALL C(71,4) = 971,635 cuts x 3,840 = 3,731,078,400 signed orders
              (both fwd & inv by T_{k,min}^(-1) == T_{k,min}) x VarFwd p=1..10 & VarRev p=1..8
  - Part B2 (24 Physical Sculpture-Row & Grid-Row Cut Partitions, k = 4..14):
            x {fwd, inv} x both orders x {STD, KRYPTOS} x 3 modes x VarFwd p=1..14 & VarRev p=1..12

Includes 18 runtime brute-force oracles (16 N=19 k=5 fixed-cut 2.60M-state conditions + 2 N=14 k=3
variable-cut duality & compiled-tree conditions), 12 blinded 97-char pure-English positive controls,
10 composition-preserving K4 shuffles, and independent pure-Python 97-char forward re-encryption.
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

from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122287
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h287_strips_exact_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def equal_cuts_py(n_len: int, k: int) -> tuple[int, ...]:
    q, rem = divmod(n_len, k)
    cuts = []
    pos = 0
    for i in range(k):
        cuts.append(pos)
        pos += q + (1 if i < rem else 0)
    cuts.append(n_len)
    return tuple(cuts)


def build_physical_cuts_catalog(work_dir: Path) -> tuple[Path, list[tuple[str, tuple[int, ...]]], str]:
    """Build 24 unique physical sculpture-panel & grid-row cut partitions (4 <= k <= 14, disjoint from equal_cuts)."""
    eq_set = {equal_cuts_py(N, k) for k in range(4, 17)}
    candidates: list[tuple[str, tuple[int, ...]]] = [
        # K4 physical sculpture panel rows (4 chars on row 25 + three 31-char rows) & reverse
        ("phys_panel_4row", (0, 4, 35, 66, 97)),
        ("phys_panel_4row_rev", (0, 31, 62, 93, 97)),
        # Panel half-row cuts (k = 7)
        ("phys_panel_halfA_k7", (0, 4, 19, 35, 50, 66, 81, 97)),
        ("phys_panel_halfB_k7", (0, 4, 20, 35, 51, 66, 82, 97)),
        ("phys_panel_half_rev_k7", (0, 15, 31, 46, 62, 77, 93, 97)),
        # Panel third-row cuts (k = 10)
        ("phys_panel_thirdA_k10", (0, 4, 14, 24, 35, 45, 55, 66, 76, 86, 97)),
        ("phys_panel_third_rev_k10", (0, 10, 20, 31, 41, 51, 62, 72, 82, 93, 97)),
        # Panel quarter-row cuts (k = 13)
        ("phys_panel_qtr_k13", (0, 4, 12, 20, 28, 35, 43, 51, 59, 66, 74, 82, 90, 97)),
        # Weltzeituhr / K3-width 24-char ring rows (4x24+1 & 1+4x24) & 12-char half-rings
        ("phys_4x24_plus1_k5", (0, 24, 48, 72, 96, 97)),
        ("phys_1_plus_4x24_k5", (0, 1, 25, 49, 73, 97)),
        ("phys_8x12_plus1_k9", (0, 12, 24, 36, 48, 60, 72, 84, 96, 97)),
        ("phys_1_plus_8x12_k9", (0, 1, 13, 25, 37, 49, 61, 73, 85, 97)),
        # 12x8+1 & 1+12x8 rows (k = 13)
        ("phys_12x8_plus1_k13", (0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 97)),
        ("phys_1_plus_12x8_k13", (0, 1, 9, 17, 25, 33, 41, 49, 57, 65, 73, 81, 89, 97)),
        # 7x14-1 & 14x7-1 short-top grid rows
        ("phys_7x14_topshort_k7", (0, 13, 27, 41, 55, 69, 83, 97)),
        ("phys_14x7_topshort_k14", (0, 6, 13, 20, 27, 34, 41, 48, 55, 62, 69, 76, 83, 90, 97)),
        # 10x10-3 grid rows (bottom-short & top-short, k = 10)
        ("phys_10x10_botshort_k10", (0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 97)),
        ("phys_10x10_topshort_k10", (0, 7, 17, 27, 37, 47, 57, 67, 77, 87, 97)),
        # 9x11-2 & 11x9-2 grid rows
        ("phys_9x11_botshort_k9", (0, 11, 22, 33, 44, 55, 66, 77, 88, 97)),
        ("phys_9x11_topshort_k9", (0, 9, 20, 31, 42, 53, 64, 75, 86, 97)),
        ("phys_11x9_botshort_k11", (0, 9, 18, 27, 36, 45, 54, 63, 72, 81, 90, 97)),
        # 5x20-3 & 6x16+1 grid rows & crib-boundary 5-block partition
        ("phys_5x20_botshort_k5", (0, 20, 40, 60, 80, 97)),
        ("phys_6x16_plus1_k7", (0, 16, 32, 48, 64, 80, 96, 97)),
        ("phys_crib_5blocks_k5", (0, 21, 34, 63, 74, 97)),
    ]

    catalog: list[tuple[str, tuple[int, ...]]] = []
    seen = set(eq_set)
    for nm, cuts in candidates:
        assert cuts[0] == 0 and cuts[-1] == N
        assert all(cuts[i] < cuts[i + 1] for i in range(len(cuts) - 1))
        assert 4 <= len(cuts) - 1 <= 14
        assert cuts not in seen, f"Duplicate or equal cut in physical catalog: {nm} {cuts}"
        seen.add(cuts)
        catalog.append((nm, cuts))

    assert len(catalog) == 24, f"Expected 24 physical cut partitions, got {len(catalog)}"
    lines = [f"{nm}\t{','.join(str(x) for x in cuts)}" for nm, cuts in catalog]
    payload = "\n".join(lines) + "\n"
    sha16 = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    tsv = work_dir / "phys_cuts_24.tsv"
    tsv.write_text(payload, encoding="utf-8")
    return tsv, catalog, sha16


# ── Independent Pure-Python H55-Reference Strip Cut-and-Paste Encryption ──

def build_strip_fwd_map_py(
    cuts: list[int] | tuple[int, ...],
    order: list[int] | tuple[int, ...],
    rev: list[int] | list[bool] | tuple[int, ...],
) -> list[int]:
    k = len(order)
    assert len(cuts) == k + 1 and len(rev) == k
    fmap = [-1] * N
    out_pos = 0
    for j in range(k):
        s = order[j]
        st, en = cuts[s], cuts[s + 1]
        indices = range(en - 1, st - 1, -1) if bool(rev[s]) else range(st, en)
        for in_pos in indices:
            fmap[in_pos] = out_pos
            out_pos += 1
    assert out_pos == N and sorted(fmap) == list(range(N))
    return fmap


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


def encrypt_strips_py(
    pt: str,
    cuts: list[int] | tuple[int, ...],
    order: list[int] | tuple[int, ...],
    rev: list[int] | list[bool] | tuple[int, ...],
    direction: str,
    layer_order: str,
    alpha_name: str,
    mode: str,
    key: list[int],
) -> str:
    """Independent 97-char forward encryption for Cut-and-Paste Paper Strips.
    - direction == 'fwd': H55 convention (z = fwd_map[u], cutting PT/MID and pasting into CT).
    - direction == 'inv': inverse convention (u = fwd_map[z], cutting CT/MID and pasting into PT).
    """
    assert len(pt) == N
    fmap = build_strip_fwd_map_py(cuts, order, rev)
    alpha_str = ALPHAS[alpha_name]
    p = len(key)
    ct = [""] * N
    if direction == "fwd":
        for u in range(N):
            z = fmap[u]
            sl = (u % p) if layer_order == "Sub->Strips" else (z % p)
            ct[z] = enc_char_3mode(pt[u], key[sl], alpha_str, mode)
    elif direction == "inv":
        for z in range(N):
            u = fmap[z]
            sl = (u % p) if layer_order == "Sub->Strips" else (z % p)
            ct[z] = enc_char_3mode(pt[u], key[sl], alpha_str, mode)
    else:
        raise ValueError(direction)
    assert "" not in ct
    return "".join(ct)


def verify_hit_reencryption_py(hit: dict, target_ct: str) -> bool:
    # desc format: "{cname}/{NoRev|AllowRev}/{fwd|inv}/{alpha}/{mode}/{Sub->Strips|Strips->Sub}/p={p}"
    parts = hit["desc"].split("/")
    assert len(parts) == 7, f"Unexpected desc: {hit['desc']}"
    _, rmode, dtag, alpha_name, mode, layer_order, p_str = parts
    p_val = int(p_str.split("=")[1])
    assert len(hit["key"]) == p_val
    if rmode == "NoRev":
        assert all(x == 0 for x in hit["rev"]), f"Non-zero rev in NoRev candidate: {hit}"
    re_ct = encrypt_strips_py(
        hit["pt"],
        cuts=hit["cuts"],
        order=hit["order"],
        rev=hit["rev"],
        direction=dtag,
        layer_order=layer_order,
        alpha_name=alpha_name,
        mode=mode,
        key=hit["key"],
    )
    return re_ct == target_ct


# ── Build 12 Blinded 97-Char Pure-English Positive Controls (3 per Sub-Part) ──

def build_positive_controls(
    phys_catalog: list[tuple[str, tuple[int, ...]]],
    windows: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 77)
    phys_by_name = dict(phys_catalog)

    def rand_perm(k: int) -> list[int]:
        arr = list(range(k))
        while arr == list(range(k)):
            rng.shuffle(arr)
        return arr

    def rand_rev(k: int, allow_rev: bool) -> list[int]:
        if not allow_rev:
            return [0] * k
        rv = [rng.randrange(2) for _ in range(k)]
        if sum(rv) == 0:
            rv[rng.randrange(k)] = 1
        return rv

    specs = [
        # Part A1: EqualFwd (k = 9, 11, 16; first 2 have p <= 4 so they test BC->ENE holdout too!)
        ("pos_A1_eq_k9_fwd_st_p3", "A1", equal_cuts_py(N, 9), False, "fwd", "Sub->Strips", "STD", "Vig", [5, 18, 11]),
        ("pos_A2_eq_k11_inv_ts_p4", "A1", equal_cuts_py(N, 11), False, "inv", "Strips->Sub", "KRYPTOS", "Beau", [14, 3, 22, 9]),
        ("pos_A3_eq_k16_fwd_st_p13", "A1", equal_cuts_py(N, 16), False, "fwd", "Sub->Strips", "STD", "Var",
         [4, 19, 7, 23, 10, 2, 15, 8, 21, 1, 13, 24, 6]),
        # Part A2: EqualRev (k = 9, 12, 14 up to 2^14 * 14! = 1.43e15, both fwd & inv)
        ("pos_A4_eqrev_k9_inv_st_p8", "A2", equal_cuts_py(N, 9), True, "inv", "Sub->Strips", "KRYPTOS", "Vig",
         [12, 5, 20, 3, 17, 9, 24, 1]),
        ("pos_A5_eqrev_k12_fwd_ts_p10", "A2", equal_cuts_py(N, 12), True, "fwd", "Strips->Sub", "STD", "Beau",
         [7, 16, 2, 23, 11, 4, 18, 0, 14, 21]),
        ("pos_A6_eqrev_k14_inv_st_p11", "A2", equal_cuts_py(N, 14), True, "inv", "Sub->Strips", "KRYPTOS", "Var",
         [9, 22, 6, 15, 3, 19, 11, 25, 4, 13, 8]),
        # Part B1: Arbitrary Variable-Length Cuts (k=4 min_len>=2 & k=5 min_len>=6, including inv duality!)
        ("pos_B1_var4_rev_inv_st_p9", "B1_4R", (0, 17, 43, 71, 97), True, "inv", "Sub->Strips", "STD", "Beau",
         [3, 18, 7, 21, 12, 0, 15, 9, 24]),
        ("pos_B2_var5_fwd_fwd_ts_p9", "B1_5F", (0, 15, 31, 58, 79, 97), False, "fwd", "Strips->Sub", "KRYPTOS", "Vig",
         [11, 4, 19, 8, 23, 2, 16, 6, 20]),
        ("pos_B3_var5_rev_inv_st_p7", "B1_5R", (0, 12, 29, 52, 68, 97), True, "inv", "Sub->Strips", "KRYPTOS", "Var",
         [6, 17, 1, 22, 10, 14, 25]),
        # Part B2: Physical Sculpture-Row & Grid-Row Cut Partitions (k = 4, 10, 13)
        ("pos_B4_phys_panel4_rev_fwd_p10", "B2_R", phys_by_name["phys_panel_4row"], True, "fwd", "Strips->Sub", "STD", "Vig",
         [8, 21, 4, 13, 19, 2, 17, 10, 23, 5]),
        ("pos_B5_phys_10x10_norev_inv_p13", "B2_F", phys_by_name["phys_10x10_botshort_k10"], False, "inv", "Sub->Strips", "KRYPTOS", "Beau",
         [15, 3, 18, 9, 24, 7, 12, 1, 20, 6, 14, 22, 5]),
        ("pos_B6_phys_panel13_rev_inv_p11", "B2_R", phys_by_name["phys_panel_qtr_k13"], True, "inv", "Sub->Strips", "STD", "Var",
         [13, 2, 19, 7, 25, 10, 4, 16, 1, 21, 8]),
    ]

    positives: list[dict] = []
    for idx, (cid, sub_part, cuts, allow_rev, dtag, layer_order, alpha_name, mode, key) in enumerate(specs):
        pt = make_cribbed_english_97(windows, idx)
        assert check_cribs(pt) == (24, 24)
        k = len(cuts) - 1
        order = rand_perm(k)
        rev = rand_rev(k, allow_rev)
        ct = encrypt_strips_py(
            pt,
            cuts=cuts,
            order=order,
            rev=rev,
            direction=dtag,
            layer_order=layer_order,
            alpha_name=alpha_name,
            mode=mode,
            key=key,
        )
        do_hold = (sub_part == "A1" and len(key) <= 4)
        positives.append({
            "id": cid,
            "sub_part": sub_part,
            "k": k,
            "cuts": list(cuts),
            "order": order,
            "rev": rev,
            "allow_rev": allow_rev,
            "direction": dtag,
            "layer_order": layer_order,
            "alpha": alpha_name,
            "mode": mode,
            "p": len(key),
            "key": key,
            "do_holdout": do_hold,
            "pt": pt,
            "ct": ct,
        })
    return positives


def build_negative_shuffles() -> list[dict]:
    rng = random.Random(SEED + 333)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("strips_exact_solver.exe" if os.name == "nt" else "strips_exact_solver")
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
    print("=== H294: Cut-and-Paste Paper Strips (Equal k=4..16, Arbitrary Var k=4..5, Physical 24) Exact Solver ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        phys_tsv, phys_catalog, phys_sha16 = build_physical_cuts_catalog(work_dir)
        print(f"[1/4] Built 24 physical sculpture-panel & grid-row strip partitions (sha16={phys_sha16})")

        positives = build_positive_controls(phys_catalog, windows)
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

        print("[2/4] Compiling Rust exact strip solver in temporary directory...")
        exe_path = compile_rust_solver(work_dir)

        raw_out = work_dir / "raw_out.json"
        print(f"[3/4] Running exact strip solver across {len(job_lines)} jobs (K4 + 12 positives + 10 shuffles)...")
        cmd = [
            str(exe_path),
            "--phys-cuts", str(phys_tsv),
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

        print("[4/4] Independently re-encrypting every returned candidate in pure Python (H55 reference)...")
        reenc_checked = 0
        for jid, jres in jobs_map.items():
            t_ct = ct_by_id[jid]
            cands = list(jres["part_a_top"]) + list(jres["part_b_top"])
            if jres["a1_hold_best"] is not None:
                cands.append(jres["a1_hold_best"])
            for h in cands:
                ok = verify_hit_reencryption_py(h, t_ct)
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
            p_idx = pos["p"] - 1
            if sp == "A1":
                sat_p = jr["a1_eq_fwd_by_p"][p_idx]
                top_list = jr["part_a_top"]
            elif sp == "A2":
                sat_p = jr["a2_eq_rev_by_p"][p_idx]
                top_list = jr["part_a_top"]
            elif sp == "B1_4R":
                sat_p = jr["b1_var4_rev_by_p"][p_idx]
                top_list = jr["part_b_top"]
            elif sp == "B1_5F":
                sat_p = jr["b1_var5_fwd_by_p"][p_idx]
                top_list = jr["part_b_top"]
            elif sp == "B1_5R":
                sat_p = jr["b1_var5_rev_by_p"][p_idx]
                top_list = jr["part_b_top"]
            elif sp == "B2_F":
                sat_p = jr["b2_phys_fwd_by_p"][p_idx]
                top_list = jr["part_b_top"]
            elif sp == "B2_R":
                sat_p = jr["b2_phys_rev_by_p"][p_idx]
                top_list = jr["part_b_top"]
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
                "k": pos["k"],
                "p": pos["p"],
                "direction": pos["direction"],
                "layer_order": pos["layer_order"],
                "alpha": pos["alpha"],
                "mode": pos["mode"],
                "sat_count_at_planted_p": sat_p,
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
            "experiment_id": "H294",
            "title": "Cut-and-Paste Paper Strips (Equal k=4..16, Arbitrary Var k=4..5, Physical 24) Exact Verification",
            "elapsed_sec": round(elapsed, 3),
            "rust_solver_sec": raw["total_rust_sec"],
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "reencryption_candidates_verified": reenc_checked,
            "physical_cuts_catalog": {
                "count": len(phys_catalog),
                "sha16": phys_sha16,
                "items": [{"name": nm, "cuts": list(c)} for nm, c in phys_catalog],
            },
            "k4": {
                "a1_equal_fwd_k4_16_by_p_1_to_14": k4_res["a1_eq_fwd_by_p"],
                "a1_equal_fwd_total": sum(k4_res["a1_eq_fwd_by_p"]),
                "a1_holdout_bc_p2_to_5_sat": k4_res["a1_hold_sat"],
                "a1_holdout_best": k4_res["a1_hold_best"],
                "a2_equal_rev_k4_14_by_p_1_to_12": k4_res["a2_eq_rev_by_p"],
                "a2_equal_rev_total": sum(k4_res["a2_eq_rev_by_p"]),
                "part_a_top": k4_res["part_a_top"],
                "b1_var4_min2_fwd_by_p_1_to_12": k4_res["b1_var4_fwd_by_p"],
                "b1_var4_min2_fwd_total": sum(k4_res["b1_var4_fwd_by_p"]),
                "b1_var4_min2_rev_by_p_1_to_10": k4_res["b1_var4_rev_by_p"],
                "b1_var4_min2_rev_total": sum(k4_res["b1_var4_rev_by_p"]),
                "b1_var5_min6_fwd_by_p_1_to_10": k4_res["b1_var5_fwd_by_p"],
                "b1_var5_min6_fwd_total": sum(k4_res["b1_var5_fwd_by_p"]),
                "b1_var5_min6_rev_by_p_1_to_8": k4_res["b1_var5_rev_by_p"],
                "b1_var5_min6_rev_total": sum(k4_res["b1_var5_rev_by_p"]),
                "b2_phys24_fwd_by_p_1_to_14": k4_res["b2_phys_fwd_by_p"],
                "b2_phys24_fwd_total": sum(k4_res["b2_phys_fwd_by_p"]),
                "b2_phys24_rev_by_p_1_to_12": k4_res["b2_phys_rev_by_p"],
                "b2_phys24_rev_total": sum(k4_res["b2_phys_rev_by_p"]),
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
                "a1_equal_fwd_totals": [sum(s["a1_eq_fwd_by_p"]) for s in sh_res],
                "a1_holdout_ene_hits": [
                    s["a1_hold_best"]["ene_hits"] if s["a1_hold_best"] is not None else 0
                    for s in sh_res
                ],
                "a2_equal_rev_totals": [sum(s["a2_eq_rev_by_p"]) for s in sh_res],
                "part_a_best_unk_lls": [
                    s["part_a_top"][0]["unk_ll"] if s["part_a_top"] else None
                    for s in sh_res
                ],
                "b1_var4_fwd_totals": [sum(s["b1_var4_fwd_by_p"]) for s in sh_res],
                "b1_var4_rev_totals": [sum(s["b1_var4_rev_by_p"]) for s in sh_res],
                "b1_var5_fwd_totals": [sum(s["b1_var5_fwd_by_p"]) for s in sh_res],
                "b1_var5_rev_totals": [sum(s["b1_var5_rev_by_p"]) for s in sh_res],
                "b2_phys_fwd_totals": [sum(s["b2_phys_fwd_by_p"]) for s in sh_res],
                "b2_phys_rev_totals": [sum(s["b2_phys_rev_by_p"]) for s in sh_res],
                "part_b_best_unk_lls": [
                    s["part_b_top"][0]["unk_ll"] if s["part_b_top"] else None
                    for s in sh_res
                ],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H294 K4 Summary ===")
        print(f"  A1 EqualFwd (k=4..16, p=1..14):    {k4_res['a1_eq_fwd_by_p']} (total={sum(k4_res['a1_eq_fwd_by_p'])})")
        print(f"  A1 Holdout (BC p=2..5 -> ENE):     sat={k4_res['a1_hold_sat']}, best={k4_res['a1_hold_best']}")
        print(f"  A2 EqualRev (k=4..14, p=1..12):    {k4_res['a2_eq_rev_by_p']} (total={sum(k4_res['a2_eq_rev_by_p'])})")
        print(f"  B1 Var4 min>=2 Fwd (p=1..12):      {k4_res['b1_var4_fwd_by_p']} (total={sum(k4_res['b1_var4_fwd_by_p'])})")
        print(f"  B1 Var4 min>=2 Rev (p=1..10):      {k4_res['b1_var4_rev_by_p']} (total={sum(k4_res['b1_var4_rev_by_p'])})")
        print(f"  B1 Var5 min>=6 Fwd (p=1..10):      {k4_res['b1_var5_fwd_by_p']} (total={sum(k4_res['b1_var5_fwd_by_p'])})")
        print(f"  B1 Var5 min>=6 Rev (p=1..8):       {k4_res['b1_var5_rev_by_p']} (total={sum(k4_res['b1_var5_rev_by_p'])})")
        print(f"  B2 Phys24 Fwd (p=1..14):           {k4_res['b2_phys_fwd_by_p']} (total={sum(k4_res['b2_phys_fwd_by_p'])})")
        print(f"  B2 Phys24 Rev (p=1..12):           {k4_res['b2_phys_rev_by_p']} (total={sum(k4_res['b2_phys_rev_by_p'])})")
        if k4_res["part_a_top"]:
            print(f"  K4 Part A best unk_ll = {k4_res['part_a_top'][0]['unk_ll']:.3f} vs shuffles {summary['negative_shuffles']['part_a_best_unk_lls']}")
        if k4_res["part_b_top"]:
            print(f"  K4 Part B best unk_ll = {k4_res['part_b_top'][0]['unk_ll']:.3f} vs shuffles {summary['negative_shuffles']['part_b_best_unk_lls']}")
        print(f"  Positives detected: {summary['positive_controls']['detected']}/{len(pos_reports)} (top1 exact PT: {summary['positive_controls']['exact_pt_top1']}/{len(pos_reports)})")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in ("strips_exact_solver.exe", "strips_exact_solver", "strips_exact_solver.pdb",
                   "raw_out.json", "jobs.tsv", "phys_cuts_24.tsv"):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
