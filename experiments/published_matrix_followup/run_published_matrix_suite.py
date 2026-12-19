"""Frozen runner for the Published Matrix Conjecture with Secret Letter Numbering:
  - Verifies SHA-256 of `hill_secret_alphabet.py` and `oracle_verification.json`
    against `protocol_frozen.json`.
  - Runs strictly on <= 2 workers (OMP_NUM_THREADS=1) and saves per-setting JSON
    checkpoints under `results/per_setting/`.
  - Suite 1: Known-alphabet (STD, KRYPTOS, HILL) 2x2 Direct & Hill-CBC reference check.
  - Suite 2 (Primary): Real K4 Direct 2x2 Linear & Affine Hill with arbitrary
    secret bijection pi: Sigma -> Z_26 (mod-2 BC-only -> BC+ENE with UNSAT certs,
    exhaustive 26,208-matrix mod-13, exact CRT coupling, full rank coverage).
  - Suite 3 (Secondary): Real K4 Teseleanu-2020 2x2 Linear & Affine Hill-CBC
    with arbitrary secret bijection pi: Sigma -> Z_26 (same exact pipeline).
  - Suite 4: 10 matched K4 ciphertext-composition shuffles through the exact same
    Direct Affine pipeline (align 0 & 1) for witness-abundance & domain-reduction
    calibration.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from hill_secret_alphabet import (
    K4_BC_CRIBS,
    K4_CRIBS,
    K4_CT,
    analyze_mod2_class,
    build_gfm_matrix,
    check_pi_m_coupling_to_mod2,
    decrypt_2x2_hill,
    decrypt_2x2_hill_cbc,
    encrypt_2x2_hill,
    encrypt_2x2_hill_cbc,
    enumerate_gl2,
    extract_decryption_equations,
    gf_nullspace_mod_p,
    mat2_det,
    reconstruct_z2m_witness,
    search_mult2_in_gfm_nullspace,
)

ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
A2I = {ch: i for i, ch in enumerate(ALPHA)}
RESULTS_DIR = ROOT / "results"
PER_SET_DIR = RESULTS_DIR / "per_setting"
PER_SET_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def make_keyed_alpha_pi(kw: str) -> list[int]:
    seen: list[str] = []
    for ch in kw.upper() + ALPHA:
        if ch in A2I and ch not in seen:
            seen.append(ch)
    # pi[letter_idx] = position in keyed alphabet
    pi = [0] * 26
    for pos, ch in enumerate(seen):
        pi[A2I[ch]] = pos
    return pi


def run_known_alphabet_benchmark(ct_nums: list[int], cribs_nums: list[tuple[int, int]]) -> list[dict[str, Any]]:
    """Exact algebraic check on known alphabets (STD, KRYPTOS, HILL) for
    2x2 Direct & Hill-CBC (linear & affine, align 0 & 1) over Z_26 (via CRT GF(2) & GF(13)).
    """
    alphas = {
        "STD": list(range(26)),
        "KRYPTOS": make_keyed_alpha_pi("KRYPTOS"),
        "HILL": make_keyed_alpha_pi("HILL"),
    }
    rows = []
    for aname, pi in alphas.items():
        for cbc in (False, True):
            for affine in (False, True):
                for align in (0, 1):
                    eqs = extract_decryption_equations(ct_nums, cribs_nums, align, cbc=cbc)
                    # For fixed pi, row r equations are linear in (A_{r,0}, A_{r,1}, b_r) mod 2 and mod 13!
                    ok_mod = {}
                    for p_mod in (2, 13):
                        row_sols = []
                        for r in (0, 1):
                            sub = [e for e in eqs if e["row"] == r]
                            sols_r = []
                            for a0 in range(p_mod):
                                for a1 in range(p_mod):
                                    b_vals = range(p_mod) if affine else (0,)
                                    for br in b_vals:
                                        good = True
                                        for e in sub:
                                            lhs = pi[e["p"]] + (pi[e["c_prev"]] if cbc else 0)
                                            rhs = a0 * pi[e["c0"]] + a1 * pi[e["c1"]] + br
                                            if (lhs - rhs) % p_mod != 0:
                                                good = False
                                                break
                                        if good:
                                            sols_r.append((a0, a1, br))
                            row_sols.append(sols_r)
                        # Count invertible pairs (a00*a11 - a01*a10 != 0 mod p_mod)
                        inv_cnt = 0
                        for a00, a01, _b0 in row_sols[0]:
                            for a10, a11, _b1 in row_sols[1]:
                                if (a00 * a11 - a01 * a10) % p_mod != 0:
                                    inv_cnt += 1
                        ok_mod[p_mod] = inv_cnt
                    rows.append({
                        "alphabet": aname,
                        "mode": "hill_cbc" if cbc else "direct_hill",
                        "affine": affine,
                        "align": align,
                        "n_eqs": len(eqs),
                        "invertible_mod2": ok_mod[2],
                        "invertible_mod13": ok_mod[13],
                        "invertible_z26": ok_mod[2] * ok_mod[13],
                    })
    return rows


def run_mod2_stage(
    ct_nums: list[int],
    cribs_nums: list[tuple[int, int]],
    align: int,
    affine: bool,
    cbc: bool,
) -> dict[str, Any]:
    eqs = extract_decryption_equations(ct_nums, cribs_nums, align, cbc=cbc)
    gl2_2 = enumerate_gl2(2)
    b2_list = [(0, 0), (0, 1), (1, 0), (1, 1)] if affine else [(0, 0)]
    classes = []
    tot_sat = 0
    tot_balanced_sum = 0
    for A2 in gl2_2:
        for b2 in b2_list:
            res = analyze_mod2_class(eqs, A2, b2, 26)
            entry: dict[str, Any] = {
                "A2": [list(A2[0]), list(A2[1])],
                "b2": list(b2),
                "status": res["status"],
                "rank": res["rank"],
                "nullity": res["nullity"],
                "balanced_count": res["balanced_count"],
                "n_forced_0": len(res["forced_0"]),
                "n_forced_1": len(res["forced_1"]),
                "n_free_bits": len(res["free_bits"]),
            }
            if res["status"] == "UNSAT_LINEAR":
                cert_idxs = res["unsat_cert_eq_indices"]
                entry["unsat_cert_positions"] = [eqs[k]["pos"] for k in cert_idxs]
                entry["unsat_cert_size"] = len(cert_idxs)
            elif res["status"] == "SAT_MOD2":
                tot_sat += 1
                tot_balanced_sum += res["balanced_count"]
                entry["forced_0_letters"] = "".join(ALPHA[c] for c in res["forced_0"])
                entry["forced_1_letters"] = "".join(ALPHA[c] for c in res["forced_1"])
            classes.append(entry)

    # Aggregate predictive domain across all SAT classes: letters forced to same bit in ALL SAT classes
    sat_classes = [c for c in classes if c["status"] == "SAT_MOD2"]
    mean_forced = round(float(np.mean([c["n_forced_0"] + c["n_forced_1"] for c in sat_classes])), 2) if sat_classes else None
    return {
        "n_eqs": len(eqs),
        "n_classes": len(classes),
        "n_sat_classes": tot_sat,
        "n_unsat_linear": sum(1 for c in classes if c["status"] == "UNSAT_LINEAR"),
        "n_unsat_balance": sum(1 for c in classes if c["status"] == "UNSAT_BALANCE"),
        "total_balanced_assignments_summed": tot_balanced_sum,
        "mean_forced_bits_in_sat_classes": mean_forced,
        "classes": classes,
    }


def _solve_one_setting(task: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    ct_str = task["ct_str"]
    ct_nums = [A2I[ch] for ch in ct_str]
    bc_nums = [(pos, A2I[ch]) for pos, ch in K4_BC_CRIBS]
    full_nums = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]
    align = int(task["align"])
    affine = bool(task["affine"])
    cbc = bool(task["cbc"])
    max_enum_dim = int(task["max_enum_dim"])

    # Stage 1: Mod-2 on BC-only (11 cribs) AND on BC+ENE (24 cribs)
    mod2_bc = run_mod2_stage(ct_nums, bc_nums, align, affine, cbc)
    mod2_full = run_mod2_stage(ct_nums, full_nums, align, affine, cbc)

    # Stage 2 & 3: Exhaustive 26,208 GL_2(Z_13) + Exact CRT coupling on 24 cribs
    eqs_full = extract_decryption_equations(ct_nums, full_nums, align, cbc=cbc)
    touched = set()
    for eq in eqs_full:
        touched.update([eq["p"], eq["c0"], eq["c1"]])
        if "c_prev" in eq:
            touched.add(eq["c_prev"])

    gl2_2 = enumerate_gl2(2)
    gl2_13 = enumerate_gl2(13)

    rank_hist: Counter[int] = Counter()
    deff_hist: Counter[int] = Counter()
    status_counts: Counter[str] = Counter()
    coupled_witnesses: list[dict[str, Any]] = []
    sat_mod13_but_unsat_coupled = 0
    sat_mod13_matrices = 0
    unresolved_matrices = 0

    # Fast check: if mod2_full has 0 SAT classes, coupled Z_26 is ALREADY guaranteed 0,
    # yet we STILL run all 26,208 mod-13 matrices to report exact marginal mod-13 SAT
    # vs coupled UNSAT counts and 100% rank coverage!
    for A13 in gl2_13:
        M_eq = build_gfm_matrix(eqs_full, A13, 26, 13, affine)
        rk, basis = gf_nullspace_mod_p(M_eq, 13)
        rank_hist[rk] += 1
        res13 = search_mult2_in_gfm_nullspace(
            basis, A13, 26, 13, affine,
            touched_letters=touched, max_enum_dim=max_enum_dim, cbc=cbc,
        )
        deff_hist[int(res13["d_eff"])] += 1
        st = res13["status"]
        status_counts[st] += 1
        if st == "UNRESOLVED_HIGH_NULLITY":
            unresolved_matrices += 1
        elif st == "SAT_MULT2":
            sat_mod13_matrices += 1
            found_coupled_here = False
            for pi13, b13 in res13["mult2_candidates"]:
                ws = check_pi_m_coupling_to_mod2(pi13, eqs_full, 26, 13, affine, gl2_2)
                for w in ws:
                    found_coupled_here = True
                    wit = reconstruct_z2m_witness(w["pi_2"], pi13.tolist(), w["A2"], A13, w["b2"], b13, 13)
                    # Full algebraic verification (NO plaintext string printed/claimed)
                    assert sorted(wit["pi"]) == list(range(26))
                    assert math.gcd(mat2_det(wit["M"], 26), 26) == 1
                    if cbc:
                        iv0 = (0, 0)
                        dec_pt = decrypt_2x2_hill_cbc(ct_nums, wit["pi"], wit["A"], wit["b"], iv0, align, 26)
                        re_ct = encrypt_2x2_hill_cbc(dec_pt, wit["pi"], wit["M"], wit["v"], iv0, align, 26)
                    else:
                        dec_pt = decrypt_2x2_hill(ct_nums, wit["pi"], wit["A"], wit["b"], align, 26)
                        re_ct = encrypt_2x2_hill(dec_pt, wit["pi"], wit["M"], wit["v"], align, 26)
                    hits = sum(1 for pos, pch in full_nums if dec_pt[pos] == pch)
                    assert hits == 24 and re_ct == ct_nums
                    if len(coupled_witnesses) < 20:
                        coupled_witnesses.append({
                            "A_mod26": [list(wit["A"][0]), list(wit["A"][1])],
                            "M_mod26": [list(wit["M"][0]), list(wit["M"][1])],
                            "b_mod26": list(wit["b"]),
                            "v_mod26": list(wit["v"]),
                            "pi_table": wit["pi"],
                            "crib_hits": hits,
                            "roundtrip_97_identity_unpaired": True,
                            "mod2_coupled_nullity": w["mod2_coupled_nullity"],
                        })
            if not found_coupled_here:
                sat_mod13_but_unsat_coupled += 1

    dt = time.perf_counter() - t0
    out = {
        "setting_id": task["setting_id"],
        "target_label": task["target_label"],
        "cbc": cbc,
        "affine": affine,
        "align": align,
        "elapsed_sec": round(dt, 2),
        "n_touched_letters_24cribs": len(touched),
        "mod2_bc_only": mod2_bc,
        "mod2_full_24cribs": mod2_full,
        "mod13_and_coupled_z26": {
            "total_gl2_mod13_matrices": len(gl2_13),
            "exact_coverage_fraction": round((len(gl2_13) - unresolved_matrices) / len(gl2_13), 6),
            "unresolved_high_nullity_matrices": unresolved_matrices,
            "rank_histogram": {str(k): v for k, v in sorted(rank_hist.items())},
            "d_eff_histogram": {str(k): v for k, v in sorted(deff_hist.items())},
            "mod13_status_counts": dict(status_counts),
            "sat_mod13_marginal_matrices": sat_mod13_matrices,
            "sat_mod13_but_unsat_coupled_matrices": sat_mod13_but_unsat_coupled,
            "sat_coupled_z26_witnesses_found": len(coupled_witnesses),
            "coupled_witnesses_sample": coupled_witnesses,
        },
    }
    if task.get("save_path"):
        Path(task["save_path"]).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    t_wall0 = time.perf_counter()
    proto = json.loads((ROOT / "protocol_frozen.json").read_text(encoding="utf-8"))
    assert sha256_file(ROOT / "hill_secret_alphabet.py") == proto["artifacts_sha256"]["hill_secret_alphabet.py"]
    assert sha256_file(ROOT / "results" / "oracle_verification.json") == proto["artifacts_sha256"]["oracle_verification.json"]

    # Suite 1: Known-alphabet benchmark
    k4_nums = [A2I[ch] for ch in K4_CT]
    k4_cribs_nums = [(pos, A2I[ch]) for pos, ch in K4_CRIBS]
    known_alpha = run_known_alphabet_benchmark(k4_nums, k4_cribs_nums)
    (RESULTS_DIR / "known_alphabet_benchmark.json").write_text(json.dumps(known_alpha, indent=2), encoding="utf-8")
    print("Suite 1 (known alphabets STD/KRYPTOS/HILL x Direct/CBC) complete.", flush=True)

    # Build tasks for Suite 2 (Direct K4), Suite 3 (CBC K4), Suite 4 (10 matched K4 shuffles)
    tasks: list[dict[str, Any]] = []
    max_dim = int(proto["primary_family"]["max_enum_dim_mod13"])
    for s in proto["primary_family"]["settings"] + proto["secondary_family_teseleanu_chaining"]["settings"]:
        tasks.append({
            "setting_id": s["id"],
            "target_label": "REAL_K4",
            "ct_str": K4_CT,
            "cbc": s["cbc"],
            "affine": s["affine"],
            "align": s["align"],
            "max_enum_dim": max_dim,
            "save_path": str(PER_SET_DIR / f"k4_{s['id']}.json"),
        })

    rng = np.random.default_rng(int(proto["matched_shuffle_calibration"]["seed"]))
    n_shuf = int(proto["matched_shuffle_calibration"]["n_shuffles"])
    for sh_i in range(n_shuf):
        chars = list(K4_CT)
        rng.shuffle(chars)
        sh_ct = "".join(chars)
        for align in (0, 1):
            sid = f"shuf{sh_i:02d}_direct_affine_align{align}"
            tasks.append({
                "setting_id": sid,
                "target_label": f"SHUFFLE_{sh_i:02d}",
                "ct_str": sh_ct,
                "cbc": False,
                "affine": True,
                "align": align,
                "max_enum_dim": max_dim,
                "save_path": str(PER_SET_DIR / f"{sid}.json"),
            })

    # Skip already checkpointed settings if resuming
    results_map: dict[str, dict[str, Any]] = {}
    todo = []
    for t in tasks:
        sp = Path(t["save_path"])
        if sp.exists():
            results_map[t["setting_id"]] = json.loads(sp.read_text(encoding="utf-8"))
        else:
            todo.append(t)

    print(f"Running {len(todo)}/{len(tasks)} exhaustive Z_26 settings on max_workers=2 ...", flush=True)
    with ProcessPoolExecutor(max_workers=2) as ex:
        futs = {ex.submit(_solve_one_setting, t): t["setting_id"] for t in todo}
        done_n = len(results_map)
        for fut in as_completed(futs):
            rec = fut.result()
            results_map[rec["setting_id"]] = rec
            done_n += 1
            m13 = rec["mod13_and_coupled_z26"]
            print(
                f"  [{done_n:2d}/{len(tasks)}] {rec['setting_id']:30s} ({rec['elapsed_sec']:5.1f}s) "
                f"mod2_sat(BC/24)={rec['mod2_bc_only']['n_sat_classes']:2d}/{rec['mod2_full_24cribs']['n_sat_classes']:2d} "
                f"mod13_sat={m13['sat_mod13_marginal_matrices']:3d} "
                f"coupled={m13['sat_coupled_z26_witnesses_found']:2d} "
                f"unres={m13['unresolved_high_nullity_matrices']}",
                flush=True,
            )

    total_sec = time.perf_counter() - t_wall0
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_compute_sec": round(total_sec, 2),
        "protocol_frozen_at_utc": proto["frozen_at_utc"],
        "known_alphabet_benchmark": known_alpha,
        "real_k4_settings": {
            s["id"]: results_map[s["id"]]
            for s in proto["primary_family"]["settings"] + proto["secondary_family_teseleanu_chaining"]["settings"]
        },
        "matched_shuffles_summary": {},
    }

    # Aggregate matched shuffle stats
    for align in (0, 1):
        sub = [results_map[f"shuf{i:02d}_direct_affine_align{align}"] for i in range(n_shuf)]
        summary["matched_shuffles_summary"][f"direct_affine_align{align}"] = {
            "n_shuffles": n_shuf,
            "mean_mod2_sat_bc": round(float(np.mean([r["mod2_bc_only"]["n_sat_classes"] for r in sub])), 2),
            "mean_mod2_sat_24": round(float(np.mean([r["mod2_full_24cribs"]["n_sat_classes"] for r in sub])), 2),
            "shuffles_with_any_mod2_sat_24": sum(1 for r in sub if r["mod2_full_24cribs"]["n_sat_classes"] > 0),
            "mean_mod13_sat_marginal": round(float(np.mean([r["mod13_and_coupled_z26"]["sat_mod13_marginal_matrices"] for r in sub])), 2),
            "shuffles_with_any_mod13_sat": sum(1 for r in sub if r["mod13_and_coupled_z26"]["sat_mod13_marginal_matrices"] > 0),
            "total_coupled_z26_witnesses_across_10_shuffles": sum(r["mod13_and_coupled_z26"]["sat_coupled_z26_witnesses_found"] for r in sub),
            "shuffles_with_any_coupled_z26": sum(1 for r in sub if r["mod13_and_coupled_z26"]["sat_coupled_z26_witnesses_found"] > 0),
            "total_unresolved_matrices": sum(r["mod13_and_coupled_z26"]["unresolved_high_nullity_matrices"] for r in sub),
        }

    (RESULTS_DIR / "suite_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"ALL DONE in {total_sec:.1f}s! Saved {RESULTS_DIR / 'suite_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
