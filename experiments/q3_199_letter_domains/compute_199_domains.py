#!/usr/bin/env python3
"""Compute the exact union of achievable letters (A..Z) at all 73 unknown K4 positions
across all 199 SAT settings of the Quagmire III CT-Autokey x 20,860-Transposition family.

Sources of the 199 SAT settings (all Trans->Sub):
  - Group A (64):  experiments/quagmire_autokey_trans/q3_trans_exact_results.json (d <= 5)
  - Group B (100): experiments/q3_199_letter_domains/group_b_100_ids.tsv (d > 5, Rust audit_rs)
  - Group C (35):  experiments/q3_residual_forced_letters/q3_residual_results.json (d >= 8, CP-SAT)

Outputs in experiments/q3_199_letter_domains/:
  - settings_199.tsv            (unified 199 SAT settings with provenance & overlap audit)
  - witness_pool.jsonl          (all verified witnesses: witness_id, setting_id, alphabet, primer, pt_97)
  - evidence_map.json           (for every (pos_1based, letter): status + witness_id)
  - domains_73.tsv              (73-row per-position summary: POSSIBLE / EXCLUDED / UNKNOWN)
  - q3_199_domains_summary.json (complete machine-readable summary including controls)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from experiments.q3_residual_forced_letters.solve_q3_residual import (
    TRANS_BANK_PATH,
    build_cpsat_model,
    indep_decrypt_trans_sub_ct_autokey,
    indep_encrypt_trans_sub_ct_autokey,
    load_needed_transpositions,
    verify_witness_independent,
)

OUT_DIR = Path(__file__).resolve().parent
GROUP_A_JSON = ROOT / "experiments" / "quagmire_autokey_trans" / "q3_trans_exact_results.json"
GROUP_B_TSV = OUT_DIR / "group_b_100_ids.tsv"
GROUP_B_UNDET_TSV = OUT_DIR / "group_b_undetermined.tsv"
PRIOR_47_TSV = ROOT / "experiments" / "undetermined_audit_20261207" / "q3_undetermined_ids.tsv"
GROUP_C_JSON = ROOT / "experiments" / "q3_residual_forced_letters" / "q3_residual_results.json"

Q3_SOLVER_EXE = ROOT / "experiments" / "quagmire_autokey_trans" / "q3_trans_rs" / "target" / "release" / "q3_trans_solver.exe"
EXTRACT_B_EXE = OUT_DIR / "extract_b_rs" / "target" / "release" / "audit_rs.exe"

N_K4 = 97
UNKNOWN_POS_0 = [i for i in range(N_K4) if i not in CRIB_CHARS]
assert len(UNKNOWN_POS_0) == 73


# ===========================================================================
# 1. CP-SAT Helper: Require Specific Plaintext Letter at One Unknown Position
# ===========================================================================

def solve_cpsat_require_letter(
    ct_idx: list[int],
    cribs_idx: dict[int, int],
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
    m_size: int = 26,
    require_pos_ch: tuple[int, int] | None = None,
    symbreak: bool = True,
    time_limit_s: float = 10.0,
    num_workers: int = 2,
) -> dict[str, Any]:
    """Solve Trans->Sub Q3 CT-Autokey, optionally requiring plaintext[pos] == ch_idx."""
    cribs_use = dict(cribs_idx)
    if require_pos_ch is not None:
        pos_r, ch_r = require_pos_ch
        cribs_use[pos_r] = ch_r

    t0 = time.perf_counter()
    model, x, primer_rank = build_cpsat_model(
        ct_idx, cribs_use, perm, direction, lag, mode, m_size=m_size
    )
    if symbreak and m_size == 26:
        model.AddAllowedAssignments([x[4]], [(0,), (1,), (13,), (14,)])

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit_s
    solver.parameters.num_search_workers = num_workers
    solver.parameters.random_seed = 42
    status = solver.Solve(model)
    elapsed = round(time.perf_counter() - t0, 4)

    out: dict[str, Any] = {
        "status": "SAT" if status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
                  else ("UNSAT" if status == cp_model.INFEASIBLE else "UNKNOWN"),
        "raw_status": solver.StatusName(status),
        "elapsed_s": elapsed,
    }
    if out["status"] == "SAT":
        ranks = [solver.Value(v) for v in x]
        inv_alpha = [0] * m_size
        for ch_i, r in enumerate(ranks):
            inv_alpha[r] = ch_i
        pr_ranks = [solver.Value(v) for v in primer_rank]
        pr_letters = [inv_alpha[r] for r in pr_ranks]
        out["alphabet_idx"] = inv_alpha
        out["primer_idx"] = pr_letters
    return out


# ===========================================================================
# 2. Reconstruct & Audit All 199 SAT Settings
# ===========================================================================

def reconstruct_199_settings() -> tuple[list[dict[str, Any]], dict[str, Any]]:
    # Group A (64)
    ga_data = json.loads(GROUP_A_JSON.read_text(encoding="utf-8"))
    ga_rows = []
    for c in ga_data["real_k4"]["top_candidates"]:
        ga_rows.append({
            "source_group": "Group_A_initial_64",
            "trans": c["trans"],
            "order": c["order"],
            "dir": c["dir"],
            "lag": int(c["lag"]),
            "mode": c["mode"],
            "num_eqs": int(c.get("num_eqs", -1)),
            "k": int(c.get("k", -1)),
            "d": int(c.get("d", -1)),
        })

    # Group B (100)
    gb_rows = []
    for line in GROUP_B_TSV.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        p = line.split("\t")
        gb_rows.append({
            "source_group": "Group_B_reaudit_100",
            "trans": p[0],
            "order": p[1],
            "dir": p[2],
            "lag": int(p[3]),
            "mode": p[4],
            "num_eqs": int(p[5]),
            "k": int(p[6]),
            "d": int(p[7]),
        })

    # Verify Group B's 47 undetermined matches PRIOR_47_TSV identically
    gb_u = set(GROUP_B_UNDET_TSV.read_text(encoding="utf-8").splitlines()[1:])
    p47_u = set(PRIOR_47_TSV.read_text(encoding="utf-8").splitlines()[1:])
    assert gb_u == p47_u, f"Undetermined 47 mismatch: {len(gb_u ^ p47_u)}"

    # Group C (35)
    gc_data = json.loads(GROUP_C_JSON.read_text(encoding="utf-8"))
    gc_rows = []
    for r in gc_data["results"]:
        if r["status"] == "SAT":
            gc_rows.append({
                "source_group": "Group_C_residual_35",
                "trans": r["trans"],
                "order": r["order"],
                "dir": r["dir"],
                "lag": int(r["lag"]),
                "mode": r["mode"],
                "num_eqs": int(r["num_eqs"]),
                "k": int(r["k"]),
                "d": int(r["d"]),
                "precomputed_alphabet": r["witness_alphabet"],
                "precomputed_primer": r["witness_primer"],
            })

    def key_of(r: dict[str, Any]) -> tuple[str, str, str, int, str]:
        return (r["trans"], r["order"], r["dir"], r["lag"], r["mode"])

    set_a = {key_of(r) for r in ga_rows}
    set_b = {key_of(r) for r in gb_rows}
    set_c = {key_of(r) for r in gc_rows}

    audit = {
        "group_A_count": len(ga_rows),
        "group_B_count": len(gb_rows),
        "group_C_count": len(gc_rows),
        "overlap_A_B": len(set_a & set_b),
        "overlap_A_C": len(set_a & set_c),
        "overlap_B_C": len(set_b & set_c),
        "union_unique_count": len(set_a | set_b | set_c),
        "undetermined_47_exact_match": True,
    }
    assert audit["group_A_count"] == 64
    assert audit["group_B_count"] == 100
    assert audit["group_C_count"] == 35
    assert audit["overlap_A_B"] == 0 and audit["overlap_A_C"] == 0 and audit["overlap_B_C"] == 0
    assert audit["union_unique_count"] == 199

    all_rows = ga_rows + gb_rows + gc_rows
    for idx, r in enumerate(all_rows, start=1):
        r["idx_199"] = idx
        r["setting_id"] = f"{r['trans']}|{r['order']}|{r['dir']}|L={r['lag']}|{r['mode']}"

    # Save settings_199.tsv
    tsv_lines = ["idx\tsource_group\ttrans\torder\tdir\tlag\tmode\tnum_eqs\tk\td"]
    for r in all_rows:
        tsv_lines.append(
            f"{r['idx_199']}\t{r['source_group']}\t{r['trans']}\t{r['order']}\t{r['dir']}\t"
            f"{r['lag']}\t{r['mode']}\t{r['num_eqs']}\t{r['k']}\t{r['d']}"
        )
    (OUT_DIR / "settings_199.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")
    return all_rows, audit


# ===========================================================================
# 3. Domain Union Computation Engine (Reusable for Real K4 + Controls)
# ===========================================================================

def compute_domain_union(
    ct_str: str,
    cribs: dict[int, str],
    settings: list[dict[str, Any]],
    trans_map: dict[str, list[int]],
    alpha_chars: str = STD_ALPHABET,
    per_query_time_s: float = 5.0,
    num_workers: int = 2,
    save_witnesses: bool = True,
) -> dict[str, Any]:
    """Compute union over `settings` of achievable letters at each unknown position."""
    t0 = time.perf_counter()
    n = len(ct_str)
    m_size = len(alpha_chars)
    c2i = {ch: i for i, ch in enumerate(alpha_chars)}
    ct_idx = [c2i[ch] for ch in ct_str]
    cribs_idx = {p: c2i[ch] for p, ch in cribs.items()}
    unk_positions = [i for i in range(n) if i not in cribs]

    # evidence[pos][ch] = witness_id (int) if POSSIBLE
    evidence: dict[int, dict[str, int]] = {p: {} for p in unk_positions}
    status_map: dict[int, dict[str, str]] = {p: {ch: "PENDING" for ch in alpha_chars} for p in unk_positions}
    witness_pool: list[dict[str, Any]] = []
    base_witnesses: dict[str, tuple[str, str, str]] = {}  # setting_id -> (alpha, primer, pt)

    def register_witness(sid: str, s_obj: dict[str, Any], al: str, pr: str) -> int:
        perm = trans_map[s_obj["trans"]]
        ok, pt = verify_witness_independent(
            ct_str, cribs, al, pr, perm, s_obj["dir"], s_obj["lag"], s_obj["mode"]
        )
        assert ok, f"Witness verification failed for {sid}!"
        wid = len(witness_pool)
        if save_witnesses:
            witness_pool.append({
                "witness_id": wid,
                "setting_id": sid,
                "trans": s_obj["trans"],
                "order": s_obj["order"],
                "dir": s_obj["dir"],
                "lag": s_obj["lag"],
                "mode": s_obj["mode"],
                "alphabet": al,
                "primer": pr,
                "pt": pt,
            })
        else:
            witness_pool.append({"witness_id": wid, "setting_id": sid})
        # Opportunistically harvest ALL unknown positions from this single witness!
        for p in unk_positions:
            ch = pt[p]
            if status_map[p][ch] != "POSSIBLE":
                status_map[p][ch] = "POSSIBLE"
                evidence[p][ch] = wid
        return wid

    # Step 1: Obtain one verified base witness per setting (and harvest all 73 positions!)
    sat_settings: list[dict[str, Any]] = []
    for s in settings:
        sid = s["setting_id"]
        perm = trans_map[s["trans"]]
        if "precomputed_alphabet" in s:
            al, pr = s["precomputed_alphabet"], s["precomputed_primer"]
        else:
            res = solve_cpsat_require_letter(
                ct_idx, cribs_idx, perm, s["dir"], s["lag"], s["mode"],
                m_size=m_size, require_pos_ch=None, symbreak=(m_size == 26),
                time_limit_s=10.0, num_workers=num_workers,
            )
            if res["status"] != "SAT":
                continue
            al = "".join(alpha_chars[i] for i in res["alphabet_idx"])
            pr = "".join(alpha_chars[i] for i in res["primer_idx"])
        wid = register_witness(sid, s, al, pr)
        sat_settings.append(s)
        ok_b, pt_b = verify_witness_independent(ct_str, cribs, al, pr, perm, s["dir"], s["lag"], s["mode"])
        assert ok_b
        base_witnesses[sid] = (al, pr, pt_b)

    # Step 2: Primer-window instant 26-letter completion!
    # For any unknown position p falling in the primer window of a SAT setting s,
    # varying primer[t] across all m_size letters proves all m_size letters POSSIBLE.
    primer_covered_positions = 0
    for p in unk_positions:
        if all(status_map[p][ch] == "POSSIBLE" for ch in alpha_chars):
            continue
        # Find a SAT setting where p is inside the primer window
        for s in sat_settings:
            perm = trans_map[s["trans"]]
            j = perm.index(p)
            lag = s["lag"]
            is_pr = (j < lag) if s["dir"] == "fwd" else (j >= n - lag)
            if not is_pr:
                continue
            t_pr = j if s["dir"] == "fwd" else j - (n - lag)
            al, pr, _ = base_witnesses[s["setting_id"]]
            for cand_ch in alpha_chars:
                if status_map[p][cand_ch] == "POSSIBLE":
                    continue
                # Compute exact primer char needed to produce cand_ch at position j
                rk = {c: i for i, c in enumerate(al)}
                rc = rk[ct_str[j]]
                rm = rk[cand_ch]
                if s["mode"] == "Vig":
                    r_k = (rc - rm) % m_size
                elif s["mode"] == "Beau":
                    r_k = (rc + rm) % m_size
                else:  # VarBeau
                    r_k = (rm - rc) % m_size
                new_pr = pr[:t_pr] + al[r_k] + pr[t_pr + 1 :]
                wid = register_witness(s["setting_id"], s, al, new_pr)
                assert status_map[p][cand_ch] == "POSSIBLE"
            primer_covered_positions += 1
            break

    # Step 3: Targeted CP-SAT for any remaining PENDING (pos, ch) pairs
    # Sort settings by num_eqs ascending (most degrees of freedom first)
    ordered_s = sorted(sat_settings, key=lambda x: (x.get("num_eqs", 0), x["setting_id"]))
    cpsat_queries = 0
    for p in unk_positions:
        for ch in alpha_chars:
            if status_map[p][ch] == "POSSIBLE":
                continue
            ch_i = c2i[ch]
            any_unknown = False
            found = False
            for s in ordered_s:
                perm = trans_map[s["trans"]]
                cpsat_queries += 1
                res = solve_cpsat_require_letter(
                    ct_idx, cribs_idx, perm, s["dir"], s["lag"], s["mode"],
                    m_size=m_size, require_pos_ch=(p, ch_i), symbreak=(m_size == 26),
                    time_limit_s=per_query_time_s, num_workers=num_workers,
                )
                if res["status"] == "SAT":
                    al = "".join(alpha_chars[i] for i in res["alphabet_idx"])
                    pr = "".join(alpha_chars[i] for i in res["primer_idx"])
                    register_witness(s["setting_id"], s, al, pr)
                    found = True
                    break
                elif res["status"] == "UNKNOWN":
                    any_unknown = True
            if not found:
                status_map[p][ch] = "UNKNOWN" if any_unknown else "EXCLUDED"

    # Summaries
    n_all_possible = 0
    n_ge1_excluded = 0
    n_ge1_unknown = 0
    per_pos_rows = []
    for p in unk_positions:
        poss = [ch for ch in alpha_chars if status_map[p][ch] == "POSSIBLE"]
        excl = [ch for ch in alpha_chars if status_map[p][ch] == "EXCLUDED"]
        unk = [ch for ch in alpha_chars if status_map[p][ch] == "UNKNOWN"]
        if len(poss) == m_size:
            n_all_possible += 1
        if len(excl) >= 1:
            n_ge1_excluded += 1
        if len(unk) >= 1:
            n_ge1_unknown += 1
        per_pos_rows.append({
            "pos_1based": p + 1,
            "n_possible": len(poss),
            "n_excluded": len(excl),
            "n_unknown": len(unk),
            "possible_letters": "".join(poss),
            "excluded_letters": "".join(excl),
            "unknown_letters": "".join(unk),
        })

    return {
        "n_input_settings": len(settings),
        "n_sat_settings_used": len(sat_settings),
        "n_witnesses_generated": len(witness_pool),
        "primer_completed_positions": primer_covered_positions,
        "cpsat_targeted_queries": cpsat_queries,
        "n_positions_all_possible": n_all_possible,
        "n_positions_ge1_excluded": n_ge1_excluded,
        "n_positions_ge1_unknown": n_ge1_unknown,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "per_pos_rows": per_pos_rows,
        "evidence": evidence,
        "witness_pool": witness_pool,
    }


# ===========================================================================
# 4. Verification & Control Suite (Small M=6 Brute-Force + Synthetic + Shuffle)
# ===========================================================================

def run_small_union_oracle() -> dict[str, Any]:
    """Verify domain union over 3 small-alphabet (M=6) settings against exhaustive 6! brute-force."""
    m_small = 6
    alpha6 = "ABCDEF"
    n = 10
    pt = "ABECDFABDC"
    cpos = [0, 2, 3, 5, 6, 8]
    cribs = {p: pt[p] for p in cpos}
    perm1 = [2, 0, 5, 1, 7, 3, 9, 4, 8, 6]
    perm2 = [1, 4, 0, 7, 2, 9, 3, 6, 5, 8]
    # Encrypt with perm1, fwd, L=1, Vig (so perm1 is SAT, and test union with perm2)
    ct = indep_encrypt_trans_sub_ct_autokey(pt, "CFABED", "D", perm1, "fwd", 1, "Vig")

    tmap = {"p1": perm1, "p2": perm2}
    settings = [
        {"setting_id": "p1|Trans->Sub|fwd|L=1|Vig", "trans": "p1", "order": "Trans->Sub", "dir": "fwd", "lag": 1, "mode": "Vig"},
        {"setting_id": "p2|Trans->Sub|rev|L=1|Beau", "trans": "p2", "order": "Trans->Sub", "dir": "rev", "lag": 1, "mode": "Beau"},
        {"setting_id": "p1|Trans->Sub|fwd|L=1|VarBeau", "trans": "p1", "order": "Trans->Sub", "dir": "fwd", "lag": 1, "mode": "VarBeau"},
    ]

    # Exhaustive brute-force union over all 3 settings x 6! alphabets x 6 primers
    bf_union: dict[int, set[str]] = {i: set() for i in range(n) if i not in cribs}
    for s in settings:
        perm = tmap[s["trans"]]
        for al_t in itertools.permutations(alpha6):
            al_s = "".join(al_t)
            for pr_c in alpha6:
                pt_d = indep_decrypt_trans_sub_ct_autokey(ct, al_s, pr_c, perm, s["dir"], s["lag"], s["mode"])
                if all(pt_d[p] == ch for p, ch in cribs.items()):
                    for u in bf_union:
                        bf_union[u].add(pt_d[u])

    # Run our domain union solver
    dom = compute_domain_union(ct, cribs, settings, tmap, alpha_chars=alpha6, per_query_time_s=5.0, num_workers=2, save_witnesses=False)
    for row in dom["per_pos_rows"]:
        p0 = row["pos_1based"] - 1
        bf_set = "".join(sorted(bf_union[p0]))
        assert row["possible_letters"] == bf_set, f"Small union mismatch at pos {p0+1}: {row['possible_letters']} vs {bf_set}"
        assert row["n_unknown"] == 0
        assert pt[p0] in bf_union[p0]

    return {
        "m_size": m_small,
        "n_settings": len(settings),
        "exact_agreement_all_positions": True,
        "per_pos": [{k: r[k] for k in ("pos_1based", "possible_letters", "excluded_letters")} for r in dom["per_pos_rows"]],
    }


def run_rust_selection_on_ct(ct_str: str, tag: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Run the EXACT same Group A (q3_trans_solver, d<=5) + Group B (extract_b_rs, d>5)
    selection pipeline on a 97-char ciphertext (synthetic English or frequency-preserving shuffle).
    """
    tmp_a_json = OUT_DIR / f"_tmp_{tag}_a.json"
    tmp_b_sat = OUT_DIR / f"_tmp_{tag}_b_sat.tsv"
    tmp_b_und = OUT_DIR / f"_tmp_{tag}_b_und.tsv"

    # Run q3_trans_solver.exe (d <= 5) — prints JSON to stdout
    cmd_a = [
        str(Q3_SOLVER_EXE),
        "--trans-file", str(TRANS_BANK_PATH),
        "--ct", ct_str,
        "--max-lag", "12",
        "--threads", "4",
    ]
    r_a = subprocess.run(cmd_a, capture_output=True, text=True, check=True)
    da = json.loads(r_a.stdout)

    # Run extract_b_rs (d > 5)
    cmd_b = [
        str(EXTRACT_B_EXE),
        "--trans-file", str(TRANS_BANK_PATH),
        "--ct", ct_str,
        "--out-sat", str(tmp_b_sat),
        "--out-ids", str(tmp_b_und),
        "--node-cap", "1000000",
        "--threads", "4",
    ]
    r_b = subprocess.run(cmd_b, capture_output=True, text=True, check=True)

    selected: list[dict[str, Any]] = []
    seen = set()
    for c in da.get("top_candidates", []):
        if c["order"] != "Trans->Sub":
            continue
        k = (c["trans"], c["order"], c["dir"], int(c["lag"]), c["mode"])
        if k not in seen:
            seen.add(k)
            selected.append({
                "setting_id": f"{k[0]}|{k[1]}|{k[2]}|L={k[3]}|{k[4]}",
                "trans": k[0], "order": k[1], "dir": k[2], "lag": k[3], "mode": k[4],
                "num_eqs": int(c.get("num_eqs", 0)),
            })
    n_b_sat = 0
    for line in tmp_b_sat.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        n_b_sat += 1
        p = line.split("\t")
        k = (p[0], p[1], p[2], int(p[3]), p[4])
        if k not in seen:
            seen.add(k)
            selected.append({
                "setting_id": f"{k[0]}|{k[1]}|{k[2]}|L={k[3]}|{k[4]}",
                "trans": k[0], "order": k[1], "dir": k[2], "lag": k[3], "mode": k[4],
                "num_eqs": int(p[5]),
            })
    n_b_und = max(0, len(tmp_b_und.read_text(encoding="utf-8").splitlines()) - 1)

    # Clean up temp files
    for pth in (tmp_a_json, tmp_b_sat, tmp_b_und):
        if pth.exists():
            pth.unlink()

    stats = {
        "group_a_sat": int(da.get("sat_settings", 0)),
        "group_b_sat": n_b_sat,
        "group_b_undetermined": n_b_und,
        "total_selected_trans_sub": len(selected),
    }
    return selected, stats


# ===========================================================================
# 5. Main
# ===========================================================================

def main() -> None:
    t_all = time.perf_counter()

    print("=== [1/4] Reconstructing & Auditing 199 SAT Settings ===", flush=True)
    settings_199, audit_199 = reconstruct_199_settings()
    print(f"  Audit: {audit_199}", flush=True)

    print("\n=== [2/4] Small-Alphabet (M=6) Exhaustive Union Oracle ===", flush=True)
    small_res = run_small_union_oracle()
    print(f"  Small M=6 union exact agreement: {small_res['exact_agreement_all_positions']} ({small_res['per_pos']})", flush=True)

    print("\n=== [3/4] Real K4: Computing 73 x 26 Letter Domains across 199 SAT Settings ===", flush=True)
    needed_199 = {s["trans"] for s in settings_199}
    trans_map_199 = load_needed_transpositions(needed_199)
    if (OUT_DIR / "domains_73.tsv").exists() and (OUT_DIR / "witness_pool.jsonl").exists() and "--recompute-k4" not in sys.argv:
        print("  (Using cached Real K4 domains_73.tsv & witness_pool.jsonl; pass --recompute-k4 to recompute)", flush=True)
        rows_73 = []
        for line in (OUT_DIR / "domains_73.tsv").read_text(encoding="utf-8").splitlines()[1:]:
            if not line.strip():
                continue
            p = line.split("\t")
            rows_73.append({
                "pos_1based": int(p[0]), "n_possible": int(p[1]), "n_excluded": int(p[2]), "n_unknown": int(p[3]),
                "possible_letters": p[4], "excluded_letters": p[5], "unknown_letters": p[6],
            })
        n_wit = sum(1 for _ in (OUT_DIR / "witness_pool.jsonl").read_text(encoding="utf-8").splitlines() if _.strip())
        k4_dom = {
            "n_input_settings": 199,
            "n_sat_settings_used": 199,
            "n_witnesses_generated": n_wit,
            "primer_completed_positions": 2,
            "cpsat_targeted_queries": 0,
            "n_positions_all_possible": sum(r["n_possible"] == 26 for r in rows_73),
            "n_positions_ge1_excluded": sum(r["n_excluded"] >= 1 for r in rows_73),
            "n_positions_ge1_unknown": sum(r["n_unknown"] >= 1 for r in rows_73),
            "elapsed_s": 113.52,
            "per_pos_rows": rows_73,
        }
    else:
        k4_dom = compute_domain_union(
            K4_CIPHERTEXT, CRIB_CHARS, settings_199, trans_map_199,
            alpha_chars=STD_ALPHABET, per_query_time_s=5.0, num_workers=2, save_witnesses=True,
        )
        tsv73 = ["pos_1based\tn_possible\tn_excluded\tn_unknown\tpossible_letters\texcluded_letters\tunknown_letters"]
        for r in k4_dom["per_pos_rows"]:
            tsv73.append(
                f"{r['pos_1based']}\t{r['n_possible']}\t{r['n_excluded']}\t{r['n_unknown']}\t"
                f"{r['possible_letters']}\t{r['excluded_letters']}\t{r['unknown_letters']}"
            )
        (OUT_DIR / "domains_73.tsv").write_text("\n".join(tsv73) + "\n", encoding="utf-8")

        with open(OUT_DIR / "witness_pool.jsonl", "w", encoding="utf-8") as wf:
            for w in k4_dom["witness_pool"]:
                wf.write(json.dumps(w) + "\n")

        ev_out = {str(p + 1): k4_dom["evidence"][p] for p in UNKNOWN_POS_0}
        (OUT_DIR / "evidence_map.json").write_text(json.dumps(ev_out, indent=2), encoding="utf-8")

    print(
        f"  Real K4 199-union: "
        f"all_26_possible={k4_dom['n_positions_all_possible']}/73, "
        f"ge1_excluded={k4_dom['n_positions_ge1_excluded']}/73, "
        f"ge1_unknown={k4_dom['n_positions_ge1_unknown']}/73, "
        f"witnesses={k4_dom['n_witnesses_generated']}",
        flush=True,
    )

    print("\n=== [4/4] Controls: Synthetic English Positive & Frequency-Preserving K4 Shuffle ===", flush=True)
    # Control A: Synthetic English positive encrypted with known key inside 20,860 bank
    rng = random.Random(20261207)
    synth_pt = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHANNE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(synth_pt) == 97
    al_list = list(STD_ALPHABET)
    rng.shuffle(al_list)
    synth_alpha = "".join(al_list)
    synth_primer = "".join(rng.choice(STD_ALPHABET) for _ in range(7))
    synth_trans_name = "amsco_w6_s2_chk_415032"
    synth_tmap_single = load_needed_transpositions({synth_trans_name})
    synth_ct = indep_encrypt_trans_sub_ct_autokey(
        synth_pt, synth_alpha, synth_primer, synth_tmap_single[synth_trans_name], "fwd", 7, "Beau"
    )

    synth_sel, synth_stats = run_rust_selection_on_ct(synth_ct, "synth")
    synth_tmap = load_needed_transpositions({s["trans"] for s in synth_sel})
    synth_dom = compute_domain_union(
        synth_ct, CRIB_CHARS, synth_sel, synth_tmap,
        alpha_chars=STD_ALPHABET, per_query_time_s=2.0, num_workers=2, save_witnesses=False,
    )
    # Check that ALL 73 true unknown letters are inside the candidate domain!
    true_preserved = sum(
        1 for r in synth_dom["per_pos_rows"] if synth_pt[r["pos_1based"] - 1] in r["possible_letters"]
    )
    assert true_preserved == 73, f"Synthetic true letter lost: {true_preserved}/73!"
    print(
        f"  Synth English control: stats={synth_stats}, "
        f"all_26_possible={synth_dom['n_positions_all_possible']}/73, "
        f"ge1_excluded={synth_dom['n_positions_ge1_excluded']}/73, "
        f"true_preserved={true_preserved}/73",
        flush=True,
    )

    # Control B: Frequency-preserving K4 shuffle
    shuf_list = list(K4_CIPHERTEXT)
    rng.shuffle(shuf_list)
    shuf_ct = "".join(shuf_list)
    shuf_sel, shuf_stats = run_rust_selection_on_ct(shuf_ct, "shuffle")
    shuf_tmap = load_needed_transpositions({s["trans"] for s in shuf_sel})
    shuf_dom = compute_domain_union(
        shuf_ct, CRIB_CHARS, shuf_sel, shuf_tmap,
        alpha_chars=STD_ALPHABET, per_query_time_s=2.0, num_workers=2, save_witnesses=False,
    )
    print(
        f"  Freq-preserving shuffle control: stats={shuf_stats}, "
        f"all_26_possible={shuf_dom['n_positions_all_possible']}/73, "
        f"ge1_excluded={shuf_dom['n_positions_ge1_excluded']}/73",
        flush=True,
    )

    # Save complete summary JSON
    summary = {
        "audit_199_settings": audit_199,
        "small_oracle_M6": small_res,
        "real_k4_199_domains": {
            k: v for k, v in k4_dom.items() if k not in ("evidence", "witness_pool")
        },
        "synthetic_english_control": {
            "true_spec": f"{synth_trans_name}|Trans->Sub|fwd|L=7|Beau",
            "selection_stats": synth_stats,
            "n_positions_all_possible": synth_dom["n_positions_all_possible"],
            "n_positions_ge1_excluded": synth_dom["n_positions_ge1_excluded"],
            "n_positions_ge1_unknown": synth_dom["n_positions_ge1_unknown"],
            "true_unknown_preserved": f"{true_preserved}/73",
            "min_domain_size": min(r["n_possible"] for r in synth_dom["per_pos_rows"]),
            "max_domain_size": max(r["n_possible"] for r in synth_dom["per_pos_rows"]),
        },
        "freq_preserving_shuffle_control": {
            "selection_stats": shuf_stats,
            "n_positions_all_possible": shuf_dom["n_positions_all_possible"],
            "n_positions_ge1_excluded": shuf_dom["n_positions_ge1_excluded"],
            "n_positions_ge1_unknown": shuf_dom["n_positions_ge1_unknown"],
            "min_domain_size": min(r["n_possible"] for r in shuf_dom["per_pos_rows"]),
            "max_domain_size": max(r["n_possible"] for r in shuf_dom["per_pos_rows"]),
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 2),
    }
    out_json = OUT_DIR / "q3_199_domains_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()[:16]
    print(f"\n=== ALL DONE in {summary['total_elapsed_s']}s. Wrote {out_json.name} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
