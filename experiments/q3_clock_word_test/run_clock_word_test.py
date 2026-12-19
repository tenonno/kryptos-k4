#!/usr/bin/env python3
"""Test simultaneous satisfaction of 24 official K4 cribs + 3-letter trigram at 1-based 61..63
(Python [60:63], immediately preceding BERLINCLOCK at 64..74) across all 199 Q3 SAT settings.

Pre-registered targets (fixed before scoring K4):
  - Primary grammatical hypothesis: THE  (at 1-based 61..63, NOT a new official crib)
  - 5 matched-frequency controls:   EHT, ETH, HET, HTE, TEH (same position, same letter multiset)
  - Conditional neighbor check (if THE is POSSIBLE): 1-based positions 60, 75, 76 (Python 59, 74, 75)

Verification suite (runs before K4):
  1. Small-alphabet (M=6) exhaustive brute-force oracle (6! = 720 alphabets x 6^L primers)
     verifying exact agreement on simultaneous 3-letter trigram feasibility and neighbor uniqueness.
  2. 97-char synthetic positive (24 cribs + THE at [60:63]) encrypted via independent forward
     encryption (verify_evidence.independent_forward_encrypt), verifying exact recovery and
     97/97 independent re-encryption.

Outputs in experiments/q3_clock_word_test/:
  - clock_word_results.json   (complete machine-readable results + verified witnesses)
  - per_setting_199x6.tsv     (199 rows x 6 trigrams: SAT / UNSAT / UNKNOWN)
  - verified_witnesses.jsonl  (complete independently verified witnesses for each trigram & neighbor pairs)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

from ortools.sat.python import cp_model

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from experiments.q3_residual_forced_letters.solve_q3_residual import (
    build_cpsat_model,
    load_needed_transpositions,
)
from experiments.q3_199_letter_domains.verify_evidence import independent_forward_encrypt

OUT_DIR = Path(__file__).resolve().parent
SETTINGS_199_TSV = ROOT / "experiments" / "q3_199_letter_domains" / "settings_199.tsv"

N_K4 = 97
TARGET_POS_0 = (60, 61, 62)       # 1-based 61..63 (just before BERLINCLOCK at 64..74)
NEIGHBOR_POS_0 = (59, 74, 75)     # 1-based 60, 75, 76
TRIGRAMS = ("THE", "EHT", "ETH", "HET", "HTE", "TEH")


# ===========================================================================
# 1. Independent Verifier (uses verify_evidence.independent_forward_encrypt)
# ===========================================================================

def indep_decrypt_general(
    ct: str, alphabet: str, primer: str, perm: list[int], direction: str, lag: int, mode: str
) -> str:
    n = len(ct)
    m_size = len(alphabet)
    pos_of = {ch: i for i, ch in enumerate(alphabet)}
    pt = [""] * n
    for j in range(n):
        if direction == "fwd":
            k_ch = primer[j] if j < lag else ct[j - lag]
        else:
            k_ch = primer[j - (n - lag)] if j >= n - lag else ct[j + lag]
        a, b = pos_of[ct[j]], pos_of[k_ch]
        r = (a - b) % m_size if mode == "Vig" else ((b - a) % m_size if mode == "Beau" else (a + b) % m_size)
        pt[perm[j]] = alphabet[r]
    return "".join(pt)


def indep_encrypt_general(
    pt: str, alphabet: str, primer: str, perm: list[int], direction: str, lag: int, mode: str
) -> str:
    n = len(pt)
    m_size = len(alphabet)
    pos_of = {ch: i for i, ch in enumerate(alphabet)}
    mid = [pt[perm[j]] for j in range(n)]
    ct = [""] * n
    if direction == "fwd":
        for j in range(n):
            k_ch = primer[j] if j < lag else ct[j - lag]
            a, b = pos_of[mid[j]], pos_of[k_ch]
            c = (a + b) % m_size if mode == "Vig" else ((b - a) % m_size if mode == "Beau" else (a - b) % m_size)
            ct[j] = alphabet[c]
    else:
        for j in range(n - 1, -1, -1):
            k_ch = primer[j - (n - lag)] if j >= n - lag else ct[j + lag]
            a, b = pos_of[mid[j]], pos_of[k_ch]
            c = (a + b) % m_size if mode == "Vig" else ((b - a) % m_size if mode == "Beau" else (a - b) % m_size)
            ct[j] = alphabet[c]
    return "".join(ct)


def verify_k4_witness(
    ct: str,
    cribs: dict[int, str],
    trigram_pos: tuple[int, int, int],
    trigram: str,
    alphabet: str,
    primer: str,
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
) -> str:
    pt = indep_decrypt_general(ct, alphabet, primer, perm, direction, lag, mode)
    assert all(pt[p] == ch for p, ch in cribs.items()), "Official 24-crib mismatch!"
    assert "".join(pt[p] for p in trigram_pos) == trigram, f"Trigram {trigram} mismatch!"
    ct_re = independent_forward_encrypt(pt, alphabet, primer, perm, direction, lag, mode)
    assert ct_re == ct, "Independent 97/97 forward re-encryption failed!"
    return pt


# ===========================================================================
# 2. CP-SAT Solver for Simultaneous Cribs + Trigram (+ Optional Forbid)
# ===========================================================================

def solve_simultaneous_cpsat(
    ct_idx: list[int],
    cribs_idx: dict[int, int],
    perm: list[int],
    direction: str,
    lag: int,
    mode: str,
    m_size: int = 26,
    forbid_at_pos: tuple[int, int] | None = None,
    symbreak: bool = True,
    time_limit_s: float = 3.0,
    num_workers: int = 2,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    model, x, primer_rank = build_cpsat_model(
        ct_idx, cribs_idx, perm, direction, lag, mode, m_size=m_size, forbid_at_pos=forbid_at_pos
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
# 3. Pre-K4 Verification Suite (Small M=6 Oracle + 97-Char Synthetic Positive)
# ===========================================================================

def run_verification_suite(trans_map: dict[str, list[int]]) -> dict[str, Any]:
    # 1) Small-alphabet (M=6) exhaustive brute-force oracle for simultaneous 3-letter trigram + neighbor
    alpha6 = "ABCDEF"
    c2i6 = {c: i for i, c in enumerate(alpha6)}
    n = 12
    pt = "ABECDFABDCFE"
    perm = [2, 0, 5, 1, 7, 3, 9, 4, 11, 6, 10, 8]
    ct = indep_encrypt_general(pt, "CFABED", "DE", perm, "fwd", 2, "Vig")
    base_cribs = {0: pt[0], 1: pt[1], 3: pt[3], 8: pt[8], 10: pt[10]}
    tri_pos = (4, 5, 6)  # true trigram is pt[4:7] = "DFA"
    test_tris = ("DFA", "DAF", "FDA", "FAD", "ADF", "AFD")
    neigh_pos = 7  # adjacent to tri_pos

    # Exhaustive brute-force over all 6! = 720 alphabets x 6^2 = 36 primers
    bf_by_tri: dict[str, set[str]] = {t: set() for t in test_tris}
    for al_t in itertools.permutations(alpha6):
        al_s = "".join(al_t)
        for pr_t in itertools.product(alpha6, repeat=2):
            pr_s = "".join(pr_t)
            pt_d = indep_decrypt_general(ct, al_s, pr_s, perm, "fwd", 2, "Vig")
            if all(pt_d[p] == ch for p, ch in base_cribs.items()):
                tri_got = "".join(pt_d[p] for p in tri_pos)
                if tri_got in bf_by_tri:
                    bf_by_tri[tri_got].add(pt_d[neigh_pos])

    ct_i6 = [c2i6[c] for c in ct]
    small_checks = []
    for tri in test_tris:
        cr_i = {p: c2i6[c] for p, c in base_cribs.items()}
        for p, ch in zip(tri_pos, tri):
            cr_i[p] = c2i6[ch]
        res = solve_simultaneous_cpsat(ct_i6, cr_i, perm, "fwd", 2, "Vig", m_size=6, symbreak=False, time_limit_s=5.0)
        bf_sat = len(bf_by_tri[tri]) > 0
        assert (res["status"] == "SAT") == bf_sat, f"M=6 trigram {tri} mismatch!"
        neigh_unique_match = True
        if bf_sat:
            w_al = "".join(alpha6[i] for i in res["alphabet_idx"])
            w_pr = "".join(alpha6[i] for i in res["primer_idx"])
            pt_w = indep_decrypt_general(ct, w_al, w_pr, perm, "fwd", 2, "Vig")
            c_n = pt_w[neigh_pos]
            res_alt = solve_simultaneous_cpsat(
                ct_i6, cr_i, perm, "fwd", 2, "Vig", m_size=6,
                forbid_at_pos=(neigh_pos, c2i6[c_n]), symbreak=False, time_limit_s=5.0,
            )
            cp_unique = (res_alt["status"] == "UNSAT")
            bf_unique = (len(bf_by_tri[tri]) == 1)
            assert cp_unique == bf_unique, f"M=6 neighbor uniqueness mismatch on {tri}!"
        small_checks.append({
            "trigram": tri, "bf_sat": bf_sat, "cp_status": res["status"],
            "bf_neighbor_letters": "".join(sorted(bf_by_tri[tri])),
        })

    # 2) 97-char synthetic positive (24 cribs + THE at [60:63]) encrypted via independent_forward_encrypt
    rng = random.Random(20261207)
    synth_pt = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHA" + "THE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(synth_pt) == 97 and synth_pt[60:63] == "THE"
    assert all(synth_pt[p] == ch for p, ch in CRIB_CHARS.items())
    al_l = list(STD_ALPHABET)
    rng.shuffle(al_l)
    s_alpha = "".join(al_l)
    s_primer = "".join(rng.choice(STD_ALPHABET) for _ in range(11))
    s_trans = "rail_r18_o20"
    s_perm = trans_map[s_trans]
    s_ct = independent_forward_encrypt(synth_pt, s_alpha, s_primer, s_perm, "rev", 11, "Vig")

    s_ct_i = [STD_ALPHABET.index(c) for c in s_ct]
    s_cr_i = {p: STD_ALPHABET.index(c) for p, c in CRIB_CHARS.items()}
    for p, ch in zip(TARGET_POS_0, "THE"):
        s_cr_i[p] = STD_ALPHABET.index(ch)
    s_res = solve_simultaneous_cpsat(s_ct_i, s_cr_i, s_perm, "rev", 11, "Vig", m_size=26, time_limit_s=10.0)
    assert s_res["status"] == "SAT", "Synthetic 97-char THE control failed!"
    rec_al = "".join(STD_ALPHABET[i] for i in s_res["alphabet_idx"])
    rec_pr = "".join(STD_ALPHABET[i] for i in s_res["primer_idx"])
    rec_pt = verify_k4_witness(s_ct, CRIB_CHARS, TARGET_POS_0, "THE", rec_al, rec_pr, s_perm, "rev", 11, "Vig")

    return {
        "small_oracle_M6": small_checks,
        "synthetic_97char_THE": {
            "setting": f"{s_trans}|Trans->Sub|rev|L=11|Vig",
            "status": s_res["status"],
            "elapsed_s": s_res["elapsed_s"],
            "reenc_97_ok": True,
            "recovered_61_74": rec_pt[60:74],
        },
    }


# ===========================================================================
# 4. Main
# ===========================================================================

def load_199_settings() -> list[dict[str, Any]]:
    rows = []
    for line in SETTINGS_199_TSV.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        p = line.split("\t")
        rows.append({
            "idx": int(p[0]),
            "source_group": p[1],
            "trans": p[2],
            "order": p[3],
            "dir": p[4],
            "lag": int(p[5]),
            "mode": p[6],
            "num_eqs": int(p[7]),
            "k": int(p[8]),
            "d": int(p[9]),
            "setting_id": f"{p[2]}|{p[3]}|{p[4]}|L={p[5]}|{p[6]}",
        })
    assert len(rows) == 199
    return rows


def main() -> None:
    t_start = time.perf_counter()
    settings = load_199_settings()
    trans_map = load_needed_transpositions({s["trans"] for s in settings})

    print("=== [1/3] Pre-K4 Verification Suite (M=6 Brute-Force Oracle + 97-Char Synthetic THE) ===", flush=True)
    verif = run_verification_suite(trans_map)
    for sc in verif["small_oracle_M6"]:
        print(f"  M=6 {sc['trigram']}: bf_sat={sc['bf_sat']} cp={sc['cp_status']} neigh={sc['bf_neighbor_letters']}", flush=True)
    print(f"  Synth 97-char THE: {verif['synthetic_97char_THE']}", flush=True)

    print("\n=== [2/3] Testing 6 Pre-Registered Trigrams (THE + 5 Permutations) at 61..63 across 199 Settings ===", flush=True)
    k4_ct_i = [STD_ALPHABET.index(c) for c in K4_CIPHERTEXT]
    base_cr_i = {p: STD_ALPHABET.index(c) for p, c in CRIB_CHARS.items()}

    # per_setting[idx][tri] = status
    per_setting: dict[int, dict[str, str]] = {s["idx"]: {} for s in settings}
    trigram_summary: dict[str, Any] = {}
    verified_witnesses: list[dict[str, Any]] = []
    the_sat_settings: list[dict[str, Any]] = []
    the_witnesses_pts: list[dict[str, Any]] = []

    for tri in TRIGRAMS:
        t_tri = time.perf_counter()
        cr_i = dict(base_cr_i)
        for p, ch in zip(TARGET_POS_0, tri):
            cr_i[p] = STD_ALPHABET.index(ch)

        n_sat = 0
        n_unsat = 0
        n_unk = 0
        first_witness: dict[str, Any] | None = None
        unk_ids: list[str] = []

        for s in settings:
            perm = trans_map[s["trans"]]
            res = solve_simultaneous_cpsat(
                k4_ct_i, cr_i, perm, s["dir"], s["lag"], s["mode"],
                m_size=26, symbreak=True, time_limit_s=3.0, num_workers=2,
            )
            if res["status"] == "UNKNOWN":
                # Retry once with 15s cap to eliminate timeouts
                res = solve_simultaneous_cpsat(
                    k4_ct_i, cr_i, perm, s["dir"], s["lag"], s["mode"],
                    m_size=26, symbreak=True, time_limit_s=15.0, num_workers=2,
                )
            st = res["status"]
            per_setting[s["idx"]][tri] = st
            if st == "SAT":
                n_sat += 1
                al = "".join(STD_ALPHABET[i] for i in res["alphabet_idx"])
                pr = "".join(STD_ALPHABET[i] for i in res["primer_idx"])
                pt = verify_k4_witness(
                    K4_CIPHERTEXT, CRIB_CHARS, TARGET_POS_0, tri, al, pr, perm, s["dir"], s["lag"], s["mode"]
                )
                w_obj = {
                    "role": f"trigram_{tri}",
                    "trigram": tri,
                    "setting_idx": s["idx"],
                    "setting_id": s["setting_id"],
                    "source_group": s["source_group"],
                    "trans": s["trans"],
                    "dir": s["dir"],
                    "lag": s["lag"],
                    "mode": s["mode"],
                    "alphabet": al,
                    "primer": pr,
                    "pt": pt,
                }
                if first_witness is None:
                    first_witness = w_obj
                    verified_witnesses.append(w_obj)
                if tri == "THE":
                    the_sat_settings.append(s)
                    the_witnesses_pts.append(w_obj)
            elif st == "UNSAT":
                n_unsat += 1
            else:
                n_unk += 1
                unk_ids.append(s["setting_id"])

        overall = "POSSIBLE" if n_sat > 0 else ("IMPOSSIBLE" if n_unk == 0 else "UNDETERMINED")
        trigram_summary[tri] = {
            "trigram": tri,
            "is_primary": (tri == "THE"),
            "overall_status": overall,
            "n_sat": n_sat,
            "n_unsat": n_unsat,
            "n_unknown": n_unk,
            "unknown_setting_ids": unk_ids,
            "elapsed_s": round(time.perf_counter() - t_tri, 2),
            "sample_witness": first_witness,
        }
        print(
            f"  {tri}: overall={overall} | SAT={n_sat}/199, UNSAT={n_unsat}/199, UNKNOWN={n_unk}/199 ({trigram_summary[tri]['elapsed_s']}s)",
            flush=True,
        )

    # Save per_setting_199x6.tsv
    tsv_lines = ["idx\tsource_group\tsetting_id\tTHE\tEHT\tETH\tHET\tHTE\tTEH"]
    for s in settings:
        row_st = [per_setting[s["idx"]][t] for t in TRIGRAMS]
        tsv_lines.append(f"{s['idx']}\t{s['source_group']}\t{s['setting_id']}\t" + "\t".join(row_st))
    (OUT_DIR / "per_setting_199x6.tsv").write_text("\n".join(tsv_lines) + "\n", encoding="utf-8")

    print("\n=== [3/3] Conditional Neighbor Check under THE (1-based positions 60, 75, 76) ===", flush=True)
    neighbor_results: dict[str, Any] = {}
    if trigram_summary["THE"]["overall_status"] == "POSSIBLE":
        for p0 in NEIGHBOR_POS_0:
            p1 = p0 + 1
            # Check if we ALREADY have 2 distinct verified THE witnesses disagreeing at p0!
            by_letter: dict[str, dict[str, Any]] = {}
            for w in the_witnesses_pts:
                ch = w["pt"][p0]
                if ch not in by_letter:
                    by_letter[ch] = w
            if len(by_letter) >= 2:
                letters = sorted(by_letter.keys())
                w1, w2 = by_letter[letters[0]], by_letter[letters[1]]
                verified_witnesses.append({**w1, "role": f"neighbor_pos{p1}_ex1_{letters[0]}"})
                verified_witnesses.append({**w2, "role": f"neighbor_pos{p1}_ex2_{letters[1]}"})
                neighbor_results[str(p1)] = {
                    "pos_1based": p1,
                    "status": "NON_UNIQUE",
                    "n_distinct_letters_seen_in_base_witnesses": len(letters),
                    "letters_seen": "".join(letters),
                    "example1": {"letter": letters[0], "setting_id": w1["setting_id"], "alphabet": w1["alphabet"], "primer": w1["primer"], "pt": w1["pt"]},
                    "example2": {"letter": letters[1], "setting_id": w2["setting_id"], "alphabet": w2["alphabet"], "primer": w2["primer"], "pt": w2["pt"]},
                }
                print(f"  pos {p1}: NON_UNIQUE ({len(letters)} distinct letters already seen across THE witnesses: {''.join(letters)})", flush=True)
            else:
                # Ask CP-SAT across THE-compatible settings to find an alternative letter at p0
                only_ch = next(iter(by_letter.keys()))
                w1 = by_letter[only_ch]
                cr_the = dict(base_cr_i)
                for tp, tch in zip(TARGET_POS_0, "THE"):
                    cr_the[tp] = STD_ALPHABET.index(tch)
                found_alt = None
                any_unk = False
                for s in the_sat_settings:
                    perm = trans_map[s["trans"]]
                    res = solve_simultaneous_cpsat(
                        k4_ct_i, cr_the, perm, s["dir"], s["lag"], s["mode"],
                        m_size=26, forbid_at_pos=(p0, STD_ALPHABET.index(only_ch)),
                        symbreak=True, time_limit_s=10.0, num_workers=2,
                    )
                    if res["status"] == "SAT":
                        al = "".join(STD_ALPHABET[i] for i in res["alphabet_idx"])
                        pr = "".join(STD_ALPHABET[i] for i in res["primer_idx"])
                        pt = verify_k4_witness(
                            K4_CIPHERTEXT, CRIB_CHARS, TARGET_POS_0, "THE", al, pr, perm, s["dir"], s["lag"], s["mode"]
                        )
                        assert pt[p0] != only_ch
                        found_alt = {"letter": pt[p0], "setting_id": s["setting_id"], "alphabet": al, "primer": pr, "pt": pt}
                        verified_witnesses.append({**found_alt, "role": f"neighbor_pos{p1}_ex2_{pt[p0]}"})
                        break
                    elif res["status"] == "UNKNOWN":
                        any_unk = True
                if found_alt is not None:
                    neighbor_results[str(p1)] = {
                        "pos_1based": p1,
                        "status": "NON_UNIQUE",
                        "example1": {"letter": only_ch, "setting_id": w1["setting_id"], "alphabet": w1["alphabet"], "primer": w1["primer"], "pt": w1["pt"]},
                        "example2": found_alt,
                    }
                    print(f"  pos {p1}: NON_UNIQUE (CP-SAT found alt {only_ch} vs {found_alt['letter']})", flush=True)
                elif any_unk or trigram_summary["THE"]["n_unknown"] > 0:
                    neighbor_results[str(p1)] = {"pos_1based": p1, "status": "UNDETERMINED", "seen_letter": only_ch}
                    print(f"  pos {p1}: UNDETERMINED", flush=True)
                else:
                    neighbor_results[str(p1)] = {"pos_1based": p1, "status": "CONDITIONALLY_UNIQUE_UNDER_THE", "forced_letter": only_ch}
                    print(f"  pos {p1}: CONDITIONALLY_UNIQUE_UNDER_THE ({only_ch})", flush=True)

    # Save verified_witnesses.jsonl
    with open(OUT_DIR / "verified_witnesses.jsonl", "w", encoding="utf-8") as wf:
        for w in verified_witnesses:
            wf.write(json.dumps(w) + "\n")

    all_6_possible = all(trigram_summary[t]["overall_status"] == "POSSIBLE" for t in TRIGRAMS)
    total_unk = sum(trigram_summary[t]["n_unknown"] for t in TRIGRAMS)
    out = {
        "pre_registered_positions_1based": [p + 1 for p in TARGET_POS_0],
        "pre_registered_neighbors_1based": [p + 1 for p in NEIGHBOR_POS_0],
        "verification": verif,
        "trigrams": trigram_summary,
        "all_6_possible": all_6_possible,
        "total_unknown_setting_trigram_pairs": total_unk,
        "neighbor_uniqueness_under_THE": neighbor_results,
        "total_elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    out_json = OUT_DIR / "clock_word_results.json"
    out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(out_json.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. all_6_possible={all_6_possible}, total_unknown={total_unk} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
