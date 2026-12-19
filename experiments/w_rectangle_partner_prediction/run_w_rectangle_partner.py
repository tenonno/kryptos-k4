"""W-Rectangle Opposite-Ciphertext Partner Running-Key Test (K4).

Reproduces Guillaume Lethuillier, "The W-Rectangle" (pp. 2-3):
  - 1-based mirror p -> 96 - p on positions 1..95 (5x19 grid),
  - Self-paired center p = 48 ('Z', 96 - 48 = 48), uncovered tail p = 96..97 ('AR'),
  - TL counterexample: (P_25, P_71) = (T, L) -> (C_25, C_71) = (V, Z) vs
                       (P_29, P_67) = (T, L) -> (C_29, C_67) = (R, V).

Tests a NEW inference (explicitly NOT claimed by Lethuillier):
  Take opposite engraved ciphertext C_{96-p} as the running-key letter:
    P_p = a * C_p + b * C_{96-p} + d  (mod 26)
  for alpha in {STD, KRY}, a in {+1, -1}, b in {+1, -1}, single constant d in 0..25,
  no position-dependent knobs.

Protocol:
  1. Verify prior workspace overlap by pointwise equivalence (6/8 covered by
     wave_next_4/exp_a_folding_mirror.py Part A1.3 at M=94; 2/8 with (a,b)=(-1,-1) uncovered).
  2. Before K4, verify independent 97-char synthetic fixtures for all 8 formulas
     (CT-generated planted PT accounting for the singular 2x2 pair matrix det = a^2 - b^2 = 0),
     testing 1-based indexing, partner retrieval, 11/11 BC recovery of d, 13/13 ENE match,
     and negative-control contradiction detection.
  3. Solve for d using BERLINCLOCK (1-based 64..74) ONLY: require 11/11 unanimous d;
     otherwise report a short checkable contradiction and emit NO prediction.
  4. If any formula achieves 11/11 on BC, freeze ENE (22..34) predictions and score with
     composition-preserving shuffles conditional on the published W geometry (W at 21,37,49,59,75).
"""

from __future__ import annotations

import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}

# 1-based positions
N_TOTAL = 97
MIRROR_SUM = 96       # p -> 96 - p for p in 1..95
CENTER_POS_1B = 48    # 96 - 48 = 48 (self-paired)
TAIL_POS_1B = [96, 97]

ENE_START_1B = 22
ENE_TEXT = "EASTNORTHEAST"  # 1-based 22..34 (13 chars)
BC_START_1B = 64
BC_TEXT = "BERLINCLOCK"     # 1-based 64..74 (11 chars)

FORMULAS: list[tuple[str, int, int]] = [
    (alpha, a, b)
    for alpha in ("STD", "KRY")
    for a in (1, -1)
    for b in (1, -1)
]


def partner_1b(p: int) -> int | None:
    """Return 1-based mirror partner 96 - p for p in 1..95, else None (uncovered tail 96..97)."""
    if 1 <= p <= 95:
        return MIRROR_SUM - p
    if p in (96, 97):
        return None
    raise ValueError(f"Position out of 1..97 range: {p}")


def char_at_1b(s: str, p: int) -> str:
    assert 1 <= p <= len(s)
    return s[p - 1]


def reproduce_w_rectangle_geometry(ct: str) -> dict[str, Any]:
    """Reproduce Lethuillier pp. 2-3: 5x19 grid, W corners, mirror pairs, and TL counterexample."""
    assert len(ct) == N_TOTAL
    w_positions = [p for p in range(1, N_TOTAL + 1) if char_at_1b(ct, p) == "W"]
    w_coords = [
        {
            "pos_1b": p,
            "row_1b": (p - 1) // 19 + 1,
            "col_1b": (p - 1) % 19 + 1,
            "partner_1b": partner_1b(p),
            "partner_char": char_at_1b(ct, partner_1b(p)) if partner_1b(p) else None,
        }
        for p in w_positions
    ]

    # Verify the 4 W-Rectangle corners: (21, 75) and (37, 59)
    assert w_positions == [21, 37, 49, 59, 75], f"Unexpected W positions: {w_positions}"
    assert partner_1b(21) == 75 and partner_1b(37) == 59

    # Build crib map (1-based)
    crib_1b: dict[int, str] = {}
    for j, ch in enumerate(ENE_TEXT):
        crib_1b[ENE_START_1B + j] = ch
    for j, ch in enumerate(BC_TEXT):
        crib_1b[BC_START_1B + j] = ch

    # All 11 opposite crib pairs (p in 22..32 <-> 96-p in 74..64)
    opposite_crib_pairs = []
    for p in range(22, 33):
        q = partner_1b(p)
        assert q is not None and 64 <= q <= 74
        opposite_crib_pairs.append({
            "p_1b": p,
            "q_1b": q,
            "pt_pair": crib_1b[p] + crib_1b[q],
            "ct_pair": char_at_1b(ct, p) + char_at_1b(ct, q),
        })

    # Verify TL counterexample at (25, 71) and (29, 67)
    tl_pairs = [row for row in opposite_crib_pairs if row["pt_pair"] == "TL"]
    assert len(tl_pairs) == 2
    assert tl_pairs[0]["p_1b"] == 25 and tl_pairs[0]["q_1b"] == 71 and tl_pairs[0]["ct_pair"] == "VZ"
    assert tl_pairs[1]["p_1b"] == 29 and tl_pairs[1]["q_1b"] == 67 and tl_pairs[1]["ct_pair"] == "RV"

    return {
        "n_total": N_TOTAL,
        "grid_shape": "5x19 (positions 1..95)",
        "mirror_rule": "p -> 96 - p (1-based, p in 1..95); 0-based i -> 94 - i (i in 0..94)",
        "center_self_paired": {
            "pos_1b": CENTER_POS_1B,
            "partner_1b": partner_1b(CENTER_POS_1B),
            "ct_char": char_at_1b(ct, CENTER_POS_1B),
        },
        "uncovered_tail": [
            {"pos_1b": p, "ct_char": char_at_1b(ct, p)} for p in TAIL_POS_1B
        ],
        "w_positions": w_coords,
        "opposite_crib_pairs": opposite_crib_pairs,
        "unpaired_ene_positions": [
            {"pos_1b": p, "pt_char": crib_1b[p], "partner_1b": partner_1b(p), "partner_in_bc": False}
            for p in (33, 34)
        ],
        "tl_counterexample": {
            "pair_1": tl_pairs[0],
            "pair_2": tl_pairs[1],
            "conclusion": "Same opposite plaintext pair TL maps to distinct opposite ciphertext pairs VZ and RV; rules out any fixed position-independent 2-to-2 pair cipher.",
        },
    }


def solve_bc_only(ct: str, alpha_name: str, a: int, b: int) -> dict[str, Any]:
    """Solve P_p = a*C_p + b*C_{96-p} + d (mod 26) for single constant d using BERLINCLOCK ONLY."""
    alpha = ALPHABETS[alpha_name]
    idx = {ch: i for i, ch in enumerate(alpha)}
    rows = []
    d_vals = []
    for j, p_ch in enumerate(BC_TEXT):
        p = BC_START_1B + j
        q = partner_1b(p)
        assert q is not None
        c_p = char_at_1b(ct, p)
        c_q = char_at_1b(ct, q)
        d_val = (idx[p_ch] - a * idx[c_p] - b * idx[c_q]) % 26
        d_vals.append(d_val)
        rows.append({
            "p_1b": p,
            "partner_1b": q,
            "P_p": p_ch,
            "C_p": c_p,
            "C_partner": c_q,
            "P_idx": idx[p_ch],
            "C_p_idx": idx[c_p],
            "C_partner_idx": idx[c_q],
            "implied_d": d_val,
        })

    cnt = Counter(d_vals)
    modal_d, max_agree = cnt.most_common(1)[0]
    unanimous = (len(cnt) == 1)

    contradiction = None
    prediction_ene = None
    if not unanimous:
        # Short checkable contradiction: first pair (p0, p1) with d(p0) != d(p1)
        r0 = rows[0]
        r1 = next(r for r in rows[1:] if r["implied_d"] != r0["implied_d"])
        contradiction = {
            "pos_a_1b": r0["p_1b"],
            "partner_a_1b": r0["partner_1b"],
            "expr_a": f"P_{r0['p_1b']}={r0['P_p']}({r0['P_idx']}), C_{r0['p_1b']}={r0['C_p']}({r0['C_p_idx']}), C_{r0['partner_1b']}={r0['C_partner']}({r0['C_partner_idx']}) => d={r0['implied_d']}",
            "pos_b_1b": r1["p_1b"],
            "partner_b_1b": r1["partner_1b"],
            "expr_b": f"P_{r1['p_1b']}={r1['P_p']}({r1['P_idx']}), C_{r1['p_1b']}={r1['C_p']}({r1['C_p_idx']}), C_{r1['partner_1b']}={r1['C_partner']}({r1['C_partner_idx']}) => d={r1['implied_d']}",
        }
    else:
        # Freeze ENE prediction (1-based 22..34) using unique d
        d_star = d_vals[0]
        pred_chars = []
        for j in range(len(ENE_TEXT)):
            p = ENE_START_1B + j
            q = partner_1b(p)
            assert q is not None
            val = (a * idx[char_at_1b(ct, p)] + b * idx[char_at_1b(ct, q)] + d_star) % 26
            pred_chars.append(alpha[val])
        prediction_ene = "".join(pred_chars)

    return {
        "formula_id": f"{alpha_name}|a={a:+d}|b={b:+d}",
        "alphabet": alpha_name,
        "a": a,
        "b": b,
        "bc_unanimous_fit": unanimous,
        "unique_d": d_vals[0] if unanimous else None,
        "n_distinct_d": len(cnt),
        "max_bc_agree": max_agree,
        "modal_d": modal_d,
        "d_histogram": dict(sorted(cnt.items())),
        "contradiction": contradiction,
        "frozen_ene_prediction": prediction_ene,
        "bc_rows": rows,
    }


def verify_synthetic_fixtures() -> dict[str, Any]:
    """Verify independent 97-char synthetic fixtures for all 8 formulas BEFORE K4 run.

    Note on singular paired equations:
      For any mirror pair (p, q = 96 - p), the 2x2 system
        [P_p - d; P_q - d] = [[a, b], [b, a]] [C_p; C_q] (mod 26)
      has det([[a, b], [b, a]]) = a^2 - b^2 = 0 for all a, b in {+1, -1}.
      Therefore arbitrary PT pairs cannot be freely encrypted into CT.
      Instead we generate consistent paired 97-char CT (fixing C_p on p in 64..74 so
      BERLINCLOCK holds for planted d*) and derive the planted PT for all p in 1..95
      directly from the formula (explicitly labeled as CT-generated planted PT).
    """
    rng = random.Random(20261207)
    positive_checks = []
    negative_checks = []

    for f_idx, (alpha_name, a, b) in enumerate(FORMULAS):
        alpha = ALPHABETS[alpha_name]
        idx = {ch: i for i, ch in enumerate(alpha)}
        d_true = (7 + 3 * f_idx) % 26

        # 1. Generate random 97-char CT first
        ct_list = [rng.choice(alpha) for _ in range(N_TOTAL)]
        # 2. Enforce exact BERLINCLOCK at 1-based 64..74 by setting C_p (p in 64..74)
        #    given random C_{96-p} (96-p in 32..22): a*C_p = P_p - b*C_{96-p} - d_true (mod 26)
        #    Since a in {+1, -1}, a^{-1} = a mod 26!
        for j, p_ch in enumerate(BC_TEXT):
            p = BC_START_1B + j
            q = partner_1b(p)
            assert q is not None and 22 <= q <= 32
            c_q_val = idx[ct_list[q - 1]]
            c_p_val = (a * (idx[p_ch] - b * c_q_val - d_true)) % 26
            ct_list[p - 1] = alpha[c_p_val]

        ct_syn = "".join(ct_list)

        # 3. Derive CT-generated planted PT on 1..95 (tail 96..97 explicitly uncovered -> '?')
        pt_planted_chars = []
        for p in range(1, N_TOTAL + 1):
            q = partner_1b(p)
            if q is None:
                pt_planted_chars.append("?")
            else:
                val = (a * idx[char_at_1b(ct_syn, p)] + b * idx[char_at_1b(ct_syn, q)] + d_true) % 26
                pt_planted_chars.append(alpha[val])
        pt_planted = "".join(pt_planted_chars)

        # Verify indexing & partner retrieval: BC matches, tail is '?', center satisfies singular identity
        assert pt_planted[BC_START_1B - 1 : BC_START_1B - 1 + len(BC_TEXT)] == BC_TEXT
        assert pt_planted[95] == "?" and pt_planted[96] == "?"
        c48_val = idx[char_at_1b(ct_syn, CENTER_POS_1B)]
        p48_val = idx[pt_planted[CENTER_POS_1B - 1]]
        assert p48_val == ((a + b) * c48_val + d_true) % 26
        if a == -b:
            assert p48_val == d_true  # center is constant d_true independent of C_48!

        # 4. Run BC-only solver on synthetic CT
        res_pos = solve_bc_only(ct_syn, alpha_name, a, b)
        assert res_pos["bc_unanimous_fit"] is True
        assert res_pos["unique_d"] == d_true
        planted_ene = pt_planted[ENE_START_1B - 1 : ENE_START_1B - 1 + len(ENE_TEXT)]
        assert res_pos["frozen_ene_prediction"] == planted_ene
        positive_checks.append({
            "formula_id": res_pos["formula_id"],
            "fixture_type": "CT-generated planted PT (accounts for det=a^2-b^2=0)",
            "d_true": d_true,
            "d_recovered": res_pos["unique_d"],
            "bc_agree": f"{res_pos['max_bc_agree']}/11",
            "ene_match_planted_pt": "13/13",
            "center_p48_verified": True,
            "tail_96_97_uncovered": True,
            "passed": True,
        })

        # 5. Negative control: perturb C_64 by +1 mod 26 -> must detect contradiction & emit no prediction
        ct_bad_list = list(ct_syn)
        ct_bad_list[BC_START_1B - 1] = alpha[(idx[ct_bad_list[BC_START_1B - 1]] + 1) % 26]
        res_neg = solve_bc_only("".join(ct_bad_list), alpha_name, a, b)
        assert res_neg["bc_unanimous_fit"] is False
        assert res_neg["frozen_ene_prediction"] is None
        assert res_neg["contradiction"] is not None
        negative_checks.append({
            "formula_id": res_neg["formula_id"],
            "max_bc_agree": res_neg["max_bc_agree"],
            "n_distinct_d": res_neg["n_distinct_d"],
            "prediction_emitted": res_neg["frozen_ene_prediction"] is not None,
            "passed": True,
        })

    return {
        "singular_pair_matrix_note": "det([[a,b],[b,a]]) = a^2 - b^2 = 0 for all a,b in {+1,-1}; fixtures are CT-generated planted PT.",
        "all_8_positive_passed": all(x["passed"] for x in positive_checks),
        "all_8_negative_passed": all(x["passed"] for x in negative_checks),
        "positive_checks": positive_checks,
        "negative_checks": negative_checks,
    }


def audit_prior_overlap() -> dict[str, Any]:
    """Document exact pointwise overlap with existing workspace experiments."""
    return {
        "fully_covered": False,
        "partially_covered_count": 6,
        "uncovered_count": 2,
        "total_formulas": 8,
        "mapping": [
            {
                "experiment": "experiments/wave_next_4/exp_a_folding_mirror.py (Part A1.3, M=94 CT_i->j & CT_j->i)",
                "report": "experiments/wave_next_4/REPORT.md",
                "pointwise_equivalence": (
                    "Exact pointwise equivalence on 1-based 64..74 (0-based 63..73, M=94 => j=94-i) "
                    "for 6 of 8 formulas: STD/KRY x {vig: (a=+1,b=-1), beau: (a=-1,b=+1), var: (a=+1,b=+1)} "
                    "with free constant shift off (d = -off for vig, d = +off for beau/var). "
                    "Saved exp_a_results.json recorded 0 exact hits and best_general_ratio=0.50 across all M,D."
                ),
                "covered_formulas": [
                    "STD|a=+1|b=-1", "STD|a=-1|b=+1", "STD|a=+1|b=+1",
                    "KRY|a=+1|b=-1", "KRY|a=-1|b=+1", "KRY|a=+1|b=+1",
                ],
            },
            {
                "experiment": "Uncovered in prior workspace",
                "report": None,
                "pointwise_equivalence": (
                    "2 of 8 formulas with (a,b)=(-1,-1) (P_p = -C_p - C_{96-p} + d mod 26 in STD and KRY) "
                    "were NOT in {vig, beau, var} of exp_a_folding_mirror.py Part A1.3. "
                    "Part A1.1 only solved invertible 2x2 affine maps (det coprime to 26), whereas det=a^2-b^2=0 here."
                ),
                "uncovered_formulas": [
                    "STD|a=-1|b=-1", "KRY|a=-1|b=-1",
                ],
            },
            {
                "experiment": "Linear routes & neighbor-feedback (panel_berlin_prediction.py, panel_neighbor_holdout.py, panel_two_neighbors_results.json, sculpture_tableau_alignment/)",
                "report": "experiments/k4_holdout_triage/REPORT.md",
                "pointwise_equivalence": (
                    "Zero pointwise equivalence: constant-lag neighbor feedback has q - p = const (slope +1), "
                    "not p + q = 96 (slope -1); tableau alignment uses the fixed right-hand tableau, not C_{96-p}."
                ),
            },
        ],
    }


def main() -> None:
    print("=== [1/4] Reproducing W-Rectangle Geometry & TL Counterexample ===", flush=True)
    geom = reproduce_w_rectangle_geometry(K4_CIPHERTEXT)
    print(f"  W positions (1-based): {[w['pos_1b'] for w in geom['w_positions']]}", flush=True)
    print(f"  TL counterexample: {geom['tl_counterexample']['pair_1']} vs {geom['tl_counterexample']['pair_2']}", flush=True)

    print("\n=== [2/4] Auditing Prior Workspace Overlap ===", flush=True)
    overlap = audit_prior_overlap()
    print(f"  Partially covered: {overlap['partially_covered_count']}/8, Uncovered: {overlap['uncovered_count']}/8", flush=True)

    print("\n=== [3/4] Verifying Independent 97-Char Synthetic Fixtures (Before K4) ===", flush=True)
    syn = verify_synthetic_fixtures()
    assert syn["all_8_positive_passed"] and syn["all_8_negative_passed"]
    print("  All 8 positive (11/11 BC -> 13/13 planted ENE) and 8 negative synthetic fixtures PASSED!", flush=True)

    print("\n=== [4/4] Testing Real K4 (BERLINCLOCK-Only Solve for d, All 8 Formulas) ===", flush=True)
    k4_results = []
    n_bc_fits = 0
    for alpha_name, a, b in FORMULAS:
        res = solve_bc_only(K4_CIPHERTEXT, alpha_name, a, b)
        k4_results.append(res)
        if res["bc_unanimous_fit"]:
            n_bc_fits += 1
        c = res["contradiction"]
        print(
            f"  {res['formula_id']:14s} | unanimous={str(res['bc_unanimous_fit']):5s} | "
            f"max_agree={res['max_bc_agree']:2d}/11 (distinct_d={res['n_distinct_d']:2d}) | "
            f"contradiction: p={c['pos_a_1b']}(d={res['bc_rows'][0]['implied_d']}) vs p={c['pos_b_1b']}",
            flush=True,
        )

    assert n_bc_fits == 0, "Unexpected BC fit! Must run frozen ENE + W-conditional shuffles!"

    payload = {
        "experiment": "w_rectangle_partner_prediction",
        "source_reference": "Guillaume Lethuillier, The W-Rectangle (https://glthr.com/kryptos-k4-the-w-rectangle.pdf, pp. 2-3)",
        "new_inference_disclaimer": "Taking opposite engraved ciphertext C_{96-p} as the running-key letter is a NEW inference tested here, NOT claimed by Guillaume Lethuillier.",
        "geometry_and_tl_counterexample": geom,
        "prior_overlap_audit": overlap,
        "synthetic_fixture_verification": syn,
        "k4_bc_only_results": {
            "total_formulas_tested": len(k4_results),
            "bc_unanimous_fits": n_bc_fits,
            "ene_predictions_emitted": 0,
            "recovered_letters": 0,
            "w_conditional_shuffles_needed": False,
            "formulas": k4_results,
        },
    }

    out_path = OUT_DIR / "results.json"
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"\n=== DONE: {n_bc_fits}/8 BC fits, 0 predictions, 0 recovered letters (results.json sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
