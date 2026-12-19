"""Version 2 Corrected Retrospective Triage of K4 Out-of-Fit Holdout Studies.

Preserves original v1 frozen artifacts (`frozen_inventory.json`, `triage_results.json`)
untouched and writes versioned v2 artifacts:
  - `frozen_inventory_v2.json` (7 eligible studies S1..S7, 5 descriptive-only D2..D6)
  - `triage_results_v2.json`

Key v2 corrections over v1:
  1. Promotes `h70_bc_predictive_power` from excluded D1 to eligible `S7_h70_bc_predictive`
     (real K4_PUBLIC was evaluated: STD(Vig)->KRY(Vig) p=(2,9), YWEUIDVTEGZMY, 1/13 exact hit;
     ~65 ms/case makes full B=999 replay feasible on the exact same shared shuffles).
  2. Corrects minor D2 observed_summary slip (52 distinct predictions across CC/CP/PC/PP,
     max_holdout=3/13 in PP, 4,074/9,999 shuffles -> p=(4074+1)/10000=0.4075).
  3. Explicitly separates `null_exceedances / 999` from plus-one `(null_exceedances + 1) / 1000`.
  4. Independently verifies min-p FWER calibration across exact exchangeable pooled-rank
     Westfall-Young (N=1000 symmetric, brute-force cross-checked), pure-null /1000, and
     v1 LOO /999 formulas for both the 6-study (S1..S6) and 7-study (S1..S7) families.
"""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(OUT_DIR))
sys.path.insert(0, str(ROOT / "experiments" / "h70_bc_predictive_power"))

import run_holdout_triage as v1  # noqa: E402
import predict_blind as h70_pb  # noqa: E402

FROZEN_INV_V2_JSON = OUT_DIR / "frozen_inventory_v2.json"
OUT_V2_JSON = OUT_DIR / "triage_results_v2.json"

B_SHUFFLES = v1.B_SHUFFLES          # 999 (exact same as v1)
SHUFFLE_SEED = v1.SHUFFLE_SEED      # 2026120799 (exact same as v1)
K4_CIPHERTEXT = v1.K4_CIPHERTEXT
STD_ALPHABET = v1.STD_ALPHABET
ENE_STR = v1.ENE_STR
BC_STR = v1.BC_STR
BC_START = 63
ENE_START = 21


def build_and_freeze_inventory_v2() -> tuple[dict[str, Any], str]:
    inv = {
        "version": "v2_corrected_7_study_replay",
        "preserves_v1_files": ["frozen_inventory.json", "triage_results.json"],
        "purpose": (
            "Corrected retrospective triage of archived K4 out-of-fit holdout/forward-prediction "
            "studies (NOT prospective discovery). Promotes h70_bc_predictive_power to S7 after "
            "correcting the v1 factual error that omitted its real K4_PUBLIC evaluation."
        ),
        "comparison_rule": {
            "null_model": (
                f"Shared B={B_SHUFFLES} composition-preserving random permutations of "
                f"K4_CIPHERTEXT (seed={SHUFFLE_SEED}, bit-for-bit identical shuffle sequence to v1)."
            ),
            "per_study_p": (
                "Explicitly report BOTH raw null exceedances `k / 999` and plus-one empirical tail "
                "`p_m(K4) = (k + 1) / 1000`."
            ),
            "family_wise_calibration": (
                "Primary: Exact exchangeable pooled-rank Westfall-Young min-p over all N = B + 1 = 1000 "
                "symmetric observations {K4, shuf_1..shuf_999}: "
                "p_pool(i, m) = #{j in 0..999 : S_m(j) >= S_m(i)} / 1000, "
                "T_pool(i) = min_m p_pool(i, m), "
                "p_FWER = (1 + #{b in 1..999 : T_pool(b) <= T_pool(0)}) / 1000. "
                "Cross-checked against brute-force O(N^2) reference loop, pure-null /1000, and v1 LOO /999."
            ),
            "tie_distinction": (
                "Strictly separate deterministic tie-breaking (fixed lexicographic/catalog order, "
                "zero peeking at held-out answer) from archive tie-max over tied training winners."
            ),
            "lead_nomination_criterion": (
                "Nominate at most one concrete reproducible lead ONLY if family-wise calibrated "
                "p_FWER <= 0.05 under strict deterministic tie-breaking with verified planted positive "
                "power; otherwise explicitly nominate NONE."
            ),
        },
        "eligible_studies_replayed_on_999_shuffles": [
            {
                "id": "S1_sculpture_tableau_alignment",
                "source": "experiments/sculpture_tableau_alignment/independent_audit.py",
                "direction": "BC (11) -> ENE (13)",
                "tie_rule": "Corrected strict deterministic tie rule: (BC desc, fixed config ID asc) across all 318 configs.",
                "coverage": "13/13",
            },
            {
                "id": "S2_k3_word_holdout",
                "source": "experiments/k3_word_holdout.py",
                "direction": "BC (11) -> ENE (13)",
                "tie_rule": "Both strict deterministic tie-break (first sorted index among BC ties) and original archive max_holdout across all tied BC winners.",
                "coverage": "13/13",
            },
            {
                "id": "S3_panel_berlin_prediction",
                "source": "experiments/panel_berlin_prediction.py",
                "direction": "BC (11) -> ENE (13)",
                "tie_rule": "Both strict deterministic tie-break (first winner per family) and original archive max_matches across tied BC winners (4 families, 33 panel routes).",
                "coverage": "13/13 (except free_lag31 partial)",
            },
            {
                "id": "S4_panel_neighbor_holdout",
                "source": "experiments/panel_neighbor_holdout.py",
                "direction": "BC (11) -> ENE (13)",
                "tie_rule": "Exact BC fit -> best_all_forced_correct coverage across 8 neighbor-feedback families x 390 settings.",
                "coverage": "variable (forced positions on exact BC survivors)",
            },
            {
                "id": "S5_east_repeat_lineage",
                "source": "experiments/east_repeat/lineage_prediction.py",
                "direction": "BC (11) -> EAST_repeat (8)",
                "tie_rule": "Strict deterministic tie-break (BC desc, catalog order asc) across 234 K1/K2 + K3-restricted models.",
                "coverage": "8/8",
            },
            {
                "id": "S6_k3_window_order_fixed_and_shortest",
                "source": "experiments/k3_window_order.py",
                "direction": "BC (11) -> ENE (13)",
                "tie_rule": "Fixed K1/K2 keys (8,784 settings, strict deterministic tie-break & max_holdout) + shortest exact periodic p=1..10.",
                "coverage": "13/13",
            },
            {
                "id": "S7_h70_bc_predictive",
                "source": "experiments/h70_bc_predictive_power/predict_blind.py",
                "direction": "BC (11) -> ENE (13)",
                "tie_rule": "Pre-registered deterministic BC-only ranking key (round(H_root_bits, 9), p1 + p2, cfg.idx, p1, p2) across 30 canonical two-layer periodic cipher configs x p1,p2 in 2..12; top-1 non-abstaining ENE exact hit count.",
                "coverage": "variable (13/13 on Real K4; abstains on uniform marginals)",
                "v2_note": "Promoted from v1 D1 after correcting factual error: K4_PUBLIC was evaluated (STD(Vig)->KRY(Vig) p=(2,9), YWEUIDVTEGZMY, 1/13 exact hit).",
            },
        ],
        "descriptive_only_excluded_studies": [
            {
                "id": "D2_panel_two_neighbors",
                "source": "experiments/panel_two_neighbors_results.json",
                "reason": "Computationally unaffordable for 999 full-pipeline replays (5,624,320 settings/replicate across CC/CP/PC/PP).",
                "observed_summary": (
                    "0 exact BC fits across 5,624,320 settings; 52 distinct tied predictions total "
                    "(CC:9, CP:2, PC:1, PP:40), max_holdout=3/13 (in PP); 4,074/9,999 shuffles >= 3/13 -> "
                    "plus-one p=(4074+1)/10000=0.4075 (noise). [v2 corrected from v1's incomplete 2/13 across 12 ties]"
                ),
            },
            {
                "id": "D3_k3_window_autokey_and_substitution",
                "source": "experiments/k3_window_autokey_results.json & k3_window_substitution_results.json",
                "reason": "Heavy per-replicate cost / 0 joint exact survivors across all lags and modes.",
                "observed_summary": (
                    "Autokey CT (43,920 settings): 0 train fits, 0 joint exact; Autokey PT (43,920 settings): "
                    "0 joint exact, 119 distinct lag-9/10 ties, max_matches=3/13; Substitution (1,098 settings): "
                    "0 joint exact (0/9,999 shuffles with any joint survivor)."
                ),
            },
            {
                "id": "D4_q3_sealed_suffix",
                "source": "experiments/q3_sealed_suffix/REPORT.md",
                "reason": "Incomparable metric & target: uses all 24 official cribs + 50 unknown training chars to score English bigrams on unknown suffix 75..97 (no ground-truth answer).",
                "observed_summary": "31/50 matched full-pipeline shuffles >= K4 (-9.09783), plus-one p=(31+1)/51=0.6275 (noise).",
            },
            {
                "id": "D5_panel_recurrence_prediction",
                "source": "experiments/panel_recurrence_prediction/REPORT.md",
                "reason": "0 feasible predictions on Real K4 (0/120 settings feasible on EASTNORTHEAST alone; exact UNSAT).",
                "observed_summary": "0 predictions to score.",
            },
            {
                "id": "D6_myszkowski_autokey",
                "source": "experiments/myszkowski_autokey/REPORT.md",
                "reason": "Computationally unaffordable for 999 full-pipeline replays (6,508,080 coupled evals/replicate).",
                "observed_summary": "max_BC=6/11 -> untouched ENE <= 2/13, 0/24 exact; 0 survivors on w=7..16 unknown-primer CT-Autokey.",
            },
        ],
    }
    raw = json.dumps(inv, indent=2)
    FROZEN_INV_V2_JSON.write_text(raw, encoding="utf-8")
    sha = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
    return inv, sha


class ScorerS7H70BC:
    """S7: h70_bc_predictive_power exact deterministic BC-only predictor (BC 11 -> ENE 13)."""

    def __init__(self) -> None:
        self.cfgs = h70_pb.build_canonical_cfgs()

    def evaluate(self, ct_str: str, case_id: str = "case") -> dict[str, Any]:
        case = {
            "case_id": case_id,
            "ciphertext": ct_str,
            "bc_start": BC_START,
            "bc_text": BC_STR,
        }
        pred = h70_pb.predict_case(case, self.cfgs)
        hits = 0
        n_abstain = 0
        n_sing = 0
        chars: list[str] = []
        for idx, ep in enumerate(pred["ene_predictions"]):
            if ep["abstain"]:
                n_abstain += 1
                chars.append("?")
            else:
                ch = ep["pred_char"]
                chars.append(ch)
                if ep["support_size"] == 1:
                    n_sing += 1
                if ch == ENE_STR[idx]:
                    hits += 1
        return {
            "selected_cfg_label": pred["selected_cfg_label"],
            "selected_p1": pred["selected_p1"],
            "selected_p2": pred["selected_p2"],
            "selected_h_root_bits": pred["selected_h_root_bits"],
            "n_bc_feasible": pred["n_bc_feasible"],
            "n_abstain": n_abstain,
            "n_sing": n_sing,
            "det_ene": hits,
            "max_ene_ties": hits,  # H70 has a strict deterministic ranking key only
            "predicted_ene": "".join(chars),
        }


def verify_s7_planted_positive(s7: ScorerS7H70BC) -> dict[str, Any]:
    """Verify S7 achieves 13/13 exact blind ENE prediction on a planted S1 known-key case."""
    pub_path = ROOT / "experiments" / "h70_bc_predictive_power" / "public_inputs.json"
    pub = json.loads(pub_path.read_text(encoding="utf-8"))
    # Pick the first S1 non-shuffled planted case with standard BC/ENE positions (bc_start=63)
    s1_case = None
    for c in pub["cases"]:
        if c["case_id"].startswith("S1_") and not c["case_id"].endswith("_SHUF") and c["bc_start"] == 63:
            s1_case = c
            break
    # Also construct a fresh deterministic known-key STD(Vig)->KRY(Vig), p=(2,9) planted ciphertext
    # with ENE at 21..33 and BC at 63..73 to test directly against ENE_STR!
    pt_chars = ["A"] * 97
    for i, ch in enumerate(ENE_STR):
        pt_chars[ENE_START + i] = ch
    for i, ch in enumerate(BC_STR):
        pt_chars[BC_START + i] = ch
    # Encrypt with cfg[0] = STD(Vig) -> KRY(Vig), p1=2, p2=3 (minimal non-degenerate p1+p2=5)
    cfg0 = s7.cfgs[0]
    k1 = [3, 17]
    k2 = [5, 11, 2]
    # Forward encryption matching dec tables: c = enc2(enc1(p, k1[i%2]), k2[i%3])
    enc1 = [[0] * 26 for _ in range(26)]
    enc2 = [[0] * 26 for _ in range(26)]
    for c in range(26):
        for k in range(26):
            enc1[cfg0.l1.dec[c][k]][k] = c
            enc2[cfg0.l2.dec[c][k]][k] = c
    ct_chars = []
    for i, ch in enumerate(pt_chars):
        p = ord(ch) - 65
        mid = enc1[p][k1[i % 2]]
        c = enc2[mid][k2[i % 3]]
        ct_chars.append(chr(65 + c))
    ct_planted = "".join(ct_chars)
    res = s7.evaluate(ct_planted, case_id="S7_planted_STDVig_KRYVig_p2_3")
    assert res["det_ene"] == 13, f"S7 planted failed: {res}"
    return {
        "selected": f"{res['selected_cfg_label']} p=({res['selected_p1']},{res['selected_p2']})",
        "det_ene": res["det_ene"],
        "n_abstain": res["n_abstain"],
        "predicted_ene": res["predicted_ene"],
        "passed": True,
        "reference_s1_case_present": s1_case is not None,
    }


def calibrate_family_wise_checked(
    obs_vec: np.ndarray,
    null_mat: np.ndarray,
    study_keys: list[str],
) -> dict[str, Any]:
    """Compute per-study tails + 3 min-p FWER variants with brute-force cross-check."""
    B, M = null_mat.shape
    N = B + 1  # 1000 exchangeable observations: row 0 = Real K4, rows 1..999 = shuffles

    # 1. Per-study raw null exceedances (out of B=999) and plus-one p-values (out of B+1=1000)
    ge_counts = (null_mat >= obs_vec[None, :]).sum(axis=0)  # (M,)
    p_obs = (1.0 + ge_counts) / float(N)
    min_p_obs = float(p_obs.min())
    min_study = study_keys[int(np.argmin(p_obs))]

    # 2. Method A (Primary): Exact exchangeable pooled-rank Westfall-Young min-p (N = 1000 symmetric)
    pooled = np.vstack([obs_vec[None, :], null_mat])  # shape (1000, M)
    p_pool = np.empty((N, M), dtype=np.float64)
    for m in range(M):
        col = pooled[:, m]
        vmax = int(col.max())
        bcnt = np.bincount(col, minlength=max(14, vmax + 1))
        ge_all_pool = np.cumsum(bcnt[::-1])[::-1]  # #{j in 0..999 : pooled[j, m] >= v}
        p_pool[:, m] = ge_all_pool[col] / float(N)

    # Independent brute-force O(N^2) verification on p_pool!
    p_pool_ref = np.empty((N, M), dtype=np.float64)
    for m in range(M):
        col = pooled[:, m]
        # Broadcast comparison (1000, 1000)
        p_pool_ref[:, m] = (col[None, :] >= col[:, None]).sum(axis=1) / float(N)
    assert np.allclose(p_pool, p_pool_ref, atol=0.0, rtol=0.0), "Vectorized p_pool mismatch vs brute force!"
    assert np.allclose(p_pool[0], p_obs, atol=1e-15), "p_pool[0] must equal p_obs!"

    min_p_pool = p_pool.min(axis=1)  # (1000,)
    fwer_pool_null_le = int((min_p_pool[1:] <= min_p_pool[0] + 1e-15).sum())
    p_fwer_pool = (1.0 + fwer_pool_null_le) / float(N)

    # 3. Method B: Pure-null matched-denominator /1000 (ge_null[b,m] / 1000 vs p_obs)
    # 4. Method C: v1 LOO /999 formula (ge_null[b,m] / 999 vs p_obs)
    p_null_1000 = np.empty((B, M), dtype=np.float64)
    p_loo_999 = np.empty((B, M), dtype=np.float64)
    for m in range(M):
        col = null_mat[:, m]
        vmax = int(col.max())
        bcnt = np.bincount(col, minlength=max(14, vmax + 1))
        ge_null = np.cumsum(bcnt[::-1])[::-1]  # #{b' in 0..998 : null[b', m] >= v}
        p_null_1000[:, m] = ge_null[col] / float(N)
        p_loo_999[:, m] = ge_null[col] / float(B)

    fwer_null1000_le = int((p_null_1000.min(axis=1) <= min_p_obs + 1e-12).sum())
    p_fwer_null1000 = (1.0 + fwer_null1000_le) / float(N)

    fwer_loo999_le = int((p_loo_999.min(axis=1) <= min_p_obs + 1e-12).sum())
    p_fwer_loo999 = (1.0 + fwer_loo999_le) / float(N)

    # Also check how many individual shuffles differ between pooled-rank and v1 LOO /999
    diff_pool_vs_loo999 = int(
        ((min_p_pool[1:] <= min_p_pool[0] + 1e-15) != (p_loo_999.min(axis=1) <= min_p_obs + 1e-12)).sum()
    )

    per_study = {}
    for m, sk in enumerate(study_keys):
        k = int(ge_counts[m])
        per_study[sk] = {
            "observed": int(obs_vec[m]),
            "null_exceedances": k,
            "null_total": B,
            "plus_one_num": k + 1,
            "plus_one_denom": N,
            "p_single": round(float(p_obs[m]), 4),
        }

    return {
        "n_studies": M,
        "per_study": per_study,
        "min_p_study": min_study,
        "min_p_obs": round(min_p_obs, 4),
        "exact_pooled_rank_fwer": {
            "null_le_obs": fwer_pool_null_le,
            "null_total": B,
            "plus_one_num": fwer_pool_null_le + 1,
            "plus_one_denom": N,
            "p_fwer": round(p_fwer_pool, 4),
            "brute_force_verified": True,
        },
        "pure_null_1000_fwer": {
            "null_le_obs": fwer_null1000_le,
            "null_total": B,
            "plus_one_num": fwer_null1000_le + 1,
            "plus_one_denom": N,
            "p_fwer": round(p_fwer_null1000, 4),
        },
        "v1_loo_999_fwer": {
            "null_le_obs": fwer_loo999_le,
            "null_total": B,
            "plus_one_num": fwer_loo999_le + 1,
            "plus_one_denom": N,
            "p_fwer": round(p_fwer_loo999, 4),
        },
        "shuffles_differing_pooled_vs_v1_loo999": diff_pool_vs_loo999,
    }


def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/5] Freezing v2 Inventory (7 Eligible, 5 Descriptive-Only) ===", flush=True)
    inv_v2, inv_v2_sha = build_and_freeze_inventory_v2()
    print(f"  Frozen {FROZEN_INV_V2_JSON.name} (sha256={inv_v2_sha})", flush=True)

    print("\n=== [2/5] Initializing All 7 Scorers & Verifying Planted Positives ===", flush=True)
    s1 = v1.ScorerS1Tableau()
    s2 = v1.ScorerS2K3Word()
    s5 = v1.ScorerS5EastLineage()
    s6 = v1.ScorerS6K3WindowFixed()
    s7 = ScorerS7H70BC()

    planted_ok = v1.verify_planted_positives(s1, s2, s5, s6)
    planted_ok["S7_planted"] = verify_s7_planted_positive(s7)
    print(f"  All 7 planted positives verified! S7_planted={planted_ok['S7_planted']}", flush=True)

    print("\n=== [3/5] Evaluating Real K4 across All 7 Eligible Procedures ===", flush=True)
    k4_std = np.array([STD_ALPHABET.index(c) for c in K4_CIPHERTEXT], dtype=np.int16)
    obs = {
        "S1_tableau_align": s1.evaluate(k4_std),
        "S2_k3_word_holdout": s2.evaluate(k4_std),
        "S3_panel_berlin": v1.eval_s3_panel_berlin(K4_CIPHERTEXT),
        "S4_panel_neighbor": v1.eval_s4_panel_neighbor(K4_CIPHERTEXT),
        "S5_east_lineage": s5.evaluate(k4_std),
        "S6_k3_window_fixed": s6.evaluate(k4_std),
        "S7_h70_bc_predictive": s7.evaluate(K4_CIPHERTEXT, case_id="K4_PUBLIC"),
    }
    # Assert S7 reproduces h70_bc_predictive_power/REPORT.md K4_PUBLIC identically!
    assert obs["S7_h70_bc_predictive"]["selected_cfg_label"] == "STD(Vig)->KRY(Vig)"
    assert obs["S7_h70_bc_predictive"]["selected_p1"] == 2
    assert obs["S7_h70_bc_predictive"]["selected_p2"] == 9
    assert obs["S7_h70_bc_predictive"]["predicted_ene"] == "YWEUIDVTEGZMY"
    assert obs["S7_h70_bc_predictive"]["det_ene"] == 1
    for k, val in obs.items():
        print(f"  {k}: {val}", flush=True)

    print(f"\n=== [4/5] Replaying All 7 Procedures on Shared B={B_SHUFFLES} Shuffles (seed={SHUFFLE_SEED}) ===", flush=True)
    rng = np.random.default_rng(SHUFFLE_SEED)
    study_keys_7 = list(obs.keys())
    study_keys_6 = study_keys_7[:6]
    null_det = np.zeros((B_SHUFFLES, 7), dtype=np.int16)
    null_max = np.zeros((B_SHUFFLES, 7), dtype=np.int16)
    s7_abstain_counts = np.zeros(B_SHUFFLES, dtype=np.int16)

    for b in range(B_SHUFFLES):
        shuf_std = rng.permutation(k4_std)
        shuf_str = "".join(STD_ALPHABET[v] for v in shuf_std)

        r1 = s1.evaluate(shuf_std)
        r2 = s2.evaluate(shuf_std)
        r3 = v1.eval_s3_panel_berlin(shuf_str)
        r4 = v1.eval_s4_panel_neighbor(shuf_str)
        r5 = s5.evaluate(shuf_std)
        r6 = s6.evaluate(shuf_std)
        r7 = s7.evaluate(shuf_str, case_id=f"shuf_{b}")

        null_det[b] = [
            r1["det_ene"], r2["det_ene"], r3["det_ene"], r4["det_ene"],
            r5["det_east"], r6["det_ene"], r7["det_ene"],
        ]
        null_max[b] = [
            r1["max_ene_ties"], r2["max_ene_ties"], r3["max_ene_ties"], r4["max_ene_ties"],
            r5["max_east_ties"], r6["max_ene_ties"], r7["max_ene_ties"],
        ]
        s7_abstain_counts[b] = r7["n_abstain"]

        if (b + 1) % 200 == 0 or (b + 1) == B_SHUFFLES:
            print(f"  Completed {b + 1}/{B_SHUFFLES} shared shuffles ({time.perf_counter() - t0:.1f}s)...", flush=True)

    obs_det_7 = np.array([
        obs["S1_tableau_align"]["det_ene"],
        obs["S2_k3_word_holdout"]["det_ene"],
        obs["S3_panel_berlin"]["det_ene"],
        obs["S4_panel_neighbor"]["det_ene"],
        obs["S5_east_lineage"]["det_east"],
        obs["S6_k3_window_fixed"]["det_ene"],
        obs["S7_h70_bc_predictive"]["det_ene"],
    ], dtype=np.int16)
    obs_max_7 = np.array([
        obs["S1_tableau_align"]["max_ene_ties"],
        obs["S2_k3_word_holdout"]["max_ene_ties"],
        obs["S3_panel_berlin"]["max_ene_ties"],
        obs["S4_panel_neighbor"]["max_ene_ties"],
        obs["S5_east_lineage"]["max_east_ties"],
        obs["S6_k3_window_fixed"]["max_ene_ties"],
        obs["S7_h70_bc_predictive"]["max_ene_ties"],
    ], dtype=np.int16)

    print("\n=== [5/5] Cross-Checking v1 Reproduction & Min-p Rank Calibrations ===", flush=True)
    # Verify exact bit-for-bit match of S1..S6 against preserved v1 triage_results.json!
    v1_res = json.loads((OUT_DIR / "triage_results.json").read_text(encoding="utf-8"))
    cal6_det = calibrate_family_wise_checked(obs_det_7[:6], null_det[:, :6], study_keys_6)
    cal6_max = calibrate_family_wise_checked(obs_max_7[:6], null_max[:, :6], study_keys_6)
    for sk in study_keys_6:
        assert cal6_det["per_study"][sk]["null_exceedances"] == v1_res["calibration_strict_deterministic"]["per_study"][sk]["null_ge"], f"v1 det mismatch on {sk}"
        assert cal6_max["per_study"][sk]["null_exceedances"] == v1_res["calibration_archive_tie_max"]["per_study"][sk]["null_ge"], f"v1 max mismatch on {sk}"
    assert cal6_det["v1_loo_999_fwer"]["null_le_obs"] == v1_res["calibration_strict_deterministic"]["fwer_null_le_obs"]
    assert cal6_max["v1_loo_999_fwer"]["null_le_obs"] == v1_res["calibration_archive_tie_max"]["fwer_null_le_obs"]
    print("  Verified 100% bit-for-bit match of S1..S6 and v1 LOO counts against preserved triage_results.json!", flush=True)

    cal7_det = calibrate_family_wise_checked(obs_det_7, null_det, study_keys_7)
    cal7_max = calibrate_family_wise_checked(obs_max_7, null_max, study_keys_7)

    for label, cal in [
        ("6-study Strict Det", cal6_det),
        ("6-study Tie-Max   ", cal6_max),
        ("7-study Strict Det", cal7_det),
        ("7-study Tie-Max   ", cal7_max),
    ]:
        ep = cal["exact_pooled_rank_fwer"]
        pn = cal["pure_null_1000_fwer"]
        v1l = cal["v1_loo_999_fwer"]
        print(
            f"  {label}: min_p={cal['min_p_obs']} ({cal['min_p_study']}) | "
            f"exact_pooled={ep['null_le_obs']}/999 -> ({ep['plus_one_num']}/1000={ep['p_fwer']}) | "
            f"pure_null_1000={pn['null_le_obs']}/999 ({pn['p_fwer']}) | "
            f"v1_loo_999={v1l['null_le_obs']}/999 ({v1l['p_fwer']}) | "
            f"diff_shuffles={cal['shuffles_differing_pooled_vs_v1_loo999']}",
            flush=True,
        )

    s7_hist = {str(v): int((null_det[:, 6] == v).sum()) for v in sorted(set(int(x) for x in null_det[:, 6]))}
    print(f"  S7 null det_ene histogram (B=999): {s7_hist}", flush=True)
    print(f"  S7 null mean abstain: {float(s7_abstain_counts.mean()):.2f}/13", flush=True)

    lead_nominated = (cal7_det["exact_pooled_rank_fwer"]["p_fwer"] <= 0.05)
    out = {
        "version": "v2_corrected_7_study_replay",
        "frozen_inventory_v2_sha256": inv_v2_sha,
        "preserved_v1_inventory_sha256": v1_res["frozen_inventory_sha256"],
        "b_shuffles": B_SHUFFLES,
        "shuffle_seed": SHUFFLE_SEED,
        "v1_bit_for_bit_reproduced": True,
        "planted_positives": planted_ok,
        "observed_k4": obs,
        "s7_null_diagnostics": {
            "det_ene_histogram": s7_hist,
            "mean_abstain": round(float(s7_abstain_counts.mean()), 3),
            "zero_abstain_shuffles": int((s7_abstain_counts == 0).sum()),
        },
        "calibration_6_study_v1_audit": {
            "strict_deterministic": cal6_det,
            "archive_tie_max": cal6_max,
        },
        "calibration_7_study_v2": {
            "strict_deterministic": cal7_det,
            "archive_tie_max": cal7_max,
        },
        "lead_nominated": cal7_det["min_p_study"] if lead_nominated else "NONE",
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_V2_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_V2_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. lead_nominated={out['lead_nominated']} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
