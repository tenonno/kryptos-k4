"""Read-only numerical equivalence check between:
  - Gemini's identification/exact_models.py (exact_rk_inference)
  - Sibling solver's two_text/two_text_dp.py (Order1TwoTextDP.forward_backward)

Verifies under the EXACT SAME priors, labeling/order, signs, boundary resets=None,
asymmetry (including asymmetric pi_p,T_p != pi_k,T_k), normalization, and BC clamps:
  1. Random full-alphabet (A=26, N=97) synthetic cases across all 6 K1/K2 tableaux
     (STD/KRY x vig/beau/var), for both symmetric and asymmetric (P != K) priors.
  2. Real K4 (K4_CIPHERTEXT + BC at 63..73) across all 6 tableaux:
     comparing complete (97, 26) posterior vectors, log P(C, BC), log P(C | BC),
     and held-out ENE (21..33) log-loss and hit counts.

Does NOT modify any sibling file. Saves results/cross_validation_two_text.json.
Max threads: 1.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
FOLLOWUP_DIR = REPO_ROOT / "experiments" / "running_key_followup"
ID_DIR = FOLLOWUP_DIR / "identification"
TWO_TEXT_DIR = FOLLOWUP_DIR / "two_text"
REPL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = REPL_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR), str(TWO_TEXT_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import exact_rk_inference, exact_stationary_dist
from two_text_dp import Order1TwoTextDP

ALPHABETS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
MODE_MAP = [("vigenere", "vig"), ("beaufort", "beau"), ("variant", "var")]
LN2 = math.log(2.0)


def permute_to_alpha(pi_std: np.ndarray, T_std: np.ndarray, alphabet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    perm = np.array([ord(c) - ord("A") for c in alphabet], dtype=np.int64)
    inv_perm = np.empty(26, dtype=np.int64)
    inv_perm[perm] = np.arange(26, dtype=np.int64)
    return pi_std[perm], T_std[np.ix_(perm, perm)], inv_perm


def encode_alpha(s: str, alphabet: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(alphabet)}
    return np.array([idx[c] for c in s], dtype=np.int64)


def compare_once(
    ct_str: str,
    bc_str: str,
    ene_str: str,
    pi_p: np.ndarray,
    T_p: np.ndarray,
    pi_k: np.ndarray,
    T_k: np.ndarray,
    alpha_key: str,
    mode_id: str,
    mode_tt: str,
) -> dict[str, Any]:
    alphabet = ALPHABETS[alpha_key]
    # 1. Gemini exact_rk_inference (alphabet-indexed, nats)
    pi_p_a, T_p_a, inv_perm = permute_to_alpha(pi_p, T_p, alphabet)
    pi_k_a, T_k_a, _ = permute_to_alpha(pi_k, T_k, alphabet)
    ct_a = encode_alpha(ct_str, alphabet)
    bc_a = encode_alpha(bc_str, alphabet)
    res_g = exact_rk_inference(
        ct_a, 63, bc_a, mode_id,
        np.log(pi_p_a), np.log(T_p_a),
        np.log(pi_k_a), np.log(T_k_a),
    )
    g_log2_joint = res_g["log_joint_c_bc"] / LN2
    g_log2_cond = res_g["log_p_c_given_bc"] / LN2
    g_marg_std = res_g["posterior_marginals"][:, inv_perm]

    # 2. Sibling Order1TwoTextDP (STD-indexed, bits)
    dp = Order1TwoTextDP(pi_p, T_p, pi_k, T_k)
    ct_std = np.array([ord(c) - ord("A") for c in ct_str], dtype=np.int32)
    clamps = {63 + j: ord(ch) - ord("A") for j, ch in enumerate(bc_str)}
    tt_log2_joint, tt_marg_std = dp.forward_backward(
        ct_std, alpha_key, mode_tt, clamps=clamps, pt_resets=None, key_rev=False, need_marginals=True
    )
    assert tt_marg_std is not None
    # Exact log2 P(BC) under pi_p, T_p
    bc_std = [ord(c) - ord("A") for c in bc_str]
    log2_p_bc = math.log2(float(pi_p[bc_std[0]])) + sum(
        math.log2(float(T_p[bc_std[j - 1], bc_std[j]])) for j in range(1, len(bc_std))
    )
    tt_log2_cond = tt_log2_joint - log2_p_bc

    # Held-out ENE scoring comparison
    def ene_metrics(marg: np.ndarray) -> dict[str, Any]:
        ene_m = marg[21:34]
        top1 = sum(int(int(np.argmax(ene_m[j])) == (ord(ene_str[j]) - ord("A"))) for j in range(13))
        top5 = sum(int((ord(ene_str[j]) - ord("A")) in np.argsort(ene_m[j])[-5:]) for j in range(13))
        ll = float(np.mean([-math.log2(max(float(ene_m[j, ord(ene_str[j]) - ord("A")]), 1e-300)) for j in range(13)]))
        return {"top1": top1, "top5": top5, "log_loss_bits": ll}

    eg = ene_metrics(g_marg_std)
    et = ene_metrics(tt_marg_std)

    joint_err = abs(g_log2_joint - tt_log2_joint)
    cond_err = abs(g_log2_cond - tt_log2_cond)
    marg_err = float(np.max(np.abs(g_marg_std - tt_marg_std)))
    ll_err = abs(eg["log_loss_bits"] - et["log_loss_bits"])
    assert joint_err < 1e-10, f"{alpha_key}/{mode_tt} joint_err={joint_err}"
    assert cond_err < 1e-10, f"{alpha_key}/{mode_tt} cond_err={cond_err}"
    assert marg_err < 1e-11, f"{alpha_key}/{mode_tt} marg_err={marg_err}"
    assert ll_err < 1e-6, f"{alpha_key}/{mode_tt} ll_err={ll_err}"
    # If top1 differs, it must be an exact floating-point symmetry tie (< 1e-12)
    for j in range(13):
        ag = int(np.argmax(g_marg_std[21 + j]))
        at = int(np.argmax(tt_marg_std[21 + j]))
        if ag != at:
            assert abs(float(g_marg_std[21 + j, ag]) - float(g_marg_std[21 + j, at])) < 1e-12, f"Non-tie argmax diff at {21+j}"

    return {
        "config": f"{alpha_key}/{mode_tt}",
        "log2_joint_gemini": round(g_log2_joint, 6),
        "log2_joint_two_text": round(tt_log2_joint, 6),
        "log2_joint_abs_err": float(f"{joint_err:.3e}"),
        "log2_cond_abs_err": float(f"{cond_err:.3e}"),
        "max_marginal_97x26_abs_err": float(f"{marg_err:.3e}"),
        "ene_log_loss_bits_gemini": round(eg["log_loss_bits"], 6),
        "ene_log_loss_abs_err": float(f"{ll_err:.3e}"),
        "ene_top1_match": f"{eg['top1']}/13",
    }


def main() -> None:
    lm = np.load(ID_DIR / "lm_bigram.npz")
    pi_eng, T_eng = lm["pi"], lm["T"]

    # Build a genuinely ASYMMETRIC non-reversible second transition matrix (pi_k != pi_p, T_k != T_p)
    rng = np.random.default_rng(0xC2055A11)
    raw_asym = rng.dirichlet(np.ones(26) * 0.8, size=26)
    T_asym = raw_asym / raw_asym.sum(axis=1, keepdims=True)
    pi_asym = exact_stationary_dist(T_asym)

    # 1. Random full-alphabet (A=26, N=97) synthetic cases: symmetric English prior + asymmetric prior
    rand_ct = "".join(chr(ord("A") + int(x)) for x in rng.integers(0, 26, size=97))
    rand_bc = "".join(chr(ord("A") + int(x)) for x in rng.integers(0, 26, size=11))
    rand_ene = "".join(chr(ord("A") + int(x)) for x in rng.integers(0, 26, size=13))

    synth_sym = []
    synth_asym = []
    for alpha_key in ("STD", "KRY"):
        for mode_id, mode_tt in MODE_MAP:
            synth_sym.append(compare_once(rand_ct, rand_bc, rand_ene, pi_eng, T_eng, pi_eng, T_eng, alpha_key, mode_id, mode_tt))
            synth_asym.append(compare_once(rand_ct, rand_bc, rand_ene, pi_eng, T_eng, pi_asym, T_asym, alpha_key, mode_id, mode_tt))

    # 2. Real K4 under exact same English bigram prior (lm_bigram.npz) across all 6 tableaux
    k4_rows = []
    for alpha_key in ("STD", "KRY"):
        for mode_id, mode_tt in MODE_MAP:
            k4_rows.append(compare_once(K4_CIPHERTEXT, CRIBS[63], CRIBS[21], pi_eng, T_eng, pi_eng, T_eng, alpha_key, mode_id, mode_tt))

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "sibling_module_read_only": "experiments/running_key_followup/two_text/two_text_dp.py",
        "gemini_module": "experiments/running_key_followup/identification/exact_models.py",
        "exact_equivalence_confirmed": True,
        "max_joint_log2_err_all_18_cases": max(r["log2_joint_abs_err"] for r in synth_sym + synth_asym + k4_rows),
        "max_marginal_97x26_err_all_18_cases": max(r["max_marginal_97x26_abs_err"] for r in synth_sym + synth_asym + k4_rows),
        "synthetic_full_alphabet_symmetric_prior": synth_sym,
        "synthetic_full_alphabet_asymmetric_prior": synth_asym,
        "real_k4_same_prior_lm_bigram": k4_rows,
        "prior_difference_note": (
            "Any numerical difference between identification/ and two_text/ standalone reports arises strictly "
            "from differing training corpora and smoothing priors (identification: 8-author Lidstone alpha=0.05; "
            "two_text: 6-author hierarchical Dirichlet alpha1=0.5, lam2=1.0), NOT from any algorithmic or sign discrepancy."
        ),
    }

    out_path = RESULTS_DIR / "cross_validation_two_text.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"ALL 18 CROSS-WORKER EQUIVALENCE CHECKS PASSED! Saved {out_path}")
    print(f"  Max log2 evidence abs err  : {payload['max_joint_log2_err_all_18_cases']:.3e}")
    print(f"  Max 97x26 marginal abs err : {payload['max_marginal_97x26_err_all_18_cases']:.3e}")


if __name__ == "__main__":
    main()
