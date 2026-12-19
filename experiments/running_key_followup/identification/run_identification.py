"""Strictly blinded full-97-char marginal inference runner for
experiments/running_key_followup/identification/.

Reads ONLY:
  - experiments/running_key_followup/identification/dataset/public_bc_only.tsv
  - experiments/running_key_followup/identification/lm_bigram.npz

NEVER opens dataset/truth.json and NEVER accesses EASTNORTHEAST (21..33).
Also computes:
  - BC-11-only ablation (using only C[63:74] + BC[63:74]) to prove full-97-char coupling.
  - Frozen single real-K4 replay (using K4_CIPHERTEXT + BERLINCLOCK only).

Max threads: 1 (fast exact DP/HMM, ~30 ms per trial).
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from exact_models import (
    exact_autokey_inference,
    exact_rk_inference,
    key_from_cp,
    logsumexp_1d,
)

ID_DIR = Path(__file__).resolve().parent
DATASET_DIR = ID_DIR / "dataset"
RESULTS_DIR = ID_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
PRIMER_RANGE = list(range(5, 21))  # 16 predeclared primer lengths: 5..20
BC_START = 63
ENE_SLICE = slice(21, 34)  # 13 blinded positions (only predicted, never read!)


def build_alphabet_lm(log_pi_std: np.ndarray, log_T_std: np.ndarray, alphabet: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Permute STD-ordered (A..Z) log_pi and log_T into `alphabet` index order."""
    # perm[a_idx] = std_idx
    perm = np.array([ord(ch) - ord("A") for ch in alphabet], dtype=np.int64)
    inv_perm = np.empty(26, dtype=np.int64)
    inv_perm[perm] = np.arange(26, dtype=np.int64)
    log_pi_a = log_pi_std[perm]
    log_T_a = log_T_std[np.ix_(perm, perm)]
    return log_pi_a, log_T_a, perm, inv_perm


def encode_str(s: str, alphabet: str) -> np.ndarray:
    idx = {ch: i for i, ch in enumerate(alphabet)}
    return np.array([idx[ch] for ch in s], dtype=np.int64)


def bc11_only_log_p_rk(ct97: str, bc11: str, alphabet: str, mode: str, log_pi_a: np.ndarray, log_T_a: np.ndarray) -> float:
    """Ablation: log P(C[63:74] | P[63:74]=bc11, H_RK) using ONLY the 11 crib positions."""
    ct11 = encode_str(ct97[63:74], alphabet)
    pt11 = encode_str(bc11, alphabet)
    k11 = np.array([key_from_cp(int(c), int(p), mode, 26) for c, p in zip(ct11, pt11)], dtype=np.int64)
    return float(log_pi_a[k11[0]] + np.sum(log_T_a[k11[:-1], k11[1:]]))


def infer_single_trial(
    trial_id: str,
    ct97: str,
    bc11: str,
    alpha_lms: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    """Run exact marginal inference under H_RK, H_AK (english & uniform primer priors),
    and H_NULL using ONLY ct97 and bc11. Returns exact Bayes factors and blinded ENE
    predicted letter probability distributions (13 x 26 in STD A..Z order).
    """
    log_p_null = -97.0 * math.log(26.0)

    # 1. H_RK over 6 predeclared K1/K2 tableaux
    rk_lps: list[float] = []
    rk_ene_posts: list[np.ndarray] = []
    rk_cfg_names: list[str] = []
    bc11_rk_lps: list[float] = []

    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        log_pi_a, log_T_a, perm, inv_perm = alpha_lms[a_name]
        ct_arr = encode_str(ct97, alpha)
        bc_arr = encode_str(bc11, alpha)

        res = exact_rk_inference(ct_arr, BC_START, bc_arr, mode, log_pi_a, log_T_a)
        rk_lps.append(res["log_p_c_given_bc"])
        # Convert posterior marginals at ENE (21..33) from alphabet order back to STD A..Z order
        ene_post_std = res["posterior_marginals"][ENE_SLICE][:, inv_perm]
        rk_ene_posts.append(ene_post_std)
        rk_cfg_names.append(f"{a_name}/{mode}")
        bc11_rk_lps.append(bc11_only_log_p_rk(ct97, bc11, alpha, mode, log_pi_a, log_T_a))

    rk_lps_arr = np.array(rk_lps, dtype=np.float64)
    log_p_rk = logsumexp_1d(rk_lps_arr) - math.log(len(BASE_CONFIGS))
    rk_weights = np.exp(rk_lps_arr - logsumexp_1d(rk_lps_arr))
    ene_pred_rk = np.sum(rk_weights[:, None, None] * np.stack(rk_ene_posts, axis=0), axis=0)  # (13, 26)
    best_rk_idx = int(np.argmax(rk_lps_arr))

    # BC-11-only ablation score for H_RK (vs uniform 11-char null)
    bc11_only_bf_rk = float(logsumexp_1d(np.array(bc11_rk_lps)) - math.log(len(BASE_CONFIGS)) - (-11.0 * math.log(26.0)))

    # 2. H_AK over 6 tableaux x 16 predeclared primer lengths L in 5..20 (both english & uniform primer priors)
    ak_results_by_prior: dict[str, Any] = {}
    for primer_prior in ("english", "uniform"):
        ak_lps: list[float] = []
        ak_ene_posts: list[np.ndarray] = []
        ak_tags: list[tuple[str, int]] = []
        ak_feasible_count = 0

        for a_name, mode in BASE_CONFIGS:
            alpha = ALPHABETS[a_name]
            log_pi_a, log_T_a, perm, inv_perm = alpha_lms[a_name]
            ct_arr = encode_str(ct97, alpha)
            bc_arr = encode_str(bc11, alpha)

            for L in PRIMER_RANGE:
                res = exact_autokey_inference(ct_arr, BC_START, bc_arr, mode, L, log_pi_a, log_T_a, primer_prior)
                ak_tags.append((f"{a_name}/{mode}", L))
                if res["feasible"]:
                    ak_feasible_count += 1
                    ak_lps.append(res["log_p_c_given_bc"])
                    ak_ene_posts.append(res["posterior_marginals"][ENE_SLICE][:, inv_perm])
                else:
                    ak_lps.append(-math.inf)
                    ak_ene_posts.append(np.full((13, 26), 1.0 / 26.0, dtype=np.float64))

        ak_lps_arr = np.array(ak_lps, dtype=np.float64)
        n_total_ak = len(BASE_CONFIGS) * len(PRIMER_RANGE)
        lse_ak = logsumexp_1d(ak_lps_arr)
        log_p_ak = lse_ak - math.log(n_total_ak)
        if math.isfinite(lse_ak):
            ak_weights = np.exp(ak_lps_arr - lse_ak)
            ene_pred_ak = np.sum(ak_weights[:, None, None] * np.stack(ak_ene_posts, axis=0), axis=0)
            best_ak_idx = int(np.argmax(ak_lps_arr))
            best_ak_cfg, best_ak_L = ak_tags[best_ak_idx]
            best_ak_lp = float(ak_lps_arr[best_ak_idx])
        else:
            ene_pred_ak = np.full((13, 26), 1.0 / 26.0, dtype=np.float64)
            best_ak_cfg, best_ak_L, best_ak_lp = None, -1, -math.inf

        ak_results_by_prior[primer_prior] = {
            "log_p_ak": round(log_p_ak, 6) if math.isfinite(log_p_ak) else None,
            "bf_ak_vs_rk": round(log_p_ak - log_p_rk, 6) if math.isfinite(log_p_ak) else None,
            "bf_ak_vs_null": round(log_p_ak - log_p_null, 6) if math.isfinite(log_p_ak) else None,
            "feasible_models": ak_feasible_count,
            "best_ak_config": best_ak_cfg,
            "best_ak_L": best_ak_L,
            "best_ak_log_p": round(best_ak_lp, 6) if math.isfinite(best_ak_lp) else None,
            "ene_pred_ak": np.round(ene_pred_ak, 6).tolist(),
        }

    # Primary model posterior (uniform 1/3 prior over H_RK, H_AK_english, H_NULL)
    lp_ak_eng = ak_results_by_prior["english"]["log_p_ak"]
    m_lps = np.array([log_p_rk, lp_ak_eng if lp_ak_eng is not None else -math.inf, log_p_null], dtype=np.float64)
    m_post = np.exp(m_lps - logsumexp_1d(m_lps))

    # Full BMA ENE prediction combining H_RK, H_AK_english, H_NULL
    ene_ak_arr = np.array(ak_results_by_prior["english"]["ene_pred_ak"], dtype=np.float64)
    ene_null_arr = np.full((13, 26), 1.0 / 26.0, dtype=np.float64)
    ene_pred_bma = m_post[0] * ene_pred_rk + m_post[1] * ene_ak_arr + m_post[2] * ene_null_arr

    return {
        "trial_id": trial_id,
        "log_p_rk": round(log_p_rk, 6),
        "log_p_null": round(log_p_null, 6),
        "bf_rk_vs_null": round(log_p_rk - log_p_null, 6),
        "best_rk_config": rk_cfg_names[best_rk_idx],
        "bc11_only_bf_rk": round(bc11_only_bf_rk, 6),
        "ak_english": ak_results_by_prior["english"],
        "ak_uniform": ak_results_by_prior["uniform"],
        "model_posterior_rk_ak_null": [round(float(x), 6) for x in m_post],
        "ene_pred_rk": np.round(ene_pred_rk, 6).tolist(),
        "ene_pred_bma": np.round(ene_pred_bma, 6).tolist(),
    }


def main() -> None:
    t0 = time.perf_counter()
    lm = np.load(ID_DIR / "lm_bigram.npz")
    log_pi_std, log_T_std = lm["log_pi"], lm["log_T"]
    alpha_lms = {name: build_alphabet_lm(log_pi_std, log_T_std, alpha) for name, alpha in ALPHABETS.items()}

    public_path = DATASET_DIR / "public_bc_only.tsv"
    lines = public_path.read_text(encoding="utf-8").strip().splitlines()
    assert lines[0] == "trial_id\tciphertext_97\tbc_11"

    pred_path = RESULTS_DIR / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as fout:
        for idx, line in enumerate(lines[1:]):
            tid, ct97, bc11 = line.split("\t")
            rec = infer_single_trial(tid, ct97, bc11, alpha_lms)
            fout.write(json.dumps(rec) + "\n")
            if (idx + 1) % 84 == 0:
                print(f"  Scored {idx + 1}/{len(lines) - 1} blind trials ({time.perf_counter() - t0:.1f}s)")

    pred_sha = hashlib.sha256(pred_path.read_bytes()).hexdigest()

    # Frozen single real-K4 replay (BC-only input: K4_CIPHERTEXT + BERLINCLOCK at 63..73; NO ENE accessed!)
    k4_rec = infer_single_trial("REAL_K4_REPLAY", K4_CIPHERTEXT, CRIBS[63], alpha_lms)
    k4_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "label": "FROZEN_SINGLE_REPLAY_AGAINST_PUBLIC_POSITIONS_NOT_PROSPECTIVE",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "predictions_jsonl_sha256": pred_sha,
        "num_trials_scored": len(lines) - 1,
        "real_k4_replay": k4_rec,
    }
    k4_out = RESULTS_DIR / "k4_replay_blind_pred.json"
    k4_out.write_text(json.dumps(k4_payload, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter() - t0:.2f}s! predictions.jsonl SHA-256: {pred_sha}")
    print(
        f"Real K4 replay: BF(RK vs NULL)={k4_rec['bf_rk_vs_null']:.3f}, "
        f"BF(AK_eng vs NULL)={k4_rec['ak_english']['bf_ak_vs_null']:.3f}, "
        f"BF(AK_eng vs RK)={k4_rec['ak_english']['bf_ak_vs_rk']:.3f}, "
        f"post(RK, AK, NULL)={k4_rec['model_posterior_rk_ak_null']}"
    )


if __name__ == "__main__":
    main()
