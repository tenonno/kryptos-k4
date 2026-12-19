"""Genuine historical positive controls (K1 & K2) and out-of-family transposition
warning (K3) for the 4-way exact marginal classifier (H_RK vs H_PER vs H_AK vs H_NULL).

Uses ONLY our disjoint 8-author bigram LM (lm_bigram.npz) — ZERO privileged
dictionary, ZERO leakage of PALIMPSEST / ABSCISSA!
Masks a freely chosen contiguous 11-letter crib and evaluates held-out plaintext
predictions on the remaining masked positions.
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
ID_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "identification"
PER_DIR = Path(__file__).resolve().parent
RESULTS_DIR = PER_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(ID_DIR), str(PER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.data import KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import K1_CIPHERTEXT, K2_CIPHERTEXT_RAW, K3_CIPHERTEXT_RAW, decrypt_k1, decrypt_k2, decrypt_k3_steps
from exact_models import exact_autokey_inference, exact_rk_inference, logsumexp_1d
from periodic_models import exact_periodic_inference

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]
PRIMER_PERIOD_RANGE = list(range(5, 21))


def load_alpha_lms() -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lm = np.load(ID_DIR / "lm_bigram.npz")
    lpi_s, lT_s = lm["log_pi"], lm["log_T"]
    out = {}
    for name, alpha in ALPHABETS.items():
        perm = np.array([ord(c) - ord("A") for c in alpha], dtype=np.int64)
        inv = np.empty(26, dtype=np.int64)
        inv[perm] = np.arange(26, dtype=np.int64)
        out[name] = (lpi_s[perm], lT_s[np.ix_(perm, perm)], inv)
    return out


def encode(s: str, alpha: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(alpha)}
    return np.array([idx[c] for c in s], dtype=np.int64)


def run_4way_on_case(
    name: str,
    ct: str,
    true_pt: str,
    crib_start: int,
    crib_len: int,
    holdout_slice: slice,
    alpha_lms: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> dict[str, Any]:
    N = len(ct)
    crib_str = true_pt[crib_start : crib_start + crib_len]
    log_p_null = -N * math.log(26.0)

    # 1. H_RK (6 tableaux)
    rk_lps = []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, _ = alpha_lms[a_name]
        rk_lps.append(exact_rk_inference(encode(ct, alpha), crib_start, encode(crib_str, alpha), mode, lpi, lT)["log_p_c_given_bc"])
    lp_rk = logsumexp_1d(np.array(rk_lps)) - math.log(6)

    # 2. H_PER (english & uniform, 6 tableaux x p=5..20)
    per_eng_lps, per_uni_lps, per_tags, per_posts = [], [], [], []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, inv = alpha_lms[a_name]
        ct_a, bc_a = encode(ct, alpha), encode(crib_str, alpha)
        for p in PRIMER_PERIOD_RANGE:
            per_tags.append((f"{a_name}/{mode}", p))
            re = exact_periodic_inference(ct_a, crib_start, bc_a, mode, p, lpi, lT, "english", True)
            ru = exact_periodic_inference(ct_a, crib_start, bc_a, mode, p, lpi, lT, "uniform", False)
            per_eng_lps.append(re["log_p_c_given_bc"] if re["feasible"] else -math.inf)
            per_uni_lps.append(ru["log_p_c_given_bc"] if ru["feasible"] else -math.inf)
            per_posts.append(re["posterior_marginals"][:, inv] if re["feasible"] else None)

    n_per = len(per_tags)
    arr_pe = np.array(per_eng_lps)
    arr_pu = np.array(per_uni_lps)
    lse_pe = logsumexp_1d(arr_pe)
    lp_per_eng = lse_pe - math.log(n_per) if math.isfinite(lse_pe) else -math.inf
    lp_per_uni = logsumexp_1d(arr_pu) - math.log(n_per) if math.isfinite(logsumexp_1d(arr_pu)) else -math.inf

    best_per_idx = int(np.argmax(arr_pe)) if math.isfinite(lse_pe) else -1
    best_per_cfg, best_per_p = per_tags[best_per_idx] if best_per_idx >= 0 else (None, -1)

    # 3. H_AK (english, 6 tableaux x L=5..20)
    ak_lps = []
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        lpi, lT, _ = alpha_lms[a_name]
        ct_a, bc_a = encode(ct, alpha), encode(crib_str, alpha)
        for L in PRIMER_PERIOD_RANGE:
            ra = exact_autokey_inference(ct_a, crib_start, bc_a, mode, L, lpi, lT, "english")
            ak_lps.append(ra["log_p_c_given_bc"] if ra["feasible"] else -math.inf)
    lse_ak = logsumexp_1d(np.array(ak_lps))
    lp_ak = lse_ak - math.log(len(ak_lps)) if math.isfinite(lse_ak) else -math.inf

    # 4-way equal-prior posterior [RK, PER_eng, AK, NULL]
    m4 = np.array([lp_rk, lp_per_eng, lp_ak, log_p_null], dtype=np.float64)
    p4 = np.exp(m4 - logsumexp_1d(m4))
    winner = ["H_RK", "H_PER", "H_AK", "H_NULL"][int(np.argmax(p4))]

    # Held-out plaintext prediction under best periodic model (if PER wins)
    holdout_true = true_pt[holdout_slice]
    if best_per_idx >= 0 and per_posts[best_per_idx] is not None:
        hp = per_posts[best_per_idx][holdout_slice]
        pred_str = "".join(chr(ord("A") + int(np.argmax(hp[i]))) for i in range(len(holdout_true)))
        hits = sum(int(a == b) for a, b in zip(pred_str, holdout_true))
        ll = float(np.mean([-math.log2(max(float(hp[i, ord(holdout_true[i]) - ord("A")]), 1e-12)) for i in range(len(holdout_true))]))
    else:
        pred_str, hits, ll = "", 0, math.log2(26.0)

    return {
        "case": name,
        "length": N,
        "crib_span": [crib_start, crib_start + crib_len],
        "crib_str": crib_str,
        "ln_bf_rk_vs_null": round(lp_rk - log_p_null, 4),
        "ln_bf_per_eng_vs_null": round(lp_per_eng - log_p_null, 4) if math.isfinite(lp_per_eng) else None,
        "ln_bf_per_uni_vs_null": round(lp_per_uni - log_p_null, 4) if math.isfinite(lp_per_uni) else None,
        "ln_bf_ak_vs_null": round(lp_ak - log_p_null, 4) if math.isfinite(lp_ak) else None,
        "ln_bf_per_vs_rk": round(lp_per_eng - lp_rk, 4) if math.isfinite(lp_per_eng) else None,
        "winner_4way": winner,
        "posterior_4way_rk_per_ak_null": [round(float(x), 6) for x in p4],
        "best_per_config_and_p": [best_per_cfg, best_per_p],
        "holdout_true": holdout_true,
        "holdout_pred_under_best_per": pred_str,
        "holdout_top1_hits": f"{hits}/{len(holdout_true)}",
        "holdout_log_loss_bits": round(ll, 4),
    }


def main() -> None:
    alpha_lms = load_alpha_lms()
    k1_ct, k1_pt = K1_CIPHERTEXT, decrypt_k1()
    k2_ct, k2_pt = K2_CIPHERTEXT_RAW.replace("?", ""), decrypt_k2()
    k3_ct, k3_pt = K3_CIPHERTEXT_RAW.replace("?", ""), decrypt_k3_steps()["plaintext"]

    cases = [
        # K1 (len 63, true: KRYPTOS/vigenere, p=10 PALIMPSEST): mask 11-char crib at 25..36, hold out 0..25
        run_4way_on_case("K1_historical_p10", k1_ct, k1_pt, 25, 11, slice(0, 25), alpha_lms),
        # K2 window 1 (0..97, exact K4 length 97 & BC position 63..74, true: KRYPTOS/vigenere, p=8 ABSCISSA)
        run_4way_on_case("K2_win0_97_historical_p8", k2_ct[0:97], k2_pt[0:97], 63, 11, slice(21, 34), alpha_lms),
        # K2 window 2 (100..197, exact K4 length 97 & BC position 63..74)
        run_4way_on_case("K2_win100_197_historical_p8", k2_ct[100:197], k2_pt[100:197], 63, 11, slice(21, 34), alpha_lms),
        # K3 out-of-family warning (matrix transposition, NO polyalphabetic key)
        run_4way_on_case("K3_win0_97_out_of_family_transposition", k3_ct[0:97], k3_pt[0:97], 63, 11, slice(21, 34), alpha_lms),
    ]

    payload = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "cases": cases}
    out = RESULTS_DIR / "k123_controls.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved {out}")
    for c in cases:
        print(
            f"  {c['case']:38s} | winner={c['winner_4way']:6s} | PER={c['best_per_config_and_p']} | "
            f"lnBF(RK/PER/AK)=({c['ln_bf_rk_vs_null']}, {c['ln_bf_per_eng_vs_null']}, {c['ln_bf_ak_vs_null']}) | "
            f"holdout={c['holdout_top1_hits']} ({c['holdout_pred_under_best_per']})"
        )


if __name__ == "__main__":
    main()
