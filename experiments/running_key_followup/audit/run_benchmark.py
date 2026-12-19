"""Strictly blind inference script for the independent running-key benchmark.

Reads ONLY:
  - experiments/running_key_followup/audit/dataset/public.tsv
  - experiments/running_key_followup/audit/train_lm.npz

NEVER opens or imports dataset/truth.json.
Also scores real K4 using the exact same frozen scorer.
Max threads: 1 (fast, deterministic).
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

AUDIT_DIR = Path(__file__).resolve().parent
DATASET_DIR = AUDIT_DIR / "dataset"
RESULTS_DIR = AUDIT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
MODES = ["vigenere", "beaufort", "variant"]
BASE_CONFIGS = [(a, m) for a in ("STD", "KRYPTOS") for m in MODES]

# Precompute crib position arrays
POS_13 = list(range(21, 34))
POS_11 = list(range(63, 74))
POS_24 = POS_13 + POS_11


def recover_key_segment(ct_seg: str, pt_seg: str, alphabet: str, mode: str) -> str:
    idx = {c: i for i, c in enumerate(alphabet)}
    out = []
    for c_ch, p_ch in zip(ct_seg, pt_seg):
        c, p = idx[c_ch], idx[p_ch]
        if mode == "vigenere":
            k = (c - p) % 26
        elif mode == "beaufort":
            k = (c + p) % 26
        elif mode == "variant":
            k = (p - c) % 26
        else:
            raise ValueError(mode)
        out.append(alphabet[k])
    return "".join(out)


def score_segment(seg: str, ll1: np.ndarray, ll2: np.ndarray, ll3: np.ndarray, ll4: np.ndarray) -> dict[str, float]:
    arr = np.frombuffer(seg.encode("ascii"), dtype=np.uint8) - ord("A")
    n = len(arr)
    # Order-0 (monogram)
    s1 = float(np.sum(ll1[arr])) / n
    # Order-1 (Markov-1: ll1[0] + sum ll2)
    s2 = float(ll1[arr[0]] + np.sum(ll2[arr[:-1], arr[1:]])) / n
    # Order-2 (Markov-2: ll1[0] + ll2[0,1] + sum ll3)
    s3 = float(ll1[arr[0]] + ll2[arr[0], arr[1]] + np.sum(ll3[arr[:-2], arr[1:-1], arr[2:]])) / n
    # Order-3 (Markov-3: ll1[0] + ll2[0,1] + ll3[0,1,2] + sum ll4)
    s4 = float(
        ll1[arr[0]]
        + ll2[arr[0], arr[1]]
        + ll3[arr[0], arr[1], arr[2]]
        + np.sum(ll4[arr[:-3], arr[1:-2], arr[2:-1], arr[3:]])
    ) / n
    return {"mono": s1, "bi": s2, "tri": s3, "quad": s4}


def score_pair(k13: str, k11: str, ll1: np.ndarray, ll2: np.ndarray, ll3: np.ndarray, ll4: np.ndarray) -> dict[str, float]:
    d13 = score_segment(k13, ll1, ll2, ll3, ll4)
    d11 = score_segment(k11, ll1, ll2, ll3, ll4)
    # Properly weighted average of the two separate contiguous segments (no cross-gap n-gram!)
    return {m: (13.0 * d13[m] + 11.0 * d11[m]) / 24.0 for m in ("mono", "bi", "tri", "quad")}


def blind_periodicity_diagnostic(k13: str, k11: str) -> dict[str, Any]:
    """Check exact congruence match rate across periods p=5..15 on the 24 crib positions."""
    k_by_pos = {POS_13[i]: k13[i] for i in range(13)}
    for i in range(11):
        k_by_pos[POS_11[i]] = k11[i]

    best_rate = -1.0
    best_p = -1
    best_pairs = 0
    for p in range(5, 16):
        matches = 0
        total = 0
        for a_idx in range(len(POS_24)):
            pa = POS_24[a_idx]
            for b_idx in range(a_idx + 1, len(POS_24)):
                pb = POS_24[b_idx]
                if (pb - pa) % p == 0:
                    total += 1
                    if k_by_pos[pa] == k_by_pos[pb]:
                        matches += 1
        if total > 0:
            rate = matches / total
            if rate > best_rate:
                best_rate = rate
                best_p = p
                best_pairs = total
    return {"max_period_match_rate": round(best_rate, 6), "best_period": best_p, "checked_pairs": best_pairs}


def blind_autokey_diagnostic(k13: str, k11: str, crib13: str, crib11: str) -> dict[str, Any]:
    """Check if K_implied matches shifted plaintext within the 13-char and 11-char cribs
    for plaintext-autokey primer lengths L in 1..12 (L >= 13 has 0 within-crib overlaps).
    """
    best_rate = -1.0
    best_L = -1
    best_total = 0
    for L in range(1, 13):
        matches = 0
        total = 0
        # Within 13-char crib: K[21+L .. 33] == crib13[0 .. 13-L]
        for j in range(L, 13):
            total += 1
            if k13[j] == crib13[j - L]:
                matches += 1
        # Within 11-char crib: K[63+L .. 73] == crib11[0 .. 11-L]
        for j in range(L, 11):
            total += 1
            if k11[j] == crib11[j - L]:
                matches += 1
        if total >= 3:  # require at least 3 overlap positions (L <= 10 gives >=4; L=11 gives 2, L=12 gives 1)
            rate = matches / total
            if rate > best_rate:
                best_rate = rate
                best_L = L
                best_total = total
    # Also check L=11 (2 overlap positions) and L=12 (1 overlap position) separately
    exact_L11 = (k13[11] == crib13[0] and k13[12] == crib13[1])
    return {
        "max_autokey_match_rate_L1_10": round(best_rate, 6),
        "best_primer_L": best_L,
        "checked_positions": best_total,
        "exact_match_L11_2pos": exact_L11,
    }


def evaluate_case(
    trial_id: str,
    ct97: str,
    crib13: str,
    crib11: str,
    ll1: np.ndarray,
    ll2: np.ndarray,
    ll3: np.ndarray,
    ll4: np.ndarray,
) -> dict[str, Any]:
    ct13 = ct97[21:34]
    ct11 = ct97[63:74]

    per_config: dict[str, Any] = {}
    for a_name, mode in BASE_CONFIGS:
        alpha = ALPHABETS[a_name]
        k13 = recover_key_segment(ct13, crib13, alpha, mode)
        k11 = recover_key_segment(ct11, crib11, alpha, mode)
        s13 = score_segment(k13, ll1, ll2, ll3, ll4)
        s11 = score_segment(k11, ll1, ll2, ll3, ll4)
        s24 = score_pair(k13, k11, ll1, ll2, ll3, ll4)
        per_diag = blind_periodicity_diagnostic(k13, k11)
        ak_diag = blind_autokey_diagnostic(k13, k11, crib13, crib11)

        cfg_key = f"{a_name}/{mode}"
        per_config[cfg_key] = {
            "s11": {k: round(v, 6) for k, v in s11.items()},
            "s13": {k: round(v, 6) for k, v in s13.items()},
            "s24": {k: round(v, 6) for k, v in s24.items()},
            "periodicity": per_diag,
            "autokey": ak_diag,
        }

    # Best-of-6 summary (realistic unknown-tableau K1/K2 family)
    def best_of_6(seg_key: str, lm_key: str) -> tuple[float, str]:
        best_cfg = max(per_config.keys(), key=lambda c: per_config[c][seg_key][lm_key])
        return per_config[best_cfg][seg_key][lm_key], best_cfg

    best_summary: dict[str, Any] = {}
    for seg_key in ("s11", "s13", "s24"):
        best_summary[seg_key] = {}
        for lm_key in ("mono", "bi", "tri", "quad"):
            val, cfg = best_of_6(seg_key, lm_key)
            best_summary[seg_key][lm_key] = {"score": val, "best_config": cfg}

    # Blind anti-decoy filtered best-of-6 (reject configs with 100% periodic match OR 100% autokey match L<=10)
    non_decoy_cfgs = [
        c for c in per_config
        if per_config[c]["periodicity"]["max_period_match_rate"] < 0.999999
        and per_config[c]["autokey"]["max_autokey_match_rate_L1_10"] < 0.999999
    ]
    if non_decoy_cfgs:
        best_filt_cfg = max(non_decoy_cfgs, key=lambda c: per_config[c]["s24"]["tri"])
        best_filt_score = per_config[best_filt_cfg]["s24"]["tri"]
    else:
        best_filt_cfg = None
        best_filt_score = -10.0

    return {
        "trial_id": trial_id,
        "per_config": per_config,
        "best_of_6": best_summary,
        "best_of_6_tri24_filtered": {"score": best_filt_score, "best_config": best_filt_cfg},
    }


def main() -> None:
    lm_data = np.load(AUDIT_DIR / "train_lm.npz")
    ll1, ll2, ll3, ll4 = lm_data["ll1"], lm_data["ll2"], lm_data["ll3"], lm_data["ll4"]

    public_path = DATASET_DIR / "public.tsv"
    lines = public_path.read_text(encoding="utf-8").strip().splitlines()
    header = lines[0].split("\t")
    assert header == ["trial_id", "ciphertext_97", "crib_13", "crib_11"]

    pred_path = RESULTS_DIR / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as fout:
        for line in lines[1:]:
            tid, ct97, c13, c11 = line.split("\t")
            rec = evaluate_case(tid, ct97, c13, c11, ll1, ll2, ll3, ll4)
            fout.write(json.dumps(rec) + "\n")

    pred_sha = hashlib.sha256(pred_path.read_bytes()).hexdigest()

    # Evaluate real K4 using the exact same blind scorer
    k4_rec = evaluate_case("REAL_K4", K4_CIPHERTEXT, CRIBS[21], CRIBS[63], ll1, ll2, ll3, ll4)
    k4_payload = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "predictions_jsonl_sha256": pred_sha,
        "num_trials_scored": len(lines) - 1,
        "real_k4": k4_rec,
    }
    k4_out = RESULTS_DIR / "k4_blind_eval.json"
    k4_out.write_text(json.dumps(k4_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Blind inference complete: {len(lines)-1} trials -> {pred_path}")
    print(f"predictions.jsonl SHA-256: {pred_sha}")
    print(f"Real K4 best-of-6 tri24: {k4_rec['best_of_6']['s24']['tri']}")


if __name__ == "__main__":
    main()
