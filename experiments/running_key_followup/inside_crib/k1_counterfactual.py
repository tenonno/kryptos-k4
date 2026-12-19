"""Paired historical counterfactual on K1: IQLUSION vs conventional ILLUSION
(plus ordinary low-frequency control elsewhere) to test whether the inscribed
spelling 'Q' actually causes the spurious restart peak in exact_multireset_hmm.

Saves results/k1_counterfactual.json. Max threads: 1.
"""

from __future__ import annotations

import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
INT_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "interrupted_key"
ID_DIR = REPO_ROOT / "experiments" / "running_key_followup" / "identification"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

for _p in (str(REPO_ROOT), str(INT_DIR), str(ID_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from k4.ciphers import vigenere_encrypt
from k4.data import KRYPTOS_ALPHABET
from k4.k123 import K1_CIPHERTEXT, K1_KEY, decrypt_k1
from interrupted_models import exact_multireset_hmm


def main() -> None:
    k1_pt = decrypt_k1()
    assert len(k1_pt) == 63
    assert vigenere_encrypt(k1_pt, K1_KEY, KRYPTOS_ALPHABET) == K1_CIPHERTEXT

    q_idx = k1_pt.index("Q")
    # Paired counterfactual: replace ONLY 'Q' with 'L' (conventional ILLUSION)
    k1_pt_cf = k1_pt[:q_idx] + "L" + k1_pt[q_idx + 1 :]
    k1_ct_cf = vigenere_encrypt(k1_pt_cf, K1_KEY, KRYPTOS_ALPHABET)

    # Low-frequency control 1: replace pos 15 ('A' in SHADING) with 'Q' on top of ILLUSION
    k1_pt_ctrl1 = k1_pt_cf[:15] + "Q" + k1_pt_cf[16:]
    k1_ct_ctrl1 = vigenere_encrypt(k1_pt_ctrl1, K1_KEY, KRYPTOS_ALPHABET)

    # Low-frequency control 2: replace pos 45 ('U' in NUANCE) with 'Z' on top of ILLUSION
    k1_pt_ctrl2 = k1_pt_cf[:45] + "Z" + k1_pt_cf[46:]
    k1_ct_ctrl2 = vigenere_encrypt(k1_pt_ctrl2, K1_KEY, KRYPTOS_ALPHABET)

    lm = np.load(ID_DIR / "lm_bigram.npz")
    perm = np.array([ord(c) - ord("A") for c in KRYPTOS_ALPHABET], dtype=np.int64)
    lpi, lT = lm["log_pi"][perm], lm["log_T"][np.ix_(perm, perm)]
    idx = {c: i for i, c in enumerate(KRYPTOS_ALPHABET)}
    enc = lambda s: np.array([idx[c] for c in s], dtype=np.int64)

    rows = []
    for label, ct, pt in [
        ("K1_real_IQLUSION", K1_CIPHERTEXT, k1_pt),
        ("K1_counterfactual_ILLUSION", k1_ct_cf, k1_pt_cf),
        ("K1_control_Q_at_0idx15", k1_ct_ctrl1, k1_pt_ctrl1),
        ("K1_control_Z_at_0idx45", k1_ct_ctrl2, k1_pt_ctrl2),
    ]:
        r = exact_multireset_hmm(enc(ct), 25, enc(pt[25:36]), "vigenere", 10, lpi, lT, 0.04, 4, True, "english", True)
        rpp = r["restart_pos_post"]
        top5 = [(int(i), pt[i], round(float(rpp[i]), 5)) for i in np.argsort(rpp)[-5:][::-1]]
        rows.append({
            "case": label,
            "ln_bf_vs_null": round(r["log_p_c_given_bc"] - (-63.0 * math.log(26.0)), 4),
            "P_R_0to4": [round(float(x), 5) for x in r["restart_count_post"]],
            "rpos_at_q_idx": round(float(rpp[q_idx]), 5),
            "rpos_at_q_idx_minus1": round(float(rpp[q_idx - 1]), 5),
            "rpos_at_q_idx_plus1": round(float(rpp[q_idx + 1]), 5),
            "top5_restart_positions_0idx_char_prob": top5,
        })

    payload = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "k1_plaintext_63": k1_pt,
        "literal_Q_0based_index": q_idx,
        "literal_Q_1based_index": q_idx + 1,
        "literal_Q_context": k1_pt[q_idx - 4 : q_idx + 7],
        "restart_pos_semantics": "restart_pos_post[i] is the posterior probability that the transition (i-1 -> i) resets phase to phi[i] = 0 (attached to the character i AFTER the transition).",
        "counterfactual_results": rows,
    }
    out = RESULTS_DIR / "k1_counterfactual.json"
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Literal Q in K1: 0-based={q_idx}, 1-based={q_idx+1}, context='{payload['literal_Q_context']}'")
    for row in rows:
        print(f"  {row['case']:28s}: lnBF={row['ln_bf_vs_null']:+7.3f} P(R=0..4)={row['P_R_0to4']} top3={row['top5_restart_positions_0idx_char_prob'][:3]}")


if __name__ == "__main__":
    main()
