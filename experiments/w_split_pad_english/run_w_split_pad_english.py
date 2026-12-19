"""Follow-up Test: W-Split Same-Ordinal Shared-Pad English LM Evaluation (K4).

Scope (strictly same_ordinal only from w_split_pad_reuse):
  - Both public cribs deliberately used as inputs:
      * EASTNORTHEAST (1-based 22..34, Stream B ordinals 1..13) -> unknown prefix 1..13 (Stream A ordinals 1..13)
      * BERLINCLOCK   (1-based 64..74, Stream A ordinals 36..46) -> unknown suffix 87..97 (Stream B ordinals 36..46)
  - Four deduped parameter-free rules: STD|vig, STD|beau, KRY|vig, KRY|beau
    (Variant Beaufort cancels identically to vig).
  - No extra offsets, routes, words, LM key fitting, or tuning across outcomes.

Frozen Disjoint Language Model:
  - Simple Laplace add-1 smoothed contiguous-segment character trigram log2-likelihood
    with reset between segments: LL(prefix_13) + LL(suffix_11) (no cross-boundary n-grams).
  - Trained strictly on 4 Gutenberg novels (pg11, pg76, pg84, pg98; interior 15%..85% A-Z letters).

Calibration & Power Gate:
  - Matched null: B = 9,999 within-stream shuffles preserving the 5 W positions [21,37,49,59,75]
    and BOTH 46-letter stream multisets, calibrating the 4-candidate family maximum.
  - Planted English positives: 48 work-clustered positives (12 per work across 4 completely disjoint
    Gutenberg novels pg103, pg174, pg219, pg345; 3 per rule per work = 12 per rule balanced),
    using real K4 W-split geometry, same public cribs, arbitrary shared pad, and EXPLICIT
    output-W-collision rejection (sampling K_k only from pad values yielding neither C_A='W' nor C_B='W').
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "experiments" / "running_key_followup" / "clue_blind" / "corpus_cache"
PRIOR_RESULTS = ROOT / "experiments" / "w_split_pad_reuse" / "results.json"
sys.path.insert(0, str(ROOT))

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRY": KRYPTOS_ALPHABET,
}
RULES: list[tuple[str, str]] = [
    ("STD", "vig"),
    ("STD", "beau"),
    ("KRY", "vig"),
    ("KRY", "beau"),
]
RULE_NAMES = [f"{a}|{m}" for a, m in RULES]

LM_TRAIN_WORKS = ["pg11.txt", "pg76.txt", "pg84.txt", "pg98.txt"]
PLANTED_TEST_WORKS = ["pg103.txt", "pg174.txt", "pg219.txt", "pg345.txt"]

W_POS_1B = [21, 37, 49, 59, 75]
STREAM_A_1B = list(range(1, 21)) + list(range(38, 49)) + list(range(60, 75))   # 46
STREAM_B_1B = list(range(22, 37)) + list(range(50, 59)) + list(range(76, 98))  # 46

ENE_TEXT = "EASTNORTHEAST"  # 22..34 -> Stream B ordinals 0..12 -> Stream A ordinals 0..12 (1..13)
BC_TEXT = "BERLINCLOCK"     # 64..74 -> Stream A ordinals 35..45 -> Stream B ordinals 35..45 (87..97)

B_NULL = 9999
NULL_SEED = 2026120788
PLANTED_SEED = 2026120789
N_PLANTED_PER_WORK = 12  # 4 works x 12 = 48 positives (3 per rule per work -> 12 per rule)


def freeze_protocol() -> tuple[dict[str, Any], str]:
    proto = {
        "experiment": "w_split_pad_english",
        "scope": "same_ordinal ONLY from w_split_pad_reuse; both public cribs used as inputs (ENE 22..34 -> 1..13; BC 64..74 -> 87..97).",
        "rules_4_deduped": RULE_NAMES,
        "language_model": {
            "type": "Contiguous-segment character trigram log2-likelihood with Laplace add-1 smoothing and segment reset.",
            "formula": "Score(prefix_13, suffix_11) = LL(prefix_13) + LL(suffix_11), where LL(s) = log2 P1(s0) + log2 P2(s1|s0) + sum_{t=2..L-1} log2 P3(s_t|s_{t-2}, s_{t-1}).",
            "train_works_disjoint": LM_TRAIN_WORKS,
            "extract_slice": "Interior 15%..85% of uppercase A-Z letters per work (excludes PG headers/footers).",
            "tuning_or_key_fitting": "NONE (frozen before scoring K4).",
        },
        "matched_null": {
            "B": B_NULL,
            "seed": NULL_SEED,
            "model": "Independent within-stream permutations of Stream A (46) and Stream B (46), preserving W positions [21,37,49,59,75] and both stream multisets.",
            "test_statistic": "Family maximum over the 4 candidate rules: T_max = max_{r in 4 rules} Score_r.",
            "alpha_nomination_threshold": 0.05,
        },
        "planted_english_positives": {
            "n_total": 4 * N_PLANTED_PER_WORK,
            "n_per_rule": 12,
            "test_works_disjoint": PLANTED_TEST_WORKS,
            "seed": PLANTED_SEED,
            "w_collision_handling": "For each pair k in 1..46, sample shared pad K_k uniformly from allowed pad values yielding neither C_A='W' nor C_B='W' (24 or 25 allowed values per pair), preserving exact 5 W positions without hiding extra Ws.",
            "marginal_caveat": "Because non-W pad rejection and natural English plaintext marginals govern synthetic CT, planted CT letter marginals may differ from K4's exact multiset.",
        },
        "decision_rule": "If K4 family-max plus-one p <= 0.05 under matched null, nominate for separate verification (never promote to plaintext from LM alone); otherwise close. Weak power or non-detection is NOT an algebraic exclusion.",
    }
    raw = (json.dumps(proto, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "frozen_protocol.json").write_bytes(raw)
    return proto, hashlib.sha256(raw).hexdigest()[:16]


def load_clean_letters(filename: str) -> str:
    txt = (CORPUS_DIR / filename).read_text(encoding="utf-8", errors="ignore").upper()
    letters = re.sub(r"[^A-Z]", "", txt)
    n = len(letters)
    # Interior 15%..85% cleanly avoids all Project Gutenberg headers/footers
    return letters[int(0.15 * n) : int(0.85 * n)]


class FrozenTrigramLM:
    """Laplace add-1 smoothed character trigram log2-likelihood with segment reset."""

    def __init__(self, train_files: list[str]) -> None:
        c1 = np.ones(26, dtype=np.float64)
        c2 = np.ones((26, 26), dtype=np.float64)
        c3 = np.ones((26, 26, 26), dtype=np.float64)
        total_chars = 0
        for fn in train_files:
            s = load_clean_letters(fn)
            total_chars += len(s)
            arr = np.frombuffer(s.encode("ascii"), dtype=np.uint8) - 65
            # Vectorized counts
            np.add.at(c1, arr, 1.0)
            np.add.at(c2, (arr[:-1], arr[1:]), 1.0)
            np.add.at(c3, (arr[:-2], arr[1:-1], arr[2:]), 1.0)
        self.total_train_chars = total_chars
        self.logp1 = np.log2(c1 / c1.sum())
        self.logp2 = np.log2(c2 / c2.sum(axis=1, keepdims=True))
        self.logp3 = np.log2(c3 / c3.sum(axis=2, keepdims=True))
        h = hashlib.sha256(self.logp3.tobytes()).hexdigest()[:16]
        self.table_sha256 = h

    def score_segment_arr(self, arr: np.ndarray) -> float:
        """Score a 1D integer array (0..25) of a single contiguous segment."""
        ll = float(self.logp1[arr[0]] + self.logp2[arr[0], arr[1]])
        ll += float(self.logp3[arr[:-2], arr[1:-1], arr[2:]].sum())
        return ll

    def score_pair_str(self, prefix_13: str, suffix_11: str) -> tuple[float, float, float]:
        a1 = np.frombuffer(prefix_13.encode("ascii"), dtype=np.uint8) - 65
        a2 = np.frombuffer(suffix_11.encode("ascii"), dtype=np.uint8) - 65
        s1 = self.score_segment_arr(a1)
        s2 = self.score_segment_arr(a2)
        return s1 + s2, s1, s2

    def score_batch_pair_arr(self, pref_mat: np.ndarray, suff_mat: np.ndarray) -> np.ndarray:
        """Vectorized score for (N, 13) prefix and (N, 11) suffix integer arrays (STD 0..25)."""
        ll1 = (
            self.logp1[pref_mat[:, 0]]
            + self.logp2[pref_mat[:, 0], pref_mat[:, 1]]
            + self.logp3[pref_mat[:, :-2], pref_mat[:, 1:-1], pref_mat[:, 2:]].sum(axis=1)
        )
        ll2 = (
            self.logp1[suff_mat[:, 0]]
            + self.logp2[suff_mat[:, 0], suff_mat[:, 1]]
            + self.logp3[suff_mat[:, :-2], suff_mat[:, 1:-1], suff_mat[:, 2:]].sum(axis=1)
        )
        return ll1 + ll2


def derive_four_candidates(ct: str) -> dict[str, dict[str, str]]:
    """Derive all 4 (prefix_13, suffix_11) candidates from ct using same_ordinal cancellation."""
    out: dict[str, dict[str, str]] = {}
    for alpha_name, mode in RULES:
        alpha = ALPHABETS[alpha_name]
        idx = {ch: i for i, ch in enumerate(alpha)}
        # Prefix 1..13 from ENE 22..34 (Stream B ordinals 0..12 -> Stream A ordinals 0..12)
        pref_chars = []
        for k in range(13):
            pa_pos = STREAM_A_1B[k]      # 1..13
            pb_pos = STREAM_B_1B[k]      # 22..34
            ca = idx[ct[pa_pos - 1]]
            cb = idx[ct[pb_pos - 1]]
            pb = idx[ENE_TEXT[k]]
            pa = (pb - cb + ca) % 26 if mode == "vig" else (pb + cb - ca) % 26
            pref_chars.append(alpha[pa])
        # Suffix 87..97 from BC 64..74 (Stream A ordinals 35..45 -> Stream B ordinals 35..45)
        suff_chars = []
        for j in range(11):
            k = 35 + j
            pa_pos = STREAM_A_1B[k]      # 64..74
            pb_pos = STREAM_B_1B[k]      # 87..97
            ca = idx[ct[pa_pos - 1]]
            cb = idx[ct[pb_pos - 1]]
            pa = idx[BC_TEXT[j]]
            pb = (pa - ca + cb) % 26 if mode == "vig" else (pa + ca - cb) % 26
            suff_chars.append(alpha[pb])
        out[f"{alpha_name}|{mode}"] = {
            "prefix_1_13": "".join(pref_chars),
            "suffix_87_97": "".join(suff_chars),
        }
    return out


def run_matched_null(ct: str, lm: FrozenTrigramLM) -> dict[str, Any]:
    """Run B=9,999 matched within-stream shuffles preserving W positions and both 46-letter multisets."""
    rng = np.random.default_rng(NULL_SEED)
    a_chars = [ct[p - 1] for p in STREAM_A_1B]
    b_chars = [ct[p - 1] for p in STREAM_B_1B]

    # Map KRY index -> STD index for fast LM lookup
    kry_to_std = np.array([STD_ALPHABET.index(ch) for ch in KRYPTOS_ALPHABET], dtype=np.int16)

    a_enc, b_enc, ene_enc, bc_enc = {}, {}, {}, {}
    for aname, astr in ALPHABETS.items():
        idx = {c: i for i, c in enumerate(astr)}
        a_enc[aname] = np.array([idx[c] for c in a_chars], dtype=np.int16)
        b_enc[aname] = np.array([idx[c] for c in b_chars], dtype=np.int16)
        ene_enc[aname] = np.array([idx[c] for c in ENE_TEXT], dtype=np.int16)
        bc_enc[aname] = np.array([idx[c] for c in BC_TEXT], dtype=np.int16)

    # Pre-generate all B_NULL permutations of indices 0..45 for Stream A and Stream B
    # Only need slices [0..12] and [35..45] of each permutation!
    perm_a_pref = np.empty((B_NULL, 13), dtype=np.int32)
    perm_a_bc = np.empty((B_NULL, 11), dtype=np.int32)
    perm_b_ene = np.empty((B_NULL, 13), dtype=np.int32)
    perm_b_suff = np.empty((B_NULL, 11), dtype=np.int32)
    base = np.arange(46, dtype=np.int32)
    for b in range(B_NULL):
        pa = rng.permutation(base)
        pb = rng.permutation(base)
        perm_a_pref[b] = pa[:13]
        perm_a_bc[b] = pa[35:46]
        perm_b_ene[b] = pb[:13]
        perm_b_suff[b] = pb[35:46]

    null_scores = np.empty((B_NULL, 4), dtype=np.float64)
    for r_idx, (aname, mode) in enumerate(RULES):
        ca_p = a_enc[aname][perm_a_pref]   # (B, 13)
        cb_p = b_enc[aname][perm_b_ene]    # (B, 13)
        ca_s = a_enc[aname][perm_a_bc]     # (B, 11)
        cb_s = b_enc[aname][perm_b_suff]   # (B, 11)
        if mode == "vig":
            pred_p = (ene_enc[aname][None, :] - cb_p + ca_p) % 26
            pred_s = (bc_enc[aname][None, :] - ca_s + cb_s) % 26
        else:
            pred_p = (ene_enc[aname][None, :] + cb_p - ca_p) % 26
            pred_s = (bc_enc[aname][None, :] + ca_s - cb_s) % 26
        if aname == "KRY":
            pred_p = kry_to_std[pred_p]
            pred_s = kry_to_std[pred_s]
        null_scores[:, r_idx] = lm.score_batch_pair_arr(pred_p, pred_s)

    null_max = null_scores.max(axis=1)
    # 95th percentile threshold (such that plus-one p <= 0.05 iff >= thresh)
    sorted_max = np.sort(null_max)
    # For B=9999, p = (k + 1) / 10000 <= 0.05 iff k <= 499 (top 500 -> index 9999 - 500 = 9499)
    thresh_alpha05 = float(sorted_max[B_NULL - 500])

    return {
        "null_scores": null_scores,
        "null_max": null_max,
        "thresh_alpha05": thresh_alpha05,
        "null_max_summary": {
            "mean": round(float(null_max.mean()), 4),
            "std": round(float(null_max.std()), 4),
            "median": round(float(np.median(null_max)), 4),
            "p95_alpha05_threshold": round(thresh_alpha05, 4),
            "max": round(float(null_max.max()), 4),
        },
    }


def run_planted_english_positives(lm: FrozenTrigramLM, thresh_alpha05: float) -> dict[str, Any]:
    """Validate power on 48 work-clustered planted English positives with explicit W-collision rejection."""
    rng = random.Random(PLANTED_SEED)
    works_text = {fn: load_clean_letters(fn) for fn in PLANTED_TEST_WORKS}

    records = []
    per_work_pass: dict[str, int] = {fn: 0 for fn in PLANTED_TEST_WORKS}
    per_rule_pass: dict[str, int] = {r: 0 for r in RULE_NAMES}
    total_w_rejections = 0
    total_pairs_sampled = 0

    for fn in PLANTED_TEST_WORKS:
        txt = works_text[fn]
        # Draw 12 well-separated non-overlapping blocks across this work (3 per rule -> balanced!)
        stride = len(txt) // (N_PLANTED_PER_WORK + 1)
        for j in range(N_PLANTED_PER_WORK):
            r_idx = j % 4
            alpha_name, mode = RULES[r_idx]
            rule_name = RULE_NAMES[r_idx]
            alpha = ALPHABETS[alpha_name]
            idx = {ch: i for i, ch in enumerate(alpha)}
            w_val = idx["W"]

            # Extract natural held-out English spans for prefix (13) and suffix (11),
            # plus natural English filler for the remaining non-crib positions!
            base_off = (j + 1) * stride
            span_prefix = txt[base_off : base_off + 13]
            span_suffix = txt[base_off + 100 : base_off + 111]
            span_filler = txt[base_off + 200 : base_off + 297]
            assert len(span_prefix) == 13 and len(span_suffix) == 11 and len(span_filler) == 97

            # Build 97-char plaintext with real K4 crib positions and natural English spans
            pt = list(span_filler)
            for k in range(13):
                pt[STREAM_A_1B[k] - 1] = span_prefix[k]  # 1..13
                pt[STREAM_B_1B[k] - 1] = ENE_TEXT[k]     # 22..34
            for k in range(11):
                pt[STREAM_A_1B[35 + k] - 1] = BC_TEXT[k]       # 64..74
                pt[STREAM_B_1B[35 + k] - 1] = span_suffix[k]   # 87..97

            # Encrypt all 46 same-ordinal pairs with shared pad K_k,
            # EXPLICITLY rejecting any K_k that would output 'W' on Stream A or Stream B!
            ct_list = ["W"] * 97
            for k in range(46):
                pa_pos = STREAM_A_1B[k]
                pb_pos = STREAM_B_1B[k]
                va = idx[pt[pa_pos - 1]]
                vb = idx[pt[pb_pos - 1]]
                allowed_k = []
                for kk in range(26):
                    if mode == "vig":
                        ca, cb = (va + kk) % 26, (vb + kk) % 26
                    else:
                        ca, cb = (kk - va) % 26, (kk - vb) % 26
                    if ca != w_val and cb != w_val:
                        allowed_k.append(kk)
                total_w_rejections += (26 - len(allowed_k))
                total_pairs_sampled += 1
                kk = rng.choice(allowed_k)
                if mode == "vig":
                    ca, cb = (va + kk) % 26, (vb + kk) % 26
                else:
                    ca, cb = (kk - va) % 26, (kk - vb) % 26
                ct_list[pa_pos - 1] = alpha[ca]
                ct_list[pb_pos - 1] = alpha[cb]

            ct_syn = "".join(ct_list)
            # Assert exact 5 W positions [21, 37, 49, 59, 75] — zero extra Ws!
            syn_ws = [p for p in range(1, 98) if ct_syn[p - 1] == "W"]
            assert syn_ws == W_POS_1B, f"W collision leaked: {syn_ws}"

            # Derive all 4 candidates and score with the frozen LM
            cands = derive_four_candidates(ct_syn)
            # Verify true rule recovers 24/24 exact planted letters!
            assert cands[rule_name]["prefix_1_13"] == span_prefix
            assert cands[rule_name]["suffix_87_97"] == span_suffix

            scores = {}
            for rn in RULE_NAMES:
                tot, _, _ = lm.score_pair_str(cands[rn]["prefix_1_13"], cands[rn]["suffix_87_97"])
                scores[rn] = tot
            fam_max = max(scores.values())
            top_rule = max(RULE_NAMES, key=lambda r: scores[r])
            detected = (fam_max >= thresh_alpha05)
            if detected:
                per_work_pass[fn] += 1
                per_rule_pass[rule_name] += 1

            records.append({
                "work": fn,
                "true_rule": rule_name,
                "true_rule_score": round(scores[rule_name], 4),
                "family_max_score": round(fam_max, 4),
                "top1_rule_is_true": (top_rule == rule_name),
                "detected_at_alpha05": detected,
                "exact_24_of_24_recovered": True,
            })

    fam_max_arr = np.array([r["family_max_score"] for r in records], dtype=np.float64)
    true_arr = np.array([r["true_rule_score"] for r in records], dtype=np.float64)
    n_det = sum(r["detected_at_alpha05"] for r in records)
    n_top1 = sum(r["top1_rule_is_true"] for r in records)

    return {
        "n_positives": len(records),
        "exact_24_of_24_count": len(records),
        "detected_at_alpha05_count": n_det,
        "power_at_alpha05": round(n_det / len(records), 4),
        "top1_true_rule_count": n_top1,
        "top1_true_rule_rate": round(n_top1 / len(records), 4),
        "per_work_detected_of_12": per_work_pass,
        "per_rule_detected_of_12": per_rule_pass,
        "w_collision_stats": {
            "total_pairs_sampled": total_pairs_sampled,
            "mean_forbidden_pad_values_per_pair": round(total_w_rejections / total_pairs_sampled, 4),
            "extra_w_leaks": 0,
        },
        "planted_family_max_summary": {
            "min": round(float(fam_max_arr.min()), 4),
            "p05": round(float(np.percentile(fam_max_arr, 5)), 4),
            "p10": round(float(np.percentile(fam_max_arr, 10)), 4),
            "median": round(float(np.median(fam_max_arr)), 4),
            "mean": round(float(fam_max_arr.mean()), 4),
            "max": round(float(fam_max_arr.max()), 4),
        },
        "planted_true_rule_scores": [round(float(x), 4) for x in sorted(true_arr)],
        "planted_family_max_scores": [round(float(x), 4) for x in sorted(fam_max_arr)],
    }


def main() -> None:
    print("=== [1/5] Freezing Disjoint Protocol ===", flush=True)
    proto, proto_sha = freeze_protocol()
    print(f"  Frozen frozen_protocol.json (sha256={proto_sha})", flush=True)

    print("\n=== [2/5] Training Frozen Character Trigram LM on 4 Disjoint Works ===", flush=True)
    lm = FrozenTrigramLM(LM_TRAIN_WORKS)
    print(f"  Trained on {lm.total_train_chars:,d} A-Z chars from {LM_TRAIN_WORKS} (table sha256={lm.table_sha256})", flush=True)

    print("\n=== [3/5] Deriving & Verifying All 4 K4 24-Letter Pairs (same_ordinal) ===", flush=True)
    k4_cands = derive_four_candidates(K4_CIPHERTEXT)
    prior = json.loads(PRIOR_RESULTS.read_text(encoding="utf-8"))
    k4_scored = {}
    for rn in RULE_NAMES:
        # Cross-verify suffix 87..97 against w_split_pad_reuse/results.json!
        prior_suffix = prior["k4_cancellation_results"][f"same_ordinal|{rn}"]["frozen_predicted_string"]
        assert k4_cands[rn]["suffix_87_97"] == prior_suffix, f"Suffix mismatch on {rn}"
        tot, s_pref, s_suff = lm.score_pair_str(k4_cands[rn]["prefix_1_13"], k4_cands[rn]["suffix_87_97"])
        k4_scored[rn] = {
            "prefix_1_13": k4_cands[rn]["prefix_1_13"],
            "suffix_87_97": k4_cands[rn]["suffix_87_97"],
            "suffix_matches_prior_w_split": True,
            "ll_prefix_13": round(s_pref, 4),
            "ll_suffix_11": round(s_suff, 4),
            "ll_total_24": round(tot, 4),
        }
        print(
            f"  {rn:8s} | 1..13={k4_cands[rn]['prefix_1_13']} ({s_pref:7.2f}) | "
            f"87..97={k4_cands[rn]['suffix_87_97']} ({s_suff:7.2f}) | total={tot:7.2f}",
            flush=True,
        )

    print(f"\n=== [4/5] Calibrating Against B={B_NULL} Matched Within-Stream Shuffles ===", flush=True)
    null_res = run_matched_null(K4_CIPHERTEXT, lm)
    null_scores = null_res["null_scores"]
    null_max = null_res["null_max"]
    thresh = null_res["thresh_alpha05"]

    for r_idx, rn in enumerate(RULE_NAMES):
        obs_s = k4_scored[rn]["ll_total_24"]
        k_ge = int((null_scores[:, r_idx] >= obs_s - 1e-12).sum())
        k4_scored[rn]["null_exceedances"] = k_ge
        k4_scored[rn]["null_total"] = B_NULL
        k4_scored[rn]["p_single"] = round((k_ge + 1) / (B_NULL + 1), 4)

    k4_best_rule = max(RULE_NAMES, key=lambda r: k4_scored[r]["ll_total_24"])
    k4_fam_max = k4_scored[k4_best_rule]["ll_total_24"]
    k_fwer = int((null_max >= k4_fam_max - 1e-12).sum())
    p_fwer = round((k_fwer + 1) / (B_NULL + 1), 4)
    print(
        f"  K4 family max = {k4_fam_max:.4f} ({k4_best_rule}) | null 95% thresh = {thresh:.4f} | "
        f"null_ge = {k_fwer}/{B_NULL} -> p_FWER = {p_fwer}",
        flush=True,
    )

    print("\n=== [5/5] Validating Power on 48 Work-Clustered Disjoint Planted English Positives ===", flush=True)
    planted = run_planted_english_positives(lm, thresh)
    print(
        f"  Planted 24/24 exact: {planted['exact_24_of_24_count']}/48 | "
        f"Power@alpha=0.05: {planted['detected_at_alpha05_count']}/48 ({planted['power_at_alpha05']*100:.1f}%) | "
        f"Top-1 true rule: {planted['top1_true_rule_count']}/48 ({planted['top1_true_rule_rate']*100:.1f}%)",
        flush=True,
    )
    print(f"  Per-work detected (/12): {planted['per_work_detected_of_12']}", flush=True)
    print(f"  Per-rule detected (/12): {planted['per_rule_detected_of_12']}", flush=True)

    # Compare K4 candidates against planted positive distribution (lower-tail rank!)
    planted_fam_arr = np.array(planted["planted_family_max_scores"], dtype=np.float64)
    planted_true_arr = np.array(planted["planted_true_rule_scores"], dtype=np.float64)
    k4_vs_planted = {}
    for rn in RULE_NAMES:
        s = k4_scored[rn]["ll_total_24"]
        n_pos_le = int((planted_true_arr <= s).sum())
        k4_vs_planted[rn] = {
            "ll_total_24": s,
            "planted_true_le_k4": n_pos_le,
            "planted_total": len(planted_true_arr),
            "lower_tail_frac_vs_planted_true": round(n_pos_le / len(planted_true_arr), 4),
        }
    k4_fam_le_planted = int((planted_fam_arr <= k4_fam_max).sum())
    print(
        f"  K4 family max ({k4_fam_max:.2f}) vs 48 planted family-max scores "
        f"(min={planted['planted_family_max_summary']['min']:.2f}, median={planted['planted_family_max_summary']['median']:.2f}): "
        f"{k4_fam_le_planted}/48 planted positives <= K4!",
        flush=True,
    )

    survives = (p_fwer <= 0.05)
    payload = {
        "experiment": "w_split_pad_english",
        "frozen_protocol_sha256": proto_sha,
        "lm_info": {
            "train_works": LM_TRAIN_WORKS,
            "total_train_chars": lm.total_train_chars,
            "trigram_table_sha256": lm.table_sha256,
        },
        "k4_four_candidates": k4_scored,
        "k4_family_max": {
            "best_rule": k4_best_rule,
            "ll_total_24": k4_fam_max,
            "null_exceedances": k_fwer,
            "null_total": B_NULL,
            "p_fwer": p_fwer,
            "survives_alpha05": survives,
        },
        "matched_null_summary": null_res["null_max_summary"],
        "planted_english_power": planted,
        "k4_vs_planted_lower_tail": {
            "family_max_planted_le_k4": k4_fam_le_planted,
            "family_max_planted_total": len(planted_fam_arr),
            "per_candidate_vs_planted_true": k4_vs_planted,
        },
        "nomination": k4_best_rule if survives else "NONE (close trial)",
        "confirmed_unknown_letters": 0,
    }
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "results.json").write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"\n=== DONE: nomination={payload['nomination']} (results.json sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
