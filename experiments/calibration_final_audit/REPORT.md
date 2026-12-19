# Independent Read-Only Final Audit: Column-Only Calibration (`3×80`), Real K4 (`+40` Shuffles), and `32` Actual-Crib Positives

**Audit Script**: [`audit_calibration.py`](audit_calibration.py) | **Machine-Readable Summary**: [`audit_summary.json`](audit_summary.json)

---

## 1. Independent Verification of Complete `3 × 80` Checkpoints vs. Official Summary

All three checkpoints (`primary_checkpoint.jsonl`, `rep1_checkpoint.jsonl`, `rep2_checkpoint.jsonl`) are **`80 / 80` complete** (`0` duplicates, `0` missing `pair_id`s). Independent decoding from raw JSONL + `dataset/truth.json` matches [`experiments/column_calibration/results/summary.json`](../column_calibration/results/summary.json) **100% identically across all `9` batch × gate triples** (TPR, FPR, gated exact `97/97` recovery, and Wilson 95% CIs to 6 decimal places).

### Raw Exact `97/97` vs. Gated Exact `97/97`, False Decryptions on Positives, and False Positives on Shuffled CT

| Batch (`n=80` pairs) | Gate / Metric | Pos Accept (`k/80`, Wilson 95%) | Gated Exact `97/97` (`k/80`, Wilson 95%) | **False Decryption on Pos** (`k/80`, `k/accept`, Wilson 95% of `FD\|accept`) | **False Positive on Shuffled CT** (`k/80`, Wilson 95%) |
|---|---|---|---|---|---|
| **`primary`** (`raw_exact97 = 44/80`, `55.0%` `[44.12%, 65.42%]`) | `orig_col_gate` | **66/80** (`82.5%`, `[72.74%, 89.28%]`) | **44/80** (`55.0%`, `[44.12%, 65.42%]`) | **22/80** (`27.5%`) \| **22/66** (`33.3%`, `[23.16%, 45.34%]`) | **7/80** (`8.75%`, `[4.30%, 16.98%]`) |
| | `fixed_eng73` | **56/80** (`70.0%`, `[59.23%, 78.94%]`) | **43/80** (`53.8%`, `[42.90%, 64.25%]`) | **13/80** (`16.3%`) \| **13/56** (`23.2%`, `[14.10%, 35.77%]`) | **0/80** (`0.00%`, `[0.00%, 4.58%]`) |
| | `eng73_only_38` | **59/80** (`73.8%`, `[63.18%, 82.14%]`) | **43/80** (`53.8%`, `[42.90%, 64.25%]`) | **16/80** (`20.0%`) \| **16/59** (`27.1%`, `[17.44%, 39.60%]`) | **0/80** (`0.00%`, `[0.00%, 4.58%]`) |
| **`rep1`** (`raw_exact97 = 34/80`, `42.5%` `[32.26%, 53.43%]`) | `orig_col_gate` | **52/80** (`65.0%`, `[54.08%, 74.55%]`) | **34/80** (`42.5%`, `[32.26%, 53.43%]`) | **18/80** (`22.5%`) \| **18/52** (`34.6%`, `[23.15%, 48.20%]`) | **2/80** (`2.50%`, `[0.69%, 8.66%]`) |
| | `fixed_eng73` | **47/80** (`58.8%`, `[47.80%, 68.89%]`) | **34/80** (`42.5%`, `[32.26%, 53.43%]`) | **13/80** (`16.3%`) \| **13/47** (`27.7%`, `[16.94%, 41.76%]`) | **0/80** (`0.00%`, `[0.00%, 4.58%]`) |
| | `eng73_only_38` | **51/80** (`63.8%`, `[52.81%, 73.43%]`) | **34/80** (`42.5%`, `[32.26%, 53.43%]`) | **17/80** (`21.3%`) \| **17/51** (`33.3%`, `[21.97%, 47.03%]`) | **0/80** (`0.00%`, `[0.00%, 4.58%]`) |
| **`rep2`** (`raw_exact97 = 31/80`, `38.8%` `[28.82%, 49.71%]`) | `orig_col_gate` | **50/80** (`62.5%`, `[51.55%, 72.31%]`) | **31/80** (`38.8%`, `[28.82%, 49.71%]`) | **19/80** (`23.8%`) \| **19/50** (`38.0%`, `[25.86%, 51.85%]`) | **1/80** (`1.25%`, `[0.22%, 6.75%]`) |
| | `fixed_eng73` | **43/80** (`53.8%`, `[42.90%, 64.25%]`) | **30/80** (`37.5%`, `[27.69%, 48.45%]`) | **13/80** (`16.3%`) \| **13/43** (`30.2%`, `[18.60%, 45.11%]`) | **0/80** (`0.00%`, `[0.00%, 4.58%]`) |
| | `eng73_only_38` | **46/80** (`57.5%`, `[46.57%, 67.74%]`) | **30/80** (`37.5%`, `[27.69%, 48.45%]`) | **16/80** (`20.0%`) \| **16/46** (`34.8%`, `[22.68%, 49.23%]`) | **0/80** (`0.00%`, `[0.00%, 4.58%]`) |

*Note on non-independence across batches:* `primary`, `rep1`, and `rep2` evaluate the **same 80 underlying pairs** with different budgets/seeds; therefore they are **not** 240 independent pairs and are intentionally reported per batch rather than pooled into a single `n=240` denominator.

---

## 2. Independent Verification of Real K4 Gates & Comparison to `32` Actual-Crib Engineered Positives

1. **Real K4 (`experiments/column_calibration_k4/k4_runs.jsonl`)**:
   - Independently recomputed all 3 pre-frozen gates across `primary`, `rep1`, and `rep2`: **`0 / 9` gate passes** (`orig_col_gate = False`, `fixed_eng73 = False`, `eng73_only_38 = False` on all 3 runs; exact match with recorded gates).
   - Independently recomputed the **40 K4-composition shuffles** (`k4_shuffles_checkpoint.jsonl`, max/any-gate across 3 seeds): **`4/40` (`10.0%`, `[3.96%, 23.05%]`)** on `orig_col_gate`, **`0/40` (`0.0%`, `[0.00%, 8.76%]`)** on `fixed_eng73`, **`0/40` (`0.0%`, `[0.00%, 8.76%]`)** on `eng73_only_38`.

2. **`32` Actual-Crib Engineered Positives (`experiments/actual_crib_power/`, `rep1` budget)**:
   - Independently decoded from `trials_checkpoint.jsonl` + `dataset/truth.json` (`raw_exact97 = 17/32`, `53.1%`, `[36.45%, 69.13%]`):

| Gate (`n=32` pairs, `rep1` budget) | Pos Accept (`k/32`, Wilson 95%) | Gated Exact `97/97` | **False Decryption on Pos** (`k/32` \| `k/accept`, Wilson 95%) | Hidden-73 Correct on False Decryptions | **False Positive on Shuffled CT** (`k/32`, Wilson 95%) |
|---|---|---|---|---|---|
| `orig_col_gate` | **24/32** (`75.0%`, `[57.89%, 86.75%]`) | **17/32** (`53.1%`) | **7/32** (`21.9%`) \| **7/24** (`29.2%`, `[14.91%, 49.17%]`) | `[13, 15, 21, 33, 37, 44, 54]` | **1/32** (`3.13%`, `[0.55%, 15.74%]`) |
| `fixed_eng73` | **22/32** (`68.8%`, `[51.43%, 82.05%]`) | **17/32** (`53.1%`) | **5/32** (`15.6%`) \| **5/22** (`22.7%`, `[10.12%, 43.44%]`) | `[21, 33, 37, 44, 54]` | **0/32** (`0.00%`, `[0.00%, 10.72%]`) |
| `eng73_only_38` | **23/32** (`71.9%`, `[54.63%, 84.44%]`) | **17/32** (`53.1%`) | **6/32** (`18.8%`) \| **6/23** (`26.1%`, `[12.55%, 46.47%]`) | `[15, 21, 33, 37, 44, 54]` | **0/32** (`0.00%`, `[0.00%, 10.72%]`) |

### Key Distinction: False Decryptions Conditional on Positive vs. False Positives on Shuffled CT
- **False positives on shuffled CT** are cleanly suppressed by `fixed_eng73`: **`0/80`** in all 3 calibration batches, **`0/40`** in K4 shuffles, and **`0/32`** in actual-crib shuffles (vs. `7/80`, `2/80`, `1/80`, `4/40`, `1/32` for `orig_col_gate`).
- **False decryptions conditional on a true positive** are **substantial even under `fixed_eng73`**: whenever `fixed_eng73` accepts a true positive, **`23.2%` (`13/56`) in `primary`, `27.7%` (`13/47`) in `rep1`, `30.2%` (`13/43`) in `rep2`, and `22.7%` (`5/22`) in actual-crib 32** return a **wrong hidden plaintext** (typically due to partial route convergence or unreachable key slots yielding `21–54 / 73` hidden letters right while still crossing `eng73 >= 38`). Thus, passing `fixed_eng73` is strong evidence against a shuffled null, **not** a guarantee of exact `97/97` plaintext recovery.

---

## 3. Epistemic Comparison: Frozen SA Non-Pass vs. Exact Constraint-Solver Result

**Verdict: A frozen SA search returning no K4-gate match is strictly LESS useful for exclusion than the exact constraint-solver result, and provides only minor complementary coverage where exact search is still `UNKNOWN`.**

1. **Why frozen SA is strictly less useful for exclusion**:
   - Even on in-family positives, `fixed_eng73` fails to accept `30.0%` (`24/80`, `primary`) to `46.3%` (`37/80`, `rep2`) of positives — and fails to recover exact `97/97` plaintext on `45.0%`–`61.3%` of positives (with power dropping sharpest on `(9,10)` and `(10,11)`). Therefore `0/9` gate passes on K4 leaves wide uncertainty and **cannot** certify exclusion.
   - By contrast, the exact constraint-solver union (`exact_calibration_routes` + `column_constraint_crosscheck`, [`final_union_512_after_p11.json`](../column_constraint_crosscheck/final_union_512_after_p11.json)) **mathematically certifies `UNSAT` (zero 24-crib witnesses across all `w1! × w2!` routes and all `26^P` keys)** on **`504 / 512` canonical (`756 / 768` full, `98.44%`)** schedules with `0` disagreements across `208` overlapping certified settings.
2. **Where frozen SA retains narrow complementary value**:
   - On the remaining **`8 / 512` canonical (`12 / 768` full, `1.56%`)** untested `(10, 11) invert=True P=12` schedules (weak heuristic evidence only, since SA power at `10×11, P=12` is low).
   - If the true crib had `1–3` transcription/model mismatches (so exact `24/24` `UNSAT` would not apply), `orig_col_gate` (`score >= 21`) still tested soft-crib alignment — though at `8.75%–10.0%` shuffled-CT FPR.

## Final verification

The raw K4 records include three individual gate flags and their derived `any_gate_passed` flag. The audit compares all four, recomputing the aggregate from the three gates. All three runs agree with their saved flags. A later exact pass closed the period-12 settings that were open at the time of the audit. [Complete finite-grid result](../p12_targeted/full_union.json)
