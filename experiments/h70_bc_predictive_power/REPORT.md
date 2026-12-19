# H70 Exact BC-Only Predict-Before-Reveal Control Report

## 1. Design, Isolation & Integrity Verification

This experiment measures the true **predict-before-reveal** power of an 11-letter crib (`63..73`, `BERLINCLOCK` position) to predict the 13 hidden letters (`21..33`, `EASTNORTHEAST` position) in the exact non-commuting two-periodic-substitution bipartite graph (`H70`: `STD <-> KRY`, 8 canonical modes covering all 18 sign-equivalent H70 modes, `p1, p2 in 2..12`, `968` total candidate settings).

- **Frozen specification:** `experiments/h70_bc_predictive_power/SPEC.md` (preregistered prior to execution; unchanged).
- **Corpus & dataset (`generate_dataset.py`, seed `20261207`):** Explicitly deduplicated pool of `123` 97-letter English plaintexts (neutral passages + stride-5 K2/K3 windows; deduplicated on full text, `21..33`, and `63..73`). Three period strata (`S1: {2,3,4}`, `S2: {5,6,7}`, `S3: {8..12}`), `40` planted + `40` matched fixed-composition shuffled-CT controls per stratum (`240` synthetic cases) plus `1` public K4 case (`K4_PUBLIC`).
- **Strict isolation (`predict_blind.py`, 1 core, `15.762s`):** Reads **only** `public_inputs.json` (ciphertext + 11-char mask at `63..73`). Zero imports of any plaintext corpus, K4 ENE crib, or `hidden_answers.json`. Ranks all BC-feasible settings deterministically by `(round(H_root_bits, 9), p1 + p2, cfg_idx, p1, p2)`, computes exact consistent 26-letter ENE marginals over the full permitted BC root domains, and abstains iff the marginal is uniform.
- **Independent scoring (`score_independent.py`):** Verified exact SHA-256 integrity across all stages:
  - `public_inputs.json` SHA-256: `b072be4246ac3652e92a645038aa10aff0e5cbb7fa402c51c2703230518aa758` (verified match in `hidden_answers.json` and `predictions.json`)
  - `predictions.json` SHA-256: `1eabc836fe35cd67d04c996ece4c484d360a4d41e680404ebf7f97811334c209`

---

## 2. Primary Preregistered Results (Blind BC-Only Predictor)

> **Calibration note on Log-Rank Gain (LRG):** Under `log2(13.5 / tie_averaged_rank)` (`0.0` on abstain), a random singleton guess has rank `1` with prob `1/26` (`+3.755 bits`) and tie-averaged rank `14.0` with prob `25/26` (`-0.0525 bits`), yielding a theoretical random-singleton baseline of **`+0.0939 bits/pos` (`+1.221 bits/case`)** due to Jensen's inequality. All comparisons below should be read against both this theoretical baseline and the empirical matched shuffled controls.

| Group | Cases | Exact Model Recovery | Coverage (Pred / Sing) | Top-1 Acc (on Pred) | Zero-Mass Contradictions | Mean LRG / case (bits) | Mean LRG / pos (bits) | Cases with 13/13 Hits |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`S1_short_2_4_planted`** | 40 | **29 / 40 (72.5%)** | 520/520 (100.0%) | **419/520 (80.6%)** | 101 | **+39.200** | **+3.015** | **31 / 40** |
| `S1_short_2_4_shuffled` | 40 | 0 / 40 (0.0%) | 520/520 (100.0%) | 21/520 (4.0%) | 499 | +1.317 | +0.101 | 0 / 40 |
| **`S2_medium_5_7_planted`** | 40 | 0 / 40 (0.0%) | 520/520 (100.0%) | 34/520 (6.5%) | 486 | +2.554 | +0.196 | 0 / 40 |
| `S2_medium_5_7_shuffled` | 40 | 0 / 40 (0.0%) | 520/520 (100.0%) | 18/520 (3.5%) | 502 | +1.031 | +0.079 | 0 / 40 |
| **`S3_long_8_12_planted`** | 40 | 0 / 40 (0.0%) | 520/520 (100.0%) | 22/520 (4.2%) | 498 | +1.412 | +0.109 | 0 / 40 |
| `S3_long_8_12_shuffled` | 40 | 0 / 40 (0.0%) | 520/520 (100.0%) | 13/520 (2.5%) | 507 | +0.555 | +0.043 | 0 / 40 |
| *Pooled Shuffled Controls* | *120* | *0 / 120* | *1560/1560 (100%)* | *52/1560 (3.33%)* | *1508* | *+0.968* | *+0.074* | *0 / 120 (max 2/13)* |
| **`K4_PUBLIC`** | **1** | **N/A (blind)** | **13/13 (100.0%)** | **1/13 (7.7%)** | **12** | **+3.125** | **+0.240** | **0 / 1 (1/13 hit)** |

### Key Findings from the Blind Controls
1. **Strong positive control validated (`S1_short_2_4_planted`):**
   - Achieves **80.6% top-1 accuracy** (`419/520`), **+39.20 bits/case** (`+37.88 bits/case` over matched shuffled), and **31/40 perfect 13/13 ENE recoveries**.
   - **100% recovery when `p1 != p2`:** All `27/27` cases with `p1 != p2` (plus `3/3` at `(2,2)` and `1/7` at `(3,3)`) achieve exact `13/13` blind recovery.
   - All `9/40` misses in `S1` occur exclusively when `p1 == p2` (`(3,3)` or `(4,4)`), where the BC bipartite graph splits into `p` disconnected 2-vertex components (`2–4` parallel edges each) that can leave `H_root > 0`, causing the global BC-only ranker to pick a spurious `H_root = 0` trap at `p1 + p2 = 10..11`.
2. **Sharp collapse in blind power for `S2` and `S3`:**
   - Across all `241` cases (planted, shuffled, and K4), `609–707` of `968` settings are BC-feasible, and **every single case** admits spurious unique-solution (`H_root = 0.00 bits`) settings around `p1 + p2 = 10..11` (e.g., `(3,7)`, `(7,3)`, `(2,9)`, `(4,6)`, `(3,8)`), where 11 BC edges on 10–11 vertices form a cycle that uniquely pins all roots even on pure noise.
   - Consequently, once the true model has `H_root > 0` or `p1 + p2 >= 11`, blind minimum-`H_root` selection picks a spurious `H_root = 0` trap (`100%` singleton coverage, `0/40` model recovery). `S2` shows only a faint residual (`6.5%` vs `3.5%` shuffled, max `3/13` hits), and `S3` (`4.2%` vs `2.5%` shuffled) is indistinguishable from chance (`3.85%`).

---

## 3. Application to `K4_PUBLIC`

- **Selected #1 setting (BC-only):** `STD(Vig)->KRY(Vig)`, `p = (2, 9)`, `H_root = 0.00 bits` (`n_bc_feasible = 630/968`; `25` settings achieved `H_root = 0.00`, minimum `p1 + p2 = 11`).
- **Blind ENE prediction (`21..33`):** `YWEUIDVTEGZMY`
- **True K4 ENE (`21..33`):** `EASTNORTHEAST`
- **Absolute evaluation:** **1 / 13 exact hit** (`pos 28 = 'T'`), **12 / 13 zero-mass contradictions**, `LRG = +3.125 bits` (`1 * log2(13.5/1) + 12 * log2(13.5/14)`).
- **Comparison vs. controls:** In the `120` pooled shuffled controls, `43/120 (35.8%)` achieve `>= 1/13` hits (mean `0.433/13`, max `2/13`), matching `Binomial(13, 1/26)` (`mean = 0.500/13`, `P(>= 1) = 39.9%`). Thus `K4_PUBLIC` is **completely indistinguishable from shuffled noise** under exact blind H70 BC-only prediction.

---

## 4. Post-Hoc Diagnostic: Separating Model-Selection Traps from Intrinsic Graph Capacity

To distinguish **blind model-selection failure** from **intrinsic BC-graph underdetermination**, we evaluated the exact same BC-only marginal predictor when handed the **true** `(cfg, p1, p2)` by an oracle (read-only diagnostic; does not alter preregistered blind results):

| Stratum (Planted, `n=40`) | True `H_root == 0` | Mean True `H_root` (bits) | Oracle Coverage (Pred) | Oracle Abstain (Uniform) | Oracle Singleton | Oracle Top-1 Acc (on Pred) | Oracle Support Membership |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `S1_short_2_4` | 31 / 40 | 0.54 | 520/520 (100.0%) | 0/520 (0.0%) | 478/520 | 500/520 (96.2%) | 520/520 (100%) |
| `S2_medium_5_7` | 7 / 40 | 6.22 | 502/520 (96.5%) | 18/520 (3.5%) | 173/520 | 297/502 (59.2%) | 502/502 (100%) |
| `S3_long_8_12` | 0 / 40 | 42.63 | 189/520 (36.3%) | 331/520 (63.7%) | 12/520 | 55/189 (29.1%) | 189/189 (100%) |

### Interpretation
1. **Regime with genuine blind BC-only power (`S1`, `p1, p2 in {2,3,4}`, especially `p1 != p2` and `(2,2)`):** BC alone overdetermines the bipartite graph (`H_root = 0`) at small `p1 + p2 <= 7`, beating all spurious `p1 + p2 >= 10` traps and yielding `100%` (`30/30`) exact `13/13` ENE recovery. **K4's `1/13` result decisively falsifies this regime** (consistent with prior exact H70 joint-consistency proofs).
2. **Regime where blind model selection fails despite partial oracle capacity (`S2`, `p1, p2 in {5,6,7}`):** Even though an oracle knowing `(cfg, p1, p2)` still achieves `59.2%` top-1 accuracy, an 11-letter BC crib alone cannot identify the true `(cfg, p1, p2)` among `968` candidates because spurious `H_root = 0` traps at `p1 + p2 = 10..11` dominate.
3. **Regime with intrinsic absence of BC-only predictive power (`S3`, `p1, p2 in {8..12}`):** With `p1 + p2 >= 16 > 11`, the BC graph is acyclic/disconnected (`mean H_root = 42.63 bits`, `63.7%` oracle abstention, `0/40` `H_root = 0`), so BC alone carries virtually no blind predictive power for ENE. In both `S2` and `S3`, a null blind result on K4 reflects **absence of BC-only identifiability/power**, not by itself a standalone falsification of `S2`/`S3` (which instead requires joint BC+ENE consistency, already proven `0/1,032` in `experiments/h70_graph_exact/`).

---

## 5. Artifacts
- `experiments/h70_bc_predictive_power/SPEC.md`
- `experiments/h70_bc_predictive_power/generate_dataset.py`
- `experiments/h70_bc_predictive_power/public_inputs.json`
- `experiments/h70_bc_predictive_power/hidden_answers.json`
- `experiments/h70_bc_predictive_power/predict_blind.py`
- `experiments/h70_bc_predictive_power/predictions.json`
- `experiments/h70_bc_predictive_power/score_independent.py`
- `experiments/h70_bc_predictive_power/scoring_results.json`
- `experiments/h70_bc_predictive_power/REPORT.md`
