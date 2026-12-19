# Preregistered Specification: Predict-Before-Reveal Control for Exact Two-Periodic-Substitution Graph (`experiments/h70_bc_predictive_power`)

**Status:** FROZEN BEFORE DATA GENERATION OR PREDICTION  
**Compute:** Strictly $\le 1$ core (single-process, `OMP/OPENBLAS/MKL_NUM_THREADS=1`), budget $\le 40$ min.

---

## 1. Strict Predict-Before-Reveal Isolation Architecture

To guarantee zero leakage from corpus, true parameters, or hidden positions `21..33`:
1. **`generate_dataset.py`** (frozen seed `20261207`):
   - Builds an explicitly deduplicated neutral English 97-letter corpus from:
     - 20 distinct 97-char neutral passages (`experiments/blind_mode9/generate_blind_mode9.py`), plus
     - Non-overlapping and stride-deduplicated 97-char windows from K2 and K3 public plaintexts (`k4/k123.py`, stripped to `A..Z`, explicitly deduplicated on both full 97-char strings and 13-char `21..33` substrings so no hidden target repeats across strata).
   - Generates **3 period strata** (`40` planted cases + `40` matched fixed-composition shuffled-CT controls per stratum = `240` synthetic cases, strictly $\le 80$ per stratum) plus **1 K4 case** (`K4_CIPHERTEXT` with only `BERLINCLOCK` at `63..73` exposed):
     - **Stratum S1 (`short`, strong positive control):** `p1, p2 ∈ {2, 3, 4}` (BC has 11 edges on $\le 8$ vertices $\implies \ge 4$ cycles).
     - **Stratum S2 (`medium`, transitional):** `p1, p2 ∈ {5, 6, 7}` (11 edges on $10..14$ vertices).
     - **Stratum S3 (`long`, disconnected/underdetermined):** `p1, p2 ∈ {8, 9, 10, 11, 12}` (11 edges on $16..24$ vertices).
   - Writes **`public_inputs.json`** containing ONLY `{case_id, ciphertext, bc_start: 63, bc_text}` (zero plaintext, zero corpus, zero true parameters, zero `21..33` letters) and **`hidden_answers.json`** (never read by the predictor).
2. **`predict_blind.py`** (strictly isolated, `<= 1` core):
   - Reads ONLY `public_inputs.json`; has zero imports of `k4.k123`, `blind_mode9`, `CRIB_CHARS`, or `hidden_answers.json`.
   - Evaluates all `968` canonical H70 settings (`8` canonical non-commuting modes `STD <-> KRY x {Vig, Beau}^2` $\times$ `121` period pairs `p1, p2 in 2..12`) using ONLY the 11 letters at `63..73`.
   - For each BC-feasible setting, computes exact bipartite connected components, exact per-component permitted root sets $R_k \subseteq \{0..25\}$, free-variable count $F$, and **exact root-domain entropy** in bits:
     $$H_{\text{root}} = F \log_2(26) + \sum_k \log_2(|R_k|) = \log_2(\#\text{BC solutions}).$$
   - **Deterministic Pre-Registered BC-Only Ranking Rule:**
     - Rank all BC-feasible settings ascending by `(round(H_root, 9), p1 + p2, cfg_idx, p1, p2)` (minimum root-domain entropy / maximum BC constraint tightness first; ties broken by smallest $p_1 + p_2$, then deterministic index).
     - Select the #1 ranked setting $s^* = (\text{cfg}^*, p_1^*, p_2^*)$.
   - **Exact Consistent Marginals for ENE (`21..33`) & Predict-vs-Abstain Rule:**
     - Under $s^*$, compute the exact marginal distribution $q_i(c) = P(P_i = c \mid \text{BC}, s^*)$ over all permitted BC key assignments for each $i \in [21..33]$:
       - If either $u = i \bmod p_1^*$ or $v = i \bmod p_2^*$ is a free (degree-0 in BC) vertex: $q_i$ is uniform ($1/26$ on all 26 letters) $\implies$ **ABSTAIN**.
       - If $u, v$ share a BC component $C_k$: $q_i$ is exact empirical frequency of $\text{dec}_1(\text{dec}_2(C_i, y_v(r)), x_u(r))$ over $r \in R_k$.
       - If $u \in C_{k_1}, v \in C_{k_2}$ ($k_1 \neq k_2$): $q_i$ is exact empirical frequency over $(r_1, r_2) \in R_{k_1} \times R_{k_2}$.
     - **Predict** on position $i$ iff $q_i$ is non-uniform (support $|S_i| < 26$ or $\max_c q_i(c) > 1/26$); otherwise **ABSTAIN**.
   - Writes **`predictions.json`** before reveal.
3. **`score_independent.py`** (independent scoring check):
   - Verifies SHA-256 integrity of `public_inputs.json` and `predictions.json` and scores all 240 synthetic cases (by stratum $\times$ planted/shuffled) plus K4 on:
     - **Coverage:** fraction of 13 hidden positions predicted (non-abstain) and fraction with singleton support ($|S_i| = 1$).
     - **Accuracy:** top-1 argmax accuracy on predicted positions and on singleton positions; overall unconditional accuracy (`correct / 13`).
     - **Calibrated Log-Rank Gain vs. Uniform (bits):** $\log_2(26 / \text{rank}(P_i^{\text{true}}))$ where $\text{rank} \in [1, 26]$ is the exact tie-averaged 1-based rank of $P_i^{\text{true}}$ under $q_i$ (`0.0` bits for abstention/uniform, `+4.7004` bits for exact singleton hit).
     - **Support Membership & Exact Contradiction Rate:** fraction of predicted positions where $q_i(P_i^{\text{true}}) > 0$ vs. $q_i(P_i^{\text{true}}) = 0$.
     - **True-Setting Recovery Rate:** fraction of planted cases where $s^*$ matches the planted `(cfg, p1, p2)`.
