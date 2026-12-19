# Frozen Specification: Exact Marginalization Over Missing Running-Key Letters (`gap_model`)

- **Status**: FROZEN BEFORE `POWER_EVAL` AND REAL-K4 EVALUATION
- **Workspace Scope**: `experiments/running_key_followup/gap_model/` only (`<= 2` threads)
- **K4 Treatment**: Real K4 is evaluated **once** strictly after protocol freeze and treated as **previously seen** (exploratory/confirmatory audit under a predeclared procedure, not newly blind).

---

## 1. Strictly Disjoint Book-Level Corpus Splits

All corpora come from the verified 16-book Project Gutenberg manifest (`solver/corpus_manifest.json`, zero K1–K4/Carter overlap), partitioned strictly by **author and work**:
1. **`TRAIN_EN`** (6 books, 3,891,197 chars): Fit smooth, strictly normalized stationary **Order-1** (26 states) and **Order-2** (676 states) Markov chains ONLY.
2. **`POWER_CAL`** (first 3 books of `POWER_EN`: Shelley *Frankenstein*, Stevenson *Treasure Island*, Wells *War of the Worlds*, 889,235 chars): Simulation-only calibration of route likelihood centering ($\mu_0(r)$) and LOO threshold verification.
3. **`POWER_EVAL`** (last 3 books of `POWER_EN`: Brontë *Jane Eyre*, Conrad *Heart of Darkness*, Thoreau *Walden*, 1,434,222 chars): Strictly held-out out-of-sample evaluation of paired power difference $\Delta\text{Power} = \text{Power}(\text{marginal}) - \text{Power}(\text{reset})$ and held-out marginal plaintext prediction.
4. **`CONFIRM_EN_UNLIKE`** (4 nonfiction books, 3,395,685 chars): Reserved for independent cross-genre confirmation if real K4 survives the frozen global test.

---

## 2. Exact Finite-State Source & Identical Fragment-Reset Baseline

- **Order-1 Stationary Markov Chain**: $\alpha_1=0.5, \lambda_2=1.0$, exact stationary $\pi^T T = \pi^T$, exact $g$-step matrix powers $T^g$.
- **Order-2 Stationary Markov Chain**: $\alpha_1=0.5, \lambda_2=1.0, \lambda_3=2.0$, exact stationary $\mu^T M = \mu^T$ ($676$ states), exact $g$-step block powers $M^g$ up to mixing tolerance $\|M^g - \mathbf{1}\mu^T\|_\infty < 10^{-12}$.
- **Identical Fragment-Reset Baseline**: Uses the **exact same** $(T, \pi)$ (Order-1) or $(P_3, \mu, \pi)$ (Order-2) and topology, resetting to stationary $\pi$ whenever gap $g > 1$ (proven identical to marginalization on any contiguous run to $< 10^{-12}$).
- **Oracle Verification**: Exhaustive brute-force marginalization over all $4^8 = 65{,}536$ strings verified to $< 10^{-14}$ in [oracle_verification.json](oracle_verification.json).

---

## 3. Scoring, Model Selection, Holdout Conditional Score, and Marginal Prediction

- **Model Selection (Locked on `BERLINCLOCK` Alone)**:
  - For each model $m = (\text{route } r, \text{alpha}, \text{mode})$, score $S_{\text{rank}}(m) = \log_2 P(O_{\text{BC}}(m)) - c(r)$, where $c(r) = 0$ (raw) or $c(r) = \mu_0(r) = \mathbb{E}_{K \sim U}[\log_2 P(O_{\text{BC}}(r))]$ (route-centered, decided strictly from `POWER_CAL` simulations before seeing `POWER_EVAL` or K4).
  - Select $m^* = \arg\max_{m \in \mathcal{M}} S_{\text{rank}}(m)$ using **ONLY `BERLINCLOCK`**.
- **Conditional Holdout Score**:
  $$S_{\text{holdout}}(m^*) = \log_2 P(O_{\text{BC}}(m^*) \cup O_{\text{ENE}}(m^*)) - \log_2 P(O_{\text{BC}}(m^*))$$
  computed in true ascending key-index order, counting any overlapping key index at most once.
- **Held-Out Plaintext Letter Prediction (ZERO Holdout Plaintext Input)**:
  - Using ONLY $O_{\text{BC}}(m^*)$ and held-out ciphertext $C[c_{\text{pos}}[p]]$ for $p \in \text{ENE}$, compute exact single-letter key posterior $P(K_t \mid O_{\text{BC}})$ and map bijectively to $P(P_p \mid O_{\text{BC}}, C_p)$.
  - Output marginal log-loss (bits/char), marginal top-1 accuracy, and selective coverage/accuracy at $\tau \in \{0.15, 0.25, 0.40, 0.50\}$.
  - Explicitly distinguish: (a) conditional joint holdout scoring $\log_2 P(O_{\text{ENE}} \mid O_{\text{BC}})$, (b) per-letter marginals $P(P_p \mid O_{\text{BC}}, C_p)$, and (c) exact plaintext recovery.

---

## 4. Predeclared Model Families & Calibration

1. **Primary Route Family (`physical_k3_92`, 92 maps × 8 = 736 models)**:
   - Exact 92 unique maps from `experiments/carter_rk_routes/routes.py` (`RTT = 48` maps / 384 models; `TTR = 44` maps / 352 models) × `{STD, KRY} × {vig, beau, var, neg_beau}`.
   - Stratified by `order` (`RTT` vs `TTR`), `frac_adj_bc` (`adj_zero`, `adj_partial`, `adj_high`), and `gap_stratum` (`short_gaps_2_3` vs `no_short_gaps`).
2. **Sculpture-Grounded Manual Sparse Family (`manual_sculpture_sparse`, 32 unique non-duplicate maps × 8 = 256 models)**:
   - Physical `4/31/31/31` anti-diagonal, main-diagonal, and left-aligned columnar/snake readings (`0` duplicates against `carter_rk_routes` and `H46`). Tested on K4 ONLY after synthetic power demonstration.
3. **Exact Null Calibration (Whole Model-Selection Procedure)**:
   - Separate threshold-calibration shuffle set (`N_CAL_SHUF = 500`) and held-out evaluation shuffle set (`N_EVAL_SHUF = 500`), PLUS leave-one-out (LOO) FPR check on `N_CAL_SHUF` so thresholds are NEVER evaluated in-sample.
   - Paired power difference $\Delta\text{TPR} = \text{TPR}(\text{marginal}) - \text{TPR}(\text{reset})$ evaluated on identical `POWER_EVAL` instances with McNemar exact two-sided $p$-value and paired AUC difference.
4. **Extra-Crib Power Curves (Synthetic Only)**:
   - Quantify detection power on `TTR` (`352` models) as extra crib letters $k_{\text{extra}} \in \{0, 4, 8, 12, 16, 24, 36\}$ are added, comparing **contiguous** vs **scattered** extra clues.
