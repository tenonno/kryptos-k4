# Frozen Specification: Inferential vs. Numerical Uncertainty in Wide `trans_then_rk` Routes (`route_resolution`)

- **Status**: FROZEN BEFORE ADDITIONAL K4 SCORES
- **Workspace Scope**: `experiments/running_key_followup/route_resolution/` only (`<= 2` threads; zero edits to prior directories)
- **Prior K4 Status**: Actual K4 prior scans are known; this is a repeated diagnostic and resolution analysis, NOT a new blind discovery. Previous p-values are NOT attached to any re-ranked or updated winners.

---

## 1. Frozen Target Sets & Compute Caps

1. **Stage 1 — Numerical Resolution & Cross-Estimator Audit (`30` K4 models)**:
   - All **25** models labeled `numerically_unresolved` in `sparse_routes/stage2_wide_smc_results.json` (`14` at `w_ub = 14..16`, `4` at `w_ub = 6..8`, `7` at `w_ub = 4..5`).
   - **5** predeclared resolved comparison rows (top-5 K4 wide models from `sparse_routes`).
   - **Two Independently Structured Estimators**:
     - **Tempered-AIS Chain-Bridge (`ais_estimator.py`)**: Exact FFBS plaintext-chain initialization ($\beta_0=0$) + power-law annealing ($\beta_k = (k/K)^{1.5}$, $K=32$) with systematic Gibbs sweeps and systematic resampling (`Np = 512, R = 6` independent seeds).
     - **Spatial Variable-by-Variable SMC (`smc_estimator.py`)**: MCS variable order + exact local-neighbor proposals + systematic resampling (`Np = 2048, R = 6` independent seeds).
   - **Resolution Criteria**: `mcse_log2_bits <= 1.0`, `min_ess >= 25.0`, AND `worst_max_weight_share <= 0.50` (catastrophic weight guard). Both `BC` and joint `BC+ENE` are estimated with propagated ratio SE $\sqrt{\text{MCSE}_{\text{BC}}^2 + \text{MCSE}_{\text{joint}}^2}$. No requirement that all 25 resolve.
   - Min-fill induced widths are explicitly labeled as constructive upper bounds, never claimed optimal.

2. **Stage 2 — Blind Matched Power on the 4 High-Width Hard Maps (`w_ub = 14..16`)**:
   - Predeclared 4 hard maps: `k3_plain_window/{first97,last97}/fwd|trans_then_rk|{fwd,rev}` (× 8 variants = 32 models).
   - **80** unseen cross-author planted positives (`20` per map: 12 from `POWER_EN` fiction/essay + 8 from `CONFIRM_EN_UNLIKE` nonfiction to separate genre mismatch & compute work-level CIs).
   - **40** matched K4 shuffles + **40** structured alternative ciphers (repeating 8-char English keyword encrypted under the same 4 hard maps).
   - **Three Regimes** (using Tempered-AIS `Np=256, K=24, R=3`, resumable JSONL checkpoints):
     1. Oracle-known `(route, alpha, mode)` (`M=1`, isolates intrinsic evidence).
     2. BC-only search over all 32 hard models (`M=32`, isolates selection penalty).
     3. Equal-prior Bayesian mixture $\log_2 \frac{1}{32}\sum_{m=1}^{32} P(C, \text{BC} \mid m)$ and predictive holdout log-loss `-log2 P(ENE | C, BC) / 13` with work-level CIs.
   - Also reports paired work-level sensitivity for the previous `sparse_routes` McNemar test (labeling McNemar conditional on independent units).

3. **Stage 3 — Synthetic-Only Additional Clue Placement on the 4 Hard Maps**:
   - Compares $k_{\text{extra}} \in \{0, 6, 12, 24\}$ extra known plaintext characters (contiguous vs scattered) under both **route-unknown (`M=32`)** and **route-known (`M=1`)** to separate plaintext-clue gain from route-knowledge gain.
