# Frozen Specification: Comparability Audit & Matched Actual-Crib Hard-4 Benchmark (`comparability_audit`)

- **Status**: FROZEN BEFORE MATCHED K4 EVALUATION
- **Workspace Scope**: `experiments/running_key_followup/comparability_audit/` only (`<= 2` threads; zero edits to prior directories)

---

## 1. Explicitly Identified Comparability Confounders in Prior `sparse_routes` vs `route_resolution`

1. **Selection-Space Difference**: `sparse_routes` searched `M = 288` wide models; `route_resolution` searched `M = 32` Hard-4 models.
2. **Crib Realization Mismatch**: In `route_resolution/stage2_hard4_blind_power.py`, the 80 positives used **natural sampled English substrings** at `21..33` and `63..73`, whereas the 40 K4 shuffles used the **official public phrases** (`EASTNORTHEAST`, `BERLINCLOCK`).
3. **Budget Mismatch (K4 vs Negatives)**: In `route_resolution/stage3_hard4_k4_ais_audit.py`, real K4 was scored at `Np=512, K=32, R=6`, whereas the 40 Stage 2 shuffles used for empirical p-values were scored at `Np=192, K=20, R=2`.

---

## 2. Stage 1 — Exact Reconstruction & 2×2 Factorized Audit of Original `0/8` Hard-4 Positives

- Deterministically reconstruct the **exact 8 original Hard-4 positives** (`SEED_WIDE_POS = 2026120794`) and **exact paired shuffles** (`SEED_WIDE_CAL = 2026120795`, `SEED_WIDE_EVAL = 2026120796`) from `sparse_routes/stage2_wide_smc_benchmark.py`, asserting exact reproduction of `sparse_routes/stage2_wide_checkpoints.jsonl`.
- Evaluate all 8 positives + paired shuffles under identical `M = 32` selection across a 2×2 design separating **estimator** from **budget**:
  - `SMC_low` (`Np=256, R=2`, original `sparse_routes` budget)
  - `SMC_high` (`Np=1024, R=4`, 8× SMC budget)
  - `AIS_low` (`Np=192, K=20, R=2`, `route_resolution` Stage 2 budget)
  - `AIS_high` (`Np=384, K=32, R=4`, high AIS budget)

---

## 3. Stage 2 — Strictly Matched Actual-Crib Benchmark (Identical Phrases, Conditioning, and Budget)

- **Identical Official Phrases**: Insert `EASTNORTHEAST` (`21..33`) and `BERLINCLOCK` (`63..73`) identically into EVERY positive plaintext, EVERY periodic-key decoy plaintext, EVERY fixed-composition K4 shuffle evaluation, AND real K4.
- **Identical Estimator & Budget**: Tempered-AIS (`Np = 192, K = 20, n_sweeps = 1, R = 2`) across ALL 32 Hard-4 models for positives, shuffles, periodic controls, AND real K4 (zero budget mismatch!).
- **Balanced Sample**:
  - `N_POS = 32` unseen cross-author planted positives (`8` per each of the 4 hard maps, spanning `POWER_EN` & `CONFIRM_EN_UNLIKE`).
  - `N_SHUF = 32` fixed-composition K4 shuffles (`16` cal + `16` eval + LOO).
  - `N_PERIODIC = 24` repeating 8-char English keyword controls (`6` per hard map) encrypted under the exact same 4 hard maps with identical official phrases.
  - Real K4 evaluated under the **identical** `Np = 192, K = 20, R = 2` protocol (treated as previously seen).
