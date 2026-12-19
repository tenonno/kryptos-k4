# Frozen Specification: Nonlocal Two-Text Inference on `trans_then_rk` Sparse Routes (`sparse_routes`)

- **Status**: FROZEN BEFORE REAL-K4 EVALUATION
- **Workspace Scope**: `experiments/running_key_followup/sparse_routes/` only (`<= 2` threads, `< 1 GB` RAM, resumable JSONL checkpoints)
- **Catalog**: Exact 44 `trans_then_rk` maps from `experiments/carter_rk_routes/routes.py` (`22` distinct undirected topologies × `fwd`/`rev` key) × `8` variants (`{STD, KRY} × {vig, beau, var, neg_beau}`) = **352 models**. No route is chosen or optimized on `EASTNORTHEAST`.

---

## 1. Exact Complexity Stratification (`graph_complexity.json`)

Constructive induced-width upper bounds (min-fill / min-degree, NOT claimed as minimum treewidth without proof) across `no_crib`, `bc_clamped`, and `joint_clamped`:
1. **Exact VE Tier (`TTR_EXACT_W2`, 8 maps × 8 = 64 models)**:
   - `ragged_4_31x3/{row_lr_bt/fwd, row_lr_bt/inv, row_rl_tb/fwd, row_snake_tb/fwd}` × `{fwd, rev}` key.
   - `w <= 2` in ALL three regimes (max clique `26^3 = 17,576` floats = `0.13 MB`).
   - Solved 100% EXACTLY by `exact_ve.py` (verified to `3.55e-15` on toy `w=2/3` permutations and `2.27e-13` against `two_text_dp` on `N=97`).
2. **Residual Wide SMC Tier (`TTR_WIDE_SMC`, 36 maps × 8 = 288 models)**:
   - `w <= 4`: 14 maps (`90.65 MB` clique); `w <= 5`: 12 maps (`2.36 GB`); `w <= 6..8`: 6 maps; `w <= 14..16`: 4 maps.
   - Evaluated via strictly positive local-neighbor Sequential Monte Carlo (`smc_estimator.py`) with systematic resampling, independent repeats, empirical MCSE, and min-ESS tracking.
   - Forced-approximation validation on all 8 exact `w <= 2` maps (`Np=512, R=4`) yields median error `0.27 bits` (`MCSE 0.19–0.75 bits`, `min_ESS 50–93`, `8/8` resolved).
   - **Numerical Resolution Policy**: Any estimate with `MCSE > 1.5 bits` or `min_ESS < 25` is explicitly reported as `numerically_unresolved` and NEVER presented as an exclusion.

---

## 2. Disjoint Corpora, Balanced Benchmarks, and Paired Key-Only Comparison

- **LM Training**: Stationary Order-1 Markov chain fit ONLY on `TRAIN_EN` (6 books, 3,891,197 chars).
- **Synthetic Positives**: Independent cross-author `(PT, Key)` pairs from `POWER_EVAL` (Brontë, Conrad, Thoreau — zero overlap with `TRAIN_EN`), balanced across every route map (`TTR_EXACT_W2`: `N=160`, 20/map; `TTR_WIDE_SMC`: `N=72`, 2/map).
- **Matched Null Controls**: Separate threshold-calibration (`N_CAL`) and held-out evaluation (`N_EVAL`) K4 shuffle sets (+ LOO FPR), evaluated through the **entire model-selection procedure** (ranking strictly on `log2 P(C, BC)`, holdout on `log2 P(ENE | C, BC)`).
- **Paired Baseline**: Identical ciphertexts scored by the earlier `gap_model` key-only Order-1 and Order-2 exact marginalizers to establish whether full-97-char two-text structure measurably improves over the earlier `36.8%` `TTR` power.
- **Survival & Independent Check**: Global survival requires `p(log2 P(C, BC)) <= 0.01` AND `p(log2 P(ENE | C, BC)) <= 0.01` vs `ctrl_k4_shuffle` (on numerically resolved routes). Any early negative or positive triggers a same-input independent verification check (`Order-1 SMC` vs `exact_ve` on K4's exact `w<=2` top model, and higher-particle `Np=2048, R=8` independent re-run on K4's top wide candidates).
