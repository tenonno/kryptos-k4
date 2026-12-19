# Frozen Specification: Exact Two-English-Text Running-Key Inference (`two_text`)

- **Status**: FROZEN BEFORE REAL-K4 EVALUATION
- **Workspace Scope**: `experiments/running_key_followup/two_text/` only (`<= 2` threads; zero edits to prior directories or registry)
- **Prior Overlap Audit**: Outside `experiments/running_key_followup/` (where the audit worker separately owns self-key/primer comparison), no prior repository experiment (`H14`, `H28`, `H46`, `H51`, `H95`, `carter_volume_rk`, `carter_rk_routes`, `pd_corpus_rk`, `german_and_books_rk`) performs exact full-97-character two-English-text HMM/chain-DP inference over both plaintext and running key. (`h39_twotap_homophonic.py` used 1D forward-backward for a homophonic cipher, not two independent English texts.)

---

## 1. Exact Generative Models & Disjoint Corpora

- **Training Corpus (`TRAIN_EN`, 6 books, 3,891,197 chars)**: Fits smooth, strictly normalized stationary **Order-1** (26 states; $\alpha_1=0.5, \lambda_2=1.0$) and **Order-2** (676 states; $\alpha_1=0.5, \lambda_2=1.0, \lambda_3=2.0$) Markov chains used as independent priors for BOTH plaintext $P$ and running key $K$ (with exact time-reversed kernel $\tilde{T}_K$ / $\tilde{P}_{3,K}$ for `rev` keys).
- **Evaluation Corpora (Strictly Disjoint Authors/Works, Zero Shared Headers/Footers)**:
  - `POWER_EN` (6 books, 2,323,457 chars): Independent cross-author pairs $(P, K)$ for clean prose, planted-crib prose (`raw` vs `splice_reset` at `{21, 34, 63, 74}`), and author-cluster uncertainty intervals.
  - `CONFIRM_EN_UNLIKE` (4 nonfiction books, 3,395,685 chars): Cross-register holdout (political essays, economics, philosophy, science essays) and author-cluster intervals.

---

## 2. Predeclared Model Families & Graphical-Model Scope

1. **Direct Family (`M_direct`, 8 models)**: `{STD, KRY} × {vig, beau, var, neg_beau}`. Exact Order-1 (26 states) AND exact Order-2 (676 states, 26 outgoing transitions, zero beam pruning).
2. **Common-Adjacency Physical/K3 Routes (`M_rtt_routes`, 48 maps × 8 = 384 models)**: All 48 `rk_then_trans` maps from `experiments/carter_rk_routes/routes.py` (`24` unique physical `4/31/31/31` and K3-restricted routes × `fwd`/`rev` key). Both $P$ and $K$ share exact 1D chain adjacency along plaintext index $p = 0..96$, so 1D chain DP is **exact**.
3. **Non-Common-Adjacency Routes (`trans_then_rk`)**: Excluded from 1D chain DP because pairing $P_p$ with $K_{r(p)}$ creates high-treewidth loops; exact toy variable elimination (`A=3, N=6`, 2×3 columnar) demonstrates the mismatch error (`0.2659 bits`) rather than silently substituting a mismatched 1D chain.

---

## 3. Separated Metrics, Model Selection, and Survival Rule

- **Model Selection (Locked on `C` and `BC` ONLY — Zero Optimization on `ENE`)**:
  - Rank models strictly by `log2 P(C, BC)` (joint evidence of full 97-char ciphertext + `BERLINCLOCK`). Ties broken deterministically by model order.
- **Separated Outputs for Selected Model $m^*$**:
  1. **Ciphertext-only model evidence**: `log2 P(C)` (zero cribs)
  2. **Joint `BC` evidence**: `log2 P(C, BC)` and conditional `log2 P(BC | C) = log2 P(C, BC) - log2 P(C)`
  3. **Masked predictive holdout**: `log2 P(ENE | C, BC) = log2 P(C, BC, ENE) - log2 P(C, BC)`
  4. **Held-out single-letter marginals**: $P(P_t \mid C, \text{BC})$ for all 13 `ENE` positions AND specifically each `EAST` position (`21..24`, `30..33`), using full $C$ and `BC` ONLY
  5. **Exact Viterbi MAP sequence**: $\arg\max_{P: P_{\text{BC}}=\text{BC}} \log_2 P(P, K(C,P), C)$
- **Calibration & Paired Comparison**:
  - Calibrate whole-selection procedure against separate threshold (`N_CAL`) and evaluation (`N_EVAL`) `ctrl_k4_shuffle` sets (plus LOO FPR), as well as `ctrl_periodic_kw`, `ctrl_fixed_comp_en`, and `ctrl_en_reversed_rk`.
  - Paired comparison against the original **key-only Order-2 detector** on the exact same instances.
  - Global survival rule: `p(log2 P(C, BC)) <= 0.01` AND `p(log2 P(ENE | C, BC)) <= 0.01` against `ctrl_k4_shuffle`. Real K4 is treated as previously seen.
