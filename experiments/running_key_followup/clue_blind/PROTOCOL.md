# Pre-Registered Protocol: Blinded Search Coverage vs Clue Information Gain & Model Misspecification (`clue_blind`)

- **Frozen Date**: 2026-12-07 (prior to any Phase 2 execution or label unsealing)
- **Thread Cap**: Strictly `<= 2` compute threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`).
- **K4 Policy**: **NO actual K4 ciphertext reruns** for clue-placement experiments. All experiments use strictly synthetic running-key ciphers and controls.

---

## 1. Separation of Research Questions

Prior `open_alphabet` Stage 1 (open-alphabet MCMC: `0/32` recovery) and Stage 2 (closed 40-table shortlist with true alphabet explicitly inserted: `71.9% -> 100%` top-1) answered **two fundamentally different questions**. This pre-registered study separates four distinct quantities:

1. **Search Coverage (Blinded Candidate Generation)**: When a candidate generator has **zero access** to the true alphabet, true keyword, true parent, or near-oracle, what is the exact / near-table ($d \le 2$) recall in the generated list $L_{\text{blind}}$ across extra clue budgets $k \in \{0, 4, 8, 12\}$ and compute budgets (`1x` vs `2x`)?
2. **Information Gain Conditional on Inclusion (Labeled Upper Comparison)**: On the paired oracle-injected list $L_{\text{oracle}} = L_{\text{blind}} \cup \{T_{\text{true}}\}$ constructed strictly inside the Evaluator on the **exact same frozen query positions**, how do four clue placement policies compare in posterior mass, top-1 identification, and untouched `ENE` predictive score?
3. **Calibration & Truthful Abstention When Absent**: When $T_{\text{true}} \notin L_{\text{blind}}$ (and on no-in-family null / periodic controls), what is the false-claim rate of naive argmax vs a predeclared null-calibrated abstention rule?
4. **Model Misspecification Independent of Search**: Using a held-out richer **Order-2 (trigram) + Word-Aware** two-text beam scorer trained strictly on disjoint training books, how often does the richer language model reverse an Order-1 wrong winner (`T_true` vs independently frozen false contenders from $L_{\text{blind}}$), and what is its null/periodic control effect?

---

## 2. Strict Blinding & Cryptographic Hash Audit Trail

The pipeline is physically separated into 4 phases:

1. **Phase 1 (`build_sealed_benchmark.py`)**:
   - Builds the synthetic cohort from held-out author clusters disjoint from all language-model training books, recording URLs, byte counts, and SHA-256 hashes in `corpus_manifest.json`.
   - Writes **`public_benchmark.json`** (only `case_id`, `author_cluster`, `ct`, `bc_crib`) and **`sealed_labels.json`** (`true_ca`, `true_mode`, `true_delta`, `family`, `ene_pt`, `full_pt`, `full_rk`).
2. **Phase 2 (`run_blind_pipeline.py`)**:
   - **NEVER opens `sealed_labels.json`**.
   - Queries extra plaintext letters strictly through `clue_oracle.py`, which enforces `pos not in ENE (21..33)`, `pos not in BC (63..73)`, and `total_queries <= 12`, logging every call to `clue_oracle_audit.jsonl`.
   - Generates $L_{\text{blind}}$ via blinded multi-restart parallel-tempering MCMC over the open prefix-alphabet space (no true alphabet, no true parent, no near-oracle).
   - Freezes and writes **`frozen_blind_outputs.json`** (candidate lists, posterior weights, queried positions, claimed IDs, abstention flags, and `13x26` untouched `ENE` prediction vectors) **before** Phase 3 runs.
   - Records SHA-256 hashes of `public_benchmark.json`, `sealed_labels.json`, `frozen_blind_outputs.json`, and `clue_oracle_audit.jsonl` in **`audit_hashes.json`**.
3. **Phase 3 (`evaluate_sealed.py`)**:
   - Verifies all SHA-256 hashes against `audit_hashes.json` and verifies `clue_oracle_audit.jsonl` contains zero queries in `ENE` or `BC`.
   - Opens `sealed_labels.json` ONLY after verification, computing both **Arm 1 (Resource-Matched Blind Arm, $L_{\text{blind}}$)** and **Arm 2 (Labeled Upper Comparison, $L_{\text{oracle}} = L_{\text{blind}} \cup \{T_{\text{true}}\}$)** separately.
4. **Phase 4 (`run_model_misspec_study.py`)**:
   - Evaluator-only comparison of `T_true` vs independently frozen top-3 Order-1 false contenders from $L_{\text{blind}}$ using held-out Order-2 and Order-2+Word-Aware two-text beam decoders, plus all 16 no-in-family null/periodic controls. Never feeds back into blind candidate selection.

---

## 3. Cohort Design (80 Cases, 8 Held-Out Author Clusters)

- **Training Corpus (strictly disjoint from evaluation)**: 6 Project Gutenberg books (`austen_pride`, `doyle_holmes`, `darwin_origin`, `melville_moby`, `poe_works1`, `federalist`).
- **Evaluation Corpus (8 held-out author clusters)**: Fresh Project Gutenberg books (or documented held-out local sources with SHA-256 provenance if mirror unavailable), with plaintext (PT) and running key (RK) always drawn from **distinct** author clusters.
- **80 Total Synthetic Cases** (10 per author cluster, >2× the original 32):
  - **64 In-Family Running-Key Cases** (8 per author cluster):
    - `32` **unlisted single keywords** (4/cluster, length 6–10, property-matched)
    - `16` **disjoint two-word phrase centers** (2/cluster, disjoint words)
    - `16` **alias / near-table variants** (2/cluster: 8 duplicate-letter keyword aliases + 8 distance-1/2 edits of unlisted keywords)
  - **16 No-In-Family Controls** (2 per author cluster):
    - `8` **null shuffled-CT controls** (preserving CT unigram distribution)
    - `8` **periodic Vigenère controls** (period 5–9, outside running-key family)

---

## 4. Clue Placement Policies (`k ∈ {0, 4, 8, 12}` Outside `BC` and `ENE`)

Allowed query set: `ALLOWED_QUERY_POS = [0..96] \ ([21..33] ∪ [63..73])` (73 positions).

1. **`contiguous`**: Leftward contiguous extension of `BC` (`62, 61, ..., 51`).
2. **`random`**: Uniform random permutation of `ALLOWED_QUERY_POS` (nested `0 -> 4 -> 8 -> 12`).
3. **`mi_table`** (Predeclared Table-Discrimination Policy): Sequentially selects the unrevealed allowed position $i$ maximizing expected **mutual information about the unknown table $T$** under the **blinded** candidate posterior $L_{\text{blind}}$:
   $$I(T; P_i \mid C, \text{obs}) = H\!\left(\sum_{h \in L_{\text{blind}}} w_h p_{h,i}\right) - \sum_{h \in L_{\text{blind}}} w_h H(p_{h,i})$$
   where $w_h = P(T=h \mid C, \text{obs})$ and $p_{h,i}(a) = P(P_i=a \mid T=h, C, \text{obs})$ from the exact 26-state Full-97 Two-Text Order-1 HMM.
4. **`neg_control`** (Independent-Data Negative Control): Uses the exact `mi_table` query sequence selected for an **independent case** `(case_idx + 1) % N` (independent CT, PT, RK, and author cluster), matching any positional bias of `mi_table` while carrying zero information about the current case's table.

---

## 5. Compute Matching, Replication, Abstention, and Statistical Inference

- **Primary Arm (`budget_1x`, 2 replicated seeds `seed_0`, `seed_1`)**: Identical MCMC budget per `(case, policy, k, seed)` (multi-restart parallel-tempering MCMC, `M = 40` top unique canonical candidates per run).
- **Compute Sensitivity Arm (`budget_2x`)**: 2× MCMC steps/restarts on a predeclared balanced 32-case subset (4 cases/author cluster) to separate compute scaling from clue-information gain.
- **Abstention Rule (Predeclared)**: Calibrate $\tau_{\text{null}}$ as the 95th percentile of `best_ll97_per_char` on an independent 16-case synthetic null calibration set (generated separately from the 80 benchmark cases). Claim top-1 table ONLY if `best_ll97_per_char > tau_null` AND `top1_posterior_mass >= 0.80`; otherwise **abstain**.
- **Cluster-Paired Statistical Inference**: All policy comparisons (`contiguous - random`, `mi_table - random`, `contiguous - neg_control`, `mi_table - neg_control`) use **author-cluster-paired bootstrap 95% CIs** (resampling the 8 author clusters with replacement, `B = 2,000`). If the cluster-paired 95% CI includes 0 or reverses across $k$, we explicitly report that the data do **not** support a universally optimal clue placement strategy.
