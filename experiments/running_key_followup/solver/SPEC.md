# Frozen Specification: Book-Free English Running-Key Identifiability & K4 Evaluation

- **Status**: FROZEN BEFORE REAL-K4 EVALUATION
- **Workspace Scope**: `experiments/running_key_followup/solver/` only (no registry or unrelated edits)
- **Compute Cap**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`)
- **Fixed Seeds**:
  - `SEED_POWER_IDENT = 2026120701` (disjoint planted English passages for identity power benchmark)
  - `SEED_CTRL_IDENT = 2026120702` (negative controls for identity family)
  - `SEED_POWER_EXT_A = 2026120703` (new disjoint planted passages for Extension A: fixed tableau offsets)
  - `SEED_CTRL_EXT_A = 2026120704` (negative controls for Extension A)
  - `SEED_POWER_EXT_B = 2026120705` (new disjoint planted passages for Extension B: physical/K3 routes)
  - `SEED_CTRL_EXT_B = 2026120706` (negative controls for Extension B)

---

## 1. Overlap Audit with Prior Repository Work

| Prior Experiment | Scope Covered | Overlap / Reuse | Methodological Gap Closed Here |
|---|---|---|---|
| `H14` (`h14_running_key_quagmire4.py`) | Quagmire IV keyed alphabets (645k configs) + small 1.1k-char Carter excerpt | Do not repeat fixed excerpts | Used coarse monogram + fixed 42-bigram/40-trigram list on combined 24 chars; no train/holdout split, no corpus-trained LM, no power bounds |
| `H28` (`h28_running_key_transposition.py`) | Fixed 12k-char historical excerpts × 12,340 transpositions | Book-dependent; do not repeat | Not book-free |
| `H46` (`h46_bookfree_rk_trans.py`) | Book-free RK × 12,340 transpositions (148k configs) | Do not repeat massive columnar sweep | Used hardcoded top-100 Norvig bigrams/trigrams; calibrated on K2/K3/Carter; scored combined 24 chars without `BERLINCLOCK`→`EASTNORTHEAST` holdout; no adjacency-structured controls or power curves |
| `H51` (`h51_quag4_rk_trans_tableau.py`) | Book-free RK × 225 Quagmire III/IV × 2,307 transpositions | Do not repeat | Same hardcoded top-N heuristic, combined 24-char scoring, no holdout split or adjacency controls |
| `H95` (`h95_sculpture_self_keying.py`) | K1–K3 self-keying (fixed sculpture text) | Fixed-source; do not repeat | Not unknown-book English running key |
| `carter_volume_rk` / `carter_rk_routes` / `pd_corpus_rk` | Fixed-book scans (Carter Vol. I 261k chars, 98 PG books 52.6M chars) + 552 physical/K3 route models | **Reuse** proven 92 unique route maps from `experiments/carter_rk_routes/routes.py` and `k4.ciphers`; **never** repeat fixed Carter-window scans | Book-specific scans can fail if the source book is absent while the running-key family remains untested |
| `german_and_books_rk` (Part 1) | Corpus-trained 2nd-order Markov LM (mostly DE/FR/LA + 2-book EN ref) | Closest book-free precursor | Combined 24-char scoring (no `BERLINCLOCK`→`EASTNORTHEAST` split); only 100 K4 shuffles (no adjacency-structured controls); no power curves on 11 vs 13 vs 24 chars; no K1/K2 baseline; no abstention-quantified prediction |

---

## 2. Disjoint English Corpora (Zero Kryptos/Carter Contamination)

All corpora are public-domain Project Gutenberg texts cached outside git (`%LOCALAPPDATA%/Temp/running_key_followup_corpus`) and strictly disjoint by author and work:
1. **`TRAIN_EN`** (6 works, ~3.4M A–Z chars): Austen, Dickens, Melville, Darwin, Doyle, Twain. Used **exclusively** to fit the primary character LM.
2. **`POWER_EN`** (6 unseen authors/works, ~1.9M A–Z chars): Shelley, Stevenson, Wells, Brontë, Conrad, Thoreau. Used **exclusively** for planted running-key power benchmarks and reversed/shifted English controls.
3. **`CONFIRM_EN_UNLIKE`** (4 unlike nonfiction/political/economic/philosophical works, ~3.5M A–Z chars): Federalist Papers, Adam Smith, J. S. Mill, T. H. Huxley. Reserved for cross-genre power robustness and independent confirmation if any real-K4 result survives the frozen global test.

No K4 ciphertext, guessed K4 plaintext, K1–K3 text, or Carter text is used in training or calibration.

---

## 3. Model Families

### Primary Identity Family (`M_ident`, 8 models)
- Alphabets: `STD` (`ABCDEFGHIJKLMNOPQRSTUVWXYZ`), `KRY` (`KRYPTOSABCDEFGHIJLMNQUVWXZ`).
- Signed linear conventions in $\mathbb{Z}_{26}$ ($\delta = 0$):
  - `vig`: $C \equiv P + K \implies K \equiv C - P$
  - `beau`: $C \equiv K - P \implies K \equiv C + P$
  - `var`: $C \equiv P - K \implies K \equiv P - C$
  - `neg_beau`: $C \equiv -P - K \implies K \equiv -C - P$

### Predeclared Extension A (`M_offset`, 208 models; independently motivated by tableau indicator alignment)
- Fixed tableau offsets $\delta \in \{0,\dots,25\} \times \{\text{STD}, \text{KRY}\} \times \{\text{vig}, \text{beau}, \text{var}, \text{neg\_beau}\}$.

### Predeclared Extension B (`M_routes`, 736 models; independently motivated by K4's physical 4/31/31/31 panel & K3's route)
- All **92 unique `(c_pos, k_pos)` maps** from `experiments/carter_rk_routes/routes.py` (`24` unique physical/K3 routes × `2` relative orders `rk_then_trans` / `trans_then_rk` × `2` key orientations `fwd` / `rev`, deduplicated) $\times \{\text{STD}, \text{KRY}\} \times \{\text{vig}, \text{beau}, \text{var}, \text{neg\_beau}\}$.
- Non-contiguous key positions under `trans_then_rk` are sorted by running-key index $k_{\text{pos}}$ and decomposed into maximal contiguous runs so that only genuinely adjacent running-key characters use higher-order context.

---

## 4. Frozen Scoring, Ranking, Verification, and Abstention Protocol

1. **Primary Language Model**: Hierarchical Dirichlet-interpolated 4-gram character LM (`CharNGramLM`, $\alpha_1=0.5, \lambda_2=1.0, \lambda_3=2.0, \lambda_4=4.0$) fit on `TRAIN_EN`.
2. **Primary Metric**: Average log-likelihood ratio vs uniform in **bits/char**:
   $$\text{LLR}_4(k) = \frac{1}{L}\sum_{t=1}^{L} \left(\log_2 P_{\text{LM}}(k_t \mid k_{\max(1,t-3):t-1}) + \log_2 26\right)$$
   (Uniform random $= 0.0$ bits/char; English prose $\approx +2.1$ to $+2.5$ bits/char. Also report raw cross-entropy $H_4 = \log_2 26 - \text{LLR}_4$ in bits/char and nats/char.)
3. **Strict Two-Stage Evaluation (Zero Holdout Peeking)**:
   - **Rank ONLY on `BERLINCLOCK`** (0-based `63..73`, len 11): select $m^* = \arg\max_{m \in \mathcal{M}} \text{LLR}_4(K_{\text{BC}}(m))$.
   - **Verify ONLY $m^*$ on `EASTNORTHEAST`** (0-based `21..33`, len 13), including its two `EAST` slices (`21..24` and `30..33`) and their lag-9 key difference vector $\Delta_9 = (K[30..33] - K[21..24]) \bmod 26$.
4. **Plaintext Prediction & Abstention Accounting**:
   - **Cross-segment (`BERLINCLOCK` $\to$ `EASTNORTHEAST`)**: Under an unknown running text with a 30-character gap, no language likelihood provides an exact letter prediction $\implies$ **100% abstention (13/13 abstained)**; explicitly logged as abstained rather than forced guesses.
   - **Conditional intra-segment (`EAST` #1 $\to$ `NORTHEAST`, 9 steps; `EASTNORTH` $\to$ `EAST` #2, 4 steps)**: Causal next-character posterior $P(P_t \mid K_{21:t-1}, C_t)$ evaluated with selective abstention thresholds $\tau \in \{0.20, 0.35, 0.50\}$, reporting abstention rate, selective accuracy, top-1/top-5 hit rate, and log-loss (bits/char).
5. **Control Families (Calibration & Multiplicity Control)**:
   - `ctrl_k4_shuffle`: Same-count permutations of `K4_CIPHERTEXT` (primary multiplicity calibration).
   - `ctrl_unif_key`: Uniform i.i.d. A–Z key encrypting K4 cribs.
   - `ctrl_en_unigram_iid`: English unigram i.i.d. key (same letter frequencies, zero adjacency structure).
   - `ctrl_en_reversed`: Reversed real English passages from `POWER_EN` (exact English unigrams, IoC, and strong adjacency structure, wrong direction).
   - `ctrl_en_caesar_shift`: Random non-zero Caesar-shifted ($\delta \in 1..25$) real English passages from `POWER_EN` (exact English entropy/IoC/mutual-information adjacency structure, wrong alignment).
   - `ctrl_periodic_kw`: Repeating 7–12 letter English dictionary keywords from `data/enable1_4_16.txt` (periodic non-running-key structure like K1/K2).
6. **Global Survival & Confirmation Rule**:
   - Empirical one-sided $p$-values $p = (1 + \#\{\text{ctrl} \ge \text{obs}\}) / (N_{\text{ctrl}} + 1)$ computed over the **entire family search** for both $T_{\text{rank}} = \max_m \text{LLR}_4(K_{\text{BC}}(m))$ and $T_{\text{holdout}} = \text{LLR}_4(K_{\text{ENE}}(m^*))$.
   - Survival requires **both** $p(T_{\text{rank}}) \le 0.01$ and $p(T_{\text{holdout}}) \le 0.01$ against `ctrl_k4_shuffle` (and separation from adjacency controls).
   - If survived, trigger independent confirmation using a separate LM implementation trained on `CONFIRM_EN_UNLIKE` before any interpretation.
7. **K1/K2 Non-Running-Key Comparison**:
   - Apply the exact same frozen identity pipeline to real K1 (63 chars; adapted non-overlapping 11+13 windows since len $< 74$) and real K2 (369 chars; both K4's exact offsets `21..33` / `63..73` and sliding 11+13 windows), documenting periodic-key (`PALIMPSEST`, `ABSCISSA`) limitations.
