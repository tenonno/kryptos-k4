# Frozen Protocol — Table Neighborhood Exact-Likelihood Mixture & Full-97 Two-Text Upgrade (`table_neighborhood`)

**Date Frozen**: 2026-12-07 (prior to any real K4 scoring in this directory)  
**Directory**: `experiments/running_key_followup/table_neighborhood/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).

---

## 1. Exact Definition of Fixed Table Departure & Neighborhood Prior

- **Global Table Swap Definition**:
  - Let $C$ be a canonical 26-letter mixed alphabet (`'A'` at index 0).
  - For each cyclic adjacent index $s \in \{0, \dots, 25\}$, $C^{(s)}$ swaps entries $C[s]$ and $C[(s+1) \bmod 26]$ and re-canonicalizes `'A'` to index 0.
  - The resulting fixed table $C^{(s)}$ applies **globally** across all 97 positions to plaintext, key, and ciphertext ranks (`same_alpha` K1/K2 Quagmire III analogue), with uniform indicator offset $\delta \in \{0..25\}$ and 3 modes (`vigenere`, `beaufort`, `variant`).
  - *Note*: This models a single fixed table transcription/construction variant, **not** a per-character correction and **not** evidence that the Kryptos sculpture contains an error.
- **Exact Mixture Prior Over Centers & Edits**:
  - Uniform prior $1/M$ over the $M$ frozen canonical centers.
  - Given center $C_m$: $P(\text{clean} \mid C_m) = 0.50$, and $P(\text{swap } s \mid C_m) = 0.50 / 26$ for each $s \in 0..25$.
  - **Cyclic Quotient & Alias Accumulation**: Deduplicate identical canonical tables across $\bigcup_{m=1}^M \mathcal{N}(C_m)$, accumulating exact generative prior mass $\pi(T)$ for any table reachable from multiple centers/edits. Record `raw_tables = 27*M`, `unique_canon_tables`, duplicate count, and effective center prior mass.
- **Frozen Center Families (Independently Fixed, Zero K4/EAST Leakage)**:
  1. `kryptos_center` ($M = 1$: historical `KRYPTOS` alphabet → `27` tables, `2,106` hypotheses).
  2. `sculpture_centers` ($M = 61$ unique canonical sculpture/K1–K3 centers → `1,647` raw tables).
  3. `dict_200_centers` (secondary power challenge: $M = 200$ disjoint generic `enable1` centers → `5,400` raw tables), paired against a **same-size unrelated negative dictionary** (`unrelated_5400`, identical hypothesis budget).

---

## 2. Independent Verification Before Benchmark

1. **5-Letter Toy All-Permutation Enumerator (`A..E`, $5! = 120$)**:
   - Independently verify roundtrip encryption/decryption, exact posterior normalization ($\sum w(h \mid \text{BC}) = 1$), and exact marginal likelihood against complete brute-force enumeration.
   - Explicitly demonstrate that swapping an adjacent pair containing a letter **unused in `BERLINCLOCK`** still alters the implied BC keystream via rank/inverse-index shift.
2. **Historical `KRYPTOS` Positive Plaintext Control**:
   - Encrypt a disjoint held-out English prose passage using `KRYPTOS` (clean and 1-swap) and verify exact recovery.

---

## 3. Stage 1: Matched Paired Benchmark & Single K4 Application

- **Paired Design (Truly Disjoint Natural English PT [Wells/Stevenson] & Running Key [Smith/Buchan], 4 Eval Authors × 15 = 60 Pairs)**:
  - For each of the 60 pairs, use the **exact same PT/key passages and exact same center** across 5 conditions:
    1. `clean` (0 swaps)
    2. `one_swap_freq` (1 adjacent swap of high-frequency English letters)
    3. `one_swap_rare` (1 adjacent swap of rare English letters `J,Q,X,Z,K,V`)
    4. `misspecified_moved` (1 entry moved by distance 3 — outside the adjacent-swap model)
    5. `unrelated_unseen_center` (genuinely unrelated center outside the catalog)
- **3 Frozen Selection-Free Models Compared at Matched Nulls (200 Full-`C` Shuffles + 50 Periodic + 50 Autokey)**:
  1. `parent_only` ($M$ centers only)
  2. `edit_marginalized_neighborhood` (all $27M$ deduplicated tables with exact edit prior)
  3. `same_size_unrelated_dict` (same number of unrelated canonical tables)
- **Separated Metrics (with 95% Wilson CI & Per-Author Range)**:
  - BC-only held-out ENE plaintext cross-entropy (`bits/letter` vs uniform `4.7004`).
  - BC-only key-language holdout (`BayesMix` at 1% shuffle FPR).
  - Parent recovery rate, exact edit recovery rate, posterior entropy $H(w \mid \text{BC})$, and 95% credible-set coverage.
- **Single K4 Application**: Executed ONLY if benchmark demonstrates substantial recovered power on `one_swap` (`kryptos_center`, `sculpture_centers`, `dict_200_centers` with 200 matched shuffles).

---

## 4. Stage 2: Exact 26-State Full-97 Two-Text Order-1 HMM Reranking

- **Principled Information Upgrade**: For any fixed `(table, mode, delta)`, observing $C_i$ uniquely determines $k_i$ from $p_i$, so the joint two-text order-1 HMM over ALL 97 characters has **exact state space size 26** per position!
- **Exact Forward-Backward Computation** (zero approximation):
  - Condition strictly on $C_{0..96}$ and `BERLINCLOCK` (`63..73`), leaving `EASTNORTHEAST` (`21..33`) **completely untouched**.
  - Compute exact full-97 marginal log-likelihood $\log P(C_{0..96}, \text{BC} \mid h)$ and exact per-letter ENE posterior predictive distribution $q_j(p_j \mid C_{0..96}, \text{BC})$!
- **Nested Evaluation**: Rerank top-$K$ (`K = 100`) BC-screened neighborhood candidates (recording exact screening-miss rate vs exact full-97 gain, runtime, and replaying the **entire** 2-stage pipeline identically on 50 matched K4 shuffles + 40 unseen paired positives + real K4!).
