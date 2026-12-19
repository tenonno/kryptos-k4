# Frozen Protocol — Source-Independent Tests for Extracted Running Keys (`token_prior`)

**Date Frozen**: 2026-12-07 (prior to any real K4 scoring in this directory)  
**Directory**: `experiments/running_key_followup/token_prior/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).  
**Core Question**: Can K4's running key be a sequence of **word-initial letters (`word_initial`)**, **word-final letters (`word_final`)**, or **word lengths (`word_len`)** extracted from an **unknown English book** under a small frozen hand-executable tableau family?

---

## 1. Author-Disjoint English Population Split (Zero Carter / CIA Leakage)

All raw texts are public-domain Project Gutenberg works cached strictly outside git in `%TEMP%/k4_token_prior_cache`. No Carter Vol. I or CIA text enters training or evaluation.

- **Training Split (6 authors, 6 genres — used ONLY to fit normalized order-0 and order-1 extraction distributions)**:
  1. Jane Austen, *Pride and Prejudice* (PG #1342, novel)
  2. Arthur Conan Doyle, *The Adventures of Sherlock Holmes* (PG #1661, detective fiction)
  3. Charles Darwin, *On the Origin of Species* (PG #1228, scientific prose)
  4. Herman Melville, *Moby-Dick* (PG #2701, maritime novel)
  5. Edgar Allan Poe, *Works Vol. 1* (PG #2147, mystery/tales)
  6. Hamilton, Madison & Jay, *The Federalist Papers* (PG #1404, political essays)
- **Held-Out Evaluation Split (4 completely disjoint authors, 4 genres — NEVER seen during training)**:
  7. G. Elliot Smith, *Tutankhamen and the Discovery of His Tomb* (PG #59783, archaeology)
  8. H. G. Wells, *The War of the Worlds* (PG #36, science fiction)
  9. Robert Louis Stevenson, *Treasure Island* (PG #120, adventure)
  10. John Buchan, *The Thirty-Nine Steps* (PG #558, espionage thriller)

### Documented Historical Token Normalizations (Evaluated on Unseen Held-Out Works)
- **`norm_default` (primary)**: Strip PG boilerplate, expand ligatures/diacritics to ASCII, rejoin line-break hyphens, strip internal apostrophes (`one's -> ones`), extract alphabetic tokens `[A-Za-z]+`, ignore pure numeric tokens.
- **`norm_split_apos_hyphen` (sensitivity 1)**: Split on apostrophes and hyphens (`left-hand -> left, hand`, `one's -> one, s`).
- **`norm_spell_digits` (sensitivity 2)**: Spell out Arabic integers (`0..9999`) as English words before tokenization (`1922 -> nineteen twenty two`).

---

## 2. Frozen Deduplicated Hand-Use Variant Set

### Letter-Valued Extracted Keys (`word_initial`, `word_final`)
- **Order-0 (unigram)**: **6 unique variants** = `{KRYPTOS, STD} × {vigenere, beaufort, variant}` (orientation-invariant).
- **Order-1 (bigram transition)**: **12 unique variants** = `{KRYPTOS, STD} × {vigenere, beaufort, variant} × {fwd, rev}` (directional bigrams).

### Length-Valued Extracted Keys (`word_len`, $L \in \{1..26\}$)
Explicitly distinguishes **direct additive integer shift mod 26** from **letter `A=1..Z=26` looked up in `KRYPTOS` keyed alphabet**, deduplicating `(STD, L-RANK) == (STD, L-ADD-0based)`:
- On `STD`:
  - `L-ADD-0based`: shift $= (L - 1) \bmod 26$ (identical to `A=1` rank in `STD`) × `{vig, beau, var}` = **3 variants**.
  - `L-ADD-1based`: shift $= L \bmod 26$ (`1-letter word shifts by 1`) × `{vig, beau, var}` = **3 variants**.
- On `KRYPTOS`:
  - `L-ADD-0based`: shift $= (L - 1) \bmod 26$ in `KRYPTOS` × `{vig, beau, var}` = **3 variants**.
  - `L-ADD-1based`: shift $= L \bmod 26$ in `KRYPTOS` × `{vig, beau, var}` = **3 variants**.
  - `L-RANK-KRY`: map length $L \in \{1..26\}$ to letter `chr(64+L)` (`1->A, ..., 26->Z`), then look up that letter's index in `KRYPTOS_ALPHABET` × `{vig, beau, var}` = **3 variants**.
- **Total unique `word_len` variants**: **15** (Order-0) / **30** (Order-1 with `fwd`/`rev`). Programmatically asserted to yield 15 distinct required-length vectors on K4 (zero duplicated offsets/signs).

---

## 3. Exact Structural Statistic & Conditional Likelihood Protocol

1. **Small-Alphabet Exact Oracle (`A, B, C, D`)**:
   - Before any K4 run, verify exact normalization ($\sum P(x)=1$, $\sum_{x'} P(x'|x)=1$) and exact order-0 / order-1 likelihood computation on a 4-letter alphabet against brute-force enumeration ($4^N$).
2. **Exact Structural Statistic for `word_len`**:
   - For each of the 15 unique `word_len` variants, compute the exact required word length $L_i \in \{1..26\}$ at every known crib position (`BERLINCLOCK` 11, `EASTNORTHEAST` 13, combined 24):
     - `max_len_bc`, `max_len_ene`, `max_len_24`, and the **minimum over all 15 variants (`min_max_word_len`)**, plus `count(L_i >= 15)` and `count(L_i >= 20)`.
   - Compare directly against the **empirical per-work word-length distributions** of the 4 held-out English works (exact fraction of real 11-word, 13-word, and 24-word windows reaching `min_max_word_len`), never arbitrary human cutoffs.
3. **Conditional Likelihood on `BERLINCLOCK` (11) & Separate `EASTNORTHEAST` (13)**:
   - Train smoothed, explicitly normalized order-0 ($P_0(c)$) and order-1 ($P_1(c_t \mid c_{t-1})$) models on the 6-author training split for `word_initial`, `word_final`, `word_len`, and `contiguous_english` (decoy).
   - Score `LL_BC` (nats/char on `BERLINCLOCK` 11) and `LL_ENE` (nats/char on `EASTNORTHEAST` 13) **strictly separately**.
   - **BC-only selection**: Freeze the top-1 variant selected strictly by `LL_BC`, then reveal its held-out `LL_ENE`.
   - **Post-freeze diagnostic ONLY**: Evaluate the two `EAST` blocks (`21..24`, `30..33`) ONLY after freezing, never for selection.
4. **Power, Cross-Rule Decoys, Negative Controls, & Cluster Uncertainty**:
   - **Positive Power & Family ID**: 4 held-out authors × 100 disjoint 97-word windows = 400 positive trials per family (`word_initial`, `word_final`, `word_len`), reporting both pooled and **per-author (cluster) range**.
   - **Hard Cross-Rule Decoys**: Test how often `word_initial` triggers `word_final` or `contiguous_english`, etc. (confusion matrix across all 4 families).
   - **Negative Controls**:
     1. **500 same-count K4 shuffles** (whole-variant-family max calibration).
     2. **100 true periodic Vigenère/Quagmire III** ciphertexts (`p = 5..12`).
     3. **100 true autokey** ciphertexts (`primer len 5..10`).
   - **Scope Boundary**: Findings are strictly scoped to **English** extracted keys under the frozen hand-use tableau family; they do not rule out unknown non-English languages or arbitrary non-standard tableaux, and no specific source book is inferred from statistical properties.
