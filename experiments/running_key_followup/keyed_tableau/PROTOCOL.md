# Frozen Protocol — Hand-Constructible Keyword-Mixed Alphabets in a Running-Key Tableau (`keyed_tableau`)

**Date Frozen**: 2026-12-07 (prior to any real K4 scoring in this directory)  
**Directory**: `experiments/running_key_followup/keyed_tableau/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).

---

## 1. Detailed Audit of Prior Keyed-Alphabet & Dynamic Tableau Studies

| Prior Study | Exact Scope Covered | Gap Addressed Here |
|---|---|---|
| `H14` (`h14_running_key_quagmire4.py`) | 45+ Kryptos keywords for `(A_P, A_C)` × 3 modes × 26 indicator shifts; scored combined 24 chars with monogram + common bigram/trigram heuristic. | No general dictionary, no BC-only selection → ENE holdout, no selection-free Bayesian posterior predictive mixture, no out-of-dictionary positive benchmark. |
| `H46` (`h46_bookfree_rk_trans.py`) | Only `STD` and `KRYPTOS` (2 alphabets) × transpositions. | Did not test unknown keyword-mixed alphabets. |
| `H51` (`h51_quag4_rk_trans_tableau.py`) | 15 Kryptos keywords (`15×15=225` Quagmire III/IV tableaux) × transpositions, scoring combined 24 chars. | Only 15 keywords; no general dictionary; no BC-only → ENE separation or posterior predictive mixture. |
| `H95` (`h95_sculpture_self_keying.py`) | Only `STD` and `KRYPTOS` (2 alphabets) for K1–K3 sculpture self-keying. | Did not test unknown keyword-mixed alphabets. |
| `wave_next_4/exp_b_mtf_dynamic.py` | 124 initial alphabets under dynamic MTF/MTB/SWAP/CUT card permutations. | Dynamic state permutations, not static hand-constructible running-key tableaux. |

---

## 2. Exact Mathematical Model, Role Separation, & Cyclic Symmetry Quotient

- **Alphabet Construction**: Given a keyword $w$, build $A_w$ by left-to-right deduplication of $w$ followed by remaining letters of `A..Z` in standard order (`k4.ciphers.make_keyed_alphabet(w)`).
- **K1/K2 Roundtrip Verification**: Assert `make_keyed_alphabet("KRYPTOS") == KRYPTOS_ALPHABET` and exact decryption of K1 (`PALIMPSEST`) and K2 (`ABSCISSA`) matching `k4/k123.py`.
- **Stream Roles & Indicator $\delta \in 0..25$**:
  1. **Primary K1/K2 Analogue (`same_alpha`: $A_P = A_C = A_K = A_w$)**:
     - `vigenere`: $c = (p + k + \delta) \bmod 26 \implies k = (c - p - \delta) \bmod 26$
     - `beaufort`: $c = (k - p + \delta) \bmod 26 \implies k = (c + p - \delta) \bmod 26$
     - `variant`: $c = (p - k + \delta) \bmod 26 \implies k = (p - c + \delta) \bmod 26$
     - Key letter is read in $A_w$: $K_i = A_w[k_i]$.
  2. **Physical Tableau Role Separation (`std_key_col`: $A_P = A_C = A_w,\ A_K = \text{STD}$)**:
     - Same shift $k_i$ in $A_w$, but key letter is read from the standard `A..Z` left column: $K_i = \text{STD}[k_i]$.
- **Exact Cyclic Symmetry Quotient**:
  - Under `same_alpha` with $\delta \in 0..25$, cyclically rotating $A_w$ by $r$ is 100% equivalent to shifting $\delta \mapsto \delta \pm r \pmod{26}$. Therefore every $A_w$ is canonicalized by rotating `'A'` to index 0 (`canon(A_w)`), and exact duplicate canonical permutations are deduplicated prior to scoring.
  - Note: Under `std_key_col` ($A_K = \text{STD}$), cyclic shifts of $A_w$ are absorbed by $\delta \in 0..25$ identically on $A_P, A_C$ since $c_i - p_i \pmod{26}$ is invariant to cyclic shifts of $A_w$ (for `vigenere`/`variant`), while for `beaufort` $c_i + p_i$ shifts by $2r$, also absorbed by $\delta \in 0..25$!

---

## 3. Predeclared Keyword Catalogs (Independent of `EAST`)

1. **Primary Sculpture-Justified List (`sculpture_primary`)**: ~45 sculpture/K1–K3/historical keywords (strictly excluding `EAST`/`NORTHEAST`/`EASTNORTHEAST`), deduplicated to unique canonical 26-symbol permutations (always including `STD` and `KRYPTOS` explicitly).
2. **Disjoint Calibrated Dictionary Stress Test (`dict_4000`)**: `4,000` unique canonical permutations deterministically sampled (fixed seed) from `data/enable1_4_16.txt` (`169,426` words → `132,895` unique canonical permutations), strictly disjoint from `sculpture_primary`. Evaluated **100% exhaustively** (zero heuristic pruning) with **200 end-to-end matched K4 shuffles**.
3. **Full `enable1_4_16.txt` Lossless Scan (`dict_full_132895`)**: All `132,895` unique canonical permutations × 3 modes × 26 indicators = `10,365,810` hypotheses evaluated **100% losslessly** on real K4 + **30 end-to-end matched shuffles**. Explicitly **not** claimed as proof for all $26!$ arbitrary alphabets.

---

## 4. Dual Estimators, Disjoint Language Model, & Benchmark Plan

- **Disjoint English Language Model**: Smoothed 2nd-order English Markov (1/2/3-gram, explicitly normalized) trained solely on the 6-author training split from `token_prior` (889,410 words, zero Carter/CIA, zero eval books). Verified on a 4-letter brute-force oracle (`4^4` / `4^5`) for exact posterior predictive mixture normalization.
- **Estimator 1 (BC-Only Selection → Held-Out ENE)**: Rank all `(canon_alpha, mode, delta)` strictly by `LL_BC` (11 chars, deterministic tie-break), freeze Top-1, reveal `heldout_LL_ENE` (13 chars).
- **Estimator 2 (Selection-Free Bayesian Posterior Predictive Mixture)**: Uniform prior $\pi(h)$ over all $h \in H$; compute exact posterior $w(h \mid \text{BC}) \propto \pi(h) \exp(11 \cdot \text{LL}_{\text{BC}}(h))$; form the **selection-free predictive distribution** $P_{\text{mix}}(\text{ENE} \mid \text{BC}) = \sum_{h \in H} w(h \mid \text{BC}) P(\text{ENE} \mid h)$ and per-letter marginals $q_j(c)$ BEFORE revealing `ENE`. Report marginal predictive log-likelihood and per-letter cross-entropy (bits/letter vs uniform `4.7004`).
- **Optional Prespecified Extension (Fixed Historical Routes)**: On `sculpture_primary`, compare `identity` vs `k3_cipher_window/first97/fwd` and `ragged_4_31x3/col_tb_lr/fwd` (both composition orders) with 200 matched shuffles.
- **Representative Benchmark (4 Disjoint Eval Authors × 25 = 100 Trials Each)**:
  - **In-dictionary positives**: true keyword inside `dict_4000`.
  - **Out-of-dictionary mixed-alphabet positives**: true keyword withheld from `dict_4000` (drawn from disjoint `enable1` words outside `dict_4000`).
  - **Structured negative decoys**: 100 periodic Vigenère (`p=5..12`) + 100 plaintext autokey (`primer=5..10`) + 200 same-count K4 shuffles.
  - Report per-author cluster uncertainty across all 4 eval authors (Smith, Wells, Stevenson, Buchan) and exact re-encryption verification of top candidates.
