# Frozen Protocol — Generalization to Out-of-List Keyword-Mixed Alphabets (`alphabet_generalization`)

**Date Frozen**: 2026-12-07 (prior to any real K4 scoring in this directory)  
**Directory**: `experiments/running_key_followup/alphabet_generalization/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).

---

## 1. Central Research Question

In `keyed_tableau/`, a 4,000-alphabet dictionary baseline achieved `93.0%` held-out ENE key-language detection (`BayesMix`) when the true keyword was **in the dictionary**, but **`0.0%`** when the true keyword was **withheld**. Here we investigate via two complementary routes:
1. **Route 1 (Distance Geometry & Generalization Bins)**: Quantify how alphabet distance (full cyclic distance and crib-restricted functional distance) governs BC-only top-$k$ recall, BC posterior mass, held-out ENE key-language detection, and retrospective joint-24 ID across 7 structured generalization bins using **truly disjoint naturally-written English book passages** for both plaintext and running key outside the cribs.
2. **Route 2 (Source-Agnostic Prefix-Prior Over Unlisted Keyword-Mixed Alphabets)**: Define a properly normalized generative prior over keyword-mixed alphabets (distinct prefix letters drawn sequentially without replacement from an English-word prefix letter distribution trained on our 6 training authors, followed by remaining letters in standard alphabetical order) — completely independent of any finite dictionary and of K4! Evaluate BOTH:
   - **Exact lossless enumeration** for short canonical prefixes ($L_{\text{pref}} \le 3$, accounting explicitly for prefix-to-table alias multiplicity), AND
   - **Independent-Prior Importance Sampling / Monte Carlo (`N = 100,000` draws × 2 independent seeds for replication)** for longer prefixes ($L_{\text{pref}} \in 4..12$), reporting **Effective Sample Size (ESS)**, **actual BC-only per-letter ENE predictive distributions $q_j(c)$** (cross-entropy bits/letter and MAP accuracy), **key-language holdout identification (`BayesMix`)**, and **out-of-sample power on unlisted held-out keywords & two-word key phrases**!

---

## 2. Route 1: Distance Metrics & 7 Generalization Bins (Frozen Seeds & Natural Prose)

- **Natural Prose Passages (Zero Leakage)**:
  - Plaintext (outside cribs): drawn from disjoint passages of `wells_worlds` & `stevenson_treasure` (with official `EASTNORTHEAST` at `21..33` and `BERLINCLOCK` at `63..73` embedded).
  - Running key (97 chars): drawn from disjoint passages of `smith_tut` & `buchan_39steps`.
  - Language model: trained ONLY on the 6 training authors (`token_prior` train split).
- **Exact Distance Metrics** (accounting for cyclic rotation $r \in 0..25$):
  - **Full cyclic Hamming distance**: $d_{\text{full}}(A_1, A_2) = \min_{r \in 0..25} \sum_{i=0}^{25} \mathbb{I}[\text{rot}_r(A_1)[i] \ne A_2[i]]$.
  - **Crib-restricted functional distance**: minimum over $\delta \in 0..25$ of Hamming disagreements on the 24 recovered key letters between $(A_{\text{true}}, \delta_{\text{true}})$ and $(A_{\text{nearest}}, \delta)$.
- **7 Bins (40 trials per bin, `dict_4000` searched catalog, `same_alpha` role, fixed seed `0x524F555445313031`)**:
  1. `bin1_same_table_alias`: A different `enable1` keyword (outside `dict_4000` word list) that generates the **exact same canonical table** as a member of `dict_4000` ($d_{\text{full}} = 0$).
  2. `bin2_adjacent_swap`: A `dict_4000` table perturbed by **1 adjacent swap** ($d_{\text{full}} = 2$).
  3. `bin3_prefix_edit_1`: A `dict_4000` keyword perturbed by **1 prefix character edit** (substitution of 1 letter in the keyword prefix).
  4. `bin4_withheld_english_word`: Ordinary withheld single English keyword from `enable1` whose canonical table is NOT in `dict_4000`.
  5. `bin4b_withheld_sculpture_family`: Leave-family-out sculpture keywords (e.g., `KRYPTOS`, `PALIMPSEST`, `ABSCISSA`, `SANBORN`, `SCHEIDT`, `CARTER`, `BERLINCLOCK`, `LODESTONE`, etc. tested against `dict_4000`, which excludes all `sculpture_primary` canons!).
  6. `bin5_two_word_keyphrase`: Two-word hand-constructible English key phrases drawn from held-out English prose bigrams (e.g., `SECRETCHAMBER`, `DARKPASSAGE`, etc.).
  7. `bin6_random_permutation`: Uniform random permutation from $S_{26}$ (clearly different model).
- **Metrics Reported Separately (with 95% Wilson CI)**:
  - **BC-only**: Top-1, Top-10, Top-50 recall of the true/nearest table, and BC posterior mass on the true/nearest table.
  - **Held-out ENE**: `BayesMix` key-language detection rate at 1% shuffle FPR.
  - **Retrospective Joint-24**: `J24` detection rate at 1% shuffle FPR and exact table ID rate.

---

## 3. Route 2: Source-Agnostic Prefix-Prior Over Unlisted Alphabets (Frozen Before K4)

- **Generative Prefix Prior** (trained ONLY on distinct-letter prefixes of words in the 6 training authors, ZERO K4 leakage):
  - Prefix length prior $P(L_{\text{pref}})$ for $L_{\text{pref}} \in \{0, 1, \dots, 12\}$:
    - Exact short-prefix tier ($L_{\text{pref}} \in \{0, 1, 2, 3\}$): **100% exact enumeration** of all canonical tables reachable by $\le 3$ distinct prefix letters (`1 + 25 + 600 + 13,800` prefixes → deduplicated to exact unique canonical tables, recording **exact alias multiplicity** and comparing **prefix-weighted prior** vs **table-uniform prior**!).
    - Long-prefix SMC/IS tier ($L_{\text{pref}} \in \{4, \dots, 12\}$, covering single words & two-word phrases): $P(L_{\text{pref}})$ proportional to empirical distinct-letter count of 5–16 char words & two-word phrases in the 6 training authors; letters drawn sequentially without replacement with probability proportional to empirical prefix-letter frequencies $q_{\text{pref}}(c)$ (trained on 6 training authors).
- **Small-Alphabet Complete-Enumeration Oracle (`6` letters, $6! = 720$)**:
  - Verify on a 6-symbol alphabet (`A..F`) that: (a) exact prefix-multiplicity weights sum to `1.0`, (b) BC-only per-letter predictive distribution $q_j(c)$ matches brute-force enumeration over all reachable tables, and (c) importance sampling converges to the exact brute-force marginal likelihood as $N$ grows.
- **K4 Inference & Calibration (Frozen Seeds `0x524F555445324131`, `0x524F555445324232`)**:
  - **Exact Short-Prefix Tier ($L_{\text{pref}} \le 3$)**: 100% lossless on K4 + 100 matched shuffles.
  - **Long-Prefix Tier ($L_{\text{pref}} \in 4..12$)**: `N = 100,000` independent prior draws × 3 modes × 26 indicators = `7,800,000` hypotheses per replicate, run across **2 independent seeds** to measure MC standard error, **Effective Sample Size (ESS)**, **BC-only per-letter ENE predictive cross-entropy (bits/letter)**, and **key-language holdout `BayesMix`**, calibrated against **30 matched K4 shuffles** AND tested on **30 unlisted held-out keywords + 30 two-word key phrases** to honestly measure whether the source-agnostic prefix prior achieves practical power (or hits an ESS/volume barrier, in which case we derive conservative bounds rather than overclaiming!).
- **Cost Documentation**: Document computational cost (wall time, hypothesis evaluations, RAM) and human hand-operation cost (constructing a keyword-mixed alphabet on paper + 97-char tableau lookup) separately.
