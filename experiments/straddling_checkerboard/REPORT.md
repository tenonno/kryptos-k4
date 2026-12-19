# Straddling Checkerboard (VIC-Style) Cryptanalysis of Kryptos K4

## Executive Summary

**Verdict: NEGATIVE (Null / Indistinguishable from 100-Shuffle Noise)** — plus a **structural impossibility finding** regarding direct Straddling Checkerboard (SC) re-lettering.

We conducted a rigorous verification of Cold War VIC-style **Straddling Checkerboard (variable-length 1-digit/2-digit encoding) + digit-level addition, transposition, and lagged-Fibonacci chain addition** against Kryptos K4 (`97` characters). Across **1,000 exact crib-driven periodic inverse configurations** and **448,990 direct decryption candidates** (evaluated identically on K4 and **100 random shuffles of K4**, >45 million total decodes), **zero** candidates recovered `EASTNORTHEAST`, `BERLINCLOCK`, `NORTHEAST`, or any joint `EAST/NORTH + BERLIN/CLOCK` hit, and every statistical metric fell squarely within the 100-shuffle null distribution (all empirical $p \ge 0.218$, all $|z| \le 1.05$).

Furthermore, our structural diagnostics uncovered a fundamental frequency-distribution obstruction (**the Row-0 Concentration Paradox**): re-decoding uniformly encrypted digits through any standard 8/10/8 Straddling Checkerboard concentrates **~80%** of ciphertext letters into the 8 Row-0 letters, driving ciphertext IoC **up** to **`~0.0844`** (verified empirically on both random digits and synthetic ciphertexts), whereas K4 has **`IoC = 0.03608`** and a uniform ~27–38% Row-0 fraction.

---

## 1. Synthetic Positive Verification (Planted Tests)

Before testing K4, we constructed three lossless planted synthetic ciphertexts from a 97-character English plaintext containing `EASTNORTHEAST` at `21..33` and `BERLINCLOCK` at `63..73`, encrypted via Straddling Checkerboard + digit operation + SC re-lettering, and verified **100% exact plaintext and 24/24 official crib recovery** via `assert`:

| Synthetic Test | Board | Digit Operation | PT Len → CT Len | PT IoC → CT IoC | Exact PT & 24/24 Cribs Recovered |
|---|---|---|---|---|---|
| **Model 1 (Periodic)** | `ETAONRIS(2,6)` | Periodic mod-10 add `[3,1,4,1,5]` | 97 → 116 | 0.05713 → **0.09520** | **PASS** (via Model 1A exact inverse) |
| **Model 2 (Columnar)** | `ETAONRIS(3,7)` | Digit columnar `w=5`, `(2,0,4,1,3)` | 97 → 105 | 0.05842 → **0.07454** | **PASS** (via Model 2 inverse perm) |
| **Model 3 (VIC Chain)** | `ETAONRIS(2,6)` | VIC 4-digit chain add seed `1989` | 97 → 112 | 0.05477 → **0.07143** | **PASS** (exact seed `1989`, `EASTNORTHEAST=1`, `BERLINCLOCK=1`) |

> [!IMPORTANT]
> Notice that in all three planted positives, encrypting English plaintext through a Straddling Checkerboard and re-decoding the encrypted digits back into `A-Z` **increased** ciphertext IoC to `0.071–0.095` rather than flattening it to `~0.038`.

---

## 2. Structural Diagnostic: The Row-0 Concentration Paradox

Under any standard 10-digit Straddling Checkerboard (8 1-digit codes in Row 0, 10 2-digit codes in Row 1, 8 2-digit codes in Row 2):
- Uniform digits `0..9` land on a 1-digit Row-0 letter with probability **$8/10 = 80\%$**, and on any individual Row-1/2 letter with probability **$\approx 1\%$**.
- Consequently, the expected Index of Coincidence of a re-lettered SC ciphertext is:
  $$\text{IoC}_{\text{SC-relettered}} \approx 8 \times (0.10)^2 + 18 \times (0.01)^2 \approx 0.0818 \quad (\text{empirical mean on 200 streams: } \mathbf{0.08436}).$$

| Board | K4 Digit Len | K4 Row-0 Letter Fraction | Expected if SC-Relettered | Random Digits Decoded IoC |
|---|---:|---:|---:|---:|
| `ETAONRIS` | 160 | **35.05%** | 80.0% | 0.08436 |
| `ASINTOER` | 160 | **35.05%** | 80.0% | 0.08436 |
| `KRYPTOS_A` | 157 | **38.14%** | 80.0% | 0.08436 |
| `STD_ALPHA` | 168 | **26.80%** | 80.0% | 0.08436 |

Even selecting the **8 most frequent letters of K4 itself** (`K, E, S, T, U, O, Q, B` regardless of board) yields only `50/97 = 51.5%`, far below 80% ($p < 10^{-10}$), and K4's overall IoC is **`0.03608`**. Thus, direct SC re-lettering into `A-Z` is structurally incompatible with K4's flat unigram distribution; any VIC-like digit stage would require a separate flattening re-lettering mechanism (e.g., polyalphabetic encryption after re-lettering, or a non-SC digit-to-letter mapping).

---

## 3. K4 Verification Results vs. 100-Shuffle Negative Control

All models checked both **arbitrary-position substring matches** (`EASTNORTHEAST`, `BERLINCLOCK`, `NORTHEAST`, `BERLIN`, `CLOCK`, `NORTH`, `EAST`, and joint `EAST/NORTH + BERLIN/CLOCK`) and **exact 97-char official crib positions** (`21..33`, `63..73`), alongside exact vectorized Norvig/Google-Books English conditional bigram log-likelihood (`bi_ll`).

### Model 1A: Crib-Driven Exact Periodic Inverse Search (`p = 1..15`)
- **Search space**: All 20 boards × all $\binom{10}{2}=45$ blank pairs (`900` same-board configs) + `100` cross-board configs (top 5 encode × top 5 decode × 5 blank pairs) = **1,000 configs**.
- **Result**: **0 joint periodic solutions** (`EASTNORTHEAST` and `BERLINCLOCK` simultaneously consistent with any period `p = 1..15`).

| Metric | K4 | 100-Shuffle Mean ± Std | Shuffle Max | z-score | Empirical $p$ |
|---|---:|---:|---:|---:|---:|
| `EASTNORTHEAST` periodic-consistent alignments | 7,145 | 7,114.6 ± 258.5 | 7,854 | +0.118 | 0.4257 |
| `BERLINCLOCK` periodic-consistent alignments | 4,354 | 4,758.5 ± 387.9 | 5,783 | -1.043 | 0.8515 |
| Joint `EASTNORTHEAST` + `BERLINCLOCK` solutions | **0** | 0.0 ± 0.0 | 0 | 0.000 | 1.0000 |

### Model 1B: Direct Keyword & Periodic Mod-10 Add/Sub
- **Search space**: 20 boards × 5 major blank pairs × 60 Kryptos/Cold-War keywords × 3 digit encodings (`A=0`, `A=1`, VIC rank) × 2 signs (`+`/`-`) + exhaustive period 1–2 (`0..9`, `00..99`) on top 10 boards = **41,500 candidates**.

| Metric | K4 | 100-Shuffle Mean ± Std | Shuffle Max | z-score | Empirical $p$ |
|---|---:|---:|---:|---:|---:|
| Best `bi_ll` | -2.7478 | -2.7261 ± 0.0306 | -2.6355 | -0.711 | 0.7426 |
| `EAST` hits | 318 | 309.4 ± 18.9 | 359 | +0.455 | 0.2970 |
| `NORTH` hits | 3 | 5.2 ± 2.6 | 13 | -0.842 | 0.8713 |
| `BERLIN` hits | 0 | 0.38 ± 0.67 | 3 | -0.563 | 1.0000 |
| `CLOCK` hits | 2 | 2.82 ± 1.53 | 8 | -0.537 | 0.8218 |
| `EASTNORTHEAST` / `BERLINCLOCK` / `joint_eb` | **0 / 0 / 0** | 0 / 0 / 0 | 0 | 0.000 | 1.0000 |

### Model 2: Checkerboard + Digit-Level Transposition
- **Search space**: 2A (all cyclic shifts + reversed cyclic shifts across 20 boards × 5 pairs), 2B (all `872` columnar permutations for `w=2..6` × 2 directions across top 6 boards × 5 pairs), 2C (keyword columnar `w=7..10` × 2 directions across 20 boards × 5 pairs) = **89,490 candidates**.

| Metric | K4 | 100-Shuffle Mean ± Std | Shuffle Max | z-score | Empirical $p$ |
|---|---:|---:|---:|---:|---:|
| Best `bi_ll` | -3.0553 | -3.0359 ± 0.0523 | -2.8763 | -0.370 | 0.6238 |
| `EAST` hits | 72 | 173.7 ± 297.8 | 1,620 | -0.342 | 0.5446 |
| `NORTH` / `BERLIN` / `CLOCK` hits | **0 / 0 / 0** | 0.60 / 0.03 / 0.10 | 6 / 1 / 4 | -0.53 to -0.18 | 1.0000 |
| `EASTNORTHEAST` / `BERLINCLOCK` / `joint_eb` | **0 / 0 / 0** | 0 / 0 / 0 | 0 | 0.000 | 1.0000 |

### Model 3: VIC Lagged-Fibonacci Chain Addition + Transposition
- **Search space**: 3A (15 historical dates/K2 coordinates × 12 transposition variants [id, rev, 10 keywords] × 2 signs across 10 boards × 5 pairs = `18,000`), 3B (exhaustive 4-digit seeds `0000..9999` × 2 signs across 3 top boards × 3 blank pairs = `180,000`, plus `ETAONRIS(2,6)` and `KRYPTOS_A(2,6)` × 3 keyword transpositions × `10,000` seeds × 2 signs = `120,000`) = **318,000 candidates**.

| Metric | K4 | 100-Shuffle Mean ± Std | Shuffle Max | z-score | Empirical $p$ |
|---|---:|---:|---:|---:|---:|
| Best `bi_ll` | -2.7557 | -2.7713 ± 0.0249 | -2.7108 | +0.625 | 0.2574 |
| `EAST` hits | 1,842 | 1,874.5 ± 30.9 | 1,957 | -1.053 | 0.8515 |
| `NORTH` hits | 24 | 21.7 ± 6.9 | 39 | +0.329 | 0.4356 |
| `BERLIN` hits | 1 | 0.31 ± 0.67 | 3 | +1.024 | 0.2178 |
| `CLOCK` hits | 1 | 0.51 ± 0.90 | 4 | +0.544 | 0.3069 |
| `EASTNORTHEAST` / `BERLINCLOCK` / `joint_eb` | **0 / 0 / 0** | 0 / 0 / 0 | 0 | 0.000 | 1.0000 |

> [!NOTE]
> The single `BERLIN` hit and single `CLOCK` hit observed in Model 3 out of 318,000 candidates occur in *different* candidates (`joint_eb = 0`) and are completely explained by random chance (100-shuffle mean `0.31 ± 0.67` for `BERLIN` with max `3`, $p = 0.2178$; mean `0.51 ± 0.90` for `CLOCK` with max `4`, $p = 0.3069$).

---

## 4. Conclusion & Artifacts

1. **Direct VIC-style Straddling Checkerboard models** (periodic mod-10 addition `p=1..15`, 60-keyword digit keys, digit-level shifts/reverse/columnar transposition `w=2..10`, and VIC lagged-Fibonacci chain addition with historical dates or exhaustive 4-digit seeds `0000..9999` + transposition) are **cleanly falsified** on Kryptos K4.
2. **Structural obstruction**: Re-decoding encrypted digits through a standard 10-digit Straddling Checkerboard produces ~80% Row-0 letter concentration and `IoC ~ 0.084`, which is directly contradicted by K4's uniform letter distribution (`IoC = 0.03608`, max 8-letter sum = 51.5%).

### Files
- Script: [sc_experiment.py](sc_experiment.py)
- Raw results: [sc_results.json](sc_results.json)
- Report: [REPORT.md](REPORT.md)
