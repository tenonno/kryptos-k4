# Milestone 2: Carry-Propagating Arithmetic & Chain-Addition Hand Ciphers (K4 Verification Report)

## 1. Objective & Cryptographic Rationale
Classical periodic polyalphabetic ciphers (Vigenère, Beaufort, Variant Beaufort, Quagmire) operate independently per column modulo 26 and are already eliminated on K4 by crib-residue collisions (`H01`). However, **hand-executed arithmetic with carry/borrow propagation** (base-26 columnar addition/subtraction, carry-propagating autokey, 2-digit decimal columnar arithmetic, and VIC-style chain addition) introduces a nonlinear state bit (`carry ∈ {0, 1}`) that couples adjacent positions and breaks mod-26 linear algebra.

This experiment rigorously tests 4 carry-propagating hand-cipher families against Kryptos K4 (`OBKRU...EKCAR`, length 97) using **mathematically exact crib-consistency solvers** (no heuristic hill-climbing) and **planted synthetic positive assertions** for every model.

- Implementation: [carry_ciphers.py](carry_ciphers.py)
- Raw results: [carry_results.json](carry_results.json)
- Total wall-clock runtime: **4.538 s** (single-threaded Python 3.12 + NumPy).

---

## 2. Planted Synthetic Positive Verification
Before running on K4, every solver was verified via `assert` on planted 97-character English plaintexts embedding K4's exact cribs (`EASTNORTHEAST` at `21..33`, `BERLINCLOCK` at `63..73`):

| Model | Planted Test Cases | Verification Result |
|---|---|---|
| **Model 1** | Pure base-26 carry `ADD` RTL (`KRY`, `p=7`, `KRYPTOS`); `SUB_PK` LTR (`STD`, `p=11`, `BERLINCLOCK`); Sub-then-Trans (`w=5`, `p=6`); Trans-then-Sub (`w=4`, `p=5`) | **PASS (100% key & plaintext recovery)** |
| **Model 2** | PT-autokey `ADD` serial carry (`lag=1`, LTR, `STD`); CT-autokey `SUB_PF` serial carry (`lag=5`, RTL, `KRY`); PT-autokey `ADD` lagged carry (`lag=7`, LTR, `STD`) | **PASS (100% exact detection)** |
| **Model 3** | 194-digit decimal carry `ADD` RTL (`00..25`, `STD`, `KRYPTOS`); exact periodic digit key `p=7` (`3141592`, `01..26`, `STD`); Polybius `11..55` `SUB_AB` LTR (`BERLIN`) | **PASS (100% exact detection & key recovery)** |
| **Model 4** | 4-digit seed `1989` carry VIC 2-digit mod-26 (`KRY` Beaufort); 8-digit date `19891109` mod-10 VIC 1-digit (`STD` Vigenère) | **PASS (100% exact detection & plaintext recovery)** |

---

## 3. K4 Verification Results

### Summary Table

| Model | Exact Search Space Tested | K4 Full Crib Hits (24/24) | Best Crib Match | Verdict |
|---|---|---:|---:|---|
| **Model 1A**: Base-26 carry periodic (`p=1..20`) | 240 configs (`STD`/`KRY` × `ADD`/`SUB_PK`/`SUB_KP` × `LTR`/`RTL` × `p=1..20`) × exact 4-state carry DP | **0** | — (0 consistent) | **Eliminated** |
| **Model 1B**: Base-26 carry (`p=2..10`) + columnar trans (`w=2..6`) | 188,352 configs (all 872 perms × both Sub-then-Trans & Trans-then-Sub × `STD`/`KRY` × 3 ops × 2 dirs × `p=2..10`) | **0** | — (0 consistent) | **Eliminated** |
| **Model 2**: Base-26 carry autokey (`lag=1..12`, `k=0..25`) | 14,976 configs (`PT`/`CT` × `STD`/`KRY` × `LTR`/`RTL` × `ADD`/`SUB_PF`/`SUB_FP` × `serial`/`lagged` carry × `L=1..12` × `k=0..25`) | **0** | — (0 consistent) | **Eliminated** |
| **Model 3A/B**: 2-digit decimal carry keywords | 19,890 configs (85 keywords × `00..25`/`01..26`/`Polybius 11..55` × `STD`/`KRY` × 3 ops × 194-digit carry / mod-10 / per-pair × `shift ∈ {0,1}` × forward & direct-decrypt) | **0** | **6/24** (`COMPASS`) | **Eliminated** |
| **Model 3C**: 2-digit decimal carry periodic digits (`p=2..12`) | 396 exact backtracking configs (700,410 nodes visited across `00..25`/`01..26`/`Polybius 11..55` × `STD`/`KRY` × 3 ops × `LTR`/`RTL` × `p=2..12`) | **0** | — (0 consistent) | **Eliminated** |
| **Model 4A**: VIC chain addition — dates & keyword seeds | 27,168 configs (39 dates/coords + keyword VIC-rank / 2-digit seeds × `VIC`/`FIB` × `mod10`/`carry` × 2 offsets × 1/2-digit × `STD`/`KRY` × `Vig`/`Beau`/`Var`) | **0** | **7/24** (`a00_8:TOMB`) | **Eliminated** |
| **Model 4B**: VIC chain addition — all 4-digit seeds (`0000..9999`) | 960,000 configs (10,000 seeds × 96 modes) | **0** | **8/24** (`2487`) | **Eliminated** |
| **Model 4C**: VIC chain addition — all 5-digit seeds (`00000..99999`) | 4,800,000 configs (100,000 seeds × 48 classic VIC modes) | **0** | **9/24** (`49885`) | **Eliminated** |

---

## 4. Mathematical & Statistical Details

### Model 1 (Base-26 Carry Periodic + Small Columnar Transposition)
- For any fixed entry carries $(c_A, c_B) \in \{0, 1\}^2$ entering Block A (`21..33`) and Block B (`63..73`), every key digit $K_i$ inside both crib blocks is uniquely determined.
- Testing all 4 carry-entry pairs eliminates **every** periodic key of length $p = 1..20$ across `STD`/`KRY`, `ADD`/`SUB_PK`/`SUB_KP`, and `LTR`/`RTL` with **zero** consistent solutions.
- Extending to all $\sum_{w=2}^{6} w! = 872$ columnar permutations in both **Sub-then-Trans** and **Trans-then-Sub** orders (exact run-entry-carry backtracking) also yields **zero** solutions for $p = 2..10$.

### Model 2 (Base-26 Self-Accumulating / Carry-Propagating Autokey)
- For CT-autokey, $P_t, C_t, C_{t-L}$ are all known inside both crib blocks; for PT-autokey, knowing Block A (`21..33`, length 13) deterministically propagates through indices `34..62` into Block B (`63..73`) for all $L \le 12$ (with only 26 values of the single boundary character needed for $L=12$ RTL).
- **Zero** configurations survive across all 14,976 combinations (including both serial carry from $t-1$, lagged carry from $t-L$, and constant key offset $k \in \{0..25\}$).

### Model 3 (2-Digit Decimal Carry Arithmetic)
- Keyword scan (85 Kryptos/Berlin keywords): maximum crib match is **6/24** (`COMPASS`, `00_25`, `STD`, `ADD`, `RTL`, `shift=1`), consistent with random binomial noise ($\mathbb{E}[\text{count} \ge 6 \mid 19890 \text{ trials}, \text{Binom}(24, 1/26)] \approx 4.4$).
- Periodic digit keys (`p = 2..12`): exact DFS over valid 2-digit preimages of each ciphertext letter (at most 4 preimages per pair for `00..25`/`01..26` and `Polybius 11..55`) visited 700,410 nodes and proved **zero** periodic digit keys of length 2..12 exist.

### Model 4 (VIC-Style Chain Addition Keystream) & 200-Shuffle Negative Control
- Across 5,787,168 total configurations (dates, keyword-derived seeds, all 10,000 4-digit seeds, and all 100,000 5-digit seeds), **zero** candidates reached even 12/24 cribs.
- The single highest crib match overall was **9/24** (`seed=49885`, classic 5-digit `VIC` with carry, 2-digit mod 26, `STD` Variant Beaufort):
  - Under the random null $\text{Binom}(24, 1/26)$, $\Pr(X \ge 9) \approx 1.34 \times 10^{-7}$, giving an expected count of **0.64** across 4.8M trials — matching pure noise.
  - **Non-crib 73-character evaluation & 200-shuffle negative control**:
    - Non-crib IoC = `0.04072` (random uniform baseline `0.03830`, $p = 0.22$ — indistinguishable from uniform random).
    - Non-crib bigram log-likelihood = `-7.7945` vs. 200-shuffle frequency-preserving permutation mean `-7.6834` ($p = 0.84$ — no English bigram structure).
    - Non-crib $\chi^2$ vs. English = `194.63` (far from English).

---

## 5. Conclusion
All four carry-propagating arithmetic and chain-addition hand-cipher families are **rigorously eliminated** on Kryptos K4 within the tested parameter spaces, with 100% verified synthetic positive sensitivity and zero surviving candidates.
