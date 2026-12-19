# Exact Bipartite-Graph Algebraic Closure of H70 Non-Commutative Double Polyalphabetic Ciphers (`experiments/h70_graph_exact`)

**Specification:** [SPEC.md](SPEC.md)  
**Exact Graph Solver & 999-Shuffle Pipeline:** [run_h70_graph_exact.py](run_h70_graph_exact.py), [results.json](results.json)  
**Long-Period Survivor Inspection, Forward Re-Encryption & Boundary Calibration:** [check_long_period_survivors.py](check_long_period_survivors.py), [long_period_survivors.json](long_period_survivors.json)  
**Compute:** Strictly $\le 2$ cores (`max_workers = 2`), no registry edits.

---

## 1. Executive Verdict

**Historical grid accounting.** The original Rust Part A and Part B grids cover 52 and 64 period pairs, with eight shared pairs, for 108 distinct historical pairs. The exact rerun covers all 108 plus 21 additional pairs (inner periods 2–4 with outer periods 6–12). References below to the 129-pair grid denote this expanded rerun. Of the 1,032 canonical settings, 864 belong to the original grid and 168 complete the extension.


**100% exact mathematical elimination of H70 Part A + Part B (`0 / 1,032` canonical = `0 / 2,322` H70-mode settings) in 0.266 seconds, and a fixed-composition control comparison for prespecified aggregate statistics up to `p1, p2 = 26`.**

1. **H70 Part A + Part B (`p1, p2 in 2..12` + Part A `p1 in 13..14, p2 in 2..5`):**
   - Previously attacked by 16-thread Simulated Annealing in H70 Part B (`p1, p2 in 5..12`).
   - Our exact bipartite-graph connected-component root-propagation solver proves **0 / 1,032 canonical** (**0 / 2,322** H70-mode) settings have **any** exact 24-crib key pair $(k_1, k_2) \in \mathbb{Z}_{26}^{p_1} \times \mathbb{Z}_{26}^{p_2}$!
2. **Full Extended Exact Sweep (`p1, p2 in 2..26`, 5,000 canonical = 11,250 H70-mode settings, `0.967 s`):**
   - **Joint feasible (24 cribs):** `2,190 / 5,000` canonical (`4,920 / 11,250` H70-mode), with **minimum `p1 + p2 = 23`** (`1` canonical survivor at `p1 + p2 = 23`, `11` at `p1 + p2 <= 24`).
   - **BC-only feasible (11 cribs):** `4,662 / 5,000` canonical (`10,488 / 11,250` H70-mode).
3. **Null Calibration (999 Fixed-Composition Shuffles) & Representative Audit:**
   - Every single H70 Part A+B diagnostic (joint counts, BC-only singleton forced ENE hits, BC-only root-domain hits, and root-domain information gain) AND the `p1 + p2 <= 24` long-period survivor boundary are **completely indistinguishable from random fixed-composition shuffles** ($p \in [0.25, 1.00]$).
   - The single tightest long-period survivor (`STD(Vig)->KRY(Vig)`, `p = (10, 13)`, exact unique key pair, verified full 97-char forward re-encryption) yields pure random noise (`IoC = 0.04446`, `chi2 = 475.2`) with `0/0` BC-only forced ENE predictions. **No survivor is ascribed as a K4 solution.**

---

## 2. Mode Equivalences & Distinguishable Setting Counts

Under wholly unknown subkeys $x \in \mathbb{Z}_{26}^{p_1}$ and $y \in \mathbb{Z}_{26}^{p_2}$, `Variant Beaufort` ($k_{\text{var}}$) is exact sign-equivalent to `Vigenère` ($k_{\text{vig}} \equiv -k_{\text{var}} \pmod{26}$) independently in each layer. Because `STD` and `KRYPTOS` do not commute, the **18** frozen H70 mode configurations collapse into **8** distinguishable canonical configurations:

| Canonical Mode (Inner $\to$ Outer) | Multiplicity in 18 H70 Modes | Equivalent H70 Modes |
|---|---:|---|
| `STD(Vig) -> KRY(Vig)` | 4 | `(Vig,Vig), (Vig,Var), (Var,Vig), (Var,Var)` |
| `STD(Vig) -> KRY(Beau)` | 2 | `(Vig,Beau), (Var,Beau)` |
| `STD(Beau) -> KRY(Vig)` | 2 | `(Beau,Vig), (Beau,Var)` |
| `STD(Beau) -> KRY(Beau)` | 1 | `(Beau,Beau)` |
| `KRY(Vig) -> STD(Vig)` | 4 | `(Vig,Vig), (Vig,Var), (Var,Vig), (Var,Var)` |
| `KRY(Vig) -> STD(Beau)` | 2 | `(Vig,Beau), (Var,Beau)` |
| `KRY(Beau) -> STD(Vig)` | 2 | `(Beau,Vig), (Beau,Var)` |
| `KRY(Beau) -> STD(Beau)` | 1 | `(Beau,Beau)` |
| **Total** | **18** | **8 distinguishable canonical modes** |

---

## 3. Verification & Validation

1. **Small-Modulus Exhaustive Cross-Check (`m = 6`, non-commuting alphabets `ABCDEF` & `CAFDBE`, `p1, p2 in 2..4`, 108 test cases):**
   - **108 / 108 exact count matches** against brute-force $6^{p_1 + p_2}$ enumeration, covering zero solutions (`35`), unique solutions (`14`), many solutions (`59`), cycles (`88`), acyclic trees (`20`), and parallel edges (`36`, `p1 == p2`).
   - Exact `18 -> 8` sign-equivalence independently verified on K4 at `(5, 7)` and `(11, 12)`.
2. **Planted 97-Char Positive Controls:** **24 / 24 PASS** across all 8 canonical modes and `(5, 6)` (cyclic), `(7, 7)` (parallel), `(11, 12)` (long/near-acyclic), each verified by full 97-character forward re-encryption.

---

## 4. Exact K4 Results, BC-Only Forced ENE (Including Root Domain) & 999 Shuffles

### 4.1 H70 Part A + Part B (`129` Period Pairs $\times$ `8` Canonical = `1,032` Canonical / `2,322` H70-Mode Settings)

| Diagnostic (Fixed Preregistered) | K4 Observed | 999-Shuffle Mean | Median | p05 | p95 | Empirical $p$ |
|---|---:|---:|---:|---:|---:|---:|
| `n_joint_can` (joint 24-crib feasible, canonical) | **0** | 0.649 | 0 | 0 | 2 | **1.00000** |
| `n_joint_18` (joint 24-crib feasible, 18 H70 modes) | **0** | 1.449 | 0 | 0 | 6 | **1.00000** |
| `min_p_sum` (min $p_1 + p_2$ feasible; `999` = none) | **999** | 532.96 | 999 | 23 | 999 | **1.00000** |
| `bc_s_hits` (BC-only forced ENE singletons, $|S_i|=1$) | **10 / 429** (2.33%) | 16.240 | 15 | 8 | 27 | **0.88300** |
| `bc_d_hits` (BC-only root-domain hits, $1 \le |S_i| < 26$) | **2,189 / 4,246** | 2,091.10 | 2,090 | 1,844 | 2,343 | **0.25800** |
| `bc_info_gain` (root-domain info gain, nats) | **1,412.39** | 1,343.78 | 1,340.87 | 1,178.09 | 1,516.87 | **0.25000** |

- **Joint vs. BC-only counts in H70 Part A+B:** `0 / 1,032` canonical joint-feasible vs. `694 / 1,032` canonical BC-only feasible.

### 4.2 Full Extended `p1, p2 in 2..26` Sweep & Long-Period Boundary Calibration (`p1 + p2 <= 24`, 999 Shuffles)

- **Full `2..26 x 2..26` (`5,000` canonical / `11,250` H70-mode):**
  - Joint feasible: **`2,190 / 5,000`** canonical (`4,920 / 11,250` H70-mode).
  - BC-only feasible: **`4,662 / 5,000`** canonical (`10,488 / 11,250` H70-mode).
- **999-Shuffle Boundary Calibration (`p1 + p2 <= 24`):**
  - `min p1 + p2`: K4 = **`23`** vs. control median = `23` (**$p = 0.959$**).
  - Canonical count at `p1 + p2 <= 23`: K4 = **`1`** vs. control mean = `3.165`, p95 = `6` (**$p = 0.959$**).
  - Canonical count at `p1 + p2 <= 24`: K4 = **`11`** vs. control mean = `14.267`, p95 = `19` (**$p = 0.916$**).

### 4.3 Representative Long-Period Survivor Full Forward Re-Encryption Check
- **Tightest K4 survivor (`p1 + p2 = 23`):** `STD(Vig) -> KRY(Vig)`, `p1 = 10, p2 = 13`, exact `total_solutions = 1`, `free_vars = 0`, `cyclomatic_number = 2`.
  - `k1_shifts = [17, 3, 2, 14, 25, 11, 22, 3, 14, 15]`, `k2_shifts = [20, 8, 13, 22, 17, 16, 11, 18, 24, 8, 14, 16, 18]`.
  - Full 97-char plaintext: `NHEAUXKDUDJOHRXIRRYHXEASTNORTHEASTBKGEKQKXBUVXEOUYQUQOCWBIRHDQOBERLINCLOCKJOUYAUUNKCUJCDWZRONSHYI`.
  - **Forward re-encryption:** `encrypt(pt, k1, k2) == K4_CIPHERTEXT` **verified exact (`97/97`)**; `24/24` cribs match.
  - **Diagnostics:** `IoC = 0.04446`, `chi2_english = 475.2`, BC-only forced ENE = **`0 / 0`** singleton and **`0 / 0`** root-domain restricted (BC leaves $26^{12} \approx 9.54 \times 10^{16}$ key pairs). Pure underdetermined degrees-of-freedom noise — **not a K4 solution**.
