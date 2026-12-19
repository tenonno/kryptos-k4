# Investigation Report: Hand-Executable Group-Feedback Switching-Table Family for Kryptos K4

**Specification:** [SPEC.md](SPEC.md) (fixed before K4 evaluation; zero post-hoc grid expansion)  
**Reproducible Code:** [run_group_feedback.py](run_group_feedback.py), [verify_reductions.py](verify_reductions.py)  
**Raw Results:** [results.json](results.json)  
**Runtime / Compute:** 8.73 s total on 1 CPU core (`OMP/OPENBLAS/MKL_NUM_THREADS=1`).

---

## 1. Executive Verdict

**No viable K4 candidates.** Across all **720 preregistered hand-executable group-feedback switching-table rules** (2 writing-group partitions $\times$ 6 table counts $M \in \{3..8\}$ $\times$ 5 transition modes $\times$ 12 preceding-ciphertext-group properties; 363 unique crib partitions), **682 rules yield exact bijection contradictions**. All **38 compatible rules** occur exclusively in letter-stepping modes (`step_*`) at large table counts $M \in \{6, 7, 8\}$:
- **30** are **compatible unconstrained states** (0 repeated `(P, C)` pairs tested; 132–184 free bijection entries).
- **8** are **compatible constrained states**, every single one relying solely on K4's lone matching crib pair `(pos 27, pos 65): R -> P` (`repeated_exact_pairs = 1`, 133–185 free entries).
- **1,000 whole-pipeline fixed-composition shuffled controls** confirm that K4's compatibility counts, constrained-compatible counts, and BERLINCLOCK-trained forced EASTNORTHEAST predictions are **statistically indistinguishable from random fixed-composition shuffles** ($p = 0.1618$ for total compatible, $p = 0.0699$ for constrained compatible, $p = 0.1269$ for BC$\to$ENE forced hits, $p = 0.1778$ for max BC$\to$ENE hits).

Furthermore, we derive **four machine-verified, human-verifiable impossibility theorems and reductions** (Section 6) proving that:
1. **ALL** group-constant switching-table rules on `PL` (4+31+31+31) and `G5` (5-letter telegram groups) are impossible for **any** $M \ge 1$ and **any** inter-group feedback function $\Delta$.
2. **ALL** `PL` letter-stepping rules for $M \in \{3, 4, 5\}$ are impossible for **any** inter-line feedback function $\Delta$.
3. Across K4's 24 cribs, `(27, 65): R -> P` is the **only** identical `(P, C)` pair, capping any switching-table rule at $\le 1$ repeated-pair confirmation and $\le 1$ BC-trained forced ENE hit.

---

## 2. Prior-Work Overlap Summary

Inspected prior repository experiments before fixing `SPEC.md`:
- `experiments/h29_rotors_disks.py`: Alberti cyclic disk (periodic, single-char trigger, Kryha), Jefferson wheel cylinder, 1-/2-rotor Hebern. **No overlap** (never $M \in \{3..8\}$ independent arbitrary bijections switched by preceding ciphertext-group properties).
- `experiments/h36_affine_poly_ragbaby.py`: Periodic affine ($p=1..20$), character-level conditional key-skip on Vig/Beau/Var ($p=2..12$), Ragbaby. **No overlap** (character-level shift triggers, not group-level properties or arbitrary bijections).
- `experiments/h58_irregular_nonperiodic.py`: Irregular transpositions $\times$ Autokey / Progressive Key. **No overlap** (transposition + shift substitution).
- `experiments/h69_datadep_4x31_2d.py`: Data-dependent bucket *transpositions* and 4$\times$31 2D *transpositions* $\times$ periodic/autokey Vig/Beau/Var. **No overlap in mechanism** (no transposition here).
- `experiments/row_phase_cribs.py`: Physical 4+31+31+31 row-phase restart for periodic Vig/Beau ($p=1..26$). **Adjacent boundary only**: our `PL` + `step_*` sub-family generalizes physical-row phase shifts to arbitrary bijections ($M=3..8$) driven explicitly by the preceding physical ciphertext line.

---

## 3. Synthetic Generated-Encryption Verification

Before evaluating K4, `run_group_feedback.py` executed two synthetic verification suites (seed `19901103`):
1. **Full-grid roundtrip test:** `decrypt(encrypt(P)) == P` passed on **720 / 720** preregistered rules with random arbitrary bijections and random initial states $s_0 \in \{0..M-1\}$.
2. **Planted crib recovery test (30 synthetic encryptions across `G5`/`PL`, all 5 modes, $M=3..8$):**
   - **30 / 30** planted rules recovered with 0 contradictions (`24/24` consistent cribs) when evaluated with $s_0 = 0$ (confirming exact $s_0$-invariance).
   - **23 / 23 (100.0%)** accuracy on all BERLINCLOCK-trained forced EASTNORTHEAST predictions across the 30 planted cases.

---

## 4. K4 Results: Contradictions vs. Compatible States & BC$\to$ENE Predictions

### 4.1 Breakdown by Writing-Group Scheme and Mode

| Scheme | Mode | Rules | Contradictions | Compatible (Constrained / Unconstrained) | Max Consistent Cribs | BC-Consistent Rules | BC$\to$ENE Forced Hits / Denom (Dec) | BC$\to$ENE Hits / Denom (Any) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `G5` | `const_add` | 72 | 72 | 0 (0 / 0) | 21 / 24 | 0 / 72 | 0 / 0 | 0 / 0 |
| `G5` | `const_direct` | 72 | 72 | 0 (0 / 0) | 21 / 24 | 0 / 72 | 0 / 0 | 0 / 0 |
| `G5` | `step_add_cont` | 72 | 65 | 7 (2 / 5) | 24 / 24 | 36 / 72 | 10 / 45 | 10 / 58 |
| `G5` | `step_add_reset` | 72 | 71 | 1 (0 / 1) | 24 / 24 | 42 / 72 | 12 / 68 | 12 / 86 |
| `G5` | `step_direct` | 72 | 71 | 1 (0 / 1) | 24 / 24 | 41 / 72 | 1 / 53 | 1 / 87 |
| `PL` | `const_add` | 72 | 72 | 0 (0 / 0) | 15 / 24 | 0 / 72 | 0 / 0 | 0 / 0 |
| `PL` | `const_direct` | 72 | 72 | 0 (0 / 0) | 15 / 24 | 0 / 72 | 0 / 0 | 0 / 0 |
| `PL` | `step_add_cont` | 72 | 61 | 11 (2 / 9) | 24 / 24 | 44 / 72 | 4 / 35 | 4 / 70 |
| `PL` | `step_add_reset` | 72 | 61 | 11 (4 / 7) | 24 / 24 | 41 / 72 | 10 / 49 | 10 / 76 |
| `PL` | `step_direct` | 72 | 65 | 7 (0 / 7) | 24 / 24 | 39 / 72 | 3 / 41 | 3 / 73 |
| **Total** | **All** | **720** | **682** | **38 (8 / 30)** | **24 / 24** | **243 / 720** | **40 / 291** | **40 / 450** |

### 4.2 Breakdown by Table Count $M$

| $M$ | Rules | Contradictions | Compatible (Constrained / Unconstrained) | Max Consistent Cribs | BC-Consistent | BC$\to$ENE Dec Hits / Denom |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 120 | 120 | 0 (0 / 0) | 23 / 24 | 17 / 120 | 9 / 39 |
| 4 | 120 | 120 | 0 (0 / 0) | 22 / 24 | 21 / 120 | 4 / 35 |
| 5 | 120 | 120 | 0 (0 / 0) | 23 / 24 | 40 / 120 | 7 / 51 |
| 6 | 120 | 111 | 9 (1 / 8) | 24 / 24 | 54 / 120 | 5 / 56 |
| 7 | 120 | 109 | 11 (5 / 6) | 24 / 24 | 53 / 120 | 12 / 66 |
| 8 | 120 | 102 | 18 (2 / 16) | 24 / 24 | 58 / 120 | 3 / 44 |

### 4.3 BERLINCLOCK-Trained Forced EASTNORTHEAST Prediction Summary
Across all **243 / 720** rules where `BERLINCLOCK` (`63..73`) is internally bijection-consistent (representing $243 \times 13 = 3{,}159$ held-out `EASTNORTHEAST` positions):
- **Decryption direction (CT $\to$ PT):** **40 / 291** hits (13.75% of covered positions; coverage = 291 / 3,159 = **9.21%**).
- **Encryption direction (PT $\to$ CT):** **40 / 204** hits (19.61% of covered positions; coverage = 204 / 3,159 = **6.46%**).
- **Combined bijection test (either CT or PT in BC table):** **40 / 450** hits (8.89%; 410 contradictions; coverage = 450 / 3,159 = **14.25%**).
- **Maximum forced hits in any single rule:** **1 / 13** (always pos 27 `R -> P` predicted from pos 65 `R -> P`).

### 4.4 The 8 Compatible Constrained Rules
All 8 compatible constrained rules (representing 8 distinct crib partitions out of 27 unique compatible partitions) have `repeated_exact_pairs = 1`, `cross_crib_agreements = 1` (solely pos 27 & pos 65 `R -> P`), `BC->ENE = 1/1`, and 133–185 free bijection entries:
- `G5`, $M=7$, `step_add_cont`, `last_rank_std1` (159/182 free)
- `G5`, $M=7$, `step_add_cont`, `sum_rank_std` (159/182 free)
- `PL`, $M=6$, `step_add_cont`, `first_plus_last_std` (133/156 free)
- `PL`, $M=7$, `step_add_reset`, `vowels_aeiouy` (159/182 free)
- `PL`, $M=7$, `step_add_reset`, `last_rank_std` (159/182 free)
- `PL`, $M=7$, `step_add_reset`, `first_rank_kry` (159/182 free)
- `PL`, $M=8$, `step_add_reset`, `sum_rank_std` (185/208 free)
- `PL`, $M=8$, `step_add_cont`, `first_plus_last_std` (185/208 free)

---

## 5. Whole-Pipeline Fixed-Composition Shuffled Controls ($N = 1{,}000$)

Each of 1,000 controls (seed `20261207`, runtime 8.43 s) randomly permuted the 97 characters of `K4_CIPHERTEXT` (preserving exact letter frequencies) and executed the entire 720-rule pipeline from scratch. Empirical one-sided $p = (1 + \#\{\text{ctrl} \ge \text{K4}\}) / 1001$:

| Metric | K4 | Ctrl Mean | Ctrl Median | Ctrl p95 | Ctrl Max | $p(\text{ctrl} \ge \text{K4})$ |
|---|---:|---:|---:|---:|---:|---:|
| `n_compatible` (all 720 rules) | 38 | 24.243 | 23 | 48 | 70 | **0.16184** |
| `n_compat_constrained` | 8 | 1.330 | 0 | 9 | 25 | **0.06993** |
| `n_compat_unconstrained` | 30 | 22.913 | 22 | 45 | 70 | **0.27373** |
| `n_compat_g5` | 9 | 9.524 | 8 | 23 | 42 | **0.46154** |
| `n_compat_pl` | 29 | 14.719 | 14 | 31 | 55 | **0.07293** |
| `n_compat_const` | 0 | 2.326 | 0 | 14 | 32 | **1.00000** |
| `n_compat_step` | 38 | 21.917 | 21 | 44 | 70 | **0.10589** |
| `max_rep_compat` | 1 | 0.249 | 0 | 1 | 2 | **0.23377** |
| `max_cross_compat` | 1 | 0.162 | 0 | 1 | 2 | **0.15584** |
| `max_consistent_all` | 24 | 23.993 | 24 | 24 | 24 | **0.99301** |
| `n_bc_consistent` | 243 | 267.040 | 266 | 382 | 473 | **0.62238** |
| `bc_total_h_dec` (BC$\to$ENE hits) | 40 | 9.332 | 0 | 62 | 137 | **0.12687** |
| `bc_total_d_dec` (Dec denom) | 291 | 248.710 | 232 | 498 | 1029 | **0.34565** |
| `bc_total_d_enc` (Enc denom) | 204 | 233.579 | 229 | 362 | 484 | **0.62138** |
| `bc_total_d_any` (Any denom) | 450 | 456.830 | 444 | 776 | 1284 | **0.49051** |
| `bc_max_h_dec` | 1 | 0.194 | 0 | 1 | 2 | **0.17782** |

Every single metric is well within the null distribution ($p > 0.069$ everywhere; no metric reaches even nominal $p < 0.05$ before multiple-testing correction).

---

## 6. Human-Verifiable Contradictions and Class Reductions

All statements below are independently verified by `verify_reductions.py` and checkable by hand directly from K4's public cribs (`21..33: EASTNORTHEAST -> FLRVQQPRNGKSS`, `63..73: BERLINCLOCK -> NYPVTTMZFPK`).

### Theorem 1: Universal Impossibility of Physical-Line (`PL`) Group-Constant Rules
*For **any** table count $M \ge 1$, **any** arbitrary bijections $T_0, \dots, T_{M-1} \in S_{26}$, and **any** inter-line switching rule $\Delta$:*
- Physical line $G_1 = [4..34]$ contains all 13 positions of `EASTNORTHEAST`. Holding one bijection constant across $G_1$ immediately fails **6 P-conflicts** and **3 C-conflicts**, e.g. pos 21 (`E->F`) vs. pos 30 (`E->G`) and pos 23 (`S->R`) vs. pos 28 (`T->R`).
- Physical line $G_3 = [66..96]$ contains `LINCLOCK`. Holding one bijection constant across $G_3$ fails **2 P-conflicts** and **1 C-conflict**: pos 66 (`L->V`) vs. pos 70 (`L->Z`), pos 69 (`C->M`) vs. pos 72 (`C->P`), and pos 67 (`I->T`) vs. pos 68 (`N->T`).
- **Consequence:** No `PL` group-constant switching-table cipher can achieve $> 15/24$ consistent cribs or be `BERLINCLOCK`-consistent.

### Theorem 2: Universal Impossibility of 5-Letter Group (`G5`) Group-Constant Rules
*For **any** $M \ge 1$, **any** arbitrary bijections, and **any** inter-group switching rule $\Delta$:*
Three disjoint ciphertext-double C-conflicts lie **strictly inside single 5-letter telegram groups**:
1. Group $G_5 = [25..29]$ (`NORTH -> QQPRN`): pos 25 (`N->Q`) vs. pos 26 (`O->Q`).
2. Group $G_6 = [30..34]$ (`EAST? -> GKSS?`): pos 32 (`S->S`) vs. pos 33 (`T->S`).
3. Group $G_{13} = [65..69]$ (`RLINC -> PVTTM`): pos 67 (`I->T`) vs. pos 68 (`N->T`).

Because each pair shares the same 5-letter group and therefore the same bijection, at least one position in each of the 3 disjoint pairs must fail.  
- **Consequence:** No `G5` group-constant switching-table cipher can exceed $24 - 3 = 21/24$ consistent cribs or be `BERLINCLOCK`-consistent (since `67/68` is inside `BERLINCLOCK`).

### Theorem 3: Universal Impossibility of `PL` Letter-Stepping Rules for $M \in \{3, 4, 5\}$
*For **any** inter-line feedback function $\Delta$ and **any** arbitrary bijections:*
Within a single physical line, letter-stepping assigns positions $a, b$ to the same table whenever $(b - a) \equiv 0 \pmod M$:
- **$M = 3$:** Pos 21 (`E->F`) and pos 30 (`E->G`) lie in $G_1$ with $30 - 21 = 9 \equiv 0 \pmod 3$ (plus 4 other within-line conflicts).
- **$M = 4$:** Pos 24 (`T->V`) and pos 28 (`T->R`) lie in $G_1$ with $28 - 24 = 4 \equiv 0 \pmod 4$; pos 66 (`L->V`) and pos 70 (`L->Z`) lie in $G_3$ with $70 - 66 = 4 \equiv 0 \pmod 4$.
- **$M = 5$:** Pos 23 (`S->R`) and pos 28 (`T->R`) lie in $G_1$ with $28 - 23 = 5 \equiv 0 \pmod 5$; pos 28 (`T->R`) and pos 33 (`T->S`) lie in $G_1$ with $33 - 28 = 5 \equiv 0 \pmod 5$.
- **Consequence:** Zero `PL step_*` rules can be crib-compatible for $M \in \{3, 4, 5\}$, regardless of $\Delta$.

### Theorem 4: Exact K4 Crib-Graph Reduction for $M \in \{6, 7, 8\}$
Across all 24 K4 crib pairs, there are **12** forbidden same-table P-conflict pairs, **10** forbidden same-table C-conflict pairs, and **exactly ONE** identical `(P, C)` pair: `(pos 27, pos 65): R -> P`.
- Therefore, **no** arbitrary-bijection switching-table rule (of any $M$ or $\Delta$) can ever achieve more than `1` repeated-pair confirmation or more than `1` BC-trained forced ENE prediction hit.
- For $M \in \{6, 7, 8\}$, assigning 24 crib positions across $M$ tables with $26M \in \{156, 182, 208\}$ free entries simply reduces to proper $M$-coloring of a sparse 24-vertex conflict graph (22 edges), which succeeds routinely by chance in fixed-composition shuffles (mean 24.24 compatible rules per 720-rule sweep; K4's 38 has $p = 0.1618$).

---

## 7. Arithmetic and Checking Caveats

1. **Duplicate Crib Partitions under `direct` Modes:** Under `const_direct` and `step_direct`, `first_rank_std1` and `last_rank_std1` add $+1 \pmod M$ to all $s_g$ ($g \ge 1$) relative to `first_rank_std` and `last_rank_std`, producing identical crib partitions up to table relabeling (720 rules $\to$ 363 unique crib partitions; 38 compatible rules $\to$ 27 unique crib partitions). Under `*_add*` modes, $+1$ accumulates across groups and produces distinct schedules. Both K4 and all 1,000 shuffled controls are evaluated over the exact same 720-rule menu, so empirical p-values remain exact.
2. **Initial State $s_0 = 0$:** Exact without loss of generality for all additive modes (global table relabeling symmetry) and exact on all 24 cribs for direct modes (group $G_0$ contains no crib positions in either `G5` or `PL`).
3. **Zero-Inflated Control Tails:** For `n_compat_constrained` (ctrl median 0, mean 1.33, p95 9) and `bc_total_h_dec` (ctrl median 0, mean 9.33, p95 62), the control distribution is bimodal because $\sim 80\%$ of fixed-composition shuffles have zero cross-crib `(P, C)` matches (yielding 0 hits across all rules), whereas the $\sim 20\%$ that have $\ge 1$ match yield 40–137 hits across rules. Reporting mean, median, p95, max, and exact empirical $p(\text{ctrl} \ge \text{K4})$ avoids any normal-approximation distortion.
4. **Scope Boundary:** This investigation tests arbitrary-bijection switching tables with no transposition and ciphertext-group feedback from the fixed 12-property menu. Plaintext-feedback rules or transposition-coupled hybrids are outside this preregistered family.
