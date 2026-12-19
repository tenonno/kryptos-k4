# Preregistered Specification: Hand-Executable Group-Feedback Switching-Table Family for Kryptos K4

**Status:** FIXED BEFORE COMPUTING K4 RESULTS (do not expand grids after observing results)  
**Scope:** Public Kryptos K4 ciphertext (97 letters) and public cribs only (`EASTNORTHEAST` at 0-based indices `21..33`, `BERLINCLOCK` at `63..73`). No Berlin Clock material, no leaked plaintext, no transposition.

---

## 1. Prior-Work Overlap Audit

Before fixing this specification, we inspected the following repository experiments for overlap:

| Prior Experiment | Mechanism Tested | Overlap with This Family |
|---|---|---|
| `experiments/h29_rotors_disks.py` | Alberti periodic/single-char-trigger/Kryha cyclic disk stepping (including 26! single-inner-disk bijection proof), Jefferson/Bazeries wheel cylinder ($B=10..36$), non-reflector 1- and 2-rotor Hebern machines. | **None.** H29 uses a single cyclically shifted disk (or fixed-offset wheel cylinder), never $M \in \{3..8\}$ independent arbitrary bijections switched by preceding ciphertext-group properties. |
| `experiments/h36_affine_poly_ragbaby.py` | Periodic affine ($p=1..20$), short periodic Vig/Beau/Var ($p=2..12$) with *character-level* conditional key-skip (vowel/consonant/single-letter pause or skip-2), and 26-letter Ragbaby. | **None.** H36 Part B uses character-level triggers on shift-based polyalphabetic keys, not group-level ciphertext properties or arbitrary bijections. |
| `experiments/h58_irregular_nonperiodic.py` | Irregular transpositions (Myszkowski, VIC disrupted, Amsco, Swagman) $\times$ PT/CT Autokey ($L=1..12$) and Progressive Key ($p=2..12$). | **None.** Transposition $\times$ shift substitution; our family has zero transposition and uses group-feedback arbitrary bijections. |
| `experiments/h69_datadep_4x31_2d.py` | Data-dependent letter-attribute bucket *transpositions* and physical 4$\times$31 sculpture 2D *transpositions* $\times$ periodic/autokey Vig/Beau/Var. | **None in mechanism.** Uses 4$\times$31 layout and letter attributes for transposition, not substitution-table switching. |
| `experiments/row_phase_cribs.py` | Physical-row (4+31+31+31) key restart and row-dependent phase for periodic Vig/Beau ($p=1..26$) over A–Z and KRYPTOS. | **Adjacent boundary only.** Shares the physical 4+31+31+31 line segmentation; our `PL` + `step_*` modes generalize row-dependent phase to $M \in \{3..8\}$ arbitrary bijections driven explicitly by the preceding physical ciphertext line. |

---

## 2. Cipher Family Definition

Let $C = C_0 C_1 \dots C_{96} \in \Sigma^{97}$ ($\Sigma = \{\text{A}, \dots, \text{Z}\}$) be the ciphertext and $P = P_0 P_1 \dots P_{96} \in \Sigma^{97}$ be the plaintext.  
There is **no transposition**: $C_i = T_{t(i)}(P_i)$, where $T_0, T_1, \dots, T_{M-1} \in S_{26}$ are $M$ **arbitrary, independent bijections** on $\Sigma$, and $t(i) \in \{0, \dots, M-1\}$ is the table index active at position $i$.

### 2.1 Causality and Hand-Executability
Positions $0..96$ are partitioned into ordered contiguous writing groups $G_0, G_1, \dots, G_{K-1}$.
- Group $G_0$ starts in initial table state $s_0 \in \{0, \dots, M-1\}$.
- After encrypting group $G_{g-1}$ to obtain its ciphertext string $C_{G_{g-1}}$, the operator computes an integer property $\Delta(C_{G_{g-1}})$ of that preceding ciphertext group and advances to group state $s_g \in \{0, \dots, M-1\}$ for group $G_g$.
- Because $C_{G_{g-1}}$ is completely known to both encrypter (immediately after encrypting $G_{g-1}$) and decrypter (from the received ciphertext), the entire table-index schedule $t(0..96)$ is **100% deterministic from $C$ and $s_0$ alone**, and decryption is uniquely invertible via $P_i = T_{t(i)}^{-1}(C_i)$.

### 2.2 Invariance to Initial State $s_0$
- For all **additive** transition modes (`const_add`, `step_add_cont`, `step_add_reset`), changing $s_0 \mapsto (s_0 + c) \bmod M$ shifts every $t(i) \mapsto (t(i) + c) \bmod M$. Because $\{T_0, \dots, T_{M-1}\}$ are arbitrary unlabeled bijections, this is an exact symmetry (table relabeling). Thus $s_0 = 0$ is fixed **without loss of generality**.
- For **direct** transition modes (`const_direct`, `step_direct`), $s_g$ for all $g \ge 1$ is independent of $s_0$. Since $G_0$ (`0..4` in `G5` and `0..3` in `PL`) contains **no crib positions**, crib compatibility and BC$\to$ENE predictions are completely independent of $s_0$. We fix $s_0 = 0$.

---

## 3. Fixed Preregistered Grid (720 Rules)

### 3.1 Writing-Group Partitions (2)
1. **`G5` (5-letter telegram groups):** 20 groups: $G_g = [5g, 5g+4]$ for $g = 0..18$ (length 5) and $G_{19} = [95, 96]$ (length 2).
2. **`PL` (Physical sculpture lines, 4+31+31+31):** 4 groups matching Kryptos panel rows 25–28:
   - $G_0 = [0..3]$ (len 4, `OBKR`)
   - $G_1 = [4..34]$ (len 31)
   - $G_2 = [35..65]$ (len 31)
   - $G_3 = [66..96]$ (len 31)

### 3.2 Table Counts (6)
- $M \in \{3, 4, 5, 6, 7, 8\}$.

### 3.3 Within-Group Usage and Inter-Group Transition Modes (5)
Let $k \in \{0, \dots, |G_g| - 1\}$ be the 0-based offset of position $i$ within group $G_g$, and $\Delta_{g-1} = \Delta(C_{G_{g-1}})$ for $g \ge 1$:
1. **`const_add`**: $t(i) = s_g$, with $s_g = (s_{g-1} + \Delta_{g-1}) \bmod M$.
2. **`const_direct`**: $t(i) = s_g$, with $s_g = \Delta_{g-1} \bmod M$.
3. **`step_add_cont`**: $t(i) = (s_g + k) \bmod M$, with $s_g = (s_{g-1} + |G_{g-1}| + \Delta_{g-1}) \bmod M$.
4. **`step_add_reset`**: $t(i) = (s_g + k) \bmod M$, with $s_g = (s_{g-1} + \Delta_{g-1}) \bmod M$.
5. **`step_direct`**: $t(i) = (s_g + k) \bmod M$, with $s_g = \Delta_{g-1} \bmod M$.

### 3.4 Preceding Ciphertext Group Properties $\Delta(G)$ (12)
For any non-empty ciphertext group string $G$:
1. `vowels_aeiou`: $\#\{c \in G : c \in \{\text{A,E,I,O,U}\}\}$
2. `vowels_aeiouy`: $\#\{c \in G : c \in \{\text{A,E,I,O,U,Y}\}\}$
3. `distinct_count`: $|\{c : c \in G\}|$
4. `repeat_count`: $|G| - |\{c : c \in G\}|$
5. `first_rank_std`: 0-based A–Z rank of $G[0]$ (`A=0..Z=25`)
6. `last_rank_std`: 0-based A–Z rank of $G[-1]$ (`A=0..Z=25`)
7. `first_rank_std1`: 1-based A–Z rank of $G[0]$ (`A=1..Z=26`)
8. `last_rank_std1`: 1-based A–Z rank of $G[-1]$ (`A=1..Z=26`)
9. `first_rank_kry`: 0-based KRYPTOS-alphabet rank of $G[0]$ (`KRYPTOSABCDEFGHIJLMNQUVWXZ`)
10. `last_rank_kry`: 0-based KRYPTOS-alphabet rank of $G[-1]$
11. `sum_rank_std`: $\sum_{c \in G} \text{rank}_{\text{A-Z},0}(c)$
12. `first_plus_last_std`: $\text{rank}_{\text{A-Z},0}(G[0]) + \text{rank}_{\text{A-Z},0}(G[-1])$

**Total preregistered rule count:** $2 \times 6 \times 5 \times 12 = 720$.  
*(Note: under `const_direct` and `step_direct`, `first_rank_std1` and `last_rank_std1` shift all $s_g$ ($g \ge 1$) by $+1 \bmod M$ relative to their 0-based counterparts, yielding identical crib partitions; we report both raw counts over all 720 rules and deduplicated partition counts.)*

---

## 4. Evaluation Protocol and Classification

### 4.1 Exact Contradiction vs. Compatible State Classification
Given a schedule $t(0..96)$ and the 24 crib pairs $\{(P_i, C_i) : i \in \mathcal{I}_{\text{crib}}\}$, group pairs by table $m = t(i)$:
- **Exact Contradiction:** There exists $m$ and $i < j$ with $t(i) = t(j) = m$ such that either ($P_i = P_j$ and $C_i \neq C_j$, a **P-conflict**) or ($C_i = C_j$ and $P_i \neq P_j$, a **C-conflict**). We compute:
  - Total conflicting unordered pairs (`p_conflicts`, `c_conflicts`, `total_conflicts`).
  - Exact maximum consistent cribs (`max_consistent_cribs` $\le 24$) via exact maximum-weight bipartite matching per table.
  - First witness pair $(i, j)$ for human verification.
- **Compatible State (`total_conflicts == 0`, `max_consistent_cribs == 24`):**
  - Let `repeated_exact_pairs` be the number of unordered crib pairs $\{i, j\}$ with $t(i) = t(j)$ and $(P_i, C_i) = (P_j, C_j)$. (In any compatible state, every shared-$P$ pair is also a shared-$C$ pair.)
  - **Unconstrained Compatible State:** `total_conflicts == 0` AND `repeated_exact_pairs == 0` (no letter repeats in either $P$ or $C$ within any table, so the bijection property is never actually tested by a repeated mapping).
  - **Constrained Compatible State:** `total_conflicts == 0` AND `repeated_exact_pairs >= 1` (at least one repeated mapping confirmed across crib positions in the same table). We separately report `cross_crib_agreements` (agreements spanning `EASTNORTHEAST` and `BERLINCLOCK`).

### 4.2 BERLINCLOCK-Trained Forced EASTNORTHEAST Predictions
For every rule:
1. Train partial bijections $T_0^{\text{BC}}, \dots, T_{M-1}^{\text{BC}}$ on `BERLINCLOCK` ($i \in [63..73]$) only.
2. Flag whether `BERLINCLOCK` itself is bijection-consistent (`bc_consistent`).
3. For every `bc_consistent` rule, evaluate on `EASTNORTHEAST` ($i \in [21..33]$, 13 positions):
   - **Decryption direction (CT $\to$ PT):** position $i$ is covered iff $C_i \in \text{Ran}(T_{t(i)}^{\text{BC}})$; hit iff $(T_{t(i)}^{\text{BC}})^{-1}(C_i) = P_i$. Report hits / coverage denominator $D_{\text{dec}}$ (and coverage fraction $D_{\text{dec}}/13$).
   - **Encryption direction (PT $\to$ CT):** position $i$ is covered iff $P_i \in \text{Dom}(T_{t(i)}^{\text{BC}})$; hit iff $T_{t(i)}^{\text{BC}}(P_i) = C_i$. Report hits / coverage denominator $D_{\text{enc}}$.
   - **Combined bijection test:** position $i$ is covered iff $C_i \in \text{Ran}(T_{t(i)}^{\text{BC}})$ OR $P_i \in \text{Dom}(T_{t(i)}^{\text{BC}})$; hit iff both agree with $(P_i, C_i)$ (else contradiction). Report hits / $D_{\text{any}}$.

### 4.3 Synthetic Generated-Encryption Verification
Before running on K4, verify:
1. Exact invertibility `decrypt(encrypt(P)) == P` across all 720 rules on synthetic 97-char plaintexts.
2. Recovery test on 30 planted synthetic encryptions (spanning both `G5` and `PL`, all 5 modes, and $M \in \{3..8\}$) containing `EASTNORTHEAST` at `21..33` and `BERLINCLOCK` at `63..73`: confirm the true planted rule achieves `total_conflicts == 0` (`24/24`) and 100% accuracy on all BC-covered ENE predictions.

### 4.4 Whole-Pipeline Fixed-Composition Shuffled Controls
- Run `N_CONTROLS = 1000` ($\ge 999$) independent fixed-composition random permutations of `K4_CIPHERTEXT` (fixed PRNG seed `20261207`).
- For each shuffled ciphertext, execute the **entire 720-rule pipeline** (recomputing all ciphertext group properties $\Delta(C_{g-1})$ and schedules $t(0..96)$ from the shuffled ciphertext).
- Compute empirical one-sided p-values $p = (1 + \#\{\text{control} \ge \text{K4}\}) / (N_{\text{controls}} + 1)$ for:
  - Number of compatible rules (total, constrained, unconstrained).
  - Maximum `repeated_exact_pairs` among compatible rules.
  - Maximum `cross_crib_agreements` among compatible rules.
  - Maximum `max_consistent_cribs` across all 720 rules.
  - Total and maximum BC-trained forced ENE hits (decryption direction and combined) among BC-consistent rules.

### 4.5 Resource & Reproducibility Constraints
- Maximum 2 CPU cores (single-threaded execution preferred for determinism; BLAS threads capped to 1).
- All code, specification, JSON results, and markdown report stored exclusively under `experiments/group_feedback/`.
- No post-hoc grid expansion.
