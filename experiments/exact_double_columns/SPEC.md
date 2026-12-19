# Preregistered Specification: Exact Double Ragged Columnar Transposition × Periodic Substitution (`experiments/exact_double_columns`)

**Status:** FIXED BEFORE RUNNING K4 SCAN  
**Compute Budget:** Strictly $\le 2$ threads (`MAX_THREADS = 2`), practical wall-clock cap $\le 90$ minutes; any per-setting timeout is preserved explicitly as `unresolved` (never reported as zero).

---

## 1. Prior-Work Overlap Audit

| Prior Work | Scope | Gap / Distinctness of This Experiment |
|---|---|---|
| `experiments/h09_nicodemus_wide_col.py` | Part C tested only 30 core Kryptos keywords ($900$ keyword pairs, fwd/inv) for double columnar $\times$ periodic sub (`Sub->Trans`, `Trans->Sub`). | Never searched unknown arbitrary column orders $(\pi_1, \pi_2) \in S_{w_1} \times S_{w_2}$ and never tested substitution between transpositions (`T1 -> Sub -> T2`). |
| `experiments/h70_rust_noncomm_double_poly` | Non-commutative mixed-alphabet double polyalphabetic (`STD(p1) <-> KRYPTOS(p2)`). | Zero transposition. |
| `experiments/exact_column_routes` | Exhaustive exact backtracking for **single** ragged columnar ($w = 9..14$) $\times$ periodic sub ($p = 2..12$). | Single transposition only; never tested double columnar composition or middle-layer substitution. |
| `notes/goal_research_log.md` (`k4_rust_lab` Stage 2-2 `double_col` & Stage 4 `guided`) | Heuristic Simulated Annealing (SA) on double columnar (`Sub->Trans` / `Trans->Sub`); blind test (`blind_mode9/results.json`) recovered only 4/10 planted double-columnar cases. | Non-exhaustive heuristic (cannot prove zero solutions) and never tested `T1 -> Sub -> T2`. |

---

## 2. Unambiguous Mathematical Definitions & Deduplication

### 2.1 Single Ragged Unpadded Columnar Transposition $E_{w,\pi}$ and Inverse $D_{w,\pi}$
For text length $N$ (with $N = 97$ on K4) and width $w \ge 2$:
- Let $q = \lfloor N / w \rfloor$ and $r = N \bmod w$.
- Columns $c \in \{0, \dots, r-1\}$ are **long** ($L(c) = q + 1$); columns $c \in \{r, \dots, w-1\}$ are **short** ($L(c) = q$). No padding characters are added.
- Given column read-out order $\pi = (\pi_0, \dots, \pi_{w-1}) \in S_w$, segment $k$ (column $c = \pi_k$) has offset $\text{off}_k = \sum_{j < k} L(\pi_j)$ and length $L(\pi_k)$.
- **Forward (`fwd`, row-write, column-read):** Position map $\tau_{w,\pi}^{\text{fwd}}(\text{row}\cdot w + \pi_k) = \text{off}_k + \text{row}$, so $\text{Out}[\tau(u)] = \text{In}[u]$.
- **Inverse (`inv`, column-write, row-read):** Exact inverse map $\tau_{w,\pi}^{\text{inv}} = (\tau_{w,\pi}^{\text{fwd}})^{-1}$, mapping $\text{off}_k + \text{row} \mapsto \text{row}\cdot w + \pi_k$.

### 2.2 Double Columnar Composition & Three Substitution Layer Locations
Given two transpositions $T_1 = (w_1, \pi_1, d_1)$ and $T_2 = (w_2, \pi_2, d_2)$ with position maps $\tau_1, \tau_2$, and periodic substitution $S_{p, k, \alpha, \text{mode}}$ (unknown key $k \in \mathbb{Z}_{26}^p$, $p \in \{2..12\}$, alphabet $\alpha \in \{\text{STD}, \text{KRY}\}$, mode $\in \{\text{Vig}, \text{Beau}\}$):
- **Variant Beaufort deduplication:** Under wholly unknown $k \in \mathbb{Z}_{26}^p$, Variant Beaufort ($C = P - k \bmod 26$) is exact sign-equivalent to Vigenère ($C = P + k \bmod 26$) via $k \mapsto -k \bmod 26$. We test only `{Vig, Beau}` and report both non-redundant and Variant-inclusive totals.
- **Layer locations (all 3 tested; `T1_S_T2` is genuinely new):**
  1. **`S_T1_T2`** ($P \xrightarrow{S} X \xrightarrow{T_1} Y \xrightarrow{T_2} C$): plaintext position $u$ pairs with ciphertext position $z = \tau_2(\tau_1(u))$ under key residue $u \bmod p$.
  2. **`T1_S_T2`** ($P \xrightarrow{T_1} X \xrightarrow{S} Y \xrightarrow{T_2} C$): plaintext position $u$ pairs with ciphertext position $z = \tau_2(\tau_1(u))$ under intermediate key residue $\tau_1(u) \bmod p$.
  3. **`T1_T2_S`** ($P \xrightarrow{T_1} X \xrightarrow{T_2} Y \xrightarrow{S} C$): plaintext position $u$ pairs with ciphertext position $z = \tau_2(\tau_1(u))$ under ciphertext key residue $z \bmod p$.

### 2.3 Preregistered Width Pairs & Route Directions
- **4 rectangular width pairs in both stage orders (8 ordered pairs):**
  `(5, 8)`, `(8, 5)`, `(6, 8)`, `(8, 6)`, `(5, 9)`, `(9, 5)`, `(6, 9)`, `(9, 6)`.
- **2 canonical route directions:**
  - `fwd_fwd`: $T_1$ is `fwd`, $T_2$ is `fwd` (classical double columnar encryption).
  - `inv_inv`: $T_1$ is `inv`, $T_2$ is `inv` (exact inverse-route double columnar encryption).
- **Total non-redundant settings:**
  $8 \text{ (ordered pairs)} \times 2 \text{ (dirs)} \times 3 \text{ (layers)} \times 2 \text{ (alphabets)} \times 2 \text{ (modes)} \times 11 \text{ (periods)} = \mathbf{2{,}112}$ settings ($\mathbf{3{,}168}$ including Variant Beaufort), covering $1.79 \times 10^{11}$ `(pi1, pi2, setting)` configurations.

---

## 3. Exact Algorithm (Small-Width Outer Enumeration + Large-Width Length-Pattern MRV Backtracking)

For every ordered pair `(w1, w2)` with $\{w_1, w_2\} = \{w_s, w_l\}$ ($w_s \in \{5, 6\}$, $w_l \in \{8, 9\}$):
1. **Case A ($w_1 = w_s \le w_2 = w_l$):** Enumerate every $\pi_1 \in S_{w_1}$ ($120$ or $720$ permutations). Fixing $\pi_1$ fixes all 24 intermediate crib positions $v_u = \tau_1(u)$ and (for `S_T1_T2` and `T1_S_T2`) all 24 key residues $r_u$. Then solve for all exact $\pi_2 \in S_{w_2}$ via length-pattern decomposition ($\binom{w_2}{97 \bmod w_2}$ patterns) + MRV backtracking with immediate key-residue conflict pruning and exact factorial leaf counting $m_L! \cdot m_S!$ for crib-free columns.
2. **Case B ($w_1 = w_l > w_2 = w_s$):** Enumerate every $\pi_2 \in S_{w_2}$ ($120$ or $720$ permutations). Fixing $\pi_2$ fixes the mapping $v \mapsto C_{\tau_2(v)}$ and $z = \tau_2(v)$ for every intermediate position $v \in \{0..96\}$. Then solve for all exact $\pi_1 \in S_{w_1}$ via length-pattern decomposition ($\binom{w_1}{97 \bmod w_1}$ patterns) + MRV backtracking with exact factorial leaf counting.
3. **Timeout Preservation:** Each setting has an explicit wall-clock cutoff (default `120s` per setting, `<= 90 min` global). Any setting hitting its cutoff is recorded with `status = "unresolved"` and exact partial node/witness counts.

---

## 4. Verification, Independent Audit & Calibration Protocol

1. **Brute-Force Small-Analog Oracle:** On a ragged length $N = 29$ (prime, ragged for all widths) with width pairs `(3, 4)` and `(4, 3)` (both `fwd_fwd` and `inv_inv`, all 3 layers, `STD`/`KRY`, `Vig`/`Beau`, $p \in \{2..6\}$), compare our exact solver's solution count against a completely independent brute-force enumeration of all $3! \times 4! = 144$ permutation pairs across all 240 settings (`0` mismatches required).
2. **Synthetic Generated-Text Power Checks:** Plant 24 synthetic 97-char K4-crib ciphertexts covering ALL 4 width pairs in both orders (`(5,8)..(9,6)`), both `fwd_fwd` and `inv_inv`, and all 3 layers (`S_T1_T2`, `T1_S_T2`, `T1_T2_S`) across `p = 2..12`; confirm **24 / 24** exact recovery with verified roundtrip plaintext.
3. **Independent Branch Audit:** Independently verify (via a separate Python script `audit_branch.py`) at least one positive synthetic witness AND one zero-survivor K4 `(w1, w2)` slice by independent brute-force / cross-check.
4. **Survivor Holdout & Matched Shuffles:** For any feasible K4 survivor, compute `BERLINCLOCK`-only trained forced `EASTNORTHEAST` matches and run $\ge 99$ matched fixed-composition shuffles using identical model selection (or run 99 matched shuffles on the `(5, 8)` / `(8, 5)` slice as a baseline null calibration even if K4 has 0 survivors).
