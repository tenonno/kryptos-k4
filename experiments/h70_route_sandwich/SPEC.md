# Preregistered Specification: Exact Bipartite-Graph Sandwich Solver (`PolySub1 -> Route -> PolySub2`) over 24 Physical/K3 Routes (`experiments/h70_route_sandwich`)

**Status:** FIXED BEFORE COMPUTING K4 RESULTS  
**Compute:** Strictly $\le 2$ threads/cores, budget $\le 25$ minutes; no Carter text, no clock routes, no keyword fishing, no registry edits.

---

## 1. Prior-Work Audit (`H48`, `H32`, `H05`)

| Prior Experiment | Exact Scope Covered | What This Experiment Narrows / Leaves Distinct |
|---|---|---|
| `experiments/h48_rust_trans_sub_trans` | `Trans1 -> PolySub(p) -> Trans2` (one periodic substitution between two transpositions), 16-thread SA. | **Opposite sandwich polarity.** We test `PolySub1 -> Route -> PolySub2` (two unknown non-commuting periodic keys around one fixed geometric route) **exactly**. |
| `experiments/h32_sandwich_rowreset.py` | Part A: row-reset/offset without transposition. Part B: `PolySub1 -> Trans -> PolySub2`, but **only 35 fixed Kryptos keywords** for outer `PolySub1` (and columnar/matrix routes, not the 24 `carter_rk_routes` physical/K3 routes). | **Narrows H32 Part B massively:** replaces 35 fixed keywords with **exact exhaustive algebraic closure over all $26^{p_1 + p_2}$ unknown key pairs** on the 24 physical 4/31/31/31 & K3-restricted routes. |
| `experiments/h05_structural_coords.py` | Coordinate/date keys, K0 Morse keys, compound pairs/triples of 14 fixed keywords, and K3-style matrix rotations with 14 fixed keywords (1 substitution layer). | **No overlap** with exact two-key non-commuting sandwich over arbitrary unknown $(k_1, k_2)$. |

---

## 2. Model Definition & Exact Source/Target Key Indexing

Using the 24 independently verified unique routes `r` from `experiments/carter_rk_routes/routes.py` (16 physical 4/31/31/31 routes including identity + 8 K3-restricted routes; zero Carter text):
- Route convention: `r[u]` is the ciphertext/target index receiving plaintext/source index `u`.
- 3-stage sandwich encryption (`a1(m1, p1) -> route r -> a2(m2, p2)` with `a1 != a2 in {STD, KRY}`):
  1. Inner substitution on **source index `u`**: $M_u = \text{enc}_1(P_u, x_{u \bmod p_1})$.
  2. Intermediate permutation: $N_{r[u]} = M_u$.
  3. Outer substitution on **target index `z = r[u]`**: $C_{r[u]} = \text{enc}_2(N_{r[u]}, y_{r[u] \bmod p_2})$.
- **Bipartite graph:** Left vertices $\{0..p_1-1\}$ ($x_u$), right vertices $\{0..p_2-1\}$ ($y_v$). Each crib $u \in \mathcal{I}$ defines a bijective edge $(u \bmod p_1, \; r[u] \bmod p_2)$ with label $f_u(x) = \text{key}_2(\text{enc}_1(P_u, x), C_{r[u]})$.
- **Mode equivalences:** As in H70, `Var` is sign-equivalent to `Vig` in each layer independently, collapsing the 18 H70 modes into **8 distinguishable canonical modes** (`2 alphabet orders x {Vig, Beau} x {Vig, Beau}`, multiplicities `4, 2, 2, 1` per alphabet order).

---

## 3. Preregistered Grids & Verification

1. **Primary Exact Grid (`p1, p2 in 2..12`):**
   - `24` routes $\times$ `8` canonical modes $\times$ `121` period pairs = **`23,232` canonical settings** (`52,272` H70-mode settings).
2. **Secondary Extended Grid (`p1, p2 in 2..16`, reported separately):**
   - `24` routes $\times$ `8` canonical modes $\times$ `225` period pairs = **`43,200` canonical settings** (`97,200` H70-mode settings).
3. **Four Positive Case Families (Independent 97-Char Encryption/Decryption + Composite Mapping Proof):**
   - Family 1: Non-involutive physical route (`ragged_4_31x3/col_tb_lr/fwd`) AND its distinct inverse (`col_tb_lr/inv`), `p1 != p2` (`(5, 7)`), `STD -> KRY`, `Vig/Beau`.
   - Family 2: Non-involutive K3-restricted route (`k3_cipher_window/first97/fwd`) AND its distinct inverse (`first97/inv`), `p1 != p2` (`(6, 11)`), `KRY -> STD`, `Beau/Vig`.
   - Family 3: Opposite alphabet order & `(Beau, Beau)` on `ragged_4_31x3/col_snake_lr/fwd`, `p1 != p2` (`(8, 5)`).
   - Family 4: Identity route baseline (`ragged_4_31x3/identity/fwd`) with `p1 != p2` (`(9, 4)`), confirming exact reduction to H70.
4. **Calibration Protocol (499 Matched Fixed-Composition Shuffles on Primary Grid `p1, p2 in 2..12`, `<= 2` cores):**
   - **BC-Only Deterministic Selection $\to$ Subsequent ENE-Only Evaluation (strictly holdout):**
     - Train ONLY on `BERLINCLOCK` (`63..73`). Rank all BC-feasible settings deterministically by BC-only tightness: `(min_bc_log26_solutions, p1 + p2, route_id, cfg_id, p1, p2)`.
     - Evaluate the top-10 BC-ranked settings AND the aggregate over all BC-feasible settings on held-out `EASTNORTHEAST` (`21..33`): singleton forced hits ($|S_i|=1$), root-domain hits ($1 \le |S_i| < 26$), and root-domain info gain (nats).
   - **Joint 24-Crib Diagnostics (explicitly labeled as `JOINT`):**
     - `n_joint_can` (count of joint 24-crib feasible canonical settings across all 23,232), `n_joint_18`, and `min_p_sum_joint` (minimum $p_1 + p_2$ among joint witnesses).
