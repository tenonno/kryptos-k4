# Stage 5A Model 4: Arbitrary Per-Block Value Shift — Mathematical Specification & Audit

## 1. Model Definition & Parameter Space

For each ciphertext position $i \in \{0, \dots, 96\}$:
- Block index: $b(i) = \lfloor (i - s) / B \rfloor$ (allowing an initial partial block $b = -1$ whenever $i < s$).
- Residue index: $r(i) = i \bmod p$.
- Effective shift: $k_{\text{eff}}(i) = (k[r(i)] + \text{shift}[b(i)]) \bmod 26$, where both the periodic key $k[0..p-1] \in \mathbb{Z}_{26}^p$ and the per-block shifts $\text{shift}[b] \in \mathbb{Z}_{26}$ are wholly unknown.
- Grid:
  - $B \in \{7, \dots, 36\}$ (30 values), $s \in \{0, \dots, B-1\}$ ($\sum_{B=7}^{36} B = 645$ pairs), $p \in \{2, \dots, 15\}$ (14 values) $\Rightarrow$ $9,030$ $(B, s, p)$ topologies.
  - Alphabets: `STD` (`ABCDEFGHIJKLMNOPQRSTUVWXYZ`) and `KRY` (`KRYPTOSABCDEFGHIJLMNQUVWXZ`).
  - Modes: `vig` ($k_{\text{req}} = c - p$), `beau` ($k_{\text{req}} = c + p$), `var` ($k_{\text{req}} = p - c$) mod 26.
  - **Total configurations**: $9,030 \times 6 = \mathbf{54,180}$.
- **Redundant sign variants & topology grouping**:
  - Because $k_{\text{req}}^{\text{var}}(i) \equiv -k_{\text{req}}^{\text{vig}}(i) \pmod{26}$ and $(k, \text{shift})$ are wholly unknown, negating $(k, \text{shift}) \mapsto (-k, -\text{shift}) \bmod 26$ establishes a 1-to-1 isomorphism between `var` and `vig` for every $(B, s, p, \text{alpha})$. Thus only 4 of the 6 alphabet×mode pairs are non-redundant ($9,030 \times 4 = \mathbf{36,120}$ configs).
  - Grouping $(B, s, p)$ by identical canonical block-and-residue partition on the 24 crib positions (`21..33` and `63..73`) collapses the $9,030$ topologies to **$1,946$ unique 24-crib topologies** ($1,946 \times 4 = \mathbf{7,784}$ unique topology × 4-mode cases).

---

## 2. Weighted Bipartite Difference-Constraint Formulation

Substitute $x_r = k[r]$ and $y_b = -\text{shift}[b] \pmod{26}$. Each crib observation $i \in I$ gives a weighted edge $e_i = (u_{r(i)}, v_{b(i)}, w_i)$ with $w_i = k_{\text{req}}(i)$ in the bipartite multigraph $G(I) = (R \sqcup B_{\text{set}}, E(I))$ enforcing:
$$x_{r(i)} - y_{b(i)} \equiv w_i \pmod{26}.$$

### Theorem (Necessary and Sufficient Consistency & Gauge Freedom)
1. **Existence**: A solution $(x, y)$ in $\mathbb{Z}_{26}$ exists **if and only if** every closed walk (equivalently, every fundamental cycle relative to a spanning forest of $G(I)$) has alternating edge-weight sum $\equiv 0 \pmod{26}$.
   - *Necessity*: Along any closed walk $u_{r_0} - v_{b_0} - u_{r_1} - v_{b_1} - \dots - u_{r_0}$, the alternating sum of $(x_{r_t} - y_{b_t}) - (x_{r_{t+1}} - y_{b_t})$ telescopes to $0 \pmod{26}$.
   - *Sufficiency*: Fix one root vertex per connected component $C$ of $G(I)$ to potential $0$ and propagate along a BFS spanning tree ($y_b = x_r - w$, $x_r = y_b + w \pmod{26}$). Every tree edge holds by construction, and every non-tree edge holds iff its fundamental cycle has alternating sum $\equiv 0 \pmod{26}$.
2. **Gauge freedom & degeneracy**: Shifting $(x_r, y_b) \mapsto (x_r + g_C, y_b + g_C) \pmod{26}$ independently on each connected component $C$ leaves all $x_r - y_b$ invariant. If $G(I)$ has $c(I)$ connected components, there are exactly $26^{c(I)}$ solutions on the active vertices, and the number of independent $\bmod\,26$ constraints is the cyclomatic number $\nu(G(I)) = |E(I)| - |V(I)| + c(I)$. A fit is **vacuous** iff $\nu(G(I)) = 0$ (a forest).
3. **Forced predictions & hidden plaintext determinability**: For any position $j \in \{0, \dots, 96\}$, the effective key $k_{\text{eff}}(j) = x_{r(j)} - y_{b(j)}$ is uniquely determined (gauge-invariant) from $I$ **if and only if** $u_{r(j)}$ and $v_{b(j)}$ lie in the **same connected component** of $G(I)$. Otherwise, relative gauge freedom varies $k_{\text{eff}}(j)$ uniformly over all 26 residues in $\mathbb{Z}_{26}$ (in particular, any block not touched by the cribs has a completely unconstrained $\text{shift}[b]$, leaving all its hidden letters undetermined).

---

## 3. Preregistered Statistic, Validation & K4 Results

- **Training / Holdout split**: Train on `BERLINCLOCK` (0-idx `63..73`, 11 chars); evaluate forced holdout predictions on `EASTNORTHEAST` (0-idx `21..33`, 13 chars) using only positions $(r(j), b(j))$ connected in $G_{\text{train}}$.
- **Preregistered primary statistic**: $T_{\text{forced}}(\text{CT}) = \max\{\text{forced\_correct}(\text{cfg}) : \text{cfg is jointly consistent on all 24 cribs}\}$ across all $54,180$ configs (default $0$ if no joint survivor).
- **Exact K4 outcome**:
  - **Joint exact survivors**: **`0 / 54,180`** (`0 / 36,120` non-redundant 4-mode; `0 / 7,784` unique-topology × 4-mode).
  - **Exact contradictions vs. vacuous fits**: Across all $9,030$ topologies, $\nu_{\text{joint}} \in [5, 21]$, so **0** joint configs are vacuous; all $54,180$ configs fail by explicit $\bmod\,26$ cycle contradiction.
  - **Training (`BERLINCLOCK`) & forced holdout**: $3,400 / 7,784$ unique × 4-mode configs are train-compatible ($3,304$ vacuous with $\nu_{\text{train}} = 0$, $96$ non-vacuous with $\nu_{\text{train}} > 0$; $14,331 / 36,120$ non-redundant; $21,614 / 54,180$ full). Among these, $243$ have $\ge 1$ forced holdout prediction (up to $6$ forced letters), and **`0 / 243`** predict even a single forced holdout letter correctly (`max_forced_correct = 0` even allowing errors).
  - **Hidden plaintext**: Because K4 has **0** joint survivors, no hidden plaintext is produced or fabricated.
- **Full selection null (`B = 499` same-count shuffles of K4, denominator `= 500`, `seed = 20261207`)**:
  - `max_joint_forced_correct`: `0` on K4 and `0` on all `499/499` shuffles (`p = 1.0`, since $\nu_{\text{joint}} \ge 5$ yields expected joint survivors $\le 36,120 \cdot 26^{-5} \approx 0.003$ per random ciphertext).
  - `max_train_zero_err_fc`: `0` on K4 vs `{0: 217, 1: 272, 2: 10}` on null (`282/499` null shuffles score $\ge 1$, `p = 1.0`).
- **Validations**:
  1. **Direct BFS solver vs. compiled fundamental-cycle matrix**: `11,676 / 11,676` (`1,946` unique topologies × `6` modes) exact agreement (`0` mismatches), verifying `var == -vig` on every case.
  2. **Brute-force oracle on small analog (`M = 5`, `p = 3`, `3` blocks, `200` trials)**: `200 / 200` exact agreement (`126` SAT, `74` UNSAT) on satisfiability, exact solution count $5^{c(G)}$, and exact forced-position set.
  3. **Synthetic 24/24 recovery (`30` random `(B, s, p, alpha, mode)` ciphers)**: `30 / 30` exact 24/24 consistency, `7 / 7` forced holdout predictions exact, and `1,218 / 1,218` gauge-determined hidden letters recovered with 100% accuracy.
