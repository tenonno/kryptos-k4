# Preregistered Specification: Exact Bipartite-Graph Algebraic Solver for H70 Non-Commutative Double Polyalphabetic Ciphers (`experiments/h70_graph_exact`)

**Status:** FIXED BEFORE COMPUTING K4 RESULTS  
**Compute:** Strictly $\le 2$ threads/processes; no edits to existing scripts or registry.

---

## 1. Exact Cipher Conventions & Mode Equivalences (Verified Against H70 Rust)

From `experiments/h70_rust_noncomm_double_poly/src/main.rs` (lines 281–452):
- **Alphabets:** `STD = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"`, `KRY = "KRYPTOSABCDEFGHIJLMNQUVWXZ"`.
- **Single layer** `(alpha, mode)` with key shift $k \in \mathbb{Z}_{26}$:
  - `Vig`: $c_{\text{idx}} = (p_{\text{idx}} + k) \bmod 26$, $p_{\text{idx}} = (c_{\text{idx}} - k) \bmod 26$, $k = (c_{\text{idx}} - p_{\text{idx}}) \bmod 26$.
  - `Beau`: $c_{\text{idx}} = (k - p_{\text{idx}}) \bmod 26$, $p_{\text{idx}} = (k - c_{\text{idx}}) \bmod 26$, $k = (c_{\text{idx}} + p_{\text{idx}}) \bmod 26$.
  - `Var`: $c_{\text{idx}} = (p_{\text{idx}} - k) \bmod 26$, $p_{\text{idx}} = (c_{\text{idx}} + k) \bmod 26$, $k = (p_{\text{idx}} - c_{\text{idx}}) \bmod 26$.
- **Double layer** `a1(m1, p1) -> a2(m2, p2)` with $a_1 \neq a_2 \in \{\text{STD}, \text{KRY}\}$:
  - Encryption at position $i$: $M_i = \text{enc}_1(P_i, x_{i \bmod p_1})$, $C_i = \text{enc}_2(M_i, y_{i \bmod p_2})$.
  - Decryption at position $i$: $M_i = \text{dec}_2(C_i, y_{i \bmod p_2})$, $P_i = \text{dec}_1(M_i, x_{i \bmod p_1})$.
- **18 Frozen H70 Mode Configs $\to$ 8 Canonical Distinguishable Mode Configs:**
  - Under unknown $x \in \mathbb{Z}_{26}^{p_1}, y \in \mathbb{Z}_{26}^{p_2}$, `Var` is exact sign-equivalent to `Vig` via $k \mapsto (-k) \bmod 26$ in each layer independently.
  - Thus the 18 H70 configs partition into **8 canonical configs** (`2 alphabet orders x {Vig, Beau} x {Vig, Beau}`):
    - `(Vig, Vig)` multiplicity `4` (`Vig/Vig`, `Vig/Var`, `Var/Vig`, `Var/Var`)
    - `(Vig, Beau)` multiplicity `2` (`Vig/Beau`, `Var/Beau`)
    - `(Beau, Vig)` multiplicity `2` (`Beau/Vig`, `Beau/Var`)
    - `(Beau, Beau)` multiplicity `1` (`Beau/Beau`)
  - Total: $2 \times (4 + 2 + 2 + 1) = 18$. Because `STD` and `KRY` do not commute, all 8 canonical configs are distinguishable.

---

## 2. Exact Bipartite-Graph Algorithm

For fixed `(cfg, p1, p2)` and crib set $\mathcal{I}$:
- Left vertices $L = \{0..p_1-1\}$, right vertices $R = \{0..p_2-1\}$.
- Each crib $i \in \mathcal{I}$ induces a bijective edge $(u = i \bmod p_1, v = i \bmod p_2)$ with exact bijection $f_i(x) = \text{key}_2(\text{enc}_1(P_i, x), C_i)$ and inverse $f_i^{-1}(y) = \text{key}_1(P_i, \text{dec}_2(C_i, y))$.
- Decompose into connected components; let $F_L, F_R$ be counts of degree-0 (free) vertices.
- For each non-trivial component $C_k$, pick canonical root $r_k \in C_k$ and test all $26$ root values $val \in \{0..25\}$ via BFS/DFS edge propagation, checking all cycle and parallel-edge closures to obtain the exact permitted root set $R_k \subseteq \{0..25\}$.
- **Exact global key-pair count:** $\#\text{Sol} = 26^{F_L + F_R} \cdot \prod_k |R_k|$ (0 if any $|R_k| = 0$).

---

## 3. Scope, Validation, Holdout & Null Protocol

1. **Small-Modulus Exhaustive Cross-Check:** Test modulus $m = 6$ (non-commuting 6-letter alphabets `ABCDEF` and `CAFDBE`, `p1, p2 in 2..4`, all 8 canonical modes) comparing exact graph counts against brute-force $6^{p_1 + p_2}$ enumeration across cases with cycles, acyclic trees, parallel edges, zero solutions, and multiple solutions.
2. **Planted 97-Char Positives:** Verify exact recovery + full forward re-encryption on 24 planted K4-crib cases spanning cycles (`p1=5,p2=6`), acyclic/long periods (`p1=11,p2=12`), parallel edges (`p1=p2=7`), and all 8 canonical modes.
3. **Exact K4 Sweeps:**
   - **H70 Part A + Part B exact:** `p1, p2 in 2..12` (plus H70 Part A `p1 in 13..14, p2 in 2..5`), reporting both canonical (8 modes) and full 18-mode counts, joint (24 cribs) vs. BC-only (11 cribs).
   - **Full Extended Exact Sweep:** ALL `p1, p2 in 2..26` ($25 \times 25 = 625$ period pairs $\times$ 8 canonical = **5,000** canonical settings = **11,250** H70-mode settings).
4. **BC-Only Forced ENE (Including Root Domain) & 999 Fixed-Composition Shuffles:**
   - For every BC-consistent setting in H70 Part A+B (`p1, p2 in 2..12`), compute exact BC-forced ENE candidate sets $S_i \subseteq \Sigma$ ($i \in [21..33]$) over the full permitted BC root domains $R_k$, reporting singleton forced hits/coverage ($|S_i|=1$), restricted-domain hits/coverage ($1 \le |S_i| < 26$), and joint 24-crib survival.
   - Run **999 fixed-composition shuffles** of `K4_CIPHERTEXT` (seed `20261207`) through the identical full-selection pipeline on H70 Part A+B (`p1, p2 in 2..12`) for fixed preregistered diagnostics:
     - `n_joint_feasible_canonical` (count of canonical settings with $\ge 1$ exact 24-crib solution)
     - `min_period_sum_feasible` (minimum $p_1 + p_2$ among joint-feasible settings)
     - `min_excess_dof_feasible` (minimum free-key-slot count / log26 solution count among feasible settings)
     - `bc_ene_singleton_hits` & `bc_ene_domain_info_gain` across all BC-consistent settings.
5. **Representative Forward Re-Encryption:** For a concrete K4 long-period survivor (if any), reconstruct a full 97-char plaintext, verify `encrypt(pt, k1, k2) == K4_CIPHERTEXT` identically, and report IoC/English diagnostics without ascribing it as a K4 solution unless independently predictive.
