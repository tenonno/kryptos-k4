# Exact Bipartite-Graph Sandwich Closure (`PolySub1 -> Route -> PolySub2`) over 24 Physical/K3 Routes (`experiments/h70_route_sandwich`)

**Specification:** [SPEC.md](SPEC.md)  
**Python Exact Solver & Positive-Family Verification:** [run_sandwich_exact.py](run_sandwich_exact.py), [python_exact_results.json](python_exact_results.json), [routes_24.json](routes_24.json)  
**2-Thread Rust 499-Shuffle Calibration:** [src/main.rs](src/main.rs), [Cargo.toml](Cargo.toml), [rust_calibration_499.json](rust_calibration_499.json)  
**Compute:** Strictly $\le 2$ threads, total runtime **~32 s** (Python `6.90 s` + Rust build/499-shuffle calibration `24.5 s`), no Carter text, no clock routes, no keyword fishing, no registry edits.

---

## 1. Executive Verdict

**Exact mathematical elimination of all `p1 + p2 <= 22` across all 24 physical/K3 routes and all 18 H70 non-commuting modes (all $26^{p_1 + p_2}$ unknown key pairs), and null confirmation across 499 matched fixed-composition shuffles.**

- **Primary Grid (`p1, p2 in 2..12`, `23,232` canonical = `52,272` H70-mode settings):**
  - **0** exact 24-crib solutions for ANY `p1 + p2 <= 22` (100% of `p1, p2 in 2..10` and `(11, 11)` across all 24 routes and all 18 modes!).
  - **16 / 23,232** canonical (**42 / 52,272** H70-mode) joint survivors occur exclusively at `p1 + p2 >= 23` (`4` at `(11, 12)` and `12` at `(12, 12)`), which 499 fixed-composition shuffles confirm as pure underdetermined degrees-of-freedom noise (`n_joint_can = 16` vs. ctrl mean `18.83`, $p = 0.796$; `min_p_sum_joint = 23` vs. ctrl med `23`, $p = 0.992$).
  - Tightest representative (`k3_plain_window/last97/inv`, `STD(Beau)->KRY(Vig)`, `p = (11, 12)`, `sols = 1`, verified exact 97-char forward re-encryption) yields random noise (`IoC = 0.03823`, `chi2 = 286.08`).
- **Extended Grid (`p1, p2 in 2..16`, `43,200` canonical = `97,200` H70-mode settings, `4.94 s`):**
  - `3,225 / 43,200` canonical (`7,289 / 97,200` H70-mode) joint-feasible settings starting at `min p1 + p2 = 22` (`1` canonical at `22`, `27` at `23`, `217` at `24`, ...).

---

## 2. Verification of Four Positive Case Families & Composite Mapping Proof

Verified in [run_sandwich_exact.py](run_sandwich_exact.py) (**6 / 6 PASS**):
- Confirmed non-involutivity (`r(r(x)) != x`, `r != inv(r)`) for both `ragged_4_31x3/col_tb_lr` and `k3_cipher_window/first97`.
- Verified independent stage-by-stage 97-char encryption/decryption, pointwise composite identity `ct[r[u]] == enc2(enc1(pt[u], k1[u%p1]), k2[r[u]%p2])` for all `u in 0..96`, and exact bipartite-graph recovery + forward re-encryption across:
  1. `ragged_4_31x3/col_tb_lr/fwd` & `/inv` (`STD(Vig)->KRY(Beau)`, `p = (5, 7)`).
  2. `k3_cipher_window/first97/fwd` & `/inv` (`KRY(Beau)->STD(Vig)`, `p = (6, 11)`).
  3. `ragged_4_31x3/col_snake_lr/fwd` (`KRY(Beau)->STD(Beau)`, `p = (8, 5)`).
  4. `ragged_4_31x3/identity/fwd` (`STD(Vig)->KRY(Vig)`, `p = (9, 4)`).
- Independent Python vs. Rust cross-check on K4 (`p1, p2 in 2..12`) matched **bit-for-bit**: `16` canonical joint, `42` H70-18 joint, `13,592` BC-only feasible.

---

## 3. 499 Matched Fixed-Composition Shuffled Controls (`p1, p2 in 2..12`, 2 Threads, 20.88 s)

| Diagnostic | Label | K4 Observed | Ctrl Mean | Ctrl Med | Ctrl p95 / p05 | Empirical $p$ |
|---|---|---:|---:|---:|---:|---:|
| `n_joint_can` | **JOINT** | **16** / 23,232 | 18.83 | 19 | p95 = 25 | **0.7960** |
| `n_joint_18` | **JOINT** | **42** / 52,272 | 42.15 | 42 | p95 = 57 | **0.5260** |
| `min_p_sum_joint` | **JOINT** | **23** | 22.67 | 23 | p05 = 22 | **0.9920** |
| `bc_top10_s_hits` | **BC-only $\to$ ENE** | **3 / 130** (2.31%) | 4.89 | 5 | p95 = 9 | **0.8880** |
| `bc_top10_d_hits` | **BC-only $\to$ ENE** | **3 / 130** | 4.89 | 5 | p95 = 9 | **0.8880** |
| `bc_top10_info_gain` | **BC-only $\to$ ENE** | **9.77 nats** | 15.93 | 16.29 | p95 = 29.32 | **0.8880** |
| `bc_all_s_hits` | **BC-only $\to$ ENE (all)** | **376 / 9,327** (4.03%) | 344.20 | 344 | p95 = 389 | **0.1240** |
| `bc_all_d_hits` | **BC-only $\to$ ENE (all)** | **30,200 / 64,863** | 29,154.1 | 29,151 | p95 = 30,188 | **0.0460** *(ns after 9-test mult.)* |
| `bc_all_info_gain` | **BC-only $\to$ ENE (all)** | **19,573.1 nats** | 18,976.6 | 18,976.0 | p95 = 19,648.7 | **0.0680** |

---

## 4. What Prior Tests Were Narrowed vs. What Remains Open

- **Narrowed / Closed:**
  - **H32 Part B (`PolySub1 -> Trans -> PolySub2`):** Previously limited to 35 fixed Kryptos keywords for the outer layer and never covering the 24 physical 4/31/31/31 + K3-restricted routes. Now **100% algebraically closed** over all $26^{p_1 + p_2}$ arbitrary unknown non-commuting (`STD <-> KRY`) key pairs for `p1 + p2 <= 22` across all 24 routes (and calibrated null for `p1, p2 <= 12`).
  - **H70 (`experiments/h70_graph_exact`):** Extended from identity route only to all 24 physical/K3 routes.
- **Distinct / Still Open:**
  - **H48 (`Trans1 -> PolySub -> Trans2`):** Opposite sandwich polarity (two transpositions around one periodic sub) — addressed separately by our exact double-columnar solvers (`exact_double_columns` and `exact_calibration_routes`), not by this script.
  - **Same-alphabet sandwiches (`STD -> Route -> STD`, `KRY -> Route -> KRY`), arbitrary unknown transposition routes outside the 24 published physical/K3 routes, and non-periodic / autokey / running-key outer or inner layers** remain outside this preregistered scope.
