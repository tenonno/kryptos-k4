# Independent Column-Constraint Sentinel Crosscheck Report

**Verdict: Exact Sentinel Validated (`60/60` brute-force equivalence; `8/8` 97-letter positive recovery; `7/8` K4 tuples certified `UNSAT`, `1/8` K4 tuple `UNKNOWN` at `10^9` node limit — never treated as `UNSAT`).**

- **Protocol Independence**: Frozen in [`protocol_frozen.json`](protocol_frozen.json) prior to running any solver on K4 or controls, and without reading `experiments/exact_calibration_routes/`.
- **Exact Conventions**: Matches [`experiments/column_calibration/generate_dataset.py`](../column_calibration/generate_dataset.py) lines 136–220 (`N = 97`, cribs at 0-idx `21..33` and `63..73`, `f = a o b` or `inv(a o b)`, `sub_on_ct in {False, True}`, `mode in {0:Vig, 1:Beau, 2:Var}`, `alphabet in {STD, KRYPTOS}`, arbitrary periodic key of period `P`, zero ad hoc scoring).
- **Resources & Limits**: Strictly `<= 1` core (single-threaded [`sentinel_solver.rs`](sentinel_solver.rs)), per-case limits `120 s` / `1,000,000,000` nodes; total benchmark runtime `220.54 s` (`3m 41s`).

---

## 1. Exact Lossless Reductions & Layer/Inversion Asymmetry

Let `L(N, w, c) = floor((N - 1 - c) / w) + 1` be the length of column `c` (`c < N % w` are long, `c >= N % w` are short).

1. **`invert = False` (`f[i] = a[b[i]]`) — Lossless Crib-Contributing Column-Tuple Compression**:
   - In `b = columnar_perm(N, w2, order_b)`, each rank `k` of `order_b` covers a contiguous output interval `[offset_k, offset_k + L2(order_b[k]))`.
   - For `N = 97` and crib segments `[21..33]` and `[63..73]`, only a small subset of ranks of `order_b` can ever overlap any crib index:
     - `w2 = 8`: **4 active ranks** (`[1, 2, 5, 6]`) -> `3,360` outer states (vs `8! = 40,320`, **12.0×** exact compression).
     - `w2 = 9`: **5 active ranks** (`[1, 2, 3, 5, 6]`) -> `39,480` outer states (vs `9! = 362,880`, **9.2×** exact compression).
     - `w2 = 10`: **4 active ranks** (`[2, 3, 6, 7]`) -> `25,704` outer states (vs `10! = 3,628,800`, **141.2×** exact compression).
     - `w2 = 11`: **4 active ranks** (`[2, 3, 7, 8]`) -> `31,104` outer states (vs `11! = 39,916,800`, **1,283.3×** exact compression).
   - Inactive gaps are collapsed losslessly to their count `d_long` of long columns; any valid witness reconstructs a concrete full `order_b` by filling inactive gaps from unused long/short columns.
   - For each outer state `m[t] = b[crib_pos[t]]`, exact column-by-column constraint-propagating backtracking over `order_a` immediately fixes `j = a[m[t]]` and checks `key[slot]` (`slot = j % P` if `sub_on_ct` else `crib_pos[t] % P`), pruning on the first contradiction.

2. **`invert = True` (`f[i] = b_inv[a_inv[i]]`) — Full `w1!` Outer Enumeration + `order_b` CP Backtracking**:
   - Because `a_inv[i]` scatters the contiguous cribs `[21..33]` across **all** `w1` columns (`i % w1`), every column of `order_a` is crib-contributing.
   - The solver enumerates all `w1!` permutations of `order_a` (`5,040` / `40,320` / `362,880` / `3,628,800`) and runs exact column-by-column CP backtracking over `order_b` (where placing `col_b` at `offset` immediately fixes `j = offset + m[t] / w2` for every crib with `m[t] % w2 == col_b`).

---

## 2. Tiny-Analog Brute-Force Equivalence & Layer/Inversion Checks

An independent pure-Python naive brute-force enumerator (iterating over all `w1! × w2!` routes and calling `build_double_col_route` + `decrypt_ref`) was compared against `sentinel_solver.exe` across all `12` combinations of `invert in {False, True}` × `sub_on_ct in {False, True}` × `mode in {0, 1, 2}` on `(3, 4) N=17` (`144` routes, 8 cribs, `P=3`) and `(4, 5) N=20` (`2,880` routes, 10 cribs, `P=3`):

| Verification Check | Count | Exact Brute-Force == Sentinel | Notes |
|---|---:|---:|---|
| Planted positives (`SAT`) | 24 | **24 / 24** | All 24 recovered witnesses independently verified |
| Shuffled-CT counterexamples (`UNSAT`) | 24 | **24 / 24** | All 24 certified `UNSAT` by both BF and sentinel |
| Layer-order / inversion swap checks (`4×5 N=20`) | 12 | **12 / 12** | `8/12` `UNSAT` on wrong `(sub_on_ct, invert)` quadrant; `4/12` tiny-space coincidental `SAT` matched by BF |
| **Total tiny-analog checks** | **60** | **60 / 60** | **Zero discrepancies** |

---

## 3. Large-Width 97-Letter Benchmark (`8` Predeclared Tuples × `{Positive, Null, K4}`)

### 3.1 Full `SAT / UNSAT / UNKNOWN` Distributions

| Case Kind | Total | `SAT` | `UNSAT` (Certified) | `UNKNOWN` (Node Limit) |
|---|---:|---:|---:|---:|
| `positive_97` (planted truth) | 8 | **8** | 0 | 0 |
| `null_shuffle_97` (fixed-comp shuffle) | 8 | 0 | **7** | **1** (`W1011_T2`) |
| `real_k4` (`EASTNORTHEAST` + `BERLINCLOCK`) | 8 | 0 | **7** | **1** (`W1011_T2`) |

By `invert` flag:
- `invert = False` (`W78_T1`, `W89_T1`, `W910_T1`, `W1011_T1`): **`4/4` positive `SAT`, `4/4` null `UNSAT`, `4/4` K4 `UNSAT` (`0` `UNKNOWN`)** — all certified in `< 0.5 s` per case!
- `invert = True` (`W78_T2`, `W89_T2`, `W910_T2`, `W1011_T2`): **`4/4` positive `SAT`, `3/4` null `UNSAT` + `1/4` `UNKNOWN`, `3/4` K4 `UNSAT` + `1/4` `UNKNOWN`**.

### 3.2 Per-Instance Results (Single Core, Limit `120 s` / `10^9` Nodes)

| Tuple ID | Params (`w1×w2`, Alpha, Mode, `P`, `subCT`, `inv`) | Case | Status | Stop Reason | Outer States | Nodes | Time (ms) | Witness Verified |
|---|---|---|---|---|---:|---:|---:|---|
| `W78_T1` | `7×8` KRY vig `P=6` `0` `0` | `positive_97` | **SAT** | `witness_found` | 686 | 1,370 | 0 | Yes (`oa` & `key` exact) |
| `W78_T1` | `7×8` KRY vig `P=6` `0` `0` | `null_shuffle_97` | **UNSAT** | `exhausted` | 3,360 | 8,166 | 0 | — |
| `W78_T1` | `7×8` KRY vig `P=6` `0` `0` | `real_k4` | **UNSAT** | `exhausted` | 3,360 | 7,261 | 1 | — |
| `W78_T2` | `7×8` STD beau `P=7` `1` `1` | `positive_97` | **SAT** | `witness_found` | 1,730 | 14,133 | 1 | Yes (`oa` & `ob` exact)* |
| `W78_T2` | `7×8` STD beau `P=7` `1` `1` | `null_shuffle_97` | **UNSAT** | `exhausted` | 5,040 | 37,817 | 3 | — |
| `W78_T2` | `7×8` STD beau `P=7` `1` `1` | `real_k4` | **UNSAT** | `exhausted` | 5,040 | 39,085 | 6 | — |
| `W89_T1` | `8×9` STD vig `P=7` `1` `0` | `positive_97` | **SAT** | `witness_found` | 16,546 | 127,785 | 12 | Yes (`oa` & `key` exact) |
| `W89_T1` | `8×9` STD vig `P=7` `1` `0` | `null_shuffle_97` | **UNSAT** | `exhausted` | 39,480 | 345,445 | 42 | — |
| `W89_T1` | `8×9` STD vig `P=7` `1` `0` | `real_k4` | **UNSAT** | `exhausted` | 39,480 | 344,691 | 33 | — |
| `W89_T2` | `8×9` KRY var `P=6` `0` `1` | `positive_97` | **SAT** | `witness_found` | 31,161 | 1,405,394 | 117 | Yes (`oa`, `ob`, `key` exact) |
| `W89_T2` | `8×9` KRY var `P=6` `0` `1` | `null_shuffle_97` | **UNSAT** | `exhausted` | 40,320 | 1,741,473 | 142 | — |
| `W89_T2` | `8×9` KRY var `P=6` `0` `1` | `real_k4` | **UNSAT** | `exhausted` | 40,320 | 1,729,851 | 165 | — |
| `W910_T1` | `9×10` KRY beau `P=7` `0` `0` | `positive_97` | **SAT** | `witness_found` | 5,274 | 881,777 | 62 | Yes (`oa` & `key` exact) |
| `W910_T1` | `9×10` KRY beau `P=7` `0` `0` | `null_shuffle_97` | **UNSAT** | `exhausted` | 25,704 | 2,650,277 | 191 | — |
| `W910_T1` | `9×10` KRY beau `P=7` `0` `0` | `real_k4` | **UNSAT** | `exhausted` | 25,704 | 2,633,603 | 197 | — |
| `W910_T2` | `9×10` STD vig `P=6` `1` `1` | `positive_97` | **SAT** | `witness_found` | 195,474 | 11,416,199 | 859 | Yes (`oa`, `ob`, `key` exact) |
| `W910_T2` | `9×10` STD vig `P=6` `1` `1` | `null_shuffle_97` | **UNSAT** | `exhausted` | 362,880 | 20,648,551 | 1,479 | — |
| `W910_T2` | `9×10` STD vig `P=6` `1` `1` | `real_k4` | **UNSAT** | `exhausted` | 362,880 | 21,102,361 | 1,508 | — |
| `W1011_T1` | `10×11` STD var `P=8` `1` `0` | `positive_97` | **SAT** | `witness_found` | 16,430 | 2,220,670 | 285 | Yes (`oa` & `key` exact) |
| `W1011_T1` | `10×11` STD var `P=8` `1` `0` | `null_shuffle_97` | **UNSAT** | `exhausted` | 31,104 | 3,771,275 | 458 | — |
| `W1011_T1` | `10×11` STD var `P=8` `1` `0` | `real_k4` | **UNSAT** | `exhausted` | 31,104 | 3,730,753 | 495 | — |
| `W1011_T2` | `10×11` KRY vig `P=7` `0` `1` | `positive_97` | **SAT** | `witness_found` | 2,547,635 | 883,431,627 | 67,125 | Yes (`oa`, `ob`, `key` exact) |
| `W1011_T2` | `10×11` KRY vig `P=7` `0` `1` | `null_shuffle_97` | **UNKNOWN** | `node_limit` | 3,028,039 / 3,628,800 | 1,000,000,000 | 70,701 | — |
| `W1011_T2` | `10×11` KRY vig `P=7` `0` `1` | `real_k4` | **UNKNOWN** | `node_limit` | 3,013,878 / 3,628,800 | 1,000,000,000 | 75,686 | — |

*\*On `W78_T2` (`sub_on_ct = True, P = 7`), key slot `5 mod 7` received zero of the 24 crib landings under the planted route, so the solver returned default `A` (`0`) vs planted `K` while recovering the exact planted `order_a`, `order_b`, and all 6 constrained key slots (`BWFZBAH` vs `BWFZBKH`, 24/24 cribs verified).*  
*On all four `invert = False` positives, the solver recovered the exact planted `order_a` and exact planted `key`, plus a crib-equivalent completion of inactive `order_b` columns (`24/24` cribs verified).*

---

## 4. Sharp Limitations & Sentinel Conclusions

1. **Certified Scoped Exclusions Work Up to `1.45 × 10^14` for `invert = False`**: Because K4's two crib blocks (`21..33`, `63..73`) touch only `4–5` ranks of `order_b`, lossless crib-tuple compression reduces `11! = 39.9M` to `31,104` outer states and certifies `(10, 11)` `UNSAT` in `0.495 s` on `1` core.
2. **Sharp Scaling Cliff for `invert = True` at `(10, 11)`**: Because `a_inv` scatters contiguous cribs across all `w1` columns, `invert = True` exposes the full `w1!` outer factor (`3,628,800` for `w1 = 10`). At `P = 7`, `W1011_T2` required `~332` inner nodes per outer state (`~1.20 × 10^9` total nodes for full exhaustion), hitting the predeclared `10^9` node limit at `83.1%` (`75.7 s`) on K4 and `83.4%` (`70.7 s`) on its paired null. Both are strictly classified as **`UNKNOWN`** — never `UNSAT` — illustrating why explicit `UNKNOWN` reporting and node/time limits are essential for any large-width exclusion claim.
3. **Artifacts**: [`protocol_frozen.json`](protocol_frozen.json), [`sentinel_solver.rs`](sentinel_solver.rs), [`run_crosscheck.py`](run_crosscheck.py), [`crosscheck_results.json`](crosscheck_results.json).
