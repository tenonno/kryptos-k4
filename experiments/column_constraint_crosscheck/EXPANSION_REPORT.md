# 256-Schedule `invert=False` Expansion, `W1011_T2` Completion & Read-Only 512-Setting Merge Report

**Executive Summary:**
1. **All `256 / 256` canonical `invert=False` K4 schedules** across `(7,8), (8,9), (9,10), (10,11)` (`STD/KRYPTOS × Vig/Beau × P=5..12 × sub_on_ct in {0,1}`, covering **`384 / 384`** full-grid `invert=False` schedules via exact `Vig <-> Var` bijection) are **certified `UNSAT` (`SAT = 0, UNSAT = 256, UNKNOWN = 0`) in `81.5 s` total on `1` single CPU core** — including **`64 / 64` canonical (`96 / 96` full-grid) `(10, 11) invert=False` in `55.54 s`**.
2. **`W1011_T2` (`10×11, KRYPTOS, Vig/Var, P=7, sub_on_ct=False, invert=True`) completed 100% (`3,628,800 / 3,628,800` outer states)**: `real_k4` is **certified `UNSAT`** (`102.2 s`, `1.182e9` nodes), `null_shuffle_97` is **certified `UNSAT`** (`85.3 s`, `1.177e9` nodes), and `positive_97` (`count_all=1`) is **certified unique (`sols = 1` out of `1.45 × 10^{14}` routes**, `90.1 s`, `1.200e9` nodes).
3. **Read-Only Merge with `exact_calibration_routes` (initial + sharded continuation)**: Across **`200` independently certified overlapping canonical settings (`300` full-grid schedules)**, there are **`0` disagreements (`200/200` exact agreement)**. Our expansion newly certifies **`57` canonical settings (`86` full-grid schedules)**, raising total certified closure of the `column_calibration` grid from `400/512` (`600/768`) to **`457/512` canonical (`89.3%`) / `686/768` full (`89.3%`) `UNSAT`**, with **`0` `SAT`** and **`55/512` canonical (`82/768` full) remaining `UNKNOWN`** — all strictly inside `(10, 11) invert=True` (`P = 6..12`).

---

## 1. Predeclared Grid & Symmetry Deduplication

Frozen prior to searching in [`expansion_protocol_frozen.json`](expansion_protocol_frozen.json) (`canonical_grid_sha256 = 3c683df8722aa73f...`):
- **Canonical `Vig <-> Var` Deduplication**: Over arbitrary periodic keys `k in Z_26^P`, Variant (`c = (p - k) mod 26`) is bijectively identical to Vigenere (`c = (p + (-k)) mod 26`). Each canonical `Vig` schedule maps 1:1 to `{mode=0 (Vig), mode=2 (Var)}` without double-counting `SAT`/`UNSAT`, while `Beau` (`mode=1`) is distinct. Thus `256` canonical `invert=False` schedules cover `384` full-grid `invert=False` schedule IDs; together with `256` canonical `invert=True` schedules, `512` canonical settings cover all `768` schedules of `column_calibration`.
- **Resource & Limit Policy**: Strictly `<= 1` CPU core (`sentinel_solver.exe`, single-threaded), `60 s / 10^9 nodes` for `invert=False`, `300 s / 2×10^9 nodes` for `W1011_T2`, `120 s / 2×10^9 nodes` for the 4 higher-period `invert=True` `(10, 11)` probes. Total runtime: `843.65 s` (`14m 04s`).

---

## 2. Per-Width Controls & `Vig <-> Var` Bijection Verification

Two fixed-seed controls per width pair (1 mid-period `P = 6..8`, 1 high-period `P = 12`), each with a planted 97-letter positive + paired fixed-composition shuffled-CT null, plus 4 explicit `Vig <-> Var` bijection checks:

| Control ID | Params (`w1×w2`, Alpha, Mode, `P`, `subCT`) | Positive (`97`) | Null Shuffle (`97`) | `Vig <-> Var` Check |
|---|---|---|---|---|
| `CTRL_W78_MID` | `7×8` STD vig `P=6` `0` | **SAT** (`0 ms`, verified) | **UNSAT** (`1 ms`, 7,187 nodes) | **Verified** |
| `CTRL_W78_HI` | `7×8` KRY beau `P=12` `1` | **SAT** (`1 ms`, verified) | **UNSAT** (`13 ms`, 125,766 nodes) | — |
| `CTRL_W89_MID` | `8×9` KRY vig `P=7` `1` | **SAT** (`11 ms`, verified) | **UNSAT** (`45 ms`, 342,664 nodes) | **Verified** |
| `CTRL_W89_HI` | `8×9` STD beau `P=12` `0` | **SAT** (`2 ms`, verified) | **UNSAT** (`1,097 ms`, 10.44M nodes) | — |
| `CTRL_W910_MID` | `9×10` STD beau `P=8` `0` | **SAT** (`32 ms`, verified) | **UNSAT** (`35 ms`, 383,581 nodes) | — |
| `CTRL_W910_HI` | `9×10` KRY vig `P=12` `1` | **SAT** (`194 ms`, verified) | **UNSAT** (`365 ms`, 3.73M nodes) | **Verified** |
| `CTRL_W1011_MID` | `10×11` KRY vig `P=8` `1` | **SAT** (`297 ms`, verified) | **UNSAT** (`536 ms`, 3.67M nodes) | **Verified** |
| `CTRL_W1011_HI` | `10×11` STD beau `P=12` `0` | **SAT** (`419 ms`, verified) | **UNSAT** (`750 ms`, 6.20M nodes) | — |

Result: **`8/8` positives `SAT` (independently verified), `8/8` nulls certified `UNSAT`, `4/4` `Vig <-> Var` bijections verified.**

---

## 3. All `256` Canonical `invert=False` Schedules on Real K4

| Width Pair | Canonical Schedules | Full-Grid Covered | `SAT` | `UNSAT` (Certified) | `UNKNOWN` | Total Time (`1` core) | Max Single Schedule |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(7, 8)` | 64 | 96 | 0 | **64** | 0 | `0.38 s` | `20 ms` |
| `(8, 9)` | 64 | 96 | 0 | **64** | 0 | `6.00 s` | `1,040 ms` |
| `(9, 10)` | 64 | 96 | 0 | **64** | 0 | `16.92 s` | `2,217 ms` |
| `(10, 11)` | 64 | 96 | 0 | **64** | 0 | `55.54 s` | `5,879 ms` |
| **Total (`invert=False`)** | **256** | **384** | **0** | **256** | **0** | **`78.84 s`** (wall `81.5 s`) | `5,879 ms` |

---

## 4. `W1011_T2` (`10×11 invert=True P=7`) Completion & 4 Higher-Period `invert=True` `(10, 11)` Probes

### 4.1 `W1011_T2` (`10×11, KRYPTOS, Vig/Var, P=7, sub_on_ct=False, invert=True`)
| Instance | Status | Stop Reason | Solutions | Outer States (`10!`) | Nodes | Time |
|---|---|---|---:|---:|---:|---:|
| `real_k4` | **UNSAT** | `exhausted` | `0` | `3,628,800 / 3,628,800` (100%) | `1,181,573,068` | `102.21 s` |
| `null_shuffle_97` | **UNSAT** | `exhausted` | `0` | `3,628,800 / 3,628,800` (100%) | `1,177,145,566` | `85.28 s` |
| `positive_97 (count_all)` | **SAT** | `exhausted` | **`1` (unique)** | `3,628,800 / 3,628,800` (100%) | `1,200,319,365` | `90.13 s` |

### 4.2 Four Preselected Higher-Period `invert=True` `(10, 11)` K4 Probes (`120 s` / `2×10^9` node cap)
| Tuple ID | Params (`10×11, inv=1`) | Status | Stop Reason | Outer Coverage (`10!`) | Nodes | Nodes / Outer | Time |
|---|---|---|---|---:|---:|---:|---:|
| `W1011_INV1_P8` | STD vig `P=8` `sub=0` | **UNKNOWN** | `time_limit` | `2,324,963 / 3,628,800` (`64.1%`) | `1.527e9` | `657` | `120.0 s` |
| `W1011_INV1_P9` | KRY beau `P=9` `sub=1` | **UNKNOWN** | `time_limit` | `1,299,150 / 3,628,800` (`35.8%`) | `1.660e9` | `1,278` | `120.0 s` |
| `W1011_INV1_P10` | STD vig `P=10` `sub=1` | **UNKNOWN** | `time_limit` | `1,091,352 / 3,628,800` (`30.1%`) | `1.338e9` | `1,226` | `120.0 s` |
| `W1011_INV1_P11` | KRY beau `P=11` `sub=0` | **UNKNOWN** | `time_limit` | `597,706 / 3,628,800` (`16.5%`) | `1.782e9` | `2,981` | `120.0 s` |

All four higher-period probes are strictly reported as **`UNKNOWN`** (never `UNSAT`), cleanly quantifying the inner branching growth from `~326` nodes/outer at `P=7` to `~2,981` nodes/outer at `P=11`.

---

## 5. Read-Only Merge with `exact_calibration_routes` (Initial + Sharded Continuation)

Read-only merge performed by [`merge_crosscheck.py`](merge_crosscheck.py) using the verified operator mapping (`invert=True <-> fwd_fwd`, `invert=False <-> inv_inv` with swapped widths, `sub_on_ct=False <-> S_T1_T2`, `sub_on_ct=True <-> T1_T2_S`) across all `512` canonical settings (`768` full-grid schedules):

- **Overlapping independently certified canonical settings**: **`200`** (`300` full-grid schedules)
- **Disagreements (`SAT` vs `UNSAT`)**: **`0`**
- **Newly certified by this expansion**: **`57` canonical settings (`86` full-grid schedules)** — `56` in `(10, 11) invert=False` (`P=6..12`) + `1` in `(10, 11) invert=True` (`W1011_T2`, `P=7`).

| Width × Invert | ECR Initial (`UNSAT / 64`) | ECR + Continuation (`UNSAT / 64`) | This Expansion (`UNSAT / 64`) | **Merged Certified (`UNSAT / 64` -> `/ 96` full)** | **Remaining `UNKNOWN` (`/ 64` -> `/ 96` full)** |
|---|---:|---:|---:|---:|---:|
| `(7, 8)` `inv=0` | 64 | 64 | 64 | **64 / 64** (`96 / 96`) | 0 (`0`) |
| `(7, 8)` `inv=1` | 64 | 64 | — | **64 / 64** (`96 / 96`) | 0 (`0`) |
| `(8, 9)` `inv=0` | 64 | 64 | 64 | **64 / 64** (`96 / 96`) | 0 (`0`) |
| `(8, 9)` `inv=1` | 64 | 64 | — | **64 / 64** (`96 / 96`) | 0 (`0`) |
| `(9, 10)` `inv=0` | 48 | 64 | 64 | **64 / 64** (`96 / 96`) | 0 (`0`) |
| `(9, 10)` `inv=1` | 50 | 64 | — | **64 / 64** (`96 / 96`) | 0 (`0`) |
| `(10, 11)` `inv=0` | 0 | 8 | **64** | **64 / 64** (`96 / 96`) | **0 (`0`)** |
| `(10, 11)` `inv=1` | 0 | 8 | **1** (`+4 UNK`) | **9 / 64** (`14 / 96`) | **55 / 64** (`82 / 96`) |
| **TOTAL (`512` / `768`)** | **354** (`532`) | **400** (`600`) | **257** (`386`) | **457 / 512 (`686 / 768`, 89.3%)** | **55 / 512 (`82 / 768`, 10.7%)** |

**Exact Remaining Unresolved Scope (`55` canonical / `82` full-grid schedules):**  
100% of `(7,8)`, `(8,9)`, `(9,10)` (both `invert` directions) and 100% of `(10,11) invert=False` are now **completely closed (`UNSAT`)**. The only remaining `UNKNOWN` settings are the `55` canonical settings inside `(10, 11) invert=True` (`8` at `P=6`, `7` at `P=7`, and `40` at `P=8..12`), listed individually in [`merged_512_crosscheck.json`](merged_512_crosscheck.json).

---

## 6. Artifacts Created (Zero Changes to Other Directories)
- [`freeze_expansion_protocol.py`](freeze_expansion_protocol.py) & [`expansion_protocol_frozen.json`](expansion_protocol_frozen.json)
- [`run_expansion.py`](run_expansion.py) & [`expansion_results.json`](expansion_results.json)
- [`merge_crosscheck.py`](merge_crosscheck.py) & [`merged_512_crosscheck.json`](merged_512_crosscheck.json)
- [`EXPANSION_REPORT.md`](EXPANSION_REPORT.md)
