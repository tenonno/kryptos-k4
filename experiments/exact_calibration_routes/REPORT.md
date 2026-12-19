# Exact Calibration-Range Double Columnar Routes (`experiments/exact_calibration_routes`)

**Specification:** [SPEC.md](SPEC.md)  
**Rust Solver:** [src/main.rs](src/main.rs)  
**Operator Mapping Audit:** [operator_mapping_verification.json](operator_mapping_verification.json)  
**Raw Results:** [results.json](results.json)  
**Compute:** Strictly $\le 2$ threads (`MAX_THREADS = 2`), **1,713.43 s (28m 34s)** total wall-clock runtime (well inside the 52 min guard), **47,551,848,868** total DFS nodes.

---

## 1. Executive Verdict

- **Zero witnesses found (`0 / 1,408` settings; `0 / 2,112` schedules counting Variant Beaufort).**
- **Exact mathematical elimination achieved on:**
  - **100% of `(7, 8)` and `(8, 9)` double ragged columnar transpositions** across **all 4 orientations (`fwd_fwd`, `inv_inv`, `fwd_inv`, `inv_fwd`)**, **all 3 substitution layer locations (`S_T1_T2`, `T1_S_T2`, `T1_T2_S`)**, `STD`/`KRYPTOS`, `Vig`/`Beau`/`Var`, and `p = 5..12` (**`1,152 / 1,152` non-redundant settings = `1,728 / 1,728` schedules proven `exact_zero`**, `0` unresolved).
  - **100% of `(9, 10)` outer layers for `p = 5..8`** (`64 / 64` settings = `96 / 96` schedules proven `exact_zero`), plus `35 / 64` settings for `p = 9..12` (`99 / 128` total in `Tier1C_cal_9_10`).
- **Explicitly preserved as `unresolved_timeout` (never counted as excluded):**
  - `29 / 128` settings in `Tier1C_cal_9_10` (`p = 9..12` hitting the 30 s per-setting cutoff).
  - `128 / 128` settings in `Tier1D_cal_10_11` (`p = 5..12` hitting the 15 s per-setting cutoff).
- **Frozen 768-Schedule Calibration Tally:** **`532 / 768` `exact_zero` | `0 / 768` `witness_found` | `236 / 768` `unresolved_timeout`**.

---

## 2. Pre-Run Verification (100% PASS)

1. **Operator Mapping Audit (`verify_operator_mapping.py`):** **768 / 768** frozen calibration schedules mapped bit-for-bit to `512` non-redundant outer-layer settings (`0` gaps).
2. **Phase 0A — Brute-Force Small-Analog Oracle (`N = 29` prime, `(3,4)` & `(4,3)`, all 4 orientations × all 3 layers, `p = 2..6`):** **480 / 480 PASS** (`0.003 s`).
3. **Phase 0B — Synthetic 97-Char Planted K4-Crib Fixtures (`(7,8)` & `(8,9)` covering `invert=T/F`, `sub_on_ct=T/F`, `fwd_inv`/`inv_fwd`, `T1_S_T2`):** **16 / 16 PASS** (`1.702 s`).

---

## 3. Tier-by-Tier Breakdown

| Tier | Description | Settings | `exact_zero` (Schedules) | `witness_found` | `unresolved_timeout` (Schedules) | DFS Nodes | Sum Setting Time (ms) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`Tier1A_cal_7_8`** | `(7,8) fwd_fwd` + `(8,7) inv_inv`, outer layers, `p=5..12` | 128 | **128** (192) | 0 | 0 (0) | 25,348,440 | 1,856 |
| **`Tier1B_cal_8_9`** | `(8,9) fwd_fwd` + `(9,8) inv_inv`, outer layers, `p=5..12` | 128 | **128** (192) | 0 | 0 (0) | 1,003,315,391 | 78,980 |
| **`Tier1C_cal_9_10`** | `(9,10) fwd_fwd` + `(10,9) inv_inv`, outer layers, `p=5..12` | 128 | **99** (148) | 0 | 29 (44) | 23,646,446,862 | 1,674,354 |
| **`Tier1D_cal_10_11`** | `(10,11) fwd_fwd` + `(11,10) inv_inv`, outer layers, `p=5..12` | 128 | **0** (0) | 0 | 128 (192) | 16,869,074,953 | 1,280,192 |
| **`Tier2A_ext_7_8`** | `7/8` middle `T1_S_T2` + mixed `fwd_inv`/`inv_fwd` all 3 layers | 448 | **448** (672) | 0 | 0 (0) | 74,344,238 | 5,405 |
| **`Tier2B_ext_8_9`** | `8/9` middle `T1_S_T2` + mixed `fwd_inv`/`inv_fwd` all 3 layers | 448 | **448** (672) | 0 | 0 (0) | 5,933,318,984 | 377,683 |
| **Grand Total** | **All 6 Tiers** | **1,408** | **1,251** (1,876) | **0** | **157** (236) | **47,551,848,868** | **1,713.43 s wall** |

### `Tier1C_cal_9_10` Period Breakdown (`p = 5..12`)
- `p = 5..8`: **64 / 64 `exact_zero`** (`0` unresolved)
- `p = 9`: `8 / 16` `exact_zero`, `8 / 16` `unresolved_timeout`
- `p = 10`: `12 / 16` `exact_zero`, `4 / 16` `unresolved_timeout`
- `p = 11`: `8 / 16` `exact_zero`, `8 / 16` `unresolved_timeout`
- `p = 12`: `7 / 16` `exact_zero`, `9 / 16` `unresolved_timeout`

---

## 4. Follow-Up Resolution of `Tier1C_cal_9_10` (`resolve_9_10`)

**Follow-Up Binary:** [src/bin/resolve_9_10.rs](src/bin/resolve_9_10.rs)  
**Follow-Up Results:** [resolve_9_10_results.json](resolve_9_10_results.json)  
**Compute:** 8 threads (`MAX_THREADS = 8`), `180 s` per-setting cap (`12 min` global guard), **191.17 s (3m 11s)** total wall-clock runtime (including pre-run verification), **16,677,169,874** DFS nodes across the 29 remaining settings (`1,200,041 ms` sum setting time).

### Pre-Run Verification (100% PASS)
1. **Phase 0A — Brute-Force Small-Analog Oracle (`N = 29`):** **480 / 480 PASS** (`0.002 s`).
2. **Phase 0B — Synthetic 97-Char Planted K4-Crib Fixtures on `(9,10)` & `(10,9)` (`p = 9..12`):** **4 / 4 PASS** (`31.144 s` parallel):
   - `(9,10) fwd_fwd S_T1_T2 STD Vig p=9`: `witness_found` (`11.29 s`, `outer_checked=156,006`)
   - `(9,10) fwd_fwd T1_T2_S KRYPTOS Beau p=10`: `witness_found` (`31.14 s`, `outer_checked=360,416`)
   - `(9,10) fwd_fwd T1_T2_S STD Beau p=11`: `witness_found` (`8.04 s`, `outer_checked=72,134`)
   - `(10,9) inv_inv S_T1_T2 STD Vig p=12`: `witness_found` (`19.42 s`, `outer_checked=336,341`)

### Resolution Outcome (29 / 29 Resolved)
- **Remaining 29 settings (`44` schedules) in `Tier1C_cal_9_10` (`p = 9..12`):**
  - **`29 / 29` `exact_zero` (`44 / 44` schedules)** — every setting exhausted all `9! = 362,880` outer permutations (max single-setting time `59.97 s`, well under the `180 s` cap).
  - **`0 / 29` `witness_found`**, **`0 / 29` `unresolved_timeout`**.
  - Verified 1-to-1 match against the exact 29 `unresolved_timeout` records in [results.json](results.json).
- **Updated `Tier1C_cal_9_10` Total (`(9,10) fwd_fwd` + `(10,9) inv_inv`, outer layers, `p = 5..12`):**
  - **`128 / 128` settings = `192 / 192` schedules proven `exact_zero`** (`0` witnesses, `0` unresolved).
- **Updated Frozen 768-Schedule Calibration Tally:**
  - **`576 / 768` `exact_zero`** (`(7,8)`, `(8,9)`, and `(9,10)` outer layers **100% eliminated**) | **`0 / 768` `witness_found`** | **`192 / 768` `unresolved_timeout`** (exclusively `Tier1D_cal_10_11`).

