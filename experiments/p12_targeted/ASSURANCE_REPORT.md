# Final Independent Assurance Check (`P = 12` Final Binaries)

- **Scope:** Preregistered `24` independent planted controls (`3` per all `8` canonical `(10, 11) invert=True, P = 12` settings, seed `20261209`), explicitly testing row-boundary and late-shard edge cases:
  - `v0`: Forced late `order_a` prefix `(a0, a1) in {(9,8), (8,9), (9,7), (7,9), (8,7), (7,8), (9,6), (6,9)}` + short column `10` (`len 8`) forced at rank `10` (offset `89` boundary).
  - `v1`: Both ragged short columns `9, 10` (`len 8`) forced at ranks `0, 1` (minimum-offset boundary `0, 8, 16, ...`).
  - `v2`: Random route with repeated key values drawn from a 4-letter subset.
- **Execution:** Strictly `1` thread, **`19.83 s`** total wall-clock (well within 3-minute budget), calling the exact final compiled binaries (`fast_p12_exact.exe` for `sub0`, `fast_p12_sub1.exe` for `sub1`) on each case's planted `(a0, a1)` shard.
- **Result:** **`24 / 24` SAT** (`12/12` `fast_p12_exact.exe`, `12/12` `fast_p12_sub1.exe`), **`24 / 24` independently verified** via a standalone Python step-by-step 97-char forward columnar+substitution encryptor (`24/24` crib positions matched on every witness; `23/24` exact planted route, `1/24` `KRY_Vig_sub1_v1` valid `24/24` crib-equivalent witness). Confirms zero silent rejection across all 8 canonical `P = 12` settings and ragged boundary offsets.

| Case ID | Binary | Shard `(a0,a1)` | Status | Elapsed | Nodes | Indep. 24-Crib | Exact Route | Boundary Case |
| :--- | :--- | :---: | :---: | ---: | ---: | :---: | :---: | :--- |
| `STD_Vig_sub0_v0` | `fast_p12_exact.exe` | `(9,8)` | **SAT** | `39 ms` | `288,547` | 24/24 | Yes | `late_shard(9,8)_offset89_col10` |
| `STD_Vig_sub0_v1` | `fast_p12_exact.exe` | `(5,4)` | **SAT** | `38 ms` | `257,782` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `STD_Vig_sub0_v2` | `fast_p12_exact.exe` | `(6,2)` | **SAT** | `26 ms` | `186,518` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `STD_Beau_sub0_v0` | `fast_p12_exact.exe` | `(8,9)` | **SAT** | `29 ms` | `199,237` | 24/24 | Yes | `late_shard(8,9)_offset89_col10` |
| `STD_Beau_sub0_v1` | `fast_p12_exact.exe` | `(9,6)` | **SAT** | `15 ms` | `97,520` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `STD_Beau_sub0_v2` | `fast_p12_exact.exe` | `(4,1)` | **SAT** | `17 ms` | `141,021` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `KRY_Vig_sub0_v0` | `fast_p12_exact.exe` | `(9,7)` | **SAT** | `44 ms` | `348,704` | 24/24 | Yes | `late_shard(9,7)_offset89_col10` |
| `KRY_Vig_sub0_v1` | `fast_p12_exact.exe` | `(1,4)` | **SAT** | `21 ms` | `154,720` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `KRY_Vig_sub0_v2` | `fast_p12_exact.exe` | `(1,3)` | **SAT** | `11 ms` | `75,531` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `KRY_Beau_sub0_v0` | `fast_p12_exact.exe` | `(7,9)` | **SAT** | `23 ms` | `153,357` | 24/24 | Yes | `late_shard(7,9)_offset89_col10` |
| `KRY_Beau_sub0_v1` | `fast_p12_exact.exe` | `(4,5)` | **SAT** | `44 ms` | `307,469` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `KRY_Beau_sub0_v2` | `fast_p12_exact.exe` | `(2,6)` | **SAT** | `42 ms` | `311,785` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `STD_Vig_sub1_v0` | `fast_p12_sub1.exe` | `(8,7)` | **SAT** | `939 ms` | `6,591,069` | 24/24 | Yes | `late_shard(8,7)_offset89_col10` |
| `STD_Vig_sub1_v1` | `fast_p12_sub1.exe` | `(2,4)` | **SAT** | `1,079 ms` | `7,925,003` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `STD_Vig_sub1_v2` | `fast_p12_sub1.exe` | `(2,6)` | **SAT** | `2,453 ms` | `17,956,227` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `STD_Beau_sub1_v0` | `fast_p12_sub1.exe` | `(7,8)` | **SAT** | `2,077 ms` | `14,522,328` | 24/24 | Yes | `late_shard(7,8)_offset89_col10` |
| `STD_Beau_sub1_v1` | `fast_p12_sub1.exe` | `(9,3)` | **SAT** | `1,837 ms` | `13,573,134` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `STD_Beau_sub1_v2` | `fast_p12_sub1.exe` | `(0,3)` | **SAT** | `1,934 ms` | `14,621,616` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `KRY_Vig_sub1_v0` | `fast_p12_sub1.exe` | `(9,6)` | **SAT** | `2,330 ms` | `16,648,350` | 24/24 | Yes | `late_shard(9,6)_offset89_col10` |
| `KRY_Vig_sub1_v1` | `fast_p12_sub1.exe` | `(5,0)` | **SAT** | `2,014 ms` | `13,969,035` | 24/24 | Equiv | `both_short_cols_rank0_1_min_offsets` |
| `KRY_Vig_sub1_v2` | `fast_p12_sub1.exe` | `(9,8)` | **SAT** | `1,417 ms` | `9,766,023` | 24/24 | Yes | `random_route_repeated_key_vals` |
| `KRY_Beau_sub1_v0` | `fast_p12_sub1.exe` | `(6,9)` | **SAT** | `763 ms` | `5,321,012` | 24/24 | Yes | `late_shard(6,9)_offset89_col10` |
| `KRY_Beau_sub1_v1` | `fast_p12_sub1.exe` | `(4,8)` | **SAT** | `260 ms` | `1,783,019` | 24/24 | Yes | `both_short_cols_rank0_1_min_offsets` |
| `KRY_Beau_sub1_v2` | `fast_p12_sub1.exe` | `(9,1)` | **SAT** | `2,166 ms` | `15,819,085` | 24/24 | Yes | `random_route_repeated_key_vals` |

## Artifacts Added (Main Summary Untouched)
- `experiments/p12_targeted/run_assurance.py`
- `experiments/p12_targeted/assurance_spec.json`
- `experiments/p12_targeted/assurance_results.json`
- `experiments/p12_targeted/ASSURANCE_REPORT.md`
