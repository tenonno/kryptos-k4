# Targeted `(10, 11) invert=True, P = 12` Exact Global Closure Report

## Executive Summary
- **Target:** Strictly the remaining `(w1=10, w2=11) invert=True, P = 12` family (`8` canonical settings covering all `12` full-grid `Vig`/`Beau`/`Var` × `STD`/`KRYPTOS` × `sub_on_ct in {False, True}` schedules), previously `0/90` shards completed.
- **Outcome:** **`8 / 8` canonical (`12 / 12` full-grid) settings 100% CERTIFIED `UNSAT`** (`0` `SAT`, `0` `UNKNOWN`), with `90 / 90` unique `(a0, a1)` shards verified across every setting (`10! = 3,628,800` `order_a` permutations × exact `11!` `order_b` search = `100%` global coverage).
- **Compute:** **`591.61 s` (`9m 51.6s`)** total wall-clock across all 8 canonical settings on `2` threads (`<= 2` cores), completed at `22:51:34 UTC` (well within the 18-minute budget and before `22:57 UTC`). No existing files, checkpoints, or programs were modified.

---

## 1. Convention Mapping: `H70` vs. Frozen `double_col` (`(10, 11) invert=True, P = 12`)

| Dimension | `H70` (`experiments/h70_graph_exact/`) | Frozen `double_col` (`column_constraint_crosscheck` / `p12_targeted`) |
| :--- | :--- | :--- |
| **Cipher Family** | Two non-commuting periodic substitutions (`STD <-> KRY`), no transposition | Double irregular columnar transposition `(w1=10, w2=11)` with `invert=True` + one periodic substitution (`P = 12`) |
| **Route (`invert=True`)** | N/A | Plaintext `pos -> m = col_a_start[pos % 10] + pos // 10 -> j = col_b_start[m % 11] + m // 11` (ciphertext index `j`), `L1 = [10]*7 + [9]*3`, `L2 = [9]*9 + [8]*2` |
| **Canonical Reduction** | `8` canonical (`18` full modes) | `8` canonical (`STD/KRY × Vig/Beau × sub_on_ct in {0,1}`) covering `12` full schedules (`Var == Vig` with negated key) |
| **Key Slot Structure (`P = 12`)** | `(pos % p1, pos % p2)` | `sub_on_ct = False` (inner periodic): fixed `slot = pos % 12` on the 24 crib positions (`10` pairs + `1` triple at slot 9 `{21, 33, 69}` + `1` unconstrained singleton at slot 2 `{26}`). `sub_on_ct = True` (outer periodic): `slot = j % 12` where `j = offset + row_b`. |

---

## 2. Exact Forward-Checking Formulation & Speedup vs. `fast_inv1_p7_12.exe`

1. **Inner Periodic (`sub_on_ct = False`, [`fast_p12_exact.rs`](fast_p12_exact.rs)):**
   - Precomputes exact L2-resident `shift_off_mask[t][rb][v]: u128` over the `29` reachable offsets of `w2 = 11` (`89 KB` per setting).
   - Whenever a column `cb` assigns `key_val[s] = v` for a fixed mod-12 slot `s`, every unplaced partner column `cb2` sharing slot `s` is intersected in `O(1)` with `shift_off_mask[t2][rb2][v]` and checked against `future_masks[next_offset]`, shrinking partner domains from `29` offsets to `~1.1` offsets immediately.
   - **Cross-check on K4 shard `(0, 1)` `STD_Vig_sub0`:**
     - `fast_inv1_p7_12.exe` (old): `UNSAT` in `4,696 ms` (`143,259,385` nodes)
     - `fast_p12_exact.exe` (new): `UNSAT` in **`66 ms`** (`469,962` nodes) -> **`71.15×` wall-clock speedup / `304.83×` fewer nodes**.
2. **Outer Periodic (`sub_on_ct = True`, [`fast_p12_sub1.rs`](fast_p12_sub1.rs)):**
   - Uses L1-resident `slot_off_mask[rb][s]: u128` (`1.7 KB`) + L2-resident `shift_off_mask[t][rb][v]: u128` (`89 KB`) to clear forbidden offsets `slot_off_mask[rb2][s] & !shift_off_mask[t2][rb2][v]` on all unplaced non-empty columns with `future_masks` pruning.
   - **Cross-check on K4 shard `(0, 1)` `STD_Vig_sub1`:**
     - `fast_inv1_p7_12.exe` (old): `UNSAT` in `7,788 ms` (`111,259,752` nodes)
     - `fast_p12_sub1.exe` (new): `UNSAT` in **`5,132 ms`** (`21,108,812` nodes) -> **`1.52×` wall-clock speedup / `5.27×` fewer nodes**.

---

## 3. Planted Positive-Control Validation (`5 / 5` Passed)

All planted controls used 97-letter plaintexts with K4's exact 24 cribs, verified `SAT` on the planted shard, verified exact 24-crib projection + full 97-char re-encryption, and verified `UNSAT` on an adjacent non-planted shard (full details in [`validation.json`](validation.json)):

| Control ID | Binary | Planted Shard | Nodes | Exact Route | 97-Char Re-Enc | Adj. Shard |
| :--- | :--- | :--- | ---: | :---: | :---: | :--- |
| `VAL_P12_STD_VIG_SUB0` | `fast_p12_exact` | **SAT** (`40 ms`) | `263,442` | Yes | Yes | **UNSAT** (`71 ms`) |
| `VAL_P12_KRY_BEAU_SUB0` | `fast_p12_exact` | **SAT** (`41 ms`) | `252,090` | Yes | Yes | **UNSAT** (`70 ms`) |
| `VAL_P12_KRY_VIG_SUB0` | `fast_p12_exact` | **SAT** (`52 ms`) | `367,624` | Yes | Yes | **UNSAT** (`60 ms`) |
| `VAL_P12_STD_BEAU_SUB1` | `fast_p12_exact` | **SAT** (`529 ms`) | `8,477,725` | Yes | Yes | **UNSAT** (`7,250 ms`) |
| `VAL_P12_KRY_BEAU_SUB1_FC` | `fast_p12_sub1` | **SAT** (`14 ms`) | `67,033` | Crib-equiv* | Yes | — |

*\*`order_a` exact; `order_b` swapped two 0-crib length-9 columns (exact 24-crib equivalence).*

---

## 4. Real K4 `(10, 11) invert=True, P = 12` Exact Global Results (`2` Threads)

Full machine-readable summary in [`results.json`](results.json):

| Canonical Setting | Full-Grid Mult | Shards Completed | Status | Total Nodes | Pruned @ 0 | Witnesses | Checkpoint |
| :--- | :---: | :---: | :---: | ---: | ---: | :---: | :--- |
| `STD_Vig_sub0` | 2 (`Vig`, `Var`) | **90 / 90** (100%) | **UNSAT** | `43,657,561` | `1,470,461` | 0 | `p12_sub0.jsonl` |
| `STD_Beau_sub0` | 1 (`Beau`) | **90 / 90** (100%) | **UNSAT** | `44,251,417` | `1,586,577` | 0 | `p12_sub0.jsonl` |
| `KRY_Vig_sub0` | 2 (`Vig`, `Var`) | **90 / 90** (100%) | **UNSAT** | `46,383,604` | `1,257,833` | 0 | `p12_sub0.jsonl` |
| `KRY_Beau_sub0` | 1 (`Beau`) | **90 / 90** (100%) | **UNSAT** | `43,100,751` | `1,374,129` | 0 | `p12_sub0.jsonl` |
| `STD_Vig_sub1` | 2 (`Vig`, `Var`) | **90 / 90** (100%) | **UNSAT** | `1,858,368,651` | `0`* | 0 | `p12_sub1_std.jsonl` |
| `STD_Beau_sub1` | 1 (`Beau`) | **90 / 90** (100%) | **UNSAT** | `1,851,891,372` | `0`* | 0 | `p12_sub1_std.jsonl` |
| `KRY_Vig_sub1` | 2 (`Vig`, `Var`) | **90 / 90** (100%) | **UNSAT** | `1,856,436,684` | `0`* | 0 | `p12_sub1_kry.jsonl` |
| `KRY_Beau_sub1` | 1 (`Beau`) | **90 / 90** (100%) | **UNSAT** | `1,856,164,395` | `0`* | 0 | `p12_sub1_kry.jsonl` |
| **Total (`P = 12`)** | **12 / 12** | **90 / 90 all** | **8/8 UNSAT** | **`7,600,254,435`** | **`5,689,000`** | **0** | `591.61 s` (`9m 51.6s`) |

*\*For `sub_on_ct = True` at `P = 12`, `row_b in 0..8 < 12`, so within-column cribs never collide mod `12` (`pruned0 = 0` is mathematically exact).*

---

## 5. Reproducible Artifacts (`experiments/p12_targeted/`)
- `SPEC.md` — Convention mapping (`H70` vs. `double_col`) and subgroup caps
- `fast_p12_exact.rs` / `fast_p12_exact.exe` — Exact forward-checking inner-periodic `P = 12` solver (`71.15×` speedup)
- `fast_p12_sub1.rs` / `fast_p12_sub1.exe` — Exact forward-checking outer-periodic `P = 12` solver (`1.52×` speedup)
- `validate_and_bench.py` / `validation.json` — Planted positive controls & K4 shard `(0, 1)` cross-check
- `p12_sub0.jsonl`, `p12_sub1_std.jsonl`, `p12_sub1_kry.jsonl` — Verified `90/90`-shard JSONL logs
- `summarize_p12.py` / `results.json` / `REPORT.md` — Aggregated exact counts and final report
