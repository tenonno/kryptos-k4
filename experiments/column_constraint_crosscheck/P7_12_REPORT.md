# `(10, 11) invert=True` `P = 7..12` Closure & Final Read-Only 512-Setting Union Report

**Executive Summary:**
1. **Scope & Non-Duplication**: Targeted strictly the remaining `(10, 11) invert=True` grid for **`P = 7..12`** (`48` canonical settings = `72` full-grid schedules), avoiding all duplication of `P = 5, 6` handled by the other worker.
2. **Independent Frozen Validation (`6/6` Passed)**: Validated [`fast_inv1_p7_12.exe`](fast_inv1_p7_12.rs) on `6` predeclared planted `10×11` `invert=True` 97-letter controls spanning both outer layers (`sub_on_ct in {0,1}`), both canonical modes (`Vig`/`Beau`), both alphabets (`STD`/`KRYPTOS`), and `P in {7, 10, 12}` — including a deliberately engineered repeated-crib + ragged-singleton-collision control (`VAL_P10_KRY_VIG_SUB0_RAGGED_SINGLETON`). All `6/6` recovered exact planted routes, exact 97-letter re-encryption, exact 24-crib projection, and certified `UNSAT` on adjacent non-planted shards.
3. **K4 `P = 7..12` Results (`2` threads, `55m 29s` within `75 min` window, resumable 90-shard JSONL checkpoints)**:
   - **`P = 7, 8, 9, 10` (`32/48` canonical = `48/72` full-grid schedules): `90/90` shards completed -> `100%` CERTIFIED `UNSAT` (`SAT = 0`, `UNKNOWN = 0`)!**
   - **`P = 11` (`8` canonical = `12` full): `62/90` shards (`68.9%` of `10!`, `0` witnesses so far) -> strictly `UNKNOWN`**, resumable directly from shard `62` in [`p7_12_checkpoints/p11.jsonl`](p7_12_checkpoints/p11.jsonl) without restarting at zero.
   - **`P = 12` (`8` canonical = `12` full): `0/90` shards -> strictly `UNKNOWN`** (global 55-min guard reached).
4. **Final Read-Only Union (`512` canonical / `768` full `column_calibration` schedules)**:
   - **`496 / 512` canonical (`96.88%`) / `744 / 768` full (`96.88%`) CERTIFIED `UNSAT`**, **`0` `SAT`**, **`0` disagreements** across **`208`** independently certified overlapping canonical settings (`312` full schedules).
   - **Only `16 / 512` canonical (`24 / 768` full, `3.12%`) remain `UNKNOWN`**, exclusively in `(10, 11) invert=True` `P = 11` (`62/90` shards done) and `P = 12` (`0/90` shards done).

---

## 1. Algorithmic Optimizations (`fast_inv1_p7_12.rs`)

Frozen in [`p7_12_protocol_frozen.json`](p7_12_protocol_frozen.json) prior to running K4:
1. **Shared `order_a -> ColBGroup` Mapping Across All 8 Settings per Period**: For each `order_a` in a shard (`8! = 40,320` per `(a0, a1)` prefix pair), `by_col_b[11]` is computed once in zero-allocation stack arrays and shared across all `8` canonical `(STD/KRYPTOS × Vig/Beau × sub_on_ct in {0,1})` settings of period `P`.
2. **Exact Within-Column Self-Consistency `u128` Bitmask Pruning**: For `w2 = 11` (`9` long cols of len `9`, `2` short cols of len `8`), only `29` offsets are reachable across all `11` ranks (with long cols forbidden at offset `89`). For both `sub_on_ct = False` (`crib_pos[t1] % P == crib_pos[t2] % P`) and `sub_on_ct = True` (`row_b[t1] % P == row_b[t2] % P`), within-column slot collisions are independent of `offset` and pre-filtered into `valid_off[col_b]: u128` before entering `order_b` backtracking. Any `valid_off[col_b] == 0` or empty rank union prunes `order_a` at `0` nodes.
3. **Resulting Speedup**: `P = 7` across all `8` settings completed `90/90` shards in `95.9 s` on `2` threads (`~12 s` per setting vs `102.2 s` previously -> **`~8.5×` net wall-clock speedup**).

---

## 2. Independent Frozen Planned Validation (`6/6` Passed)

Full output in [`p7_12_validation.json`](p7_12_validation.json):

| Validation ID | Params (`10×11, inv=1`) | Planted Shard | Nodes | Pruned @ 0 | Adj. Shard | Exact Route | 97-Char Re-Enc | 24-Crib Exact |
|---|---|---|---:|---:|---|---|---|---|
| `VAL_P7_STD_VIG_SUB0` | STD vig `P=7` `sub=0` | **SAT** (`63 ms`) | 1.35M | 4,912 | **UNSAT** (`259 ms`) | Yes | Yes | Yes |
| `VAL_P7_KRY_BEAU_SUB1` | KRY beau `P=7` `sub=1` | **SAT** (`143 ms`) | 2.87M | 19,529 | **UNSAT** (`185 ms`) | Yes | Yes | Yes |
| `VAL_P10_KRY_VIG_SUB0_RAGGED_SINGLETON`* | KRY vig `P=10` `sub=0` | **SAT** (`1,604 ms`) | 42.45M | 0 | **UNSAT** (`3,606 ms`) | Yes | Yes | Yes |
| `VAL_P10_STD_BEAU_SUB1` | STD beau `P=10` `sub=1` | **SAT** (`3,292 ms`) | 51.18M | 0 | **UNSAT** (`4,530 ms`) | Yes | Yes | Yes |
| `VAL_P12_STD_VIG_SUB1` | STD vig `P=12` `sub=1` | **SAT** (`7,279 ms`) | 107.41M | 0 | **UNSAT** (`10,884 ms`) | Yes | Yes | Yes |
| `VAL_P12_KRY_BEAU_SUB0` | KRY beau `P=12` `sub=0` | **SAT** (`2,264 ms`) | 74.00M | 6,460 | **UNSAT** (`5,327 ms`) | Yes | Yes | Yes |

*\*`VAL_P10_KRY_VIG_SUB0_RAGGED_SINGLETON` deliberately inserted K4's repeated cribs (`EASTNORTHEAST` + `BERLINCLOCK`) with a planted `order_a` placing a singleton crib (`count = 1`) in a ragged short column (`col 9` or `10`, len `8`) of `w2 = 11` whose `mod 10` key slot collides with another crib in a different column. (Note: at `P = 10 = w1, sub_on_ct = False`, two cribs with the same `pos % 10` lie in the same `w1` column so their `a_inv` values differ by `< 10 < 11`, hence `pruned0 = 0` is mathematically exact.)*

---

## 3. Real K4 `(10, 11) invert=True` `P = 7..12` Execution Summary (`2` Threads)

Full output in [`p7_12_results.json`](p7_12_results.json) and resumable shards in `p7_12_checkpoints/p{7..11}.jsonl`:

| Period `P` | Shards Completed | Canonical Status (`/8`) | Full-Grid Covered (`/12`) | Total Nodes (8 settings) | Wall Time (`2` threads) |
|---:|---:|---|---|---:|---:|
| `P = 7` | **`90 / 90`** (100%) | **`8 UNSAT`**, `0 SAT`, `0 UNK` | **`12 UNSAT`** | `3,642,675,935` | `95.9 s` |
| `P = 8` | **`90 / 90`** (100%) | **`8 UNSAT`**, `0 SAT`, `0 UNK` | **`12 UNSAT`** | `11,087,227,529` | `261.7 s` |
| `P = 9` | **`90 / 90`** (100%) | **`8 UNSAT`**, `0 SAT`, `0 UNK` | **`12 UNSAT`** | `25,853,660,311` | `523.4 s` |
| `P = 10` | **`90 / 90`** (100%) | **`8 UNSAT`**, `0 SAT`, `0 UNK` | **`12 UNSAT`** | `59,478,212,411` | `1,375.9 s` |
| `P = 11` | `62 / 90` (68.9%) | `0 UNSAT`, `0 SAT`, **`8 UNK`** | **`12 UNK`** (resumable) | `47,184,005,718` | `1,071.9 s` |
| `P = 12` | `0 / 90` (0.0%) | `0 UNSAT`, `0 SAT`, **`8 UNK`** | **`12 UNK`** (not started) | `0` | `0.0 s` |
| **Total** | — | **`32 UNSAT`, `16 UNK`** | **`48 UNSAT`, `24 UNK`** | **`147,245,781,904`** | **`3,328.8 s`** (`55m 29s`) |

---

## 4. Final Read-Only Union Across All `512` Canonical (`768` Full) Schedules

Computed read-only by [`merge_final_union.py`](merge_final_union.py) -> [`final_union_512.json`](final_union_512.json), merging `exact_calibration_routes` (`results.json`, `resolve_9_10_results.json`, `62` checkpoint `.jsonl` files) with `column_constraint_crosscheck` (`expansion_results.json`, `p7_12_results.json`):

- **Overlapping independently certified canonical settings**: **`208`** (`312` full schedules)
- **Disagreements (`SAT` vs `UNSAT`)**: **`0`**
- **Overall Unified Closure**:
  - **Certified `UNSAT`**: **`496 / 512` canonical (`96.88%`) / `744 / 768` full (`96.88%`)**
  - **Witnesses (`SAT`)**: **`0`**
  - **Remaining `UNKNOWN`**: **`16 / 512` canonical (`3.12%`) / `24 / 768` full (`3.12%`)**

### Breakdown of `(10, 11) invert=True` by Period (`P = 5..12`)

| Period | Source | Canonical (`/8`) | Full-Grid (`/12`) | Shard Coverage |
|---:|---|---|---|---|
| `P = 5` | `exact_calibration_routes` | **`8 / 8 UNSAT`** | **`12 / 12 UNSAT`** | `90/90` |
| `P = 6` | `exact_calibration_routes` | **`8 / 8 UNSAT`** | **`12 / 12 UNSAT`** | `90/90` |
| `P = 7` | `column_constraint_crosscheck` | **`8 / 8 UNSAT`** | **`12 / 12 UNSAT`** | `90/90` |
| `P = 8` | `column_constraint_crosscheck` | **`8 / 8 UNSAT`** | **`12 / 12 UNSAT`** | `90/90` |
| `P = 9` | `column_constraint_crosscheck` | **`8 / 8 UNSAT`** | **`12 / 12 UNSAT`** | `90/90` |
| `P = 10` | `column_constraint_crosscheck` | **`8 / 8 UNSAT`** | **`12 / 12 UNSAT`** | `90/90` |
| `P = 11` | `column_constraint_crosscheck` | **`8 / 8 UNKNOWN`** | **`12 / 12 UNKNOWN`** | `62/90` (`68.9%`, resumable) |
| `P = 12` | `column_constraint_crosscheck` | **`8 / 8 UNKNOWN`** | **`12 / 12 UNKNOWN`** | `0/90` (not started) |

All other blocks — `(7,8)` (`128/128`), `(8,9)` (`128/128`), `(9,10)` (`128/128`), and `(10,11) invert=False` (`64/64`) — are **100% certified `UNSAT`**. Resuming `p11.jsonl` (`28` shards left, `~8 min` on `2` threads) and running `p12.jsonl` (`90` shards, `~36 min` on `2` threads) would close the entire remaining `3.12%` of the `768`-schedule `column_calibration` grid without restarting any completed shard.
