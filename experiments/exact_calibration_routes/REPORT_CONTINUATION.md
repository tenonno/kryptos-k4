# Sharded Continuation Report: Complete Closure of `(9,10)` & `(10,11)` `p = 5, 6` (`experiments/exact_calibration_routes`)

**Frozen Continuation Spec:** [SPEC_CONTINUATION.md](SPEC_CONTINUATION.md) *(frozen before execution; `column_constraint_crosscheck` was NOT read; no recalibration)*  
**Sharded Continuation Binary:** [src/bin/continue_shards.rs](src/bin/continue_shards.rs)  
**Resumable Per-Tuple Checkpoints:** `experiments/exact_calibration_routes/checkpoints/*.jsonl` (62 checkpoint files, one per unique non-redundant tuple; `72/72` shards for `(9,10)`, `90/90` shards for `(10,11)` `p=5,6`)  
**Continuation Results:** [continuation_results.json](continuation_results.json) (prior matrix preserved untouched in [results.json](results.json))  
**Compute:** Strictly $\le 2$ cores (`MAX_THREADS = 2`); Pass 1 = `25m 47s`, Checkpoint-Resumption Pass 2 (resuming the 8 `unresolved_partial` `(10,11)` `p=5,6` tuples from saved shards) = `2m 52s` $\implies$ **28m 39s total wall-clock** (strictly within the 50-minute budget).

---

## 1. 97-Letter Planted Controls (at Each Period Range & Time Cap)

All **6 / 6** planted 97-char K4-crib controls passed under the exact sharded solver and identical per-setting time caps (with planted permutations placed in shard 4):

| Control | Widths & Dir | Layer | Period $p$ | Cap | Recovery Result |
|---:|---|---|---:|---:|---|
| 1 | `(9, 10)` `fwd_fwd` | `S_T1_T2` | 9 | 120 s | **RECOVERED** in shard 4/72 (`1.16 s`) |
| 2 | `(10, 9)` `inv_inv` | `S_T1_T2` | 10 | 120 s | **RECOVERED** in shard 4/72 (`0.62 s`) |
| 3 | `(9, 10)` `fwd_fwd` | `T1_T2_S` | 11 | 120 s | **RECOVERED** in shard 4/72 (`1.45 s`) |
| 4 | `(9, 10)` `fwd_fwd` | `S_T1_T2` | 12 | 120 s | **RECOVERED** in shard 4/72 (`1.97 s`) |
| 5 | `(10, 11)` `fwd_fwd` | `S_T1_T2` | 5 | 90 s | **RECOVERED** in shard 4/90 (`3.45 s`) |
| 6 | `(11, 10)` `inv_inv` | `T1_T2_S` | 6 | 90 s | **RECOVERED** in shard 4/90 (`1.34 s`) |

---

## 2. Newly Closed Continuation Tuples (Zero Redundant Work on Prior Closed Outcomes)

- **Priority 1 — Remaining `(9, 10)` outer-layer tuples (`p = 9..12`):**
  - **30 / 30 canonical** (**44 / 44 schedules** = 30 canonical + 14 duplicated `Variant` labels) proved **`exact_zero`** (`72/72` shards = 100.0% certified each, `0` witnesses).
  - **`(9, 10)` is now 100% mathematically closed across all `p = 5..12`.**
- **Priority 2A — `(10, 11)` outer-layer `p = 5`:**
  - **16 / 16 canonical** (**24 / 24 schedules** = 16 canonical + 8 duplicated `Variant` labels) proved **`exact_zero`** (`90/90` shards = 100.0% certified each, `0` witnesses; 4 `fwd_fwd T1_T2_S` tuples resumed cleanly from 77–84/90 shards in Pass 2 and closed in 3–8 s each).
- **Priority 2B — `(10, 11)` outer-layer `p = 6`:**
  - **16 / 16 canonical** (**24 / 24 schedules** = 16 canonical + 8 duplicated `Variant` labels) proved **`exact_zero`** (`90/90` shards = 100.0% certified each, `0` witnesses; 4 `fwd_fwd T1_T2_S` tuples resumed cleanly from 52–53/90 shards in Pass 2 and closed in 70–75 s each).

---

## 3. Combined Calibration Totals (Canonical vs. Duplicated `Vig`/`Variant` Labels)

| Calibration Width Pair | Canonical (`Vig` + `Beau`) Exact Zero | Canonical Unresolved | Duplicated `Variant` Labels Exact Zero | Duplicated `Variant` Labels Unresolved | Total 768 Schedules Exact Zero | Total 768 Schedules Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| **`(7, 8)`** (`p = 5..12`, prior) | **128 / 128** | 0 | **64 / 64** | 0 | **192 / 192** (100%) | 0 |
| **`(8, 9)`** (`p = 5..12`, prior) | **128 / 128** | 0 | **64 / 64** | 0 | **192 / 192** (100%) | 0 |
| **`(9, 10)`** (`p = 5..12`, prior 98 + cont. 30) | **128 / 128** | 0 | **64 / 64** | 0 | **192 / 192** (100%) | 0 |
| **`(10, 11)` `p = 5..6`** (continuation) | **32 / 32** | 0 | **16 / 16** | 0 | **48 / 48** (100%) | 0 |
| **`(10, 11)` `p = 7..12`** (not run in cont.; prior 10s cap) | 0 / 96 | **96 / 96** | 0 / 48 | **48 / 48** | 0 / 144 (0%) | **144 / 144** |
| **COMBINED TOTAL** | **416 / 512 (81.25%)** | **96 / 512 (18.75%)** | **208 / 256 (81.25%)** | **48 / 256 (18.75%)** | **624 / 768 (81.25%)** | **144 / 768 (18.75%)** |

*(Separately, the independent `7/8` & `8/9` mixed-orientation and middle-layer extension from the prior run remains 100% closed at `896 / 896` canonical = `1,344 / 1,344` schedules `exact_zero`.)*

---

## 4. Exact Enumeration of Remaining Unresolved Schedules (`96` Canonical = `144` Schedules)

**Zero** schedules remain unresolved in `(7, 8)`, `(8, 9)`, `(9, 10)`, or `(10, 11)` at `p = 5, 6`.  
The **exact** remaining unresolved set consists **exclusively** of:
- **Width pair:** `(10, 11)` (both `invert = True` $\to$ `(10, 11) fwd_fwd` and `invert = False` $\to$ `(11, 10) inv_inv`)
- **Periods:** `p ∈ {7, 8, 9, 10, 11, 12}` (6 periods)
- **Outer layers:** `sub_on_ct ∈ {False (S_T1_T2), True (T1_T2_S)}` (2 layers)
- **Alphabets:** `{STD, KRYPTOS}` (2 alphabets)
- **Modes:** `{Vig, Beau}` (2 canonical modes $\implies$ **96 canonical tuples**) plus `{Var}` (1 duplicated mode $\implies$ **48 duplicated Variant labels**, total **144 / 768 schedules**).
- **Status:** Strictly **`unresolved`** (no exclusion claimed; prior `Tier1D` 10s/setting probes checked ~53k–1.15M of $10! = 3.63\text{M}$ outer perms with 0 witnesses, and no shard checkpoints have been run yet for `p = 7..12`).
