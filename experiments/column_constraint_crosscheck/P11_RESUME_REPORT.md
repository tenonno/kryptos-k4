# `(10, 11) invert=True` `P = 11` Resume Completion & Updated Final Union Report

**Executive Summary:**
- **Resumed ONLY `P = 11` (`62/90` -> `90/90`)** using the verified existing [`fast_inv1_p7_12.exe`](fast_inv1_p7_12.rs) on `2` threads (`448.79 s` = `7m 29s`, well inside the `~20-min` / `1,100 s` ceiling).
- **Exact Shard Audit (`0..89` once)**: [`p7_12_checkpoints/p11.jsonl`](p7_12_checkpoints/p11.jsonl) contains `90` lines covering shard IDs `0..89` **exactly once** (`duplicate_shard_ids = []`, `missing_shard_ids = []`, `exact_0_to_89_once = True`).
- **`P = 11` Verdict**: All **`8 / 8` canonical (`12 / 12` full-grid)** `(10, 11) invert=True P = 11` settings are **certified `UNSAT`** (`SAT = 0, UNSAT = 8, UNKNOWN = 0`, `65,742,987,506` total nodes across all `90` shards).
- **`P = 12` Policy**: Deliberately **NOT launched** (untested, strictly `UNKNOWN`, `0/90` shards).
- **Chronology Preserved**: All prior frozen protocols, `p7_12_results.json`, `final_union_512.json`, and `P7_12_REPORT.md` remain completely untouched; new outputs are written to distinct files [`p11_resume_results.json`](p11_resume_results.json) and [`final_union_512_after_p11.json`](final_union_512_after_p11.json).

---

## 1. Per-Setting `P = 11` (`(10, 11) invert=True`) Truth & Status Table

| Setting ID | Alphabet | Mode (Canonical) | Full Schedules Covered | `sub_on_ct` | Unique Shards | Status | Total Nodes (`90` shards) | Pruned @ 0 Nodes |
|---:|---|---|---|---:|---:|---|---:|---:|
| `0` | `STD` | `Vig` (covers `Var`) | `601, 665` | `False` | `90 / 90` | **UNSAT** | `8,009,258,205` | `1,641,305` |
| `1` | `STD` | `Vig` (covers `Var`) | `603, 667` | `True` | `90 / 90` | **UNSAT** | `7,713,567,230` | `0` |
| `2` | `STD` | `Beau` | `633` | `False` | `90 / 90` | **UNSAT** | `8,797,219,840` | `1,401,358` |
| `3` | `STD` | `Beau` | `635` | `True` | `90 / 90` | **UNSAT** | `7,704,543,430` | `0` |
| `4` | `KRYPTOS` | `Vig` (covers `Var`) | `697, 761` | `False` | `90 / 90` | **UNSAT** | `9,375,622,898` | `1,186,083` |
| `5` | `KRYPTOS` | `Vig` (covers `Var`) | `699, 763` | `True` | `90 / 90` | **UNSAT** | `7,710,688,080` | `0` |
| `6` | `KRYPTOS` | `Beau` | `729` | `False` | `90 / 90` | **UNSAT** | `8,755,481,496` | `1,360,040` |
| `7` | `KRYPTOS` | `Beau` | `731` | `True` | `90 / 90` | **UNSAT** | `7,676,606,327` | `0` |

*(Note: For `sub_on_ct = True` at `P = 11`, every `row_b in 0..8` is strictly `< 11`, so no two cribs in the same column of `w2 = 11` can share `row_b mod 11`, hence `pruned_zero_node = 0` is mathematically exact.)*

---

## 2. Updated Read-Only Final Union (`512` Canonical / `768` Full Schedules)

Computed read-only by [`resume_p11_only.py`](resume_p11_only.py) -> [`final_union_512_after_p11.json`](final_union_512_after_p11.json):

- **Overlapping independently certified canonical settings (`ECR` vs `CC`)**: **`208`** (`312` full schedules)
- **Disagreements (`SAT` vs `UNSAT`)**: **`0`**
- **Certified `UNSAT`**: **`504 / 512` canonical (`98.44%`) / `756 / 768` full (`98.44%`)**
- **Witnesses (`SAT`)**: **`0`**
- **Remaining `UNKNOWN`**: **`8 / 512` canonical (`1.56%`) / `12 / 768` full (`1.56%`)** — exclusively `(10, 11) invert=True P = 12` (`0/90` shards, deliberately untested / not launched; full schedule IDs `605, 669, 607, 671, 637, 639, 701, 765, 703, 767, 733, 735`).

| Scope Block | Canonical (`/ total`) | Full-Grid (`/ total`) | Status |
|---|---|---|---|
| `(7, 8)` `inv=0, 1` (`P = 5..12`) | `128 / 128` | `192 / 192` | **100% CERTIFIED UNSAT** |
| `(8, 9)` `inv=0, 1` (`P = 5..12`) | `128 / 128` | `192 / 192` | **100% CERTIFIED UNSAT** |
| `(9, 10)` `inv=0, 1` (`P = 5..12`) | `128 / 128` | `192 / 192` | **100% CERTIFIED UNSAT** |
| `(10, 11)` `inv=0` (`P = 5..12`) | `64 / 64` | `96 / 96` | **100% CERTIFIED UNSAT** |
| `(10, 11)` `inv=1` (`P = 5..11`) | `56 / 56` | `84 / 84` | **100% CERTIFIED UNSAT** (`P=5,6` ECR; `P=7..11` CC) |
| `(10, 11)` `inv=1` (`P = 12`) | `0 / 8` (`8 UNK`) | `0 / 12` (`12 UNK`) | **UNTESTED / UNKNOWN** (`0/90` shards, not launched) |
| **TOTAL** | **`504 / 512` UNSAT (`8` UNK)** | **`756 / 768` UNSAT (`12` UNK)** | **`98.44%` CERTIFIED UNSAT (`0` SAT, `0` disagreements)** |
