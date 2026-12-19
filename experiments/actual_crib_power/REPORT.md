# Actual-Crib Power Simulation (`EASTNORTHEAST` & `BERLINCLOCK`) for Frozen Column-Only Solver

> **Study Classification & Scope Warning**: This is a **pre-registered simulation, NOT an examiner-blind study**. Engineered synthetic 97-letter English sentences carrying `EASTNORTHEAST` (0-idx `21..33`) and `BERLINCLOCK` (0-idx `63..73`) do **not** identify K4 or represent every natural English distribution. No ongoing calibration results were read for tuning/thresholding, and the frozen solver (`col_only_sa.exe`) was not retrained or tuned.

---

## Executive Summary

Using the unchanged frozen binary (`col_only_sa.exe`, SHA-256 `10bc208990d1c20dffc0d5eeaca001d0d7bb8b9cb1f60cd937c01c39a79289d6`) at the fixed **`rep1`** budget/seed (`steps=50000`, `restarts=1`, `evals=38,400,768`, `base_seed=13843116376002134018`, **one run per sample**, `<= 2` single-core workers, `16.74 min` total) across **32 balanced positive / matched-shuffle pairs** (64 anonymous trials, `public.tsv` only passed to the solver; 32/32 independent round-trips verified):

- **Predetermined Primary Metric — Raw Energy-Selected Top Plaintext 97/97 Exact Recovery**:
  - **Positives**: **`17 / 32` (`53.1%`)**, Wilson 95% CI `[36.45%, 69.13%]`
  - **Matched composition shuffles**: **`0 / 32` (`0.0%`)**, Wilson 95% CI `[0.00%, 10.72%]`
  - **Paired distinction**: `b = 17` positive-only, `c = 0` null-only, exact McNemar $p = \mathbf{1.5 \times 10^{-5}}$.
  - All `17 / 17` exact 97/97 recoveries also passed both `orig_col_gate` and `fixed_eng73` (`orig_exact_97 = 17/32`, `f73_exact_97 = 17/32`).
- **True-Schedule Detected (`raw.schedule_id == truth.schedule_id`)**: **`17 / 32` (`53.1%`)**, Wilson 95% CI `[36.45%, 69.13%]`.
- **All Original Pre-Frozen Gates (32 Positives vs. 32 Matched Shuffles)**:
  - `orig_col_gate`: **`24 / 32` (`75.0%`, `[57.89%, 86.75%]`)** vs. **`1 / 32` (`3.1%`, `[0.55%, 15.74%]`)** — McNemar $p = 2.0 \times 10^{-6}$.
  - `fixed_eng73`: **`22 / 32` (`68.8%`, `[51.43%, 82.05%]`)** vs. **`0 / 32` (`0.0%`, `[0.00%, 10.72%]`)** — McNemar $p < 10^{-6}$ (`b=22, c=0`).
  - `eng73_only_38`: **`23 / 32` (`71.9%`, `[54.63%, 84.44%]`)** vs. **`0 / 32` (`0.0%`, `[0.00%, 10.72%]`)** — McNemar $p < 10^{-6}$ (`b=23, c=0`).
- **Paired Continuous Distinction**:
  - `raw.eng73`: positive beats matched shuffle in **`30 / 32` (`93.8%`, `[79.85%, 98.27%]`)** pairs; ROC-AUC = **`0.9238`** (paired bootstrap 95% CI `[0.8438, 0.9893]`).
  - `raw.energy97`: positive beats matched shuffle in **`27 / 32` (`84.4%`, `[68.25%, 93.14%]`)** pairs; ROC-AUC = **`0.8320`** (paired bootstrap 95% CI `[0.7090, 0.9414]`).
- **Hidden-Correct (out of 73 unexposed letters) vs. Unreachable Key Slots**:
  - Overall positives: median **`73 / 73`**, mean `46.47 / 73` (range `1..73`).
  - `0` unreachable key slots (`n = 27`): `17/27` (`63.0%`) exact 97/97, median **`73 / 73`** hidden-correct (mean `50.85`), `fixed_eng73 = 19/27` vs `0/27` nulls.
  - `>= 1` unreachable key slots (`n = 5`): `0/5` (`0.0%`) exact 97/97 (expected, since unreachable slots are unconstrained by the 24 crib letters), median **`21 / 73`** hidden-correct (mean `22.8`), yet `fixed_eng73 = 3/5` and `orig_col_gate = 4/5` vs `0/5` nulls.

---

## 1. Experimental Design & Frozen Artifact Hashes

- **Balanced factorial design**: `4` width pairs (`7×8, 8×9, 9×10, 10×11`) × `2` `invert` (`False, True`) × `2` `sub_on_ct` (`Tr->Sub, Sub->Tr`) × `2` `alphabets` (`STD, KRYPTOS`) = **32 cells**, balanced across periods `5..12` (4 each) and modes `vig/beau/var` (`11/11/10`), each with a unique random route `(order_a, order_b)` and unique random periodic key (`master_seed = 0xac70a1c420260032`).
- **Matched null controls**: 1 deterministic Fisher-Yates ciphertext-composition shuffle per positive, retaining `EASTNORTHEASTBERLINCLOCK` (`64` anonymous trials `trial_00..trial_63` in randomized order).
- **Verified SHA-256 Hashes** (frozen before any solver run):
  - `protocol_frozen.json`: `f6ece6cadcd725d6ea677f75f1daff6f154307d25924a916964bead6fd54314b`
  - `dataset/public.tsv`: `d69efa938b9553eb075e30eea16c65fa8315d523d886cb21567ddeffa63a455b`
  - `dataset/truth.json`: `a4a56395081b9cdbd0946978524a19c8e3213bc343596ceff9e7639d6b36c45e`
  - `results/trials_checkpoint.jsonl`: `3632efa986229b3d4ac68548fcda546882936aff6b1234267f0a9b5a608c473e`
  - `results/summary.json`: `532231417eaf58beb43e5b85bea7d132c6277558b1bce2b4680bbe4b61677eba`

---

## 2. Small Strata Summaries (Descriptive Only)

*Small strata (`n = 4..16`) are descriptive only and underpowered for formal subgroup inference.*

| Factor | Stratum | `n` | Raw Exact 97/97 | True Sched | `fixed_eng73` (Pos / Null) | `orig_col_gate` (Pos / Null) | Hidden-Correct Median (`/73`) |
|---|---|---:|---:|---:|---|---|---:|
| **Widths** | `7x8` | 8 | 6 | 6 | 8 / 0 | 8 / 0 | 73.0 |
| | `8x9` | 8 | 6 | 5 | 7 / 0 | 7 / 0 | 73.0 |
| | `9x10` | 8 | 2 | 2 | 4 / 0 | 4 / 0 | 22.0 |
| | `10x11` | 8 | 3 | 4 | 3 / 0 | 5 / 1 | 14.0 |
| **Unreachable Slots** | `0` | 27 | 17 | 16 | 19 / 0 | 20 / 1 | 73.0 |
| | `>= 1` | 5 | 0 | 1 | 3 / 0 | 4 / 0 | 21.0 |
| **Invert** | `False` | 16 | 6 | 8 | 11 / 0 | 13 / 0 | 40.5 |
| | `True` | 16 | 11 | 9 | 11 / 0 | 11 / 1 | 73.0 |
| **Sub Order** | `Tr->Sub` (`False`) | 16 | 9 | 7 | 9 / 0 | 9 / 1 | 73.0 |
| | `Sub->Tr` (`True`) | 16 | 8 | 10 | 13 / 0 | 15 / 0 | 63.5 |
| **Alphabet** | `STD` | 16 | 9 | 8 | 11 / 0 | 12 / 1 | 73.0 |
| | `KRYPTOS` | 16 | 8 | 9 | 11 / 0 | 12 / 0 | 63.5 |

Per-period descriptive counts (`n = 4` each): `p=5` (`4` exact97, `4/0` f73), `p=6` (`2`, `2/0`), `p=7` (`1`, `3/0`), `p=8` (`4`, `4/0`), `p=9` (`3`, `3/0`), `p=10` (`2`, `2/0`), `p=11` (`0`, `3/0`), `p=12` (`1`, `1/0`). Power drops noticeably on wider grids (`9x10`, `10x11`) and higher periods (`p=11, 12`) at the 1/4 `rep1` budget, confirming that a `gate not passed` outcome on K4 does not exhaustively exclude the wider/higher-period tail of the search space.

---

## 3. Reproduction

```bash
python experiments/actual_crib_power/generate_and_freeze.py
python experiments/actual_crib_power/run_simulation.py
python experiments/actual_crib_power/analyze_power.py
```

Full per-pair results are in [`results/summary.json`](results/summary.json).
