# Frozen Column-Only Calibration Protocol Executed on Real K4 + 40 K4-Composition Shuffles

## Executive Verdict

- **Protocol outcome**: **`gate not passed`** (`0/9` pre-frozen gate passes across `primary`, `rep1`, and `rep2` on real K4).
- **Method exclusion**: **`method excluded` is NOT claimed.** This experiment evaluates a specific finite-budget simulated annealing search (`col_only_sa.exe`), schedule set (768 schedules), and three pre-frozen acceptance gates. Because simulated annealing is stochastic and finite-budget, `'gate not passed'` does not exhaustively exclude double-columnar + periodic substitution ciphers in general.
- **Comparison against 40 dedicated K4-composition shuffles** (40 independent trials; 120 dependent runs = 40 trials × 3 unchanged budgets/seeds, retaining the actual 24-letter official crib `EASTNORTHEASTBERLINCLOCK`):
  - Conditional false-positive rate (FPR) across the 40 independent shuffle trials under max/any-gate-across-3-seeds:
    - `any_orig_col_gate`: **4 / 40 = 10.0%** (Wilson 95% CI: `[3.96%, 23.05%]`)
    - `any_fixed_eng73`: **0 / 40 = 0.0%** (Wilson 95% CI: `[0.00%, 8.76%]`)
    - `any_eng73_only_38`: **0 / 40 = 0.0%** (Wilson 95% CI: `[0.00%, 8.76%]`)
    - `any_gate_passed`: **4 / 40 = 10.0%** (Wilson 95% CI: `[3.96%, 23.05%]`)
  - Real K4's max-across-3-seeds sits squarely inside (or below the median of) the 40 K4-composition shuffles on every predeclared diagnostic:
    - `max_raw_score = 21/24` (2 greater, 25 ties; plus-one tail $p = 28/41 = \mathbf{0.6829}$; rank `3–28 / 41`)
    - `max_raw_energy97 = 107.90` (18 greater, 0 ties; $p = 19/41 = \mathbf{0.4634}$; rank `19 / 41`)
    - `max_raw_eng73 = 22.09` (28 greater, 0 ties; $p = 29/41 = \mathbf{0.7073}$; rank `29 / 41`)
    - `max_raw_bg73 = -7.263` (28 greater, 0 ties; $p = 29/41 = \mathbf{0.7073}$; rank `29 / 41`)
    - `max_raw_ioc73 = 0.0453` (31 greater, 1 tie; $p = 33/41 = \mathbf{0.8049}$; rank `32–33 / 41`)

---

## 1. Chronology, Isolation & Preserved Source Hashes

- **Isolation**: `experiments/column_calibration/` was accessed strictly read-only; no ongoing calibration files, checkpoints, or registry entries were modified. No reports or summaries in `experiments/column_calibration/` were read prior to freezing [k4_run_spec.json](k4_run_spec.json) and completing all three K4 runs.
- **Verified Local Chronology (`chronology_verified = True`)**:
  1. `protocol_frozen.json` frozen: `2026-12-06T20:11:45.727157+00:00`
  2. `k4_run_spec.json` frozen: `2026-12-06T20:24:21.236207+00:00`
  3. `primary` run (1 CPU): `20:24:21.241716Z → 20:26:11.209348Z` (`109.97 s`)
  4. `rep1` run (1 CPU): `20:26:11.210353Z → 20:26:38.503914Z` (`27.29 s`)
  5. `rep2` run (1 CPU): `20:26:38.504917Z → 20:27:05.743948Z` (`27.24 s`)
  6. 40 K4-composition shuffles (2 concurrent single-core workers): `20:33:03.575525Z → 21:32:27.738276Z`
- **Verified Artifact Hashes (SHA-256; original K4 outputs preserved verbatim)**:
  - `protocol_frozen.json`: `efc928b315c7c83981e94597a98df7e1fec63a1b08276a8a9027d7b43e46da4f`
  - `col_only_sa.rs`: `bd27aa7036d5c6c95cde0cb85dbe1ecebe16224df22eeeda4171f6d468ec157e`
  - `col_only_sa.exe`: `10bc208990d1c20dffc0d5eeaca001d0d7bb8b9cb1f60cd937c01c39a79289d6`
  - `k4_run_spec.json`: `38a1294dabe54ce0dc50f86ccad6851ebb6de56f35c72a16492b474a4e65e4d7`
  - `k4_runs.jsonl`: `5e6b6b0b79dd9d5b37ca125fd5731ecf736def8e4c1c99935ab89af20ce533f2`
  - `k4_shuffles_manifest.json`: `718ab1ece5010b50c8fc7c81f7817d7ded36365b40c9ebf72eeb895775c9c222`
  - `k4_shuffles_checkpoint.jsonl`: `1bdfe59fc2e8921aabcf3d0a37bd91d1740f8f4fed6783d92f306cc27932bd3f`

---

## 2. Independence Accounting & Real K4 Per-Run Outcomes

- **Real K4**: `primary`, `rep1`, and `rep2` are **3 dependent runs on 1 input**, NOT 3 independent observations.
- **Controls**: 40 Fisher-Yates shuffles of `K4_CIPHERTEXT` (seed `0x4b34540f20260040`, retaining `EASTNORTHEASTBERLINCLOCK`) form **40 independent trials**, executed across the same 3 budgets/seeds (**120 dependent runs**). Every control is aggregated with the identical max-across-3-seeds (and any-gate-across-3-seeds) operator applied to real K4.

| Run | Seed (hex) | Evals | Wall (s) | Raw Score | `bg97` | `ioc97` | `energy97` | `bg73` | `ioc73` | `eng73` | `orig_col_gate` | `fixed_eng73` | `eng73_only_38` | Schedule |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|:---:|:---:|---|
| `primary` | `0xc01ca10000000001` | 153,601,536 | 109.97 | 20/24 | -7.030 | 0.0440 | 104.69 | -7.663 | 0.0411 | 16.62 | False | False | False | `Col(10,11) inv=true KRY/var/p=12/Tr->Sub` |
| `rep1` | `0xc01ca10000000002` | 38,400,768 | 27.29 | 21/24 | -7.098 | 0.0442 | 107.90 | -7.559 | 0.0396 | 17.63 | False | False | False | `Col(10,11) inv=true KRY/var/p=12/Sub->Tr` |
| `rep2` | `0xc01ca10000000003` | 38,400,768 | 27.24 | 20/24 | -6.811 | 0.0460 | 107.62 | -7.263 | 0.0453 | 22.09 | False | False | False | `Col(10,11) inv=true KRY/var/p=11/Sub->Tr` |
| **Max across 3 runs** | *(1 K4 input)* | — | — | **21/24** | **-6.811** | **0.0460** | **107.90** | **-7.263** | **0.0453** | **22.09** | **False** | **False** | **False** | **0 / 9 gate passes** |

---

## 3. Conditional False-Positive Rates on 40 Independent K4-Composition Trials (Wilson 95% CIs)

| Aggregation (n = 40 independent trials) | `orig_col_gate` | `fixed_eng73` | `eng73_only_38` | `any_gate_passed` |
|---|---|---|---|---|
| **Max / Any across 3 seeds** | **4/40 (10.0%)** `[3.96%, 23.05%]` | **0/40 (0.0%)** `[0.00%, 8.76%]` | **0/40 (0.0%)** `[0.00%, 8.76%]` | **4/40 (10.0%)** `[3.96%, 23.05%]` |
| `primary` (153.6M evals) | 3/40 (7.5%) `[2.58%, 19.86%]` | 0/40 (0.0%) `[0.00%, 8.76%]` | 0/40 (0.0%) `[0.00%, 8.76%]` | 3/40 (7.5%) `[2.58%, 19.86%]` |
| `rep1` (38.4M evals) | 2/40 (5.0%) `[1.38%, 16.50%]` | 0/40 (0.0%) `[0.00%, 8.76%]` | 0/40 (0.0%) `[0.00%, 8.76%]` | 2/40 (5.0%) `[1.38%, 16.50%]` |
| `rep2` (38.4M evals) | 1/40 (2.5%) `[0.44%, 12.88%]` | 0/40 (0.0%) `[0.00%, 8.76%]` | 0/40 (0.0%) `[0.00%, 8.76%]` | 1/40 (2.5%) `[0.44%, 12.88%]` |

---

## 4. Predeclared Diagnostic Ranks, Tie Counts & Plus-One Tail P-Values (No Tuning)

### Max-Across-3-Seeds (1 Real K4 vs. 40 Independent Shuffle Trials; $N+1 = 41$)

| Diagnostic | Obs K4 | Controls `>` | Ties `==` | Controls `≥` | Plus-One Tail $p$ | Rank (in 41) | Control Median | Control Range |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `max_raw_score` | 21 | 2 | 25 | 27 | **0.6829** | 3–28 / 41 | 21.0 | `19 .. 22` |
| `max_raw_energy97` | 107.90 | 18 | 0 | 18 | **0.4634** | 19 / 41 | 107.71 | `105.75 .. 110.82` |
| `max_raw_eng73` | 22.09 | 28 | 0 | 28 | **0.7073** | 29 / 41 | 23.29 | `17.93 .. 30.78` |
| `max_raw_bg73` | -7.263 | 28 | 0 | 28 | **0.7073** | 29 / 41 | -7.175 | `-7.574 .. -6.620` |
| `max_raw_ioc73` | 0.0453 | 31 | 1 | 32 | **0.8049** | 32–33 / 41 | 0.0472 | `0.0426 .. 0.0578` |
| `max_raw_bg97` | -6.811 | 25 | 0 | 25 | **0.6341** | 26 / 41 | -6.763 | `-6.997 .. -6.312` |
| `max_raw_ioc97` | 0.0460 | 37 | 0 | 37 | **0.9268** | 38 / 41 | 0.0506 | `0.0449 .. 0.0621` |

### Per-Budget Diagnostics (1 Real K4 vs. 40 Independent Shuffles per Budget)

| Budget | `score` ($p$, gt/eq) | `energy97` ($p$, rank) | `eng73` ($p$, rank) | `bg73` ($p$, rank) | `ioc73` ($p$, rank) |
|---|---|---|---|---|---|
| `primary` | 20 ($p=0.7317$, 11/18) | 104.69 ($p=0.9756$, 40/41) | 16.62 ($p=0.9756$, 40/41) | -7.663 ($p=0.9756$, 40/41) | 0.0411 ($p=0.8537$, 34–35/41) |
| `rep1` | 21 ($p=0.3171$, 1/11) | 107.90 ($p=0.1951$, 8/41) | 17.63 ($p=0.7805$, 32/41) | -7.559 ($p=0.7561$, 31/41) | 0.0396 ($p=0.8049$, 33/41) |
| `rep2` | 20 ($p=0.6341$, 13/12) | 107.62 ($p=0.1463$, 6/41) | 22.09 ($p=0.4146$, 17/41) | -7.263 ($p=0.3659$, 15/41) | 0.0453 ($p=0.4390$, 18/41) |

---

## 5. Inspection Outside Cribs & Witness Reconstruction Status

- **Witness reconstruction**: Not triggered (`0/9` pre-frozen gates passed).
- **Unexposed 73-character inspection (descriptive only)**:
  - `primary`: `QBOPCFAYVMEKDTMJERUHB` `[NASTNORTHEAST]` `DBTDTTQKHRVWAQIRERIIFGPLDRXZCE` `[ERSENCLOCK]` `EBROFINSEEIQCTUWMCMIBUI`
  - `rep1`: `ACFNUNAVCRSCJEFJIMGLP` `[EASTNORTHEAST]` `VPLWOOOXBIFPRWWERCDNTOITXYREL` `[BEHLINCLOIJ]` `TTBGOKOJNIPGHSWPOGTNHIY`
  - `rep2`: `UWNFUXNVTOGDHIEHMVNUH` `[EADTNORTHEAST]` `EKPAMIUWYOYHGSYIDHOIOXMVEHOOS` `[BESLINGLOCC]` `VEAHRFLNACNFANOTRRAPODQ`

---

## 6. Reproduction

```bash
python experiments/column_calibration_k4/run_k4_frozen.py
python experiments/column_calibration_k4/run_k4_shuffles.py --workers 2
python experiments/column_calibration_k4/analyze_k4.py
```

Full machine-readable outputs are in [summary.json](summary.json) and [k4_shuffles_checkpoint.jsonl](k4_shuffles_checkpoint.jsonl).
