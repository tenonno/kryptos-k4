# Column-Only Extended Calibration Report

> **Study Classification**: Pre-registered simulation (**not examiner-blind**). Dataset generation, independent verification, and calibration execution were performed in the same worker session; all rules, thresholds, seeds, and trial orders were cryptographically frozen (`protocol_frozen.json`) before any search or scoring.

## 1. Experimental Design & Engine Fidelity
- **Search family**: Restricted strictly to **double-columnar + periodic substitution** (world clock / Weltzeituhr-24 and single-columnar excluded).
- **Planted width pairs preserved**: `(7, 8)`, `(8, 9)`, `(9, 10)`, `(10, 11)` — balanced **20 pairs each** (80 independent positive/null pairs = 160 cases total).
- **Explicit schedule enumeration (thread-invariant)**: All `768 = 4 x 2 x 3 x 8 x 2 x 2` schedules (`width_pair x {STD,KRY} x {vig,beau,var} x p in 5..12 x {Tr->Sub,Sub->Tr} x {inv=F,T}`) are enumerated explicitly with schedule-and-restart-indexed deterministic seeds. Running with 1 vs 3 threads was verified bit-for-bit identical before launch; all runs used `<= 3` logical cores.
- **Upstream preservation**: `experiments/goal_lab/k4_rust_lab/src/common.rs` and `english_guided_sa.rs` were never modified. `src/col_only_sa.rs` reuses unmodified `common.rs` and preserves upstream `eval_full_english`, `columnar_perm`, SA energy, temperature schedule, move operator, and original column gate (`sc >= 21 && (bg97 > -6.3 || ioc97 > 0.052)`).
- **Batches**:
  - `primary`: 80 pairs, `steps=100,000`, `restarts/sched=2` (`153,601,536` evals/case), `seed=13843116376002134017`, wall time `106.35 min` (`79.8s/pair`).
  - `rep1`: 80 pairs, `steps=50,000`, `restarts/sched=1` (`38,400,768` evals/case), `seed=13843116376002134018`, wall time `25.34 min` (`19.0s/pair`).
  - `rep2`: 80 pairs, `steps=50,000`, `restarts/sched=1` (`38,400,768` evals/case), `seed=13843116376002134019`, wall time `24.03 min` (`18.0s/pair`).

## 2. Primary Batch Results: Original Acceptance vs Fixed Unexposed-73 English Score

| Acceptance Rule | Positive TPR (95% Wilson / CP) | Shuffled Null FPR (95% Wilson / CP) | Accepted Exact Recovery |
|---|---|---|---|
| Original Mode 9 Column Gate (`sc>=21 && (bg97>-6.3 || ioc97>0.052)`) | 66/80 (82.5%, Wilson [72.7%, 89.3%], CP [72.4%, 90.1%]) | 7/80 (8.8%, Wilson [4.3%, 17.0%], CP [3.6%, 17.2%]) | 44/80 (55.0%, Wilson [44.1%, 65.4%], CP [43.5%, 66.2%]) |
| Pre-frozen Fixed Unexposed-73 (`sc==24 && bg73>-6.15 && ioc73>0.050 && eng73>=38.0`) | 56/80 (70.0%, Wilson [59.2%, 78.9%], CP [58.7%, 79.7%]) | 0/80 (0.0%, Wilson [0.0%, 4.6%], CP [0.0%, 4.5%]) | 43/80 (53.8%, Wilson [42.9%, 64.3%], CP [42.2%, 65.0%]) |
| Pure Unexposed-73 Score (`eng73 >= 38.0`, no crib gate) | 59/80 (73.8%, Wilson [63.2%, 82.1%], CP [62.7%, 83.0%]) | 0/80 (0.0%, Wilson [0.0%, 4.6%], CP [0.0%, 4.5%]) | 43/80 (53.8%, Wilson [42.9%, 64.3%], CP [42.2%, 65.0%]) |

- **Unconditional exact recovery (`raw`)**: 44/80 (55.0%, Wilson [44.1%, 65.4%], CP [43.5%, 66.2%])
- **Exact schedule match (`raw`)**: 41/80 (51.2%, Wilson [40.5%, 61.9%], CP [39.8%, 62.6%])
- **Unexposed-73 letter accuracy (`raw`)**: mean `52.013/73`, median `73.0/73`
- **Energy landscape**: true plaintext energy exceeded `raw` energy in `27/80` cases; `raw` matched or beat true energy in `53/80` cases.
- **Paired McNemar test (`orig_col_gate` vs `fixed_eng73`)**: FPR discordant `(orig_only=7, fixed73_only=0)`, exact `p = 0.01562`; TPR discordant `(orig_only=10, fixed73_only=0)`, exact `p = 0.001953`.

## 3. Continuous Unexposed-73 vs Full-97 Score Separation (Primary Batch)

| Metric | Positive Mean (Median) | Null Mean (Median, Max) | ROC-AUC (95% Paired Bootstrap CI) | Paired `Pos > Null` (Sign `p`) |
|---|---|---|---|---|
| `eng73` | 39.7167 (43.3074) | 21.7679 (21.4378, max 32.2106) | 0.9306 [0.8862, 0.9666] | 73/80 (`p=5.8e-15`) |
| `bg73` | -5.9831 (-5.6809) | -7.2919 (-7.2994, max -6.6171) | 0.9317 [0.8878, 0.9680] | 72/80 (`p=5.38e-14`) |
| `ioc73` | 0.0595 (0.0605) | 0.0454 (0.0453, max 0.0624) | 0.8791 [0.8224, 0.9276] | 71/80 (`p=4.37e-13`) |
| `energy97` | 133.1463 (138.7811) | 106.9050 (106.9063, max 112.2645) | 0.9428 [0.9033, 0.9747] | 76/80 (`p=2.76e-18`) |
| `bg97` | -5.9332 (-5.7300) | -6.9851 (-7.0034, max -6.4948) | 0.9286 [0.8825, 0.9659] | 73/80 (`p=5.8e-15`) |
| `ioc97` | 0.0593 (0.0611) | 0.0477 (0.0475, max 0.0612) | 0.8811 [0.8241, 0.9296] | 71/80 (`p=4.37e-13`) |

## 4. Stratified Exact Recovery & Acceptance (Primary Batch)

### By Width Pair (n=20 each)
| Width Pair | Raw Exact Recovery | `fixed_eng73` TPR | `fixed_eng73` FPR | `orig_col_gate` FPR | Mean Hidden Hits (/73) |
|---|---|---|---|---|---|
| `7x8` | 17/20 (85.0%, Wilson [64.0%, 94.8%], CP [62.1%, 96.8%]) | 20/20 | 0/20 | 1/20 | 69.05 |
| `8x9` | 13/20 (65.0%, Wilson [43.3%, 81.9%], CP [40.8%, 84.6%]) | 17/20 | 0/20 | 2/20 | 61.75 |
| `9x10` | 7/20 (35.0%, Wilson [18.1%, 56.7%], CP [15.4%, 59.2%]) | 9/20 | 0/20 | 2/20 | 42.15 |
| `10x11` | 7/20 (35.0%, Wilson [18.1%, 56.7%], CP [15.4%, 59.2%]) | 10/20 | 0/20 | 2/20 | 35.10 |

### By Key-Slot Determinacy (Unseen Crib Key Residues)
| Stratum | n | Raw Exact Recovery | `fixed_eng73` TPR | Mean Hidden Hits (/73) |
|---|---|---|---|---|
| Fully determined (0 unseen key slots) | 68 | 44/68 (64.7%, Wilson [52.8%, 75.0%], CP [52.2%, 75.9%]) | 52/68 (76.5%, Wilson [65.1%, 85.0%], CP [64.6%, 85.9%]) | 54.40 |
| Underdetermined (>=1 unseen key slot) | 12 | 0/12 (0.0%, Wilson [0.0%, 24.2%], CP [0.0%, 26.5%]) | 4/12 (33.3%, Wilson [13.8%, 60.9%], CP [9.9%, 65.1%]) | 38.50 |

## 5. Budget Scaling & Fixed-Seed Replication Stability (`primary` vs `rep1`, `rep2`)

| Batch | Evals/Case | Wall Time | `orig_col_gate` FPR | `fixed_eng73` TPR | `fixed_eng73` FPR | Raw Exact Recovery |
|---|---|---|---|---|---|---|
| `primary` | 153,601,536 | 106.3m | 7/80 (8.8%) | 56/80 (70.0%) | 0/80 (0.0%) | 44/80 (55.0%) |
| `rep1` | 38,400,768 | 25.3m | 2/80 (2.5%) | 47/80 (58.8%) | 0/80 (0.0%) | 34/80 (42.5%) |
| `rep2` | 38,400,768 | 24.0m | 1/80 (1.2%) | 43/80 (53.8%) | 0/80 (0.0%) | 31/80 (38.8%) |

- Exact in all 3 runs (`primary`, `rep1`, `rep2`): `24/80`
- Exact in `primary` only (gained by 4x compute budget): `6/80`
- Reduced-budget seed agreement (`rep1` & `rep2` both exact vs XOR): `24` both, `17` discordant
- Recovered in `rep1` or `rep2` but missed in `primary`: `3/80`
- `fixed_eng73` false positives across ANY of the 3 batches (240 total null runs): `0` distinct null pairs

## 6. Exploratory Post-Hoc `eng73` Threshold Sweep (Primary Batch, Not Pre-Frozen)
| `eng73` Threshold | TPR | FPR |
|---|---|---|
| `>= 32.0` | 63/80 (78.8%) | 1/80 (1.2%) |
| `>= 34.0` | 62/80 (77.5%) | 0/80 (0.0%) |
| `>= 36.0` | 61/80 (76.2%) | 0/80 (0.0%) |
| `>= 38.0` | 59/80 (73.8%) | 0/80 (0.0%) |
| `>= 40.0` | 54/80 (67.5%) | 0/80 (0.0%) |
| `>= 42.0` | 47/80 (58.8%) | 0/80 (0.0%) |

## 7. Limitations: Generator, Blindness, and Ciphertext-Shuffle Controls
1. **Simulation, not examiner-blind**: All dataset generation, independent verification, and search execution occurred in the same worker session. While rules, seeds, and trial order were cryptographically frozen prior to execution, this is strictly a pre-registered simulation rather than a third-party blind evaluation.
2. **Synthetic natural 97-letter passages**: Passages are hand-authored, space-free 97-letter English sentences with verified natural English `bg73` and `ioc73` distributions, but they are cleaner and more stylistically uniform than arbitrary historical prose or K4.
3. **Uniform schedule & key sampling / unconstrained key slots**: Keys were drawn uniformly over `A..Z` and schedules uniformly over the 768 combinations. When `sub_on_ct=True` or `period` is large, some key residues never occur among the 24 crib positions (`12/80` positives had `>=1` unseen key slot); the upstream engine fills unseen key slots with `0` (`A`/`K`), structurally preventing exact 73/73 recovery even if the exact transposition route is found.
4. **Ciphertext-shuffle null limitations**: Letter-level ciphertext shuffles preserve the exact 97-letter unigram multiset (and ciphertext IoC) of paired positives while destroying double-columnar structure. However, shuffled controls only calibrate pure-noise overfitting under matched letter counts; they do **not** test cross-family confusion against structured non-target ciphers (e.g., autokey, Hill, running key, single-columnar, or Weltzeituhr-24).

## 8. Archived SHA-256 Hashes & Reproduction
```json
{
  "upstream_common_rs": "e7107613d2131f6163e65d24462fdae963e509bec1abd496fe34700a4cfed26f",
  "upstream_english_guided_sa_rs": "c5086db20e49e03b8433f39e8e0ed2f182ed8ed41cad17e1f309b9907da79eb0",
  "col_only_sa_rs": "bd27aa7036d5c6c95cde0cb85dbe1ecebe16224df22eeeda4171f6d468ec157e",
  "compiled_col_only_sa_exe": "10bc208990d1c20dffc0d5eeaca001d0d7bb8b9cb1f60cd937c01c39a79289d6",
  "generate_dataset_py": "686643827af95f84e8c358f2e98e907b00d9a78cad63a71164e725b9e2825d13",
  "verify_dataset_py": "25531913b889e5ec92ab0320809b56cca39681445d2aadb1ae6b74fd38c45c9b",
  "dataset_public_tsv": "ee2daaddca9cb95cdff65043ed62ee49678c64fafedf36c734c5dc38a3092a5e",
  "dataset_truth_json": "69e3900ac4542ba299a3d32b4f5c697ecb9e6939aac2e81a55a69e96ffe410ec",
  "dataset_trial_order_json": "b3ea24af280df66a7774a0fe97d2d57a322e39c4e5adac1a2b34bd507ac07642",
  "dataset_verification_report_json": "ac812440d5016ca81067117adc06c43421ec540dcf849d406558718ce48a45a3"
}
```
- `protocol_frozen.json` SHA256: `efc928b315c7c83981e94597a98df7e1fec63a1b08276a8a9027d7b43e46da4f`
- `primary` checkpoint SHA256: `88cd13bc4b4cc643c0f011acebfd400aa6ae86784b15d4d94e827976de780c44`
- `rep1` checkpoint SHA256: `19b1dc5aa0129d33f8f4791b121784bccc13575f1cf472fa25200fee48d22ee7`
- `rep2` checkpoint SHA256: `06b5bd967a5f2d90bb912cc85ae4238b320e8a04ab99932a75a5267dca6f2ea1`

To reproduce end-to-end (builds in `%TEMP%`, uses `<= 3` logical cores):
```powershell
python experiments/column_calibration/reproduce.py
```
