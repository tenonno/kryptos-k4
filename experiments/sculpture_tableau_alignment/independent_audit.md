# Independent Audit: `sculpture_tableau_alignment` vs. H15, Tie Rules, Provenance & H21/H38 Cross-Reference

Implementation: [`independent_audit.py`](independent_audit.py)  
Machine-readable results: [`independent_audit.json`](independent_audit.json)

---

## 1. H15 Overlap Audit (Full-97 Exact Duplicates vs. Train-Only Equivalence)

`experiments/sculpture_tableau_alignment/REPORT.md` (Section 3) reviewed `k4/sculpture_layout.py`, `panel_neighbor_holdout.py`, `panel_berlin_prediction.py`, `H43`, and `H69`, and claimed *"None of the prior work tested the physical right-hand Vigenere tableau alignment; zero numerics are duplicated here."* **This claim is incorrect.** Registry entry **H15** ([`experiments/h15_sculpture_overlay.py`](../h15_sculpture_overlay.py), Part A) specifically tested the 28×31 right-hand KRYPTOS Vigenère tableau overlay across 6 tableau variants (`phys_label_31`, `phys_body_31`, `extra_L_rowN_shift`, `extra_L_stream_wrap`, `kryptos_header_31`, `pure_kryptos_28x31`) × 4 planar symmetries (`identity`, `flip_h`, `flip_v`, `rot_180`) × all `28 × 31 = 868` cyclic `(dr, dc)` offsets × 6 `(alphabet, mode)` combinations (`124,992` raw configs → `63,228` unique effective full-97 key vectors; `20,862` unique BC-11 train vectors).

Deduplicating all `318` `sculpture_tableau_alignment` (STA) configs as **canonical effective 97-character key vectors** `(k_int_97, alpha, mode)` and **train-only 11-character BC vectors** `(k_int_BC11, alpha, mode)`:

| Scope | Total Configs | Exact Full-97 Duplicates of H15 Part A | Train-Only (BC-11) Equivalent to H15 Part A | Distinct from H15 Part A (Full-97) |
|---|---:|---:|---:|---:|
| Family A (same-height seam) | 120 | **36** | 0 | 84 |
| Family B (row-index / seam-edge / `HILL`) | 84 | **0** | 0 | 84 |
| Family C (`14+14` midline / top-4) | 48 | **24** | **12** | 12 |
| Family D (linear anchors / seam col) | 66 | **0** | **24** | 42 |
| **Overall (A–D)** | **318** | **60** (60 unique vectors) | **36** | **258** (222 distinct on BC-11) |

- **Critical overlap finding**: The sole `3/11` BC winner in `sculpture_tableau_alignment` — `A_slide_mirror_dc+1_blank_left_justify|KRY|vig` (`3/11` BC, `3/13` ENE) — is an **exact full-97 duplicate** of H15 Part A's `phys_label_31/flip_h/dr=0,dc=30|KRY|vig`!
- **Internal effective-key duplicates inside STA (`318 → 306` unique full-97 vectors; 12 internal duplicates)**:
  - `D_linear_r25c28_blank0` equals `A_fold_seam_dc+0_blank_as_zero` across all 6 `(alpha, mode)` combinations (cross-family duplicate not caught by STA's per-family deduplication).
  - `B_row_index_A|STD|* == B_row_index_blank0|STD|*` (3 duplicates, since `'A' == 0` in `STD`) and `B_row_index_K|KRY|* == B_row_index_blank0|KRY|*` (3 duplicates, since `'K' == 0` in `KRYPTOS`).
- **What is genuinely distinct from H15 Part A (`258` full-97 configs)**:
  - Explicit blank-cell handling at Row 28 col 1 (`blank_as_zero` in `KRYPTOS` and `blank_inherit_above` in both alphabets; H15 only modeled `blank_left_justify`), `30`-col body-only alignment (`fold_seam_body30`, `slide_mirror_body30`), Family B's row-constant and periodic `KRYD` / `HILL` keys, and Family D's continuous linear streams (skipping blanks or starting at Row 15 / Row 25 col 1) and vertical seam-column reads.
  - Across **all 258 H15-distinct configs**, the maximum `BERLINCLOCK` score is only **`2/11`** (9 ties: 7 with `0/13` ENE, 2 with `2/13` ENE; deterministic tie-broken ENE = `0`, $p = 1.0000$; retrospective max ENE = `2`, $p = 0.2600$).

---

## 2. Photo Evidence & CIA / Museum Image Provenance Check

All public URLs cited in `sculpture_tableau_alignment/REPORT.md` were independently verified (`HTTP 200`):
- CIA Kryptos page (`https://www.cia.gov/legacy/headquarters/kryptos-sculpture/`), front courtyard photo (`kryptos_sculpture_6_lg.jpg`, 80 KB), back seam close-up (`kryptos_sculpture_5_lg.jpg`, 185 KB), CIA panel PNGs (`kryptos-panel-cipher.png`, `kryptos-panel-encoded-text.png`), Elonka's transcript (`transcript.html`), and Library of Congress / Wikimedia Commons Carol M. Highsmith TIFF (`LCCN2011631531.tif`, 87 MB).
- **Direct visual verification** of `kryptos_sculpture_6_lg.jpg` and `kryptos_sculpture_5_lg.jpg` confirms the physical orientation claims:
  - From the courtyard side (`6_lg.jpg`), the ciphertext reads L→R on the left (`...RNGKSSO`, `...NFBNYP`, `...UEKCAR` at the central seam) while the right-hand tableau is viewed from behind (mirrored).
  - From the back side (`5_lg.jpg`), the tableau reads L→R on the left (clearly showing `...DEFGH`, `...DEFGHI`, protruding Row 15 extra `L` `...DEFGHIJL`, `...FGHIJL`, and bottom-4 edge `K, R, Y, D` touching the seam) while the ciphertext is mirrored on the right.
- **Genuinely added evidence vs. H15**: H15 already tested the `flip_h` (book-fold) symmetry and Row 15 extra `L` numerically, but did not cite primary CIA photographic provenance or model the Row 28 col-1 blank cell (`blank_as_zero` in `KRYPTOS`, `blank_inherit_above`) or `KRYD` / `HILL` seam-edge keys. The primary CIA photo provenance and explicit blank-cell geometry are genuinely added; the `blank_left_justify` (`phys_label_31`) numeric tests were duplicated from H15.

---

## 3. Tie-Rule Audit & Recalibration (`B = 1,999`, Denom `= 2,000`, Seed `0x5441424c45415531`)

### Misleading `'BC-only'` Language Identified in `REPORT.md`
`experiments/sculpture_tableau_alignment/REPORT.md` repeatedly described `max_ENE | best_BC` as *"strict BC-only (`BERLINCLOCK`) selection -> ENE (`EASTNORTHEAST`) holdout"* (lines 4, 87–88, 109–111). Even when shuffle-calibrated, taking `max_ENE` across BC ties peeks at `ENE` to resolve ties and **must be labeled `retrospective max ENE among BC ties`**, distinct from **strict deterministic tie-broken ENE** (selecting the unique winner strictly by `(BC desc, fixed deterministic config ID asc)` with zero access to `ENE`).

### Recalibrated Results (1 CPU, `B = 1,999` Fixed-Composition K4 Shuffles)

| Scope | Configs | Best BC (`/11`) | `p(best_BC)` | BC Ties | ENE Counts Among BC Ties (`0,1,2,3`) | Det. Tie-Broken ENE | `p(det_ENE)` | Retrospective Max ENE | `p(retro_max_ENE)` |
|---|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **Primary `dc=0` (incl. `body30`)** | **48** | **2** | — | **2** | `0:2, 1:0, 2:0, 3:0` | **0** | **1.0000** | **0** | **1.0000** |
| **Primary `dc=0` (31-col only)** | **36** | **2** | — | **2** | `0:2, 1:0, 2:0, 3:0` | **0** | **1.0000** | **0** | **1.0000** |
| Family A (all) | 120 | 3 | 0.3515 | 1 | `0:0, 1:0, 2:0, 3:1` | 3 | 0.0100* | 3 | 0.0450* |
| Family B (all) | 84 | 2 | 0.9900 | 5 | `0:3, 1:0, 2:2, 3:0` | **0** | **1.0000** | **2** | **0.2300** |
| Family C (all) | 48 | 2 | 0.9410 | 2 | `0:2, 1:0, 2:0, 3:0` | 0 | 1.0000 | 0 | 1.0000 |
| Family D (all) | 66 | 2 | 0.9945 | 1 | `0:1, 1:0, 2:0, 3:0` | 0 | 1.0000 | 0 | 1.0000 |
| Overall (all 318) | 318 | 3 | 0.7850 | 1 | `0:0, 1:0, 2:0, 3:1` | 3 | 0.0120* | 3 | 0.0515* |
| **Overall distinct from H15** | **258** | **2** | **0.9960** | **9** | `0:7, 1:0, 2:2, 3:0` | **0** | **1.0000** | **2** | **0.2600** |

*\*Note:* On Family A and Overall (318), the sole `BC=3/11` config (`A_slide_mirror_dc+1_blank_left_justify|KRY|vig`, `ENE=3/13`, unintelligible plaintext `RAMHGHXWJEZSA`/`MYTINQCLOTX`) is an **exact full-97 duplicate of H15 Part A** (`phys_label_31/flip_h/dr=0,dc=30|KRY|vig`) and still fails both the `p <= 0.01` retrospective-max threshold and the `>= 4/13` ENE threshold (`p(best_BC)=0.7850`). On Family B, strict deterministic tie-breaking (`det_ENE = 0, p = 1.0000`) cleanly exposes how retrospective max (`2, p = 0.2300`) inflated the apparent ENE score across 5 ties. On both the **primary zero-offset geometry (`dc = 0`)** and the **H15-distinct subset (`258` configs)**, deterministic tie-broken ENE is `0/13` ($p = 1.0000$).

---

## 4. Cross-Reference Audit: H21 / H38 Overlap with `experiments/exact_autokey_columns`

`experiments/exact_autokey_columns/REPORT.md` (Section 1) disclosed overlap with `H02`, `H07`, `Mode 6`, and `exact_column_routes`, but **overlooked H21 and H38**:

| Prior Experiment | Transposition Coverage | Autokey / Sub Coverage | Method | Exact Overlap with `exact_autokey_columns` (`w=5..12, L=1..12`) |
|---|---|---|---|---|
| **H21** ([`h21_transposition_nonperiodic.py`](../h21_transposition_nonperiodic.py), Part A) | `w = 2..7` **all $w!$ permutations** (`fwd` & `inv`); `w = 8..14` **fixed Kryptos keyword list only** (not enumerated) | PT/CT autokey `L = 1..12`, `STD`/`KRYPTOS`, `Vig`/`Beau`/`Var`, both orders (`Autokey->Trans`, `Trans->Autokey`) | **Exact enumerated** (`w=2..7`); **fixed-list** (`w=8..14`) | **100% exact overlap on `w = 5..7, L = 1..12`** (`1,728 / 4,608` tuples already proven empty by H21). **Strictly new exact proof** for `w = 8..12` (H21 only tested fixed keywords there). |
| **H38** ([`h38_rust_trans_nonper/src/main.rs`](../h38_rust_trans_nonper/src/main.rs), Family A) | Single columnar `w = 8..16` (plus double columnar in other families) | PT/CT autokey `L = 1..12`, `STD`/`KRYPTOS`, `Vig`/`Beau`/`Var`, both orders | **Heuristic sampled** (Rust parallel simulated annealing, 402M states) | **Parameter-space overlap on `w = 8..12, L = 1..12`**, but H38 was **stochastic/sampled**, NOT exact; `exact_autokey_columns` upgrades H38's heuristic null on `w = 8..12` to an **exact mathematical exclusion**. |
