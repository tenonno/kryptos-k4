# Independent Audit of Stage 1–9 & H68 / H70 / H72 Exclusion Claims

This report audits the claims in `notes/goal_research_log.md`, `experiments/registry.json`, `experiments/column_ioc_power.py`, and the underlying Stage 1–9 and H68/H70/H72 implementations. All independent checks were run with `<= 2` CPU threads via `experiments/exclusion_audit/audit_verify.py` (outputs saved in `experiments/exclusion_audit/audit_verify_results.json`), without rerunning any 16-thread billion-scale search.

---

## 1. Existing Facts vs. Independent Tests

### 1.1 Exact Exhaustive Contradictions vs. Statistical Nondetection / Heuristic SA

| Claimed Result | Code Anchor | True Evidence Class | Scope & Qualification |
|---|---|---|---|
| **Stage 1 Frontier 6** (`column IoC`, `p=2..26`) | `experiments/goal_lab/stage1_invariants_and_k3rot.py:81-109`; `notes/goal_research_log.md:27,119` | **Statistical nondetection (low–moderate power)** | NOT a proof against `T -> PolySub(p<=26)`. Independent check of `experiments/column_ioc_power.py` confirms power at `p=19..26` is only 41–59% (`z>=1.8`) and 13.5–19.4% (`z>=3.528` 95% cut). |
| **Stage 1 Frontier 7** (K3 rotations × `p=1..15`) | `stage1_invariants_and_k3rot.py:150-304` | **Exact exhaustive** | Valid within the 6,072 generated 1–2 stage matrix permutations × 6 modes × 2 orders × `p=1..15`. |
| **Stage 2-1, 2-2, Modes 3, 4, 7, 8, 9, 10, 13B, 14B, 17, 18B** | `experiments/goal_lab/k4_rust_lab/src/*.rs` | **Heuristic SA nondetection (incomplete coverage)** | None of these prove impossibility. Modes 9 and 18B also suffer from severe restart/parameter bitfield coupling leaving 18–37.5% of parameter tuples with **0 restarts**. |
| **Stage 2-3 Mode 5, Stage 3 Mode 6, Stage 5A (Models 1–3), Stage 5C Mode 11, Stage 6A Modes 12A/12B, Stage 6B Mode 13A, Stage 7 Modes 14A/15, Stage 8 Mode 16, Stage 9 Mode 18A** | `k4_rust_lab/src/*.rs`, `stage5_block_boundary_reset.py:118-195` | **Exact exhaustive (within fixed finite parameter list)** | Valid strictly for the enumerated discrete parameter sets. Note Stage 5A docstring (`stage5_block_boundary_reset.py:10-11`) promises Model 4 ("Arbitrary Per-Block Value Shift") which is **unimplemented**. |
| **H68** (`p=5` outer × `27!` Trifid / `26!` 2×13 Bifid) | `experiments/h68_rust_p5_trifid/src/main.rs:44-45,1153-1430`; `registry.json:1301-1315` | **Exact exhaustive (scoped)** | Covers ONLY 4 outer modes (STD/KRY Vig/Beau; **no Variant Beaufort**), ONLY `p=5`, ONLY `Inner -> Outer`, ONLY 7 Trifid periods `[5,7,8,9,10,11,97]` (requiring `#`-free intermediate), and ONLY 6 custom 2×13 Bifid shift/rev periods `[5,7,8,9,10,97]`. Stage-2 node cap = `5,000,000` (`main.rs:1353`). |
| **H70** (Non-commuting STD ↔ KRY double poly) | `experiments/h70_rust_noncomm_double_poly/src/main.rs:1047-1461`; `registry.json:1338-1352` | **Mixed: Part A exact / Part B heuristic SA** | Part A (`p2=2..5 × p1=2..14`, 18 configs) is exact (`0` 24/24 hits). Part B (`p1,p2=5..12`) is heuristic SA (`6 × 25,000 = 150k` states per task in up to `26^12` outer space; synthetic recovery only verified for `p1=7, p2=6/7` at `main.rs:959-1017`). `registry.json:1344` overclaims "完全棄却" across both parts. |
| **H72** (169,426-word outer × Trifid / 2×13 Bifid) | `experiments/h72_rust_dict_trifid/src/main.rs:87-1434`; `registry.json:1376-1390` | **Exact exhaustive (scoped)** | Exact for `Inner -> Outer` over `enable1_4_16.txt` (`169,426` words, 4–16 chars) × 6 modes × 95 Trifid periods (`#`-free intermediate) + 574 custom 2×13 Bifid schedules. Does NOT cover proper nouns absent from ENABLE1, `#`-containing Trifid outputs, `Outer` Trifid/Bifid, or standard 5×5 / general-shift Bifid. |

---

## 2. Independent Verification of `experiments/column_ioc_power.py`

- **Analytic formula audit** (`experiments/column_ioc_power.py:26-56`):
  - Independent brute-force pair-type enumeration of unweighted mean column IoC weights (`same`, `shared`, `disjoint`) matches `column_ioc_power.design()` across `L in {96, 97}` and `p in 2..26` to **`1.73e-18`** (`same`) and **`3.47e-17`** (`shared`).
  - Independent Monte Carlo (`2,000` shuffles of `K4_CIPHERTEXT`, fresh seed `991234`) confirms the analytic null moments (`max |mean z| = 0.0666`, `max |sd z - 1| = 0.0408`) and reproduces K4's exact peak `z = 1.469006` at `p = 25` (`matches_column_ioc_power_json = true`).
- **Statistical power audit** (`column_ioc_power_results.json:7-92` vs. independent `500`-trial K3 MC):
  - At `z >= 1.8` across 75 tests (`25` periods × `3` trims), the null false-positive rate is **`68.4%`** (`2,736 / 4,000`), and the 95% family-wise cutoff is **`z = 3.5281`**.
  - Independent K3 planted power (matching `column_ioc_power_results.json`):
    - `p = 3`: `94.4%` (`z>=1.8`) / `74.6%` (`>=3.5281`) [ref: `95.5%` / `72.1%`]
    - `p = 7`: `91.0%` / `52.6%` [ref: `88.3%` / `52.0%`]
    - `p = 12`: `74.2%` / `39.2%` [ref: `75.4%` / `36.7%`]
    - `p = 19`: `59.4%` / `19.4%` [ref: `59.1%` / `18.7%`]
    - `p = 26`: `47.6%` / `15.0%` [ref: `47.3%` / `17.2%`]
  - **Correction**: `notes/goal_research_log.md:27` and `119` must be downgraded from proving impossibility of `T -> PolySub(p <= 26)` to **statistical nondetection with ~25–59% miss rate at the true period for `p = 12..26`** (and >80% miss rate above the family-wise 95% cut for `p >= 19`).

---

## 3. Concrete Software Defects, Restart/Parameter Coupling & Candidate Thresholds

### 3.1 Restart/Parameter Bitfield Coupling (Software Defects)

1. **Mode 9 (`experiments/goal_lab/k4_rust_lab/src/english_guided_sa.rs:244-258,327`, invoked with `threads=16, restarts_per_thread=240` at `main.rs:36`)**:
   - `mode = (restart >> 2) % 3` shares bits `3..7` with `use_rots` (bit 3), `sub_on_ct` (bit 4), `invert` (bit 5), `col_read` (bit 6), and `lead_extra` (bit 7). Once bits `3..7` are fixed, only bit 2 varies, making 1 of the 3 `mode` values algebraically unreachable for every fixed `(bit3..bit7)` tuple; moreover, `restart < 240` never reaches `240..255` (`bits 7..4 = 1111`).
   - **Exact counts**:
     - `W24`: **`576 / 1,536` (37.5%)** parameter tuples receive **0 restarts**. Concrete counterexample: `(use_kry=false, mode=0, use_rots=false, sub_on_ct=false, invert=false, col_read=false, lead_extra=false, p=5)`.
     - `Col`: **`384 / 2,112` (18.2%)** parameter tuples receive **0 restarts**. Concrete counterexample: `(spec=(10,0), use_kry=false, mode=0, sub_on_ct=false, invert=false, p=7)`.
2. **Mode 18B (`experiments/goal_lab/k4_rust_lab/src/stage9_ultra_deep.rs:250-283`, `threads=16, restarts_per_thread=300`)**:
   - Same bitfield coupling (`use_kry`, `mode`, `sub_on_ct`, `invert` all deterministic functions of `restart`).
   - **Exact counts**: **`1,480 / 4,416` (33.5%)** parameter tuples receive **0 restarts**. Concrete counterexample: `(spec=(8,0), use_kry=false, mode=0, sub_on_ct=false, invert=false, p=6)`.
   - **Header/code mismatch**: `stage9_ultra_deep.rs:8` claims Mode 18B searches `Weltzeituhr 24-Facet Cylinder (4x24 + 1)`, but `specs` (`lines 250-253`) contains only 11 single-columnar and 12 double-columnar widths (0 Weltzeituhr entries).
3. **Stage 5A (`experiments/goal_lab/stage5_block_boundary_reset.py:10-11,118-195`)**:
   - Docstring lists Model 4 ("Arbitrary Per-Block Value Shift"), but `main()` implements only Models 1–3.
4. **Candidate Recording Thresholds (`english_guided_sa.rs:302,380`; `stage9_ultra_deep.rs:339`; `stage8_final_frontiers.rs:420`)**:
   - Recording gates (`sc2 >= 22 && (bg2 > -6.1 || ioc2 > 0.055)` in Mode 18B; `sc2 >= 22/21 && (bg2 > -6.3 || ioc2 > 0.052)` in Mode 9) are only evaluated inside accepted SA steps (skipping `step = 0`) and silently drop any `24/24` solution whose `bg` and `ioc` both fall below the cutoff. (On 513 real 97-char K2/K3 English windows, `0/513` had `IoC <= 0.055`, so the IoC disjunct mitigates this for standard English, but unusual low-IoC plaintexts would still be dropped.)
5. **Data History vs. Software Defect in Supplied Positive Tests (`experiments/blind_mode9/results.json`)**:
   - `blind_mode9/results.json:5` records a **software defect** in the frozen blind run (`"thread-local mutex shadowed the shared maximum"`), AND the graded results show Mode 9 recovered exact plaintext on only **`3/10` clock** and **`4/10` columns** planted positives while accepting **`10/10` shuffled negatives** as clock. Even for Mode 9-attainable ciphers, nondetection is therefore high (~60–70% miss rate).

---

## 4. H72 Audit: Theorem Scope, Deadlines, Gating, and Counters

- **Exact counter verification** (`experiments/h72_rust_dict_trifid/src/main.rs:1222-1433`):
  - `data/enable1_4_16.txt` contains exactly **`169,426`** words (lengths 4–16, A–Z).
  - Part A: `169,426 × 6 × 95 = 96,572,820` Trifid checks (`tp = 3..97`).
  - Part B: `169,426 × 6 × 574 = 583,503,144` custom 2×13 Bifid checks (`bp = 2..97`: 4 modes at `bp=2`, 6 modes at `bp=3..97`).
  - Grand total: **`680,075,964`** — matches `registry.json:1382` exactly.
- **Deadlines, gating, and soundness**:
  - **No wall-clock deadline**; Stage-2 Trifid DFS uses `node_limit = 10_000_000` (`main.rs:1281`), and `grand_proved_impossible` (`main.rs:1418`) correctly excludes `trifid_s2_caphit` and `trifid_s2_sat`.
  - Stage-2 symmetry breaking (`step 0 -> {0}`, `step 1 -> {0,1}`, `main.rs:536-540`) is **mathematically valid** under global `S_3` trit permutation.
  - `bifid_sat_hits` caps stored witnesses at `100` (`main.rs:1203,1325`), while the `bifid_s2_sat` counter itself is uncapped.
- **Concrete theorem-scope boundaries (not software bugs, but required qualifications)**:
  1. **Dictionary omissions**: `KRYPTOS`, `WELTZEITUHR`, `ALEXANDERPLATZ`, `SANBORN`, `SCHEIDT`, `BERLINCLOCK`, and `MENGENLEHREUHR` are all **absent** from `data/enable1_4_16.txt` (only `PALIMPSEST` and `ABSCISSA` are present).
  2. **Trifid 27th-symbol `#` exclusion**: In `1,000` random 27-symbol Trifid cubes encrypting a 97-char K3 plaintext (`tp = 7`), **`93.2%` (`932/1,000`)** produce at least one `#` in the intermediate ciphertext, which H72's 26-letter outer PolySub cannot represent (H72's own self-test at `main.rs:1039-1044` had to rotate the cube until `#` vanished).
  3. **Custom 2×13 Bifid vs. standard Bifid**: `rect_bifid_encrypt` (`main.rs:975-1003`) tests only `ShiftCol(1)`, `ShiftRow(1)`, `ShiftCol(p-1)`, `ShiftRow(p-1)`, `RevCol`, `RevRow` — not standard 5×5 Delastelle Bifid and not shifts `s in 2..p-2`.
  4. **Fixed layer order**: Tests only `Inner Trifid/Bifid -> Outer PolySub(word)`, not `Outer Trifid/Bifid`.

---

## 5. Highest-Priority Corrections (Ranked)

1. **Downgrade Stage 1 Frontier 6 claims (`notes/goal_research_log.md:27,119`)** from proof/exclusion of `T -> PolySub(p<=26)` to low-to-moderate power statistical nondetection (miss rate 25–59% at true period for `p=12..26`; 68.4% null FP rate at `z>=1.8`).
2. **Fix/qualify restart bitfield coupling in Mode 9 (`english_guided_sa.rs:244-258,327`) and Mode 18B (`stage9_ultra_deep.rs:276-282`)**, where `576/1,536` W24, `384/2,112` Mode 9 Col, and `1,480/4,416` Mode 18B parameter tuples received **0 restarts**, and note that Mode 9's blind test (`blind_mode9/results.json`) showed only 3/10 (clock) and 4/10 (columns) recovery.
3. **Separate exact proofs from heuristic SA in `registry.json` and `goal_research_log.md`**: explicitly split H70 Part A (exact, `p2<=5`) from Part B (SA, `p2=6..12`), and remove "完全排除/完全棄却" phrasing from SA-only stages (Stages 2-1, 2-2, 4, 5B, 6B-13B, 7-14B, 8-17, 9-18B).
4. **Qualify H68 & H72 theorem scope in `registry.json:1307-1308,1382-1383`**: state explicitly `Inner -> Outer` only, `#`-free Trifid intermediate, custom `±1`/rev 2×13 Bifid (not standard Bifid), H68's 4 modes (no Variant) & 7/6 periods, and H72's ENABLE1 dictionary boundary (omitting `KRYPTOS`/`WELTZEITUHR`/proper nouns).
5. **Fix docstring/code mismatches**: `stage5_block_boundary_reset.py:10-11` (Model 4 unimplemented) and `stage9_ultra_deep.rs:8` (Weltzeituhr not in Mode 18B `specs`).
