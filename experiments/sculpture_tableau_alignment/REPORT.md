# Physical Kryptos Right-Hand Vigenere Tableau Alignment Audit

**Verdict: DISCONFIRMED (Null / No Held-Out Crib Signal).**  
Across `318` predeclared deterministic configurations (`306` unique effective full-97 key vectors across `53` schedules × `2` alphabets `STD`/`KRYPTOS` × `3` modes `Vigenere`/`Beaufort`/`Variant`) grounded in official CIA photographs and authoritative transcriptions of the Kryptos sculpture, **BC (`BERLINCLOCK`) selection -> ENE (`EASTNORTHEAST`) evaluation** yields a best overall result of `3/11` BC and `3/13` ENE (`6/24` joint; plaintext slices `RAMHGHXWJEZSA` / `MYTINQCLOTX`). Under a fixed-composition whole-pipeline null (`B = 999` shuffles, denominator `= 1,000`), `p(best_BC) = 0.7900`, `p(retrospective max_ENE | best_BC) = 0.0570`, and `p(max_joint) = 0.0610` — failing both predeclared support criteria (`p <= 0.01` and `>= 4/13` ENE hits). *Independent audit correction (see [`independent_audit.md`](independent_audit.md)):* `60/318` configs (including the sole `3/11` BC winner `A_slide_mirror_dc+1_blank_left_justify|KRY|vig`) are exact full-97 duplicates of prior **H15 Part A** (`phys_label_31/flip_h/dr=0,dc=30|KRY|vig`); across the `258` H15-distinct configs (and across the primary `dc = 0` geometry), strict deterministic tie-broken ENE is `0/13` (`p = 1.0000`, `B = 1,999`). All four predeclared families pass positive synthetic reconstruction (`11/11` BC -> `13/13` ENE exact recovery).

---

## 1. Authoritative Public Sources & Original URLs

All physical layout facts and anomaly checks were verified directly against public, non-leaked authoritative sources:

1. **Official CIA Kryptos Sculpture Page**:  
   `https://www.cia.gov/legacy/headquarters/kryptos-sculpture/`
   - **Front/courtyard-side photo (ciphertext readable L->R on left, tableau mirrored on right)**:  
     `https://www.cia.gov/static/e5039a94943ddb456ba5b910c7aa5f82/843a3/kryptos_sculpture_6_lg.jpg`
   - **Back-side seam close-up (tableau readable L->R on left, ciphertext mirrored on right; shows Row 15 extra `L` at seam)**:  
     `https://www.cia.gov/static/a27ae725e303b7c021384ac9688579e8/1949f/kryptos_sculpture_5_lg.jpg`
   - **Official CIA right-hand Vigenere tableau diagram**:  
     `https://www.cia.gov/static/476cb12a7ba0f8daf619bd0ba004b424/22a16/kryptos-panel-cipher.png`
   - **Official CIA left-hand ciphertext panel diagram**:  
     `https://www.cia.gov/static/c6456b39c2bdb6357627b71321fdd086/22a16/kryptos-panel-encoded-text.png`
   - **Copper cutout detail photo**:  
     `https://www.cia.gov/static/bc5188e5768e6c394ec8dff5f1083da0/1949f/kryptos_sculpture_lg.jpg`
2. **Elonka Dunin's Authoritative Character-by-Character Transcript**:  
   `https://www.elonka.com/kryptos/transcript.html`
3. **Library of Congress / Wikimedia Commons Public-Domain High-Resolution Photograph (Carol M. Highsmith)**:  
   `https://upload.wikimedia.org/wikipedia/commons/8/87/Art_made_of_%22code%22_named_Kryptos_sits_on_the_grounds_of_the_C.I.A._Headquarters_in_Virginia_LCCN2011631531.tif`

---

## 2. Physical Orientation, Seam Geometry & Substantiated Anomalies

Direct visual inspection of the official CIA photographs (`kryptos_sculpture_5_lg.jpg` and `kryptos_sculpture_6_lg.jpg`) alongside the CIA diagrams and Elonka's transcript substantiates the following physical facts — including a critical orientation detail that flat side-by-side transcripts obscure:

### 2.1 Mirror-Opposed Panel Orientation Across the Central Vertical Seam
- On flat paper (`transcript.html`, or side-by-side PNGs), both panels are printed left-to-right, placing ciphertext column `31` next to tableau column `1`.
- **On the actual physical copper sculpture**, the two halves are **mirror-opposed across the central vertical seam**:
  - From the **front / courtyard side** (`kryptos_sculpture_6_lg.jpg`), the left panel (ciphertext) reads **left-to-right** (`col 1` at the far left petrified wood post, `col 31` at the central vertical seam: `...RNGKSSO`, `...NFBNYP`, `...UEKCAR`), while the right panel (Vigenere tableau) is viewed **from behind (mirrored / right-to-left)** so its **rightmost column (`col 31`: `K, R, Y, D` on Rows 25–28)** sits directly across the central vertical seam from ciphertext `col 31`.
  - From the **back side** (`kryptos_sculpture_5_lg.jpg`), the tableau is on the left reading **left-to-right** (`...UVWXZK`, `...VWXZKR`, `...WXZKRY`, `...YZABCD` touching the seam), while the ciphertext is on the right seen **mirrored** (`R, O, P, R` touching the seam).
- **Geometric consequence for column mapping**:
  - Let `c_ct in {1..31}` be the 1-indexed reading column of the ciphertext and `c_tab in {1..31}` be the 1-indexed reading column of the tableau.
  - Because `col 31` of both panels meets at the central vertical seam, **folding the copper S-curve across the vertical seam** (`d_ct = d_tab` from the seam) maps `c_tab = c_ct` (`fold_seam`).
  - Conversely, **horizontal translation without reflection** as viewed from a single side maps `c_tab = 32 - c_ct` (`slide_mirror`).

### 2.2 Exact 28-Row (`14 + 14`) Vertical Registration
- Both panels contain exactly **28 rows**, split into **14 upper rows** (Rows 1–14) and **14 lower rows** (Rows 15–28) by the **same horizontal midline gap** (`kryptos_sculpture_5_lg.jpg` and `kryptos_sculpture_6_lg.jpg`).
- Across the central vertical seam, Row `r` of the ciphertext sits at the **same physical height** as Row `r` of the tableau for all `r = 1..28` (zero vertical row offset):

| Sculpture Row | Left Panel (Ciphertext, len 31) | Right Panel (Vigenere Tableau) | Right Len | Seam-Adjacent Edge (`col 31`) |
|---|---|---|---|---|
| Row 25 | `ECDMRIPFEIMEHNLSSTTRTVDOHW?OBKR` (`OBKR` = K4 `0..3`) | `XWXZKRYPTOSABCDEFGHIJLMNQUVWXZK` | 31 | `R` (CT) \| `K` (Tab) |
| Row 26 | `UOXOGHULBSOLIFBBWFLRVQQPRNGKSSO` (K4 `4..34`) | `YXZKRYPTOSABCDEFGHIJLMNQUVWXZKR` | 31 | `O` (CT) \| `R` (Tab) |
| Row 27 | `TWTQSJQSSEKZZWATJKLUDIAWINFBNYP` (K4 `35..65`) | `ZZKRYPTOSABCDEFGHIJLMNQUVWXZKRY` | 31 | `P` (CT) \| `Y` (Tab) |
| Row 28 | `VTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR` (K4 `66..96`) | ` ABCDEFGHIJKLMNOPQRSTUVWXYZABCD` | 31 (col 1 blank) | `R` (CT) \| `D` (Tab) |

### 2.3 Substantiated Physical Anomalies vs. Bounded Uncertainty
- **Substantiated**:
  1. **Row 15 (`N` row) extra `L` (length 32)**: Clearly visible in `kryptos_sculpture_5_lg.jpg` immediately below the horizontal midline gap — `NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL` extends 1 character closer to the vertical seam than Row 16 (`O` row, length 31, also ending in `L`).
  2. **`H-I-L-L` rightmost edge on Rows 13–16**: Verified in `kryptos_sculpture_5_lg.jpg` and `kryptos-panel-cipher.png` (`L` row ends `H`, `M` ends `I`, `N` ends extra `L`, `O` ends `L`).
  3. **Blank corner cells at Row 1 col 1 and Row 28 col 1**: Verified in `kryptos-panel-cipher.png` and `transcript.html`. Notably, under `fold_seam` (`c_tab = c_ct`), K4 index `66` (`r=28, c=1`: `C[66]='V'`, `P[66]='L'` inside `BERLINCLOCK`) lands directly on the **Row 28 col 1 blank cell**.
- **Documented Uncertainty (Bounded Rather Than Invented)**:
  - Because the copper sheet is S-curved and left-panel row lengths vary across the full 28 rows (`29..33` chars, though K4 Rows 25–28 are all exact length `31`), exact column registration across the seam has a natural `±1` column tolerance, and the tableau's col-1 index column (`A..Z` + 2 blanks) makes the body width `30` vs. total width `31`. We therefore bound horizontal registration with `dc in {-1, 0, +1}`, both `fold_seam` and `slide_mirror`, a `30`-column body-only variant, and `3` explicit deterministic blank-cell rules (`blank_as_zero`, `blank_left_justify`, `blank_inherit_above`).

---

## 3. Overlap Audit vs. Prior Repository Work (Corrected per `independent_audit.md`)

Prior layout and neighborhood experiments reviewed:
- [`experiments/h15_sculpture_overlay.py`](../h15_sculpture_overlay.py) (**H15, Part A — overlooked in original draft**): Already tested the 28×31 right-hand KRYPTOS Vigenere tableau across 6 tableau variants (including extra `L` on Row 15) × 4 planar symmetries (including `flip_h` book-fold) × all `868` `(dr, dc)` offsets × 6 modes (`124,992` raw configs / `63,228` unique full-97 key vectors). Exact effective-key deduplication ([`independent_audit.md`](independent_audit.md)) shows **`60/318` configs are exact full-97 duplicates of H15 Part A** (36 in Family A, 24 in Family C — including the sole `3/11` BC winner `A_slide_mirror_dc+1_blank_left_justify|KRY|vig`), **`36/318` are train-only (BC-11) equivalent**, **`12/318` are internal duplicates** (`306` unique full-97 vectors), and **`258/318` are genuinely distinct from H15 Part A at full-97** (explicit Row 28 col-1 blank-cell rules in `KRYPTOS` / `blank_inherit_above`, `body30`, Family B `KRYD`/`HILL`, Family D linear/seam-column reads, plus primary CIA photo provenance).
- [`k4/sculpture_layout.py`](../../k4/sculpture_layout.py): Encodes only the 28-row **left** ciphertext panel (`CIPHER_PANEL_ROWS`); contains no right-hand tableau.
- [`experiments/panel_neighbor_holdout.py`](../panel_neighbor_holdout.py) & [`experiments/panel_berlin_prediction.py`](../panel_berlin_prediction.py): Test K3 rows above K4 on the **left** panel only.
- [`experiments/h43_k123_lineage_compass.py`](../h43_k123_lineage_compass.py): Tests K1–K3 lineage keywords and compass/bearing shifts (`ENE`/`WSW`), not the right-hand tableau.
- [`experiments/h69_datadep_4x31_2d.py`](../h69_datadep_4x31_2d.py): Tests 2D data-dependent neighbor shifts internal to K4's `4×31` left-panel grid.

---

## 4. Predeclared Families & Disconfirmation Criteria

### Predeclared Families (`53` unique schedules × `6` cipher modes = `318` configs)
1. **Family A (`120` configs — Same-Height Seam-Aligned Tableau Keystream)**: `r_tab = r_ct in {25..28}`, orientations `{fold_seam, slide_mirror}`, bounded offsets `dc in {-1, 0, +1}`, blank rules `{blank_as_zero, blank_left_justify, blank_inherit_above}`, plus `30`-col body-only (`fold_seam_body30`, `slide_mirror_body30`).
2. **Family B (`84` configs — Row-Index, Seam-Edge Column & `HILL` Anomaly Keys)**: Row-constant col-1 index keys `(X, Y, Z, blank/Z/A/K)`, seam-edge col-31 keys `(K, R, Y, D)` as row-constant and periodic period-4 (phases `0..3`), and substantiated `HILL` right-edge keys as row-constant and periodic period-4 (phases `0..3`).
3. **Family C (`48` configs — `14 + 14` Midline Symmetry & Top-4 Alignment)**: Pairing K4 Rows `25..28` with Rows `4,3,2,1` (midline mirror), `1,2,3,4` (top 4), `11,12,13,14` (bottom 4 of upper half), and `15,16,17,18` (top 4 of lower half) under `{fold_seam, slide_mirror}`.
4. **Family D (`66` configs — Continuous Tableau Running Keys from Physical Anchors)**: Linear streams starting at `(25, 28)` (exact K4 start, `blank=0` and `skip_blank`), `(25, 1)` (`X` row), `(15, 1)` (`N` row, with and without extra `L`), plus the 28-char seam-adjacent right-edge column read down/up from Rows `1`, `15`, and `25`.

### Predeclared Disconfirmation Criteria
- **Selection**: Rank by `BERLINCLOCK` (`0`-idx `63..73`, `11` chars) matches. Note: taking `max_ENE` across BC ties is a **retrospective max among BC ties** (not strictly BC-only tie-breaking); strict deterministic tie-broken ENE (BC desc, fixed config ID asc) is reported separately alongside retrospective max ENE in [`independent_audit.md`](independent_audit.md).
- **Support threshold**: Retrospective `max_ENE | best_BC` must achieve `p <= 0.01` against the fixed-composition whole-pipeline null (`B = 999` shuffles preserving K4's exact letter multiset, denominator `1,000`) **and** reach `>= 4/13` ENE hits.
- **Disconfirmation**: Failure to clear both criteria overall and per family disconfirms direct deterministic alignment between the right-hand Vigenere tableau and left-hand K4 ciphertext within the tested physical bounds.

---

## 5. Results

Implementation: [`tableau_alignment_audit.py`](tableau_alignment_audit.py)  
Raw results: [`tableau_alignment_results.json`](tableau_alignment_results.json)  
Runtime: `0.63 s` on `1` CPU core (`OPENBLAS_NUM_THREADS=1`).

### 5.1 Positive Synthetic Reconstruction (Sanity & Pipeline Recovery)
One representative configuration from each family (`A`, `B`, `C`, `D`) was used to encrypt a synthetic 97-char plaintext containing `EASTNORTHEAST` (`21..33`) and `BERLINCLOCK` (`63..73`):

| Family | Planted Config | Exact Round-Trip | BC-Selected Best BC | Held-Out ENE | Planted Recovered? |
|---|---|---|---|---|---|
| A | `A_fold_seam_dc-1_blank_as_zero\|KRY\|vig` | Yes | `11/11` | `13/13` | Yes (`ties=1`) |
| B | `B_row_index_blank0\|KRY\|vig` | Yes | `11/11` | `13/13` | Yes (`ties=2`) |
| C | `C_midline_mirror_4_3_2_1_fold_seam\|KRY\|vig` | Yes | `11/11` | `13/13` | Yes (`ties=1`) |
| D | `D_linear_r25c28_blank0\|KRY\|vig` | Yes | `11/11` | `13/13` | Yes (`ties=2`) |

### 5.2 Real K4: BC Selection -> ENE Evaluation & Whole-Pipeline Null (`B = 999`, denom `= 1,000`)

*(Note: `Max ENE` below is the **retrospective max ENE among BC ties**; see [`independent_audit.md`](independent_audit.md) for strict deterministic tie-broken ENE, exact `0/1/2/3` ENE counts among ties, primary `dc = 0` geometry, and the `258`-config H15-distinct subset at `B = 1,999`.)*

| Scope | Configs | Best BC (`/11`) | Ties at Best BC | Retrospective Max ENE (`/13`) | Mean ENE (`/13`) | `p(best_BC)` | `p(retro max_ENE \| best_BC)` | `p(mean_ENE \| best_BC)` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Overall (A–D)** | **318** | **3** | **1** | **3** | **3.000** | **0.7900** `(789+1)/1000` | **0.0570** `(56+1)/1000` | **0.0040** `(3+1)/1000`* |
| Family A | 120 | 3 | 1 | 3 | 3.000 | 0.3500 `(349+1)/1000` | 0.0450 `(44+1)/1000` | 0.0050 `(4+1)/1000`* |
| Family B | 84 | 2 | 5 | 2 | 0.800 | 0.9870 `(986+1)/1000` | 0.2360 `(235+1)/1000` | 0.2670 `(266+1)/1000` |
| Family C | 48 | 2 | 2 | 0 | 0.000 | 0.9310 `(930+1)/1000` | 1.0000 `(999+1)/1000` | 1.0000 `(999+1)/1000` |
| Family D | 66 | 2 | 1 | 0 | 0.000 | 0.9950 `(994+1)/1000` | 1.0000 `(999+1)/1000` | 1.0000 `(999+1)/1000` |

*\*Note on `p(mean_ENE | best_BC)` tie-count artifact:* The sole BC-only winner on real K4 is `A_slide_mirror_dc+1_blank_left_justify|KRY|vig` (`3/11` BC, `3/13` ENE, `6/24` joint). Because `ties = 1`, its `mean_ENE` equals its `max_ENE` (`3.0`), whereas in the `56` null shuffles that reached `max_ENE >= 3`, most had `>= 2` configs tied at `best_BC`, pulling their `mean_ENE` below `3.0`. Both non-artifact whole-pipeline statistics confirm pure chance:
- `p(best_BC >= 3) = 0.7900` (null distribution: `2`: 210, `3`: 641, `4`: 142, `5`: 6).
- `p(max_ENE | best_BC >= 3) = 0.0570` (null distribution: `0`: 332, `1`: 401, `2`: 210, `3`: 53, `4`: 3).
- `p(max_joint >= 6) = 0.0610` `(60+1)/1000`.
- The decrypted crib slices of that top config are unintelligible noise (`pt_ene = RAMHGHXWJEZSA` vs `EASTNORTHEAST`; `pt_bc = MYTINQCLOTX` vs `BERLINCLOCK`), and all zero-offset (`dc = 0`) physical alignments scored `<= 2/11` on BC.

---

## 6. Conclusion

1. **Physical audit finding**: Official CIA photographs (`kryptos_sculpture_5_lg.jpg`, `kryptos_sculpture_6_lg.jpg`) prove that the two copper panels are **mirror-opposed across the central vertical seam** (placing tableau `col 31` `K, R, Y, D` and Row 15's protruding extra `L` directly across the seam from ciphertext `col 31` `R, O, P, R`), with **zero vertical row offset** across all 28 rows (`14 + 14`).
2. **Cryptanalytic verdict**: Within the predeclared physical bounds (same-height fold/mirror alignment with `dc in {-1, 0, +1}`, blank-cell handling, row-index / seam-edge / `HILL` keys, `14+14` midline symmetries, and continuous tableau running keys), direct deterministic alignment between the right-hand Vigenere tableau and the left-hand K4 ciphertext is **disconfirmed** (`p(best_BC) = 0.7900`, `p(max_ENE | best_BC) = 0.0570`, `p(max_joint) = 0.0610`, best crib hit `3/11` BC + `3/13` ENE).
