# Antipodes vs. Kryptos: Primary-Imagery Geometric Audit & Row-Boundary Comparison

**Scope:** Primary museum collection records, published archival photographs of Jim Sanborn's *Antipodes*, direct letter-by-letter visual verification of K4 across copies, and preregistered comparison of printed row boundaries against Kryptos (`k4/sculpture_layout.py`).  
**Constraints observed:** No outside messages to people or museums; no K4 plaintext searches; copyrighted/archival photographs inspected strictly in OS temp and referenced by URL, date, and pixel crop coordinates only (no image files committed to the repository).  
**Reproducible Scripts & Data:**
- [fetch_sources.py](../experiments/antipodes_comparison/fetch_sources.py)
- [fetch_gallery_meta.py](../experiments/antipodes_comparison/fetch_gallery_meta.py)
- [inspect_images_meta.py](../experiments/antipodes_comparison/inspect_images_meta.py)
- [make_temp_crops.py](../experiments/antipodes_comparison/make_temp_crops.py)
- [compare_row_boundaries.py](../experiments/antipodes_comparison/compare_row_boundaries.py)
- [comparison_results.json](../experiments/antipodes_comparison/comparison_results.json)

---

## 1. Audit of Existing Repository Scripts (Distinctness Check)

| Existing Script | What It Uses | Distinctness of This Study |
|---|---|---|
| [h43_k123_lineage_compass.py](../experiments/h43_k123_lineage_compass.py) | K1–K3 Quagmire III $\times$ double 90° matrix rotations on composite lengths `96..108`, and compass bearing / magnetic declination shifts on Kryptos K4 only. | Never examines *Antipodes*, its dates, orientation, English-text repetition, or physical row boundaries. |
| [h69_datadep_4x31_2d.py](../experiments/h69_datadep_4x31_2d.py) | Part A: letter-attribute bucket transpositions. Part B: embeds K4 into Kryptos's exact physical `4×31` bounding box (`4+31+31+31`) and tests cyclic shifts $\times D_4 \times$ readouts. | Assumes Kryptos's `4×31` panel grid; never tests whether *Antipodes* preserves or breaks those row boundaries. |
| [panel_neighbor_holdout.py](../experiments/panel_neighbor_holdout.py) | Physical-neighbor plaintext feedback ($P = a C + b P_{\text{neighbor}} \pmod{26}$) on Kryptos's `4×31` coordinates (`left`, `up`, `up_left`, `up_right`), trained on `BERLINCLOCK` and scored on `EASTNORTHEAST`. | Depends directly on Kryptos's physical neighbor graph; our audit shows **0%** of Kryptos's vertical/diagonal neighbor edges (`up`, `up_left`, `up_right`) survive on *Antipodes* Copy 1 or Copy 2. |

---

## 2. Primary Collection Metadata, Dates, Versions & Orientation

### 2.1 Primary Collection Record (Hirshhorn Museum and Sculpture Garden, Smithsonian Institution)
- **Archived Hirshhorn Record URL:** `https://web.archive.org/web/20100604125304/http://www.hirshhorn.si.edu/visit/collection_object.asp?key=32&subkey=14714`
- **Artist:** James Sanborn (American, b. Washington, DC, 1945)
- **Title:** *Antipodes* (also historically cited as *Covert Balance*, *Untitled Kryptos Piece*, or *Secret Past*)
- **Date:** **1997** (Hirshhorn large-scale version, originally commissioned for the 1997 Neuberger Museum of Art Biennial at Purchase College; traded by Sanborn to the Hirshhorn in exchange for the smaller 1992 version)
- **Medium:** Copper and petrified wood (waterjet-cut lettering)
- **Dimensions:** approx. **96 × 75 × 26 in.** (240 × 190 × 66 cm)
- **Credit Line / Acquisition:** *Partial Gift of Gilbert and Ann Kinney and Joseph H. Hirshhorn Purchase Fund, by Exchange, **1998***
- **Accession Number:** **`98.22`**
- **Earlier Version (1992):** A smaller ~6-foot version created in **1992**, originally acquired by Gilbert and Ann Kinney, donated to the Hirshhorn, then exchanged back to Sanborn for the 1997 piece and subsequently sold to a private collector in California via L.A. Louver (confirmed via Elonka Dunin's archival page `https://www.elonka.com/kryptos/sanborn/antipodes.html` and Wikipedia `https://en.wikipedia.org/wiki/Antipodes_(sculpture)`).

### 2.2 Physical Orientation & Structural Comparison vs. Kryptos (1990)
- **Kryptos (1990, CIA Langley):** S-curved vertical copper screen with **side-by-side** panels — Ciphertext on the **left** panel (28 rows, width 29–33; K4 on rows 25–28 as `4 + 31 + 31 + 31 = 97`), Vigenère tableau on the **right** panel.
- **Antipodes (1997, Hirshhorn):** Two opposing **semi-cylindrical (curved) copper scrolls** bolted by steel bands to a central vertical **burned petrified-wood pillar**:
  - **English scroll:** Vigenère tableau stacked **above** the ciphertext on the **same** scroll (confirmed directly in `AntipodesHirshhorn.jpg`, `Antipodes10.jpg`, `Antipodes11.jpg`, `Antipodes12.jpg`, `Antipodes13.jpg`, `Antipodes14.jpg`). Text reads **left-to-right on the convex outer face** (`Antipodes6.jpg`–`Antipodes14.jpg`) and **horizontally mirrored (right-to-left) on the concave inner face** (`Antipodes1.jpg`, `Antipodes3.jpg`, `Antipodes5.jpg`).
  - **Cyrillic scroll:** Cyrillic tableau stacked above Cyrillic ciphertext (derived from *Cyrillic Projector* plus an additional section solved in Sept. 2003; visible in `Antipodes2.jpg`, `Antipodes4.jpg`, `Antipodes15.jpg`–`Antipodes17.jpg`).

### 2.3 English-Text Sequence & Inter-Section Differences (Directly Verified in Imagery)
- **Sequence on the English scroll (top to bottom below the Vigenère tableau):**
  `K3 (ENDYAHR...)` $\to$ `?` $\to$ **`K4 (Copy 1)`** $\to$ **`[1 BLANK SPACE]`** $\to$ `K1 (EMUFPHZ...)` $\to$ `K2` $\to$ `K3 (Copy 2)` $\to$ `?` $\to$ **`K4 (Copy 2)`** $\to$ **`[NO SPACE]`** $\to$ `K1 (Copy 2)` $\to$ `K2 (truncated at bottom copper rim)`.
- **Directly verified inter-section & physical differences vs. Kryptos:**
  1. **Copy 1 K4 $\to$ K1 separator:** Exactly **1 blank space** (`...UEKCAR EMUFPHZL...`), directly visible in `AntipodesDetail.jpg`, `Antipodes5.jpg`, `Antipodes7.jpg`, `Antipodes11.jpg`, `Antipodes12.jpg`, and `Kryptos2Large.jpg`.
  2. **Copy 2 K4 $\to$ K1 separator:** **0 spaces** (`...UEKCAREMUFPHZLRFAXYUSDJKZ`), directly visible in `Antipodes1.jpg`, `Antipodes6.jpg`, `Antipodes8.jpg`, and `Kryptos2Large.jpg`.
  3. **Start of K3 (`ENDYAHR`):** On Kryptos, `Y`, `A`, `R` are raised ~1 cm above the baseline. On *Antipodes* (`Antipodes10.jpg`, `Antipodes12.jpg`), `ENDYAHROHNLSRHEOCPTE...` lies on a **level baseline** (no raised `YAR`).
  4. **Vigenère tableau width & extra `L`:** On *Antipodes*, the tableau sits above the ciphertext at ~34 characters per row (`Antipodes10.jpg`, `Antipodes11.jpg`, `Antipodes13.jpg`, `Antipodes14.jpg`), wrapping the 26-letter `KRYPTOS` alphabet continuously across ~34 columns rather than Kryptos's 31-column layout with the extra `L`.
  5. **K2 `WW` dots (documented in secondary archive):** Elonka Dunin's page records two dots in K2 corresponding to plaintext `WW` on *Antipodes* not present on Kryptos; this study did not separately zoom-audit K2 beyond verifying K4.

---

## 3. Published Imagery Catalog, Crop References & Direct K4 Coverage

All photographs below are public URLs from Elonka Dunin's *Antipodes* gallery (`https://www.elonka.com/kryptos/sanborn/antipodes/images1.html`–`images4.html`) and English Wikipedia (`https://en.wikipedia.org/wiki/Antipodes_(sculpture)`). Pixel crop boxes are `(left, top, right, bottom)` in pixels from `make_temp_crops.py`.

| Source / Filename | URL | Resolution | Date / EXIF | View & Crop Reference | Direct K4 Coverage |
|---|---|---:|---|---|---|
| `Antipodes12.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes12.jpg` | 833×585 | Server `2021-04-24`; no EXIF (c. 2003 archive) | Front convex left edge (Copy 1 K4), full frame | Copy 1 cols `0..~24` of all 4 rows (left-edge boundaries `RUOX...`, `TQSJ...`, `PKWG...` directly legible) |
| `Antipodes9.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes9.jpg` | 807×587 | Server `2021-04-24`; no EXIF | Front convex left-to-mid (Copy 1 K4), full frame | Independently confirms Copy 1 left edge + middle of all 4 rows |
| `Antipodes11.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes11.jpg` | 849×583 | Server `2021-04-24`; no EXIF | Front convex right edge (Copy 1 K4), full frame | Copy 1 right-edge boundaries (`?OBK`, `...KSSOTW`, `...VTTMZF`, `...UEKCAR EMUFPHZL`) directly legible |
| `Antipodes5.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes5.jpg` | 791×573 | Server `2021-04-24`; no EXIF | Backlit concave rear (Copy 1 K4); horizontally mirrored, crop `(0, 183, 791, 355)` | Full-width backlit bridge connecting left & right edges of Copy 1 (all 97/97 chars confirmed with `Antipodes12/9/11`) |
| `AntipodesDetail.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/AntipodesDetail.jpg` | 500×326 | EXIF `2003:07:24 15:51:20` | High-res front close-up (Copy 1 K4 rows 3–4) | Confirms `WATJKLUDIAWINFBNYPVT` & `CDIGKUHUAUEKCAR EMU` + exact 1-space separator |
| `Antipodes7.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes7.jpg` | 757×571 | Server `2021-04-24`; no EXIF | Front convex center-right (Copy 1 K4) | Confirms Copy 1 center & right edge |
| `Antipodes8.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes8.jpg` | 833×587 | Server `2021-04-24`; no EXIF | Front convex left edge (Copy 2 K4), crop `(99, 246, 624, 422)` | Copy 2 left-edge boundaries (`FEIM...`, `OLIF...`, `WATJ...`, `CDIG...`) directly legible |
| `Antipodes6.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes6.jpg` | 627×567 | Server `2021-04-24`; no EXIF | Front convex right edge (Copy 2 K4), crop `(0, 141, 627, 368)` | Copy 2 right-edge boundaries (`?OBKRUOXOGHULBS`, `...SSEKZZ`, `...DKZXTJ`, `...UEKCAREMUFPHZLRFAXYUSDJKZ`) directly legible |
| `Antipodes1.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Antipodes1.jpg` | 823×561 | Server `2021-04-24`; no EXIF | Backlit concave rear (Copy 2 K4); horizontally mirrored, crop `(0, 224, 823, 403)` | Full-width backlit bridge connecting left & right edges of Copy 2 (all 97/97 chars confirmed with `Antipodes8/6`) |
| `Kryptos2Large.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/Kryptos2Large.jpg` | 1201×1802 | EXIF `2003:06:04 13:12:15` (EPSON scanner) | Outdoor brick-wall setting; crop `(720, 720, 1104, 1621)` | Right ~58% of Copy 1 (~56/97 chars) and Copy 2 (~56/97 chars) legible; **all visible right-edge breaks match 1997 Hirshhorn identically** (left ~42% occluded by petrified-wood post) |
| `AntipodesHirshhorn.jpg` | `https://www.elonka.com/kryptos/sanborn/antipodes/images/AntipodesHirshhorn.jpg` | 500×768 | EXIF `2003:07:24 15:50:31` | Full sculpture overview at Hirshhorn | Overview orientation & stacked tableau/ciphertext layout; individual K4 letters too small for standalone transcription |
| Wikipedia 4 files (`Antipodes Front/Label/Proper Left/Proper Right.jpg`) | `https://en.wikipedia.org/wiki/Antipodes_(sculpture)` | 273×364 / 365×273 | Uploaded 2017–2018 (Fair use) | Low-res overview & museum label | **0/97** K4 letters legibly readable |

### 3.1 Coverage Summary & Explicit Provenance Gaps
- **1997 Hirshhorn *Antipodes* — Copy 1:** **97 / 97 (100%)** letters and **4 / 4** row boundaries directly read from overlapping photographs (`Antipodes12`, `Antipodes9`, `Antipodes5` mirrored, `AntipodesDetail`, `Antipodes11`), **0/97** borrowed from Kryptos. Exact character-for-character match (`97/97`) with `K4_CIPHERTEXT`.
- **1997 Hirshhorn *Antipodes* — Copy 2:** **97 / 97 (100%)** letters and **4 / 4** row boundaries directly read from overlapping photographs (`Antipodes8`, `Antipodes1` mirrored, `Antipodes6`), **0/97** borrowed from Kryptos. Exact character-for-character match (`97/97`) with `K4_CIPHERTEXT`.
- **1992 6-foot private-collection *Antipodes*:** **0 / 97 (0%)** letters independently verifiable from published imagery with confirmed 1992 provenance. (*Gap recorded precisely:* `Kryptos2Large.jpg` shows an outdoor brick-wall setting that may depict either the 1992 small version or the 1997 version prior to Hirshhorn installation, and even there ~42% of each K4 row is occluded behind the wood post; we do not claim a complete independent transcription of the 1992 sculpture.)

---

## 4. Normalized Row-Boundary Alignment (Kryptos vs. Antipodes Copy 1 & Copy 2)

| Layout | K4 Row-Length Vector | 0-Based Break Indices | Row-by-Row Directly Read K4 Segments (with Full Antipodes Row Context) |
|---|---|---|---|
| **Kryptos (1990)** | `4 + 31 + 31 + 31 = 97` | `[4, 35, 66]` | `...DOHW?`**`OBKR`** / **`UOXOGHULBSOLIFBBWFLRVQQPRNGKSSO`** / **`TWTQSJQSSEKZZWATJKLUDIAWINFBNYP`** / **`VTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR`** |
| **Antipodes Copy 1 (1997)** | `3 + 34 + 35 + 25 = 97` | `[3, 37, 72]` | `EUHEECDMRIPFEIMEHNLSSTTRTVDOHW?`**`OBK`** (len 34) / **`RUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTW`** (len 34) / **`TQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZF`** (len 35) / **`PKWGDKZXTJCDIGKUHUAUEKCAR`**` EMUFPHZL` (len 34) |
| **Antipodes Copy 2 (1997)** | `14 + 34 + 34 + 15 = 97` | `[14, 48, 82]` | `FEIMEHNLSSTTRTVDOHW?`**`OBKRUOXOGHULBS`** (len 34) / **`OLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZ`** (len 34) / **`WATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJ`** (len 34) / **`CDIGKUHUAUEKCAR`**`EMUFPHZLRFAXYUSDJKZ` (len 34) |

### Crib Row-Split Comparison
- **Kryptos (`4+31+31+31`):** `EASTNORTHEAST` (`21..33`) intact on Row 1; `BERLINCLOCK` (`63..73`) split `3 + 8` (`BER` | `LINCLOCK`) across Rows 2–3.
- **Antipodes Copy 1 (`3+34+35+25`):** `EASTNORTHEAST` (`21..33`) intact on Row 1; `BERLINCLOCK` (`63..73`) split `9 + 2` (`BERLINCLO` | `CK`) across Rows 2–3.
- **Antipodes Copy 2 (`14+34+34+15`):** Both `EASTNORTHEAST` (`21..33`, Row 1) and `BERLINCLOCK` (`63..73`, Row 2) are **completely intact** on single rows.

---

## 5. Preregistered Quantitative Comparison of Printed Row Boundaries

Executed via [compare_row_boundaries.py](../experiments/antipodes_comparison/compare_row_boundaries.py) (results in [comparison_results.json](../experiments/antipodes_comparison/comparison_results.json)):

### 5.1 Physical-Neighbor Graph Edge Overlap (`panel_neighbor_holdout.py` Directions)

| Neighbor Direction | `|Kryptos|` | `|Antipodes C1|` | `|Antipodes C2|` | Shared `K ∩ C1` | Shared `K ∩ C2` | Shared `C1 ∩ C2` | Shared `All 3` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `left (0, -1)` | 93 | 93 | 93 | 90 | 90 | 90 | 87 |
| `up (-1, 0)` | 66 | 62 | 63 | **0** | **0** | 37 | **0** |
| `up_left (-1, -1)` | 63 | 60 | 60 | **0** | **0** | 35 | **0** |
| `up_right (-1, +1)` | 64 | 61 | 62 | **0** | **0** | 35 | **0** |

**Geometric Constraint:** **Zero** vertical or diagonal physical-neighbor edges (`up`, `up_left`, `up_right`) are preserved between Kryptos (1990) and either copy of K4 on *Antipodes* (1997). Likewise, **zero** internal K4 row breaks (`[4, 35, 66]` vs. `[3, 37, 72]` vs. `[14, 48, 82]`) are preserved across any two of the three copies.

### 5.2 Row-Phase Periodic Crib Consistency (`periods = 1..20`, `STD`/`KRYPTOS` $\times$ `Vig`/`Beau`)
- **Kryptos (`4+31+31+31`):** **0** compatible periods in `1..20` (both zero-phase and arbitrary relative row phases).
- **Antipodes Copy 1 (`3+34+35+25`):** **0** compatible periods in `1..20` (both zero-phase and arbitrary relative row phases).
- **Antipodes Copy 2 (`14+34+34+15`):** **0** compatible periods in `1..20` (both zero-phase and arbitrary relative row phases).

### 5.3 Vertical-Neighbor Letter Coincidence Rate (1,000 Fixed-Composition Shuffles, Seed `20261207`)
- **Kryptos (`4+31+31+31`):** `4 / 66` (`0.0606`, ctrl mean `2.44`, $p = 0.2228$).
- **Antipodes Copy 1 (`3+34+35+25`):** `3 / 62` (`0.0484`, ctrl mean `2.27`, $p = 0.4106$).
- **Antipodes Copy 2 (`14+34+34+15`):** `3 / 63` (`0.0476`, ctrl mean `2.25`, $p = 0.3966$).

---

## 6. Conclusions & Cryptanalytic Implications

1. **Exact 1D Text Invariance:** Both K4 occurrences on the 1997 Hirshhorn *Antipodes* are 100% directly readable (`97/97` in Copy 1, `97/97` in Copy 2) and are **character-for-character identical** to Kryptos K4 (no extra dots, no letter substitutions, no dropped characters inside K4).
2. **Complete 2D Row-Boundary Non-Invariance:** Sanborn did **not** preserve Kryptos's `4+31+31+31` row breaks, column widths (`31` vs. `34`/`35`), K4-to-K1 spacing (`1 space` in Copy 1 vs. `0 spaces` in Copy 2), raised `YAR` baseline offset, or side-by-side tableau placement when re-cutting the Kryptos ciphertext onto *Antipodes*.
3. **Constraint on Physical-Grid Hypotheses:** Because *Antipodes* breaks all 3 internal K4 row boundaries (`[4, 35, 66]` $\to$ `[3, 37, 72]` and `[14, 48, 82]`) and destroys **100%** of Kryptos's vertical/diagonal neighbor edges (`0` shared `up`/`up_left`/`up_right` edges), any hypothesis requiring Kryptos's `4×31` physical row breaks or vertical neighbor graph to be an intrinsic, portable property of K4's ciphertext is contradicted by Sanborn's own sister sculpture — unless one posits that *Antipodes* is strictly decorative and non-decipherable as laid out. Conversely, all three physical row layouts independently show null vertical coincidence rates ($p \ge 0.22$) and zero row-phase periodic crib solutions for $p = 1..20$.
