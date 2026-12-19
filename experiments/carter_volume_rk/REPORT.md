# Whole-Volume Running-Key Test: Carter & Mace, *The Tomb of Tut-Ankh-Amen*, Vol. I (1923)

## Executive Verdict

**Null / negative result (fully calibrated against full-search negative controls).** Across the entire cleaned English text of Howard Carter and A. C. Mace, *The Tomb of Tut-Ankh-Amen*, Volume I (1923) — **261,680** A–Z characters (**261,584** unique contiguous 97-character windows, **523,168** forward/reversed oriented windows, **3,139,008** total `(window, orientation, variant)` evaluations) — the maximum `BERLINCLOCK` (0-based indices 63..73, length 11) match is **6/11**, achieved by **4** top ties (**4** unique windows), with a best `EASTNORTHEAST` (0-based indices 21..33, length 13) score among those ties of **1/13** (and a global maximum 24-character sum of **8/24**).

Calibrating the **entire optimized search** across **1,000 ciphertext-multiplicity-preserving shuffles** of K4 on the identical 261,680-character volume yields:
- Empirical $p(\max \text{BERLINCLOCK} \ge 6) = \mathbf{0.7952}$ (795 / 1,000 shuffles reach $\ge 6$; 75 reach 7; 1 reaches 8).
- Empirical $p(\text{lexicographic } \text{BC} > 6 \text{ or } (\text{BC} = 6 \land \max \text{ENE}_{\text{ties}} \ge 1)) = \mathbf{0.6004}$ (600 / 1,000 shuffles match or exceed the best observed tie).
- Empirical $p(\max \text{total}_{24} \ge 8) = \mathbf{0.9640}$ (964 / 1,000 shuffles reach $\ge 8$).

A comparable 1923 Tutankhamen book control (G. Elliot Smith, *Tutankhamen and the Discovery of His Tomb*, 1923, Project Gutenberg #59783, 102,002 chars) independently achieves `max_bc = 6/11` and a higher `max_total_24 = 9/24`, and a second independent 1923 UK edition scan (Cassell & Co., London, `in.gov.ignca.17094`) likewise tops out at `max_bc = 6/11`, `best_ene_among_ties = 1/13`. Direct fixed-length contiguous running-key encryption of K4 from Carter & Mace (1923) Vol. I under STD/KRYPTOS × Vigenère/Beaufort/Variant Beaufort (forward or reversed) is therefore **not supported**.

---

## 1. Repository Scope Check (Prior H14 / H28)

Inspection of [h14_running_key_quagmire4.py](../h14_running_key_quagmire4.py#L369-L389) and [h28_running_key_transposition.py](../h28_running_key_transposition.py#L42) confirms that prior experiments H14 and H28 tested only a single **1,100-character** (~200-word) excerpt (`CARTER_TUT_1923`: the Nov 26, 1922 breach passage *"Slowly, desperately slowly ... we inserted an electric torch"*). They did **not** scan Volume I as a whole. This experiment expands coverage by **~238×** to the full 1923 volume.

---

## 2. Book vs. Journal vs. Edition Distinction

- **Published Book vs. Field Journals**: The target text is the **published 1923 book** co-authored by Howard Carter and Arthur C. Mace (*The Tomb of Tut-Ankh-Amen: Discovered by the Late Earl of Carnarvon and Howard Carter*, Volume I), **not** Carter's unpublished excavation journals, diaries, or object cards (1922–1932, archived at the Griffith Institute, University of Oxford).
- **Volume & Edition Scope**:
  - **Primary source (1923 First US Edition)**: George H. Doran Company, New York, 1923 (334 pp. + front matter + 104 Burton plates; preserves British spellings such as *labours*, *honoured*, *equalled*). Digitized from MIT Libraries by Internet Archive (`tomboftutankhame00cart_1`, public domain — *No Copyright – United States*).
    - Source link: `https://archive.org/details/tomboftutankhame00cart_1`
  - **Secondary source (1923 First UK Edition, independent scan)**: Cassell and Company, Ltd., London, Toronto, Melbourne and Sydney, 1923. Digitized from Central Archaeological Library, New Delhi (`in.gov.ignca.17094`).
    - Source link: `https://archive.org/details/in.gov.ignca.17094`
  - **Excluded works**: Volume II (1927), Volume III (1933), and later abridged/reprint editions (Cooper Square 1963, Dutton 1972, Dover 1977 *The Discovery of the Tomb of Tutankhamen*).
  - **Comparable 1923 Book Negative Control**: G. Elliot Smith, *Tutankhamen and the Discovery of His Tomb* (London, 1923), Project Gutenberg eBook #59783 (`https://www.gutenberg.org/cache/epub/59783/pg59783.txt`).

---

## 3. Source Hashes & Exact OCR / Layout / Editorial Conventions

All third-party source texts are fetched on demand into `--cache-dir` outside git; no full book texts or large third-party blobs are committed to the repository.

### Cryptographic Hashes (SHA-256)

| Artifact | Size | SHA-256 |
|---|---|---|
| Raw `tomboftutankhame00cart_1_djvu.xml` (Doran 1923) | 5,333,993 B | `35f391b7419ff5f574b6c1cf3d2e83889ff8380b64e33c61daaa9f666417f70b` |
| Raw `tomboftutankhame00cart_1_djvu.txt` (Doran 1923) | 436,201 B | `05e90d80a0e4469f523156381764c219b571c656d83360fed2dfabbbdaf12f46` |
| Raw `tomboftutankhame00cart_1_page_numbers.json` | 66,992 B | `7559944d075498b447551108f71856979e546d79976f5c9460951f3917513da2` |
| **Primary cleaned `carter_vol1_clean.alpha`** | **261,680 chars** | **`c92f284252490b67dac39e16fba6e769da249e4ed683f9126869491cd1726073`** |
| Sensitivity `carter_vol1_raw_djvu.alpha` (unfiltered) | 284,914 chars | `2e398a0b57f6ce5f0d16710e968fd4da7fa5662981474212a345376b7d996865` |
| Secondary `17094_djvu.txt` (Cassell 1923 UK) | 431,150 B | `e7904dde8d1316f8bd71612135ad85cf71c8f442a80604bd5c4245d40ffe1eff` |
| Secondary `ignca_1923_raw.alpha` (Cassell 1923 UK A–Z) | 283,107 chars | `2f8f85fd64d140c70400899d837e58b84733f00201f74184f86aa548772b850a` |
| Control `pg59783.txt` (G. Elliot Smith 1923) | 154,822 B | `f90f6f8ff164f05d3f8515a88d4838ab397e8e3d97028b159384a1c6f7df2c99` |
| Control `smith_1923_clean.alpha` (PG boilerplate stripped) | 102,002 chars | `314e581babfe3be17521f922dab4ef8c7435cc01170355a7be23f13071199629` |

### Cleaning & Editorial Conventions (`prepare_corpus.py`)

1. **Included sections (247 text leaves)**: Dedication (leaf 13), Preface (leaves 15–27), Introduction / Biographical Sketch of Lord Carnarvon by Lady Burghclere (leaves 39–80), Chapters I–XI (leaves 83–309), and Appendix: Description of the Objects (leaves 312–380).
2. **Excluded material (85 skipped leaves inside section spans + front/back matter)**: Library stamps, covers/endpapers, title/copyright pages (leaves 1–12, 388–394), Table of Contents & List of Illustrations (leaves 29–36), Index (leaves 381–387), blank verso leaves, chapter half-title divider leaves, and interleaved photographic plate leaves (excluded cleanly because body text pages carry running headers at `y < 280` px whereas interleaved plate leaves do not; opening leaves of each section are explicitly whitelisted).
3. **Running header stripping**: Every XML `<LINE>` with minimum word `y < 280` px (274 header/page-number lines audited; 0 body lines dropped) is removed from the text stream and used only to extract printed page numbers for location mapping. This prevents mid-sentence splices across page breaks (verified on the p. 141→142 breach passage: `...inquired anx- / [142 THE TOMB OF TUT ANKH AMEN] / iously...` rejoins cleanly as `INQUIREDANXIOUSLY...` at offset `132,071`).
4. **Chapter headings**: Retained inline as printed on chapter-opening pages (only ~0.1% of volume length; noted explicitly where Tie #3 crosses the Chapter IV → Chapter V heading).
5. **Character normalization**: Unicode ligatures (`æ`, `œ`, `fi`, `fl`, `ff`, `ffi`, `ffl`) expanded and NFKD-decomposed to ASCII base letters; non-`A–Z` characters (spaces, punctuation, digits, line-break hyphens `¬`/`-`) stripped; uppercased to `[A-Z]`. **Zero manual OCR edits** are applied in the primary pipeline so extraction is 100% deterministic from the public Internet Archive XML.
6. **Sensitivity check**: The unfiltered `djvu.txt` A–Z stream (`284,914` chars, retaining TOC, plate captions, running headers, and Index) was also scanned and produced identical top-line results (`max_bc = 6/11`, `n_top_ties = 4`, `best_ene_among_ties = 1/13`, `max_total_24 = 8/24`).

### Section-by-Section Character Counts (`carter_vol1_clean.alpha`)

| Section | Leaves | Chars | Offset Span |
|---|---:|---:|---|
| Dedication | 1 | 456 | `[0, 456)` |
| Preface | 11 | 11,321 | `[456, 11777)` |
| Introduction (Lady Burghclere) | 42 | 51,411 | `[11777, 63188)` |
| Chapter I: The King and the Queen | 9 | 10,467 | `[63188, 73655)` |
| Chapter II: The Valley and the Tomb | 14 | 16,655 | `[73655, 90310)` |
| Chapter III: The Valley in Modern Times | 12 | 14,752 | `[90310, 105062)` |
| Chapter IV: Our Prefatory Work at Thebes | 12 | 13,859 | `[105062, 118921)` |
| Chapter V: The Finding of the Tomb | 12 | 13,312 | `[118921, 132233)` |
| Chapter VI: A Preliminary Investigation | 14 | 17,080 | `[132233, 149313)` |
| Chapter VII: A Survey of the Antechamber | 14 | 16,727 | `[149313, 166040)` |
| Chapter VIII: Clearing the Antechamber | 20 | 24,094 | `[166040, 190134)` |
| Chapter IX: Visitors and the Press | 11 | 12,886 | `[190134, 203020)` |
| Chapter X: Work in the Laboratory | 29 | 35,804 | `[203020, 238824)` |
| Chapter XI: The Opening of the Sealed Door | 11 | 13,237 | `[238824, 252061)` |
| Appendix: Description of the Objects | 35 | 9,619 | `[252061, 261680)` |
| **Total** | **247** | **261,680** | `[0, 261680)` |

---

## 4. Cipher Definitions, Ranking Protocol & Self-Verification

Definitions match [k4/data.py](../../k4/data.py) and [k4/ciphers.py](../../k4/ciphers.py) exactly:
- **Ciphertext**: Official 97-char K4 (`OBKRUO...UEKCAR`).
- **Cribs (both treated as exploratory, not newly blind)**:
  - `BERLINCLOCK`: 0-based `63..73` (len 11), CT = `NYPVTTMZFPK`.
  - `EASTNORTHEAST`: 0-based `21..33` (len 13), CT = `FLRVQQPRNGKSS`.
- **Alphabets**: `STD = ABCDEFGHIJKLMNOPQRSTUVWXYZ`, `KRYPTOS = KRYPTOSABCDEFGHIJLMNQUVWXZ`.
- **Cipher modes** (indices $c, k, p \in \{0,\dots,25\}$ in the active alphabet):
  - `vigenere`: $p = (c - k) \bmod 26$
  - `beaufort`: $p = (k - c) \bmod 26$
  - `variant`: $p = (c + k) \bmod 26$
- **Windows**: Fixed 97-character contiguous slices `T[s .. s+97)` for `s in 0..(L-96)`, tested both **forward** (`K[i] = T[s + i]`) and **reversed** (`K[i] = T[s + 96 - i]`).
- **Ranking rule**: Rank **strictly by `BERLINCLOCK`**. Report **all** top ties' `EASTNORTHEAST` scores.
- **Verification**:
  1. Built-in Rust roundtrip self-tests encrypt synthetic 97-char K4-crib plaintexts under all 12 `(variant × orientation)` modes using real volume slices and assert exact `bc=11, ene=13` recovery at the exact offset.
  2. `run_experiment.py` independently re-decrypts every top tie with `k4.ciphers` in Python and asserts exact 97-character plaintext and crib-score equality.

---

## 5. Results: Per-Variant Counts, Unique-Window Counts & All Top Ties

### Per-Variant × Orientation Summary (`carter_vol1_clean`, $W = 261{,}584$ unique windows)

| Variant | Orient. | Max BC | Max Total (24) | BC = 4 | BC = 5 | BC = 6 | BC ≥ 7 |
|---|---|---:|---:|---:|---:|---:|---:|
| `STD/vigenere` | fwd | 5 | 7 | 162 | 7 | 0 | 0 |
| `STD/vigenere` | rev | 5 | 7 | 133 | 2 | 0 | 0 |
| `STD/beaufort` | fwd | 5 | 7 | 119 | 5 | 0 | 0 |
| `STD/beaufort` | rev | **6** | 8 | 145 | 6 | **1** | 0 |
| `STD/variant` | fwd | 5 | 6 | 37 | 1 | 0 | 0 |
| `STD/variant` | rev | 5 | 6 | 117 | 4 | 0 | 0 |
| `KRYPTOS/vigenere` | fwd | **6** | 8 | 357 | 31 | **3** | 0 |
| `KRYPTOS/vigenere` | rev | 5 | 7 | 382 | 32 | 0 | 0 |
| `KRYPTOS/beaufort` | fwd | 4 | 7 | 55 | 0 | 0 | 0 |
| `KRYPTOS/beaufort` | rev | 5 | 8 | 167 | 5 | 0 | 0 |
| `KRYPTOS/variant` | fwd | 5 | 6 | 160 | 5 | 0 | 0 |
| `KRYPTOS/variant` | rev | 5 | 7 | 108 | 1 | 0 | 0 |

### Unique-Window Distribution (Best `BERLINCLOCK` across all 12 modes per source offset `s`)

| Best BC | 0 | 1 | 2 | 3 | 4 | 5 | 6 | ≥ 7 | Total Unique Windows |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Count | 1,030 | 105,853 | 128,875 | 23,786 | 1,937 | 99 | **4** | **0** | **261,584** |

### Positives: ALL Top Ties (`BERLINCLOCK = 6/11`, 4 ties / 4 unique windows)

1. **Tie #1 (Best tie by ENE)** — Offset `[246816, 246913)` | `fwd` | `KRYPTOS/vigenere` | **BC = 6/11** (`BERLBNLBOHJ`) | **ENE = 1/13** (`BBVPHOWWBPUQZ`) | Total = 7/24
   - **Location**: Chapter XI (*The Opening of the Sealed Door*), printed p. 251, IA leaf 303 (`https://archive.org/details/tomboftutankhame00cart_1/page/n302/mode/1up`).
   - **Verbatim passage**: *"der and admiration. The central portion of it consisted of a large shrine-shaped chest, completely overlaid with gold, and surmounted by a cornice of sacred"*
   - **Key (97)**: `NTHECENTRALPORTIONOFITCONSISTEDOFALARGESHRINESHAPEDCHESTCOMPLETELYOVERLAIDWITHGOLDANDSURMOUNTEDBY`
   - **PT (97)**: `FTFJFQORFATHPORYDNPVBBBVPHOWWBPUQZHWVLCKYNLGKQEMQVQAFSISSYOFYRTBERLBNLBOHJKXSFFNGSYLOAOQVJFYAIZZZ`

2. **Tie #2** — Offset `[68908, 69005)` | `rev` | `STD/beaufort` | **BC = 6/11** (`BTRWLCCTOCK`) | **ENE = 0/13** (`DHNNBKFCPHQAZ`) | Total = 6/24
   - **Location**: Chapter I (*The King and the Queen*), printed p. 79, IA leaf 87 (`https://archive.org/details/tomboftutankhame00cart_1/page/n86/mode/1up`).
   - **Verbatim passage**: *"their holy places overthrown, and their courts overgrown with weeds. I reconstructed their sanctuaries, I re-endowed the temples, and made them gifts of all"*
   - **Key (97, reversed)**: `NASELPMETEHTDEWODNEERISEIRAUTCNASRIEHTDETCURTSNOCERISDEEWHTIWNWORGREVOSTRUOCRIEHTDNANWORHTREVOSEC`
   - **PT (97)**: `ZZINRBPQNXNICMIDVIDDVDHNNBKFCPHQAZULLANMKMCZPIOPGEYZISKBOHXAJIVBTRWLCCTOCKSWOYFKAULXFQEXAZRKREQEL`

3. **Tie #3** — Offset `[118852, 118949)` | `fwd` | `KRYPTOS/vigenere` | **BC = 6/11** (`BRRLENCEOKV`) | **ENE = 0/13** (`CJJJCRZUBSQRG`) | Total = 6/24
   - **Location**: Chapter IV → Chapter V boundary, printed p. 128 → Chapter V opening, IA leaves 146 & 149 (`.../page/n145/mode/1up`, `.../page/n148/mode/1up`). Note: matches `BERLINCLOCK` across the inline chapter heading `...everyone. Chapter V...`.
   - **Key (97)**: `TORSTHATBRINGSUSTOTHEPRESENTSEASONANDTHERESULTSTHATAREKNOWNTOEVERYONECHAPTERVTHEFINDINGOFTHETOMBH`
   - **PT (97)**: `RPZULLLROGSXUKDEEATQFCJJJCRZUBSQRGXEGKSUICKEQVNUCKKCZSULDDTEHRFBRRLENCEOKVFFHVEGMRJKKQGJYLNDAULZG`

4. **Tie #4** — Offset `[200195, 200292)` | `fwd` | `KRYPTOS/vigenere` | **BC = 6/11** (`BERMJNCBOHB`) | **ENE = 0/13** (`PPJXLCQWTQGYR`) | Total = 6/24
   - **Location**: Chapter IX (*Visitors and the Press*), printed p. 207, IA leaf 249 (`https://archive.org/details/tomboftutankhame00cart_1/page/n248/mode/1up`).
   - **Verbatim passage**: *"if he had a succession of ten parties of visitors in the course of the morning, each expecting to be shown all over the office? Yet, surely, the claims of archaeology for considera-"*
   - **Key (97)**: `ECOURSEOFTHEMORNINGEACHEXPECTINGTOBESHOWNALLOVERTHEOFFICEYETSURELYTHECLAIMSOFARCHAEOLOGYFORCONSID`
   - **PT (97)**: `QZUSQZGKRDASJRTXKNUWJPPJXLCQWTQGYRWNLJICWGIISTHXNNNEHOSRTOFEGLABERMJNCBOHBLBXNXIJCXOXBGNYJSFSAPML`

---

## 6. Verification Against Original 1923 Page Scan & Second Independent Edition

1. **Direct Visual Page-Scan Verification (Tie #1, Doran 1923 p. 251, IA leaf 303)**:
   - Downloaded the original high-resolution scan (`https://archive.org/download/tomboftutankhame00cart_1/page/leaf303.jpg`) and visually verified lines 15–18: *"der and admiration. The central portion of it con- / sisted of a large shrine-shaped chest, completely over- / laid with gold, and surmounted by a cornice of sacred / cobras."*
   - **Result**: 97/97 characters match the printed 1923 page with **zero OCR errors**.
2. **Second Independent 1923 Edition (London: Cassell & Co., `in.gov.ignca.17094`)**:
   - All four top-tie passages appear verbatim in the 1923 UK edition (with minor OCR noise in the IGNCA scan such as `shrine-s Imped` on Tie #1).
   - Full scan of `ignca_1923_raw.alpha` (`283,107` chars) likewise yields `max_bc = 6/11` (5 unique windows), `best_ene_among_ties = 1/13`, `max_total_24 = 9/24`.

---

## 7. Negative-Control Calibration (Full Optimized Statistic)

We deliberately avoid reporting nominal single-window p-values for the winning window alone. Instead, we calibrate the **entire optimization** (all 261,584 windows × 2 orientations × 6 variants = 3,139,008 evaluations) via:

1. **1,000 Ciphertext-Multiplicity-Preserving Shuffles** (seeded deterministic Fisher-Yates permutations of `K4_CIPHERTEXT`, seed `0x4b34ca17e1231923`, preserving exact K4 letter counts):
   - Distribution of `shuf_max_bc`: `5`: 205, `6`: 719, `7`: 75, `8`: 1 (mean = 5.87, median = 6).
   - Distribution of `shuf_max_total_24`: `7`: 36, `8`: 643, `9`: 285, `10`: 33, `11`: 3.
   - Calibrated empirical p-values:
     - $p_{\text{emp}}(\max\text{BC} \ge 6) = (795 + 1) / 1001 = \mathbf{0.7952}$
     - $p_{\text{emp}}(\text{lex BC}=6, \text{ENE}_{\text{ties}} \ge 1) = (600 + 1) / 1001 = \mathbf{0.6004}$
     - $p_{\text{emp}}(\max\text{total}_{24} \ge 8) = (964 + 1) / 1001 = \mathbf{0.9640}$
2. **Comparable 1923 Book Negative Control** (G. Elliot Smith, *Tutankhamen and the Discovery of His Tomb*, 1923, PG #59783, 102,002 chars):
   - `max_bc = 6/11` (1 window, `ENE = 0/13`), `max_total_24 = 9/24` — matching Carter Vol. I on `BERLINCLOCK` and exceeding it on 24-char total despite being 2.6× shorter.

---

## 8. Reproduction

Requires Python 3.10+ (stdlib only + repo's `k4` package) and `rustc` (Rust stdlib only). Uses at most **2 logical cores** and completes in ~6 seconds once sources are cached:

```bash
python experiments/carter_volume_rk/run_experiment.py --shuffles 1000 --threads 2
```

Outputs are written to [results.json](results.json); downloaded third-party texts and the compiled binary stay in `--cache-dir` (system temp directory by default, outside git).
