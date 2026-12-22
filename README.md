# Kryptos K4 — Exhaustive Cryptanalysis & 3D Physical-Optics Research Archive

**English** | [日本語 (README.ja.md)](README.ja.md)

A reproducible, strictly controlled research archive investigating **K4**—the final unsolved 97-character passage on the **Kryptos** sculpture in the CIA headquarters courtyard (Langley, Virginia).

Across **313 registry entries (`H00` baseline + `H01`–`H312` controlled experiments)**, this repository pairs classical cryptanalysis, multi-threaded **Rust branch-and-bound / CSP / state-DAG solvers**, corpus-scale running-key scanners (**61,730 English Project Gutenberg books** + 41 primary historical transcripts), **full-scale 3D S-curve physical optics & specular caustics** (cross-checked in **Godot 4.7** headless 3D physics raycasting to `< 0.15 mm`), **exact `N = 98` (`7 × 14` complete-rectangle) & rule-driven null/effective-length proofs**, and **exact closures of Fleissner `10 × 10` ($4^{25}$) & `180°`/folding ($2^{49}$) grilles, Weltzeituhr 24-gon cylinders ($24! \times 24^3$), M-138-A/Chaocipher/tableau state machines, ACA word-boundary interrupted keys, and arbitrary $26!$ mixed-alphabet Quagmire III**.

> **Current Bottom Line (`H00`–`H312`)**  
> **Unconditionally recovered unknown K4 plaintext characters: `0 / 73`.**  
> Every investigated hypothesis is machine-classified in [`experiments/registry.json`](experiments/registry.json) so researchers can immediately distinguish **mathematically proven zero-solution closures (`exact`)** from **matched-control statistical non-identifiability (`statistical`)** and **bounded search non-detections (`heuristic_search`)**—preventing redundant searches and separating genuine structural constraints from 24-crib overfitting.

---

## Table of Contents

1. [Registry Summary & Evidence Taxonomy](#1-registry-summary--evidence-taxonomy)
2. [Canonical Dataset & Physical Sculpture Geometry](#2-canonical-dataset--physical-sculpture-geometry)
3. [Experimental Protocol & Anti-Overfitting Controls](#3-experimental-protocol--anti-overfitting-controls)
4. [Exhaustive Map of Investigated Domains (`H00`–`H312`)](#4-exhaustive-map-of-investigated-domains-h00h312)
   - [4.1 Classical Polyalphabetic, Wide Transposition CSP & Fractionation](#41-classical-polyalphabetic-wide-transposition-csp--fractionation)
   - [4.2 Double Incomplete Columnar Transposition Closure (`H125`, `H279`–`H282`, `H287`)](#42-double-incomplete-columnar-transposition-closure-h125-h279h282-h287)
   - [4.3 Matrix / Affine Hill Ciphers & Secret Letter Bijections](#43-matrix--affine-hill-ciphers--secret-letter-bijections)
   - [4.4 Corpus-Scale (61,730 Books) & Primary-Source Running Keys (`H300`)](#44-corpus-scale-61730-books--primary-source-running-keys-h300)
   - [4.5 Engraving Error Robustness & Exact `N = 98` (`7 × 14`) Dropped-Character Proofs (`H285`)](#45-engraving-error-robustness--exact-n--98-7--14-dropped-character-proofs-h285)
   - [4.6 Full-Scale 3D S-Curve Physical Optics, Specular Caustics & `X LAYER TWO` (`H283`–`H284`)](#46-full-scale-3d-s-curve-physical-optics-specular-caustics--x-layer-two-h283h284)
   - [4.7 Crib Parity, Width-9 Progression, Digraph Couplings & Conditional Equivalences (`H143`–`H278`)](#47-crib-parity-width-9-progression-digraph-couplings--conditional-equivalences-h143h278)
   - [4.8 Statistical Baselines & Published Literature Audits](#48-statistical-baselines--published-literature-audits)
   - [4.9 Physical Devices, Stateful/Tableau Masking, Effective-Length Nulls, Turning Grilles, Weltzeituhr 24-Gon & Arbitrary $26!$ / Word-Interrupted Closures (`H286`–`H312`)](#49-physical-devices-statefultableau-masking-effective-length-nulls-turning-grilles-weltzeituhr-24-gon--arbitrary-26--word-interrupted-closures-h286h312)
5. [Unfalsified Frontier (What Remains Genuinely Open)](#5-unfalsified-frontier-what-remains-genuinely-open)
6. [Repository Architecture & Guide for Non-Japanese Readers](#6-repository-architecture--guide-for-non-japanese-readers)
7. [Quick Start, Independent Verification & 3D Simulators](#7-quick-start-independent-verification--3d-simulators)
8. [License, Third-Party Rights & Non-Commercial Research Notice](#8-license-third-party-rights--non-commercial-research-notice)

---

## 1. Registry Summary & Evidence Taxonomy

All 313 entries in [`experiments/registry.json`](experiments/registry.json) carry both an outcome `status` and a strict `evidence` classification (rules defined in [`AGENTS.md`](AGENTS.md)):

| Field | Value | Count | Meaning |
| --- | --- | ---: | --- |
| **`evidence`** | `exact` | **191** | Exhaustive / mathematically lossless proof over the stated parameter space (`0` solutions, or exact forced-letter equivalence proof, with `0` timeouts/cutoffs). |
| **`evidence`** | `statistical` | **74** | Out-of-sample / holdout statistical test calibrated against planted positive controls and frequency-preserving shuffle negative controls. |
| **`evidence`** | `mixed` | **35** | Combines an `exact` algebraic/CSP domain reduction with `statistical` holdout or Hungarian global-maximum evaluation on surviving candidates. |
| **`evidence`** | `heuristic_search` | **9** | Bounded beam search, simulated annealing, or compute-capped exploration (non-detection does **not** constitute a mathematical exclusion; major SA families subsequently closed via exact proofs in `H286`–`H312`). |
| **`evidence`** | `analysis` | **4** | Baseline statistical profiling and primary-source archival verification. |
| **`status`** | `ruled_out` | **147** | Hypothesis family rejected across its entire specified scope. |
| **`status`** | `ruled_out_standalone` | **23** | Ruled out as a standalone single-stage mechanism (leaves multi-layer compositions to dedicated follow-up proofs). |
| **`status`** | `reference` | **143** | Foundational baseline, conditional forced-letter equivalence, identifiability bound, or statistical calibration study. |

---

## 2. Canonical Dataset & Physical Sculpture Geometry

To eliminate transcription drift, every experiment imports canonical constants directly from [`k4/data.py`](k4/data.py) and [`k4/sculpture_layout.py`](k4/sculpture_layout.py).

### 2.1 Ciphertext & Published Cribs

- **Ciphertext (`N = 97`, prime length; Friedman IoC = `0.03608` vs. `0.03846` uniform random / `0.0667` English)**:
  ```text
  OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWATJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR
  ```
- **Known Plaintext Cribs (24 characters total; 73 unknown positions remaining)**:

  | Crib | Length | 1-Based Positions | Python 0-Based Slice | Ciphertext Segment | Self-Encrypting Position |
  | --- | ---: | :---: | :---: | :---: | :---: |
  | `EASTNORTHEAST` | 13 | `22..34` | `[21:34]` | `FLRVQQPRNGKSS` | Pos `33` (`0`-idx `32`): `S → S` |
  | `BERLINCLOCK` | 11 | `64..74` | `[63:74]` | `NYPVTTMZFPK` | Pos `74` (`0`-idx `73`): `K → K` |

- **Primary-Source Provenance ([`notes/verified_clues.md`](notes/verified_clues.md))**:
  - Distinguishes verbatim creator records (Jim Sanborn's 2005–2025 statements, alignment diagrams, November 2025 letter, *Antipodes* cross-check in [`notes/antipodes_comparison.md`](notes/antipodes_comparison.md), and *Cyrillic Projector* precedent in [`notes/cyrillic_projector.md`](notes/cyrillic_projector.md)) from secondary journalist phrasing (e.g., direct positional mapping remarks in press articles do **not** come from a primary statement by Sanborn ruling out transposition).
  - All 97 K4 characters match *Antipodes* verbatim, making accidental post-design mis-carving unlikely (while deliberate or pre-cut omissions such as K2's dropped `S` are tested explicitly in [`H102`](experiments/ciphertext_error_robustness/REPORT.md), [`H106`](experiments/ciphertext_error_autokey_columns/REPORT.md), and [`H285`](experiments/n98_dropped_char_double_exact/REPORT.md)).

### 2.2 Alphabets & Physical Copper Screen Layout

- **Standard Alphabet (`STD_ALPHABET`)**: `ABCDEFGHIJKLMNOPQRSTUVWXYZ`
- **Keyed Tableau Alphabet (`KRYPTOS_ALPHABET`)**: `KRYPTOSABCDEFGHIJLMNQUVWXZ`
- **Left Cipher Panel (28 rows)**: K4 occupies the bottom 4 rows immediately after K3's trailing `?` on Row 25:
  - Row 25, cols `28..31` (4 chars): `OBKR`
  - Row 26, cols `1..31` (31 chars): `UOXOGHULBSOLIFBBWFLRVQQPRNGKSSO`
  - Row 27, cols `1..31` (31 chars): `TWTQSJQSSEKZZWATJKLUDIAWINFBNYP`
  - Row 28, cols `1..31` (31 chars): `VTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR`
- **Right Vigenère Tableau Panel (28 rows)**: Contains outer standard `A–Z` header/index borders (`STD`) framing an inner `KRYPTOS`-keyed body (normally 31 columns wide, except Row 15—the `N` row—which carries an anomalous trailing **`Extra L`** at column 32, aligning across the center seam with the raised/misaligned `YAR` letters on Row 15 of the left panel; cataloged in [`notes/marker_inventory.md`](notes/marker_inventory.md)).

---

## 3. Experimental Protocol & Anti-Overfitting Controls

High-degree-of-freedom classical ciphers easily produce spurious 24/24 crib matches whose remaining 73 characters are gibberish. Every major experiment in this archive enforces four structural safeguards:

1. **Two-Stage Split-Crib Blind Holdout (`Stage 1: EASTNORTHEAST → BERLINCLOCK`)**
   - When evaluating predictive power or model selection, the solver receives **only** the 13-character `EASTNORTHEAST` crib (`22..34`).
   - Candidate ranking, English n-gram scoring (computed strictly outside the held-out span `[64..74]`), and tie-breaking are frozen before exposing `BERLINCLOCK` (`64..74`), which is scored **exactly once** blindly (`0..11` character matches).
   - `Stage 2` then performs an exhaustive exact satisfaction check against all 24 known crib characters (`unresolved = 0`).
2. **Matched Positive & Frequency-Preserving Negative Controls**
   - **Planted Positive Controls**: Out-of-sample real English passages encrypted with hidden keys, primers, and permutations (including dropped-character 98→97 mutations in `H285` and 3D ray/caustic projections in `H283`–`H284`) are fed blindly into the exact same pipeline to verify `0` false negatives and measure true unknown-plaintext recovery (`?/73` chars).
   - **Shuffle Negative Controls**: Random permutations of K4 preserving its exact 97-letter frequency multiset undergo the identical search space, compute budget, and scoring function to measure empirical false-positive rates.
3. **Startup Small-Instance Brute-Force Oracles**
   - Complex Rust bit-parallel / state-DAG / branch-and-bound solvers execute automated startup self-tests against naive full enumeration on toy parameters (e.g., modulus $M=5, N=19$ in `H280`; 1-char deletion $N=14 \to 13$ across 400 cases in `H285`; 216–960 brute-force layer checks in `H284`) before touching real K4.
4. **Zero-Shared-Code Independent Re-Encryption (`verify.py`)**
   - Witness plaintexts and all positive-control recoveries are stored with explicit direction, alphabet, key/primer, and incomplete-grid remainder conventions, then re-encrypted from scratch across all 97 (or 98) positions by an independent `verify.py` script producing [`verification.json`](experiments/n98_dropped_char_double_exact/verification.json).

---

## 4. Exhaustive Map of Investigated Domains (`H00`–`H312`)

| Domain | Representative IDs | Scope & Key Scale | Outcome & Evidence |
| --- | --- | --- | --- |
| **Wide Single Transposition & Classical Systems** | `H01`–`H101`, `H105`, `H116`–`H120`, `H124`, `H295` | Wide columnar $w=10..16$ ($2.23\times 10^{13}$), block $B=2..14$ ($4.06\times 10^{13}$), VIC staircase $w=7..10$, Nicodemus, AMSCO $w=3..16$, progressive/Autokey×$w=9..14!$, $132,989$ keyed Q3 ($6.53\times 10^{14}$), $5\times 5$ Bifid ($25! \times 96$ periods), dual-keyword ($7.74\times 10^{48}$) | **`0` solutions (`exact`)** |
| **Double Incomplete Columnar & 3-Layer Sandwiches** | `H92`, `H125`, `H279`–`H282`, `H286`–`H287`, `H297` | Arbitrary $(\pi_1,\pi_2) \in S_{w_1}\times S_{w_2}$ × all 4 directions × all 3 layers (`T1→Sub→T2`), `PolySub1→Trans(105,982)→PolySub2` ($p_1+p_2\le 21$), and reverse `Trans1→PolySub→Trans2` ($15,362^2 = 2.36\times 10^8$ pairs) | **`0` solutions (`exact` / `mixed`)** |
| **Matrix / Invertible Affine Hill** | `H04`, `H104`, `published_matrix_followup` | Arbitrary secret $S_{26}$ bijection $2\times 2$ affine Hill & chaining modes; all $132,989^2 \times 3 = 5.306\times 10^{10}$ ordered dictionary pairs for $3\times 3$ affine Hill | **`0` solutions (`exact`)** |
| **Gutenberg, Gapped & Primary Running Keys** | `H107`–`H115`, `H121`–`H123`, `H126`–`H129`, `H300` | **61,730 English Gutenberg books**; gapped / interrupted 41 primary-source streams (2.21M chars) × **105,982 routes** × 832 shift-equations & arbitrary $S_{26}$ | **Fixed/Gapped: `0` (`exact`); Free $S_{26}$: noise (`statistical`)** |
| **1-Char Error, `N = 98` (`7×14`) & Effective-Length Nulls** | `H102`, `H103`, `H106`, `H109`, `H285`, `H307`–`H309` | 1-char error proofs; **all 294 `N=98` drop hypotheses** (`1.516\times 10^{13}$ nodes); phantom word-space key-stepping; 6 frame-stripped composite cores (`98,96,93,92`); **all 78 rule-driven non-crib null removals** × all $25!$ `5×5` Bifid & primary RK | **`0` solutions (`exact`)** |
| **3D S-Curve Optics, Caustics & `LAYER TWO`** | `H148`, `H283`, `H284` | Godot 4.7 `<0.145 mm` 3D mesh raycast; **20,794,967** 3D shadow-ribbon orders; **1,180,790** concave specular caustic focal-inversion orders; **21,759** diurnal solar keys; 360 3D-visual × $w=2..9!$ matrix `LAYER TWO` compositions | **`0` solutions (`exact`)** |
| **Turning Grilles, Weltzeituhr 24-Gon, Devices & $S_{26}$ Q3** | `H288`–`H299`, `H301`–`H306`, `H310`–`H312` | Fleissner `10×10` ($4^{25}\times 16$) & `180°`/flip ($2^{49}\times 104$ = **$7.59\times 10^{16}$ grilles**); Weltzeituhr **all $24!$ faces × $24^3$ ring rotations**; M-138-A/Chaocipher/Phillips/Wheatstone; `Extra L` tableau chain & cross-keys; ACA word-interrupted & **all $26!$ Q3** × 107,490 routes | **`0` solutions (`exact`; underdetermined tails = noise `mixed`)** |
| **Crib Parity, Width-9 & Digraph Equivalences** | `H143`–`H278` | 136 experiments testing mod-2 crib parity, width-9 progression (`36=O, 40..42=LAN`), digraph repeats (`43..44=ST`), and remote equivalence `45=H ⇔ 48=R ⇔ P[3]=P[39]=P[75]` against blind holdouts & 48-book corpora | **Conditional proofs (`exact`) + indistinguishable in blind holdouts (`statistical`)** |

---

### 4.1 Classical Polyalphabetic, Wide Transposition CSP & Fractionation

- **Wide Single Columnar & Periodic Block CSPs**:
  - [`H88`](experiments/h88_rust_wide_columnar_csp/): Multi-threaded Rust CSP branch-and-bound over all $w!$ single incomplete columnar permutations for widths **$w = 10..16$** ($16! = 2.09 \times 10^{13}$) × periodic polyalphabetic ($p = 1..12$, `STD`/`KRYPTOS`, Vigenère/Beaufort/Variant Beaufort, both operation orders): **22.3 trillion configurations proven UNSAT in 0.86 s**.
  - [`H100`](experiments/h100_rust_block_trans_csp/): Periodic block transpositions ($B = 2..14$) × periodic polyalphabetic ($p = 1..12$, **40.6 trillion configurations**) plus rotating-block variants (1.02 billion configurations): **`0` solutions (`exact`)**.
- **Historical Manual & Agency Hybrid Ciphers**:
  - **VIC Staircase + Periodic**: All column orders for widths $w = 7..9$ ($1.437 \times 10^8$ settings, [`experiments/vic_staircase_exact/`](experiments/vic_staircase_exact/)) and width $w = 10$ ($3,628,800$ permutations, $1.277 \times 10^9$ evaluations, [`experiments/vic_staircase_width10/`](experiments/vic_staircase_width10/)), $p = 2..12$: **`0` solutions (`exact`)**.
  - **Nicodemus Cipher**: Full 5-row unpadded Nicodemus for widths $w = 8..10$ ($4,032,000$ orders × standard + 11 variants, [`experiments/nicodemus_coupled_exact/`](experiments/nicodemus_coupled_exact/)) and under any single ciphertext character substitution ($48,384,000$ settings, [`experiments/nicodemus_one_error/`](experiments/nicodemus_one_error/)): **`0` solutions (`exact`)**.
  - **AMSCO & Myszkowski**: Complete AMSCO × periodic closure across widths $w = 3..16$ (5,952 settings, [`experiments/amsco_exact_recovery/frontier_closure/REPORT.md`](experiments/amsco_exact_recovery/frontier_closure/REPORT.md)); Myszkowski tied-column transposition × unknown-primer `PT/CT-Autokey` ([`experiments/myszkowski_autokey/PT_AUTOKEY_REPORT.md`](experiments/myszkowski_autokey/PT_AUTOKEY_REPORT.md)).
  - **Classical & Periodic Gromark**: Exhaustive forced-plaintext domain audit across surviving 5-digit primers ([`experiments/gromark_forced_plaintext/`](experiments/gromark_forced_plaintext/), [`experiments/periodic_gromark/`](experiments/periodic_gromark/), and Gromark × crib-parity incompatibility `H144`).
- **Keyed Quagmire III & Dual-Keyword Superencipherment**:
  - [`H101`](experiments/h101_dual_keyword_superencipher.py): Bipartite cycle-consistency proof eliminating $7.74 \times 10^{48}$ additive dual-keyword superencipherment keys ($K_1[i \bmod p_1] \pm K_2[i \bmod p_2]$) + non-commutative `STD ↔ KRYPTOS` 169k dictionary sweep (`0` solutions).
  - [`H105`](experiments/quagmire3_keyed_trans_exact/REPORT.md): Keyed-alphabet Quagmire III × transposition across all **132,989 dictionary alphabets × 20,860 routes × $p = 2..12$** ($1.22 \times 10^{11}$ settings) and **79 sculpture-thematic alphabets × all $w = 8..14$ permutations × $p = 2..12$** (**$6.53 \times 10^{14}$ configurations, `0` cutoffs, `0` solutions**). Residual unconstrained Q3 parameterizations (`199` surviving settings) were proven to allow all 26 letters `A–Z` at every one of the 73 unknown sites (`0` forced unknown letters, [`experiments/q3_199_letter_domains/REPORT.md`](experiments/q3_199_letter_domains/REPORT.md)).
- **Fractionation, Tableau State Machines & Stream Ciphers**:
  - [`H124`](experiments/standard_bifid5x5_outer_exact/): Standard $5 \times 5$ Delastelle Bifid across **arbitrary $25!$ grids** × all 96 Bifid periods ($bp = 2..97$) × letter-merge conventions × outer polyalphabetic dictionaries & $p = 2..5$ full keys (`0` solutions, `exact`).
  - 26-letter non-square digraphs ($2 \times 13, 3 \times 9$ Playfair/Two-Square & 2-round Feistel, `H93`/`H118`), $2 \times 13$ mixed-radix bitplanes (`H96`), 2D Polybius coordinate shear/cross-Bifid (`H99`), right-tableau 30/31-column `Extra L` boundary-overrun state machines ([`H119`](experiments/tableau_boundary_step_exact/)), dynamic 2-channel trigger masking ([`H116`](experiments/dynamic_channel_switch/)), and hand-computable stream/PRNG ciphers (RC4-26, Solitaire/Pontifex, LCG, Lagged Fibonacci, `H98`): all **`0` solutions (`exact`)**.

---

### 4.2 Double Incomplete Columnar Transposition Closure (`H125`, `H279`–`H282`, `H287`)

Motivated by K3's 2-stage transposition, K1/K2 keyword lengths (`PALIMPSEST`=10, `ABSCISSA`=8, `KRYPTOS`=7, `BERLIN`=6), and K2's `X LAYER TWO`, this series closed padding-free double incomplete columnar transposition $T_1(w_1, \pi_1) \circ T_2(w_2, \pi_2)$ over **all arbitrary permutation pairs $(\pi_1, \pi_2) \in S_{w_1} \times S_{w_2}$**, **all 4 transposition directions** (`fwd_fwd`, `inv_inv`, `fwd_inv`, `inv_fwd`), and **all 3 substitution layers**—explicitly including the middle sandwich layer **`T1 → Sub → T2`**:

1. **Homogeneous Periodic Closure ([`H125`](experiments/double_col_nonconsecutive_exact/REPORT.md), [`H279`](experiments/double_col_same_and_k12_closure/REPORT.md))**:
   - Closed equal-width arbitrary pairs `(6,6), (7,7), (8,8), (9,9)` (up to $9! \times 9! = 131,681,894,400$ pairs), non-consecutive pairs `(7,9), (9,7), (7,10), (10,7), (8,10), (10,8)` ($1.463 \times 10^{11}$ pairs), and consecutive short-period gaps `(7,8), (8,7), (8,9), (9,8)` across $p = 2..12$ (`0` solutions, `0` timeouts; 5/8 blind positive controls predicted `11/11` `BERLINCLOCK` characters from `EASTNORTHEAST` alone).
2. **Unknown-Primer `PT-Autokey` & `CT-Autokey` Closure ([`H280`](experiments/double_col_autokey_exact/REPORT.md))**:
   - Core 9 thematic width pairs `(6,6), (7,7), (8,8), (7,8), (8,7), (7,10), (10,7), (8,10), (10,8)` × all 4 directions × all 3 layers × `PT/CT-Autokey` × `STD`/`KRYPTOS` × 3 cipher variants × **all $26^L$ unknown initial primers for $L = 1..12$** (**15,552 exact configurations**, $6.93 \times 10^9$ DAG/monotone-lattice nodes on real K4 + $3.52 \times 10^{10}$ on shuffles): **`15,552 / 15,552` exact zero (`0` timeouts)**; `6/6` blind Stage-2 positives uniquely recovered with `0` forced-letter errors.
3. **On-Sculpture Primary Running Key × Wide Double Transposition ([`H281`](experiments/double_trans_sculpture_rk_exact/REPORT.md))**:
   - All **29 on-sculpture primary streams** (15,226 directed 97-char windows from panel rows/cols, K1–K3 plaintexts, K0 entrance Morse variants, right-tableau direct/mirror overlays, and word-level extractions) × **20 homogeneous & heterogeneous tableau equations** × **346 thematic/K3-rotation stages $\tau$ × all $w!$ column orders for $w = 2..14$** ($14! = 8.72 \times 10^{10}$) across all 6 composition orders (**$1.188 \times 10^{20}$ equivalent configurations**): **`0` solutions (`exact`)**; `8/8` Stage-1 blind positives scored $\ge 8/11$ on held-out `BERLINCLOCK`.
4. **Right-Tableau Heterogeneous Lookup (`STD` Border × `KRYPTOS` Body) × Double Columnar ([`H282`](experiments/double_col_tableau_hetero_exact/REPORT.md))**:
   - Models the physical right tableau as used in Sanborn's *Cyrillic Projector* (Quagmire I/II lookup between outer `STD` headers and inner `KRYPTOS` body, which naturally resolves K4's `S→S` and `K→K` self-encryptions without zero keys):
     - **Part A**: Heterogeneous periodic $p = 2..12$ across 13 width pairs (6,864 non-redundant settings = 27,456 schedules).
     - **Part B**: All **32 heterogeneous `PT/CT-Autokey` rules including nonlinear cross-axis feedback** across $L = 1..12$ unknown primers and 4 core width pairs (18,432 settings).
     - Result: **`25,296 / 25,296` exact zero (`0` timeouts)**; `7/8` Stage-1 blind positives passed $\ge 8/11$ on `BERLINCLOCK`.

---

### 4.3 Matrix / Affine Hill Ciphers & Secret Letter Bijections

- **Arbitrary Secret Bijection $2 \times 2$ Invertible Affine Hill ([`experiments/published_matrix_followup/REPORT.md`](experiments/published_matrix_followup/REPORT.md))**:
  - Tests Bauer, Link & Molle (2016) / Teseleanu (2020) secret-letter-numbering Hill conjectures over $\mathbb{Z}_{26}$ using a shared arbitrary bijection $\phi \in S_{26}$ for PT and CT, arbitrary invertible $2 \times 2$ matrix, optional translation vector, both pair alignments, and CBC/chaining variants. Coupled $(\bmod\ 2, \bmod\ 13)$ residue-bijection constraints prove **strictly `0` solutions (`exact`)**.
- **All-Dictionary × All-Dictionary $3 \times 3$ Invertible Affine Hill ([`H104`](experiments/hill3_all_dictionary_pairs/REPORT.md))**:
  - Sweeps every ordered pair $(A_P, A_C)$ from the 132,989-alphabet dictionary catalog across all 3 block alignments (**$132,989^2 \times 3 = 53,058,222,363$ configurations**, zero cutoffs): **`0` solutions compatible with the 24 cribs (`exact`)**, while `6/6` synthetic positives recovered their true plaintexts.

---

### 4.4 Corpus-Scale (61,730 Books) & Primary-Source Running Keys (`H300`)

- **Full English Project Gutenberg Running-Key Sweep ([`H126`–`H128`](experiments/gutenberg_rk/REPORT.md), [`experiments/initials_rk/REPORT.md`](experiments/initials_rk/REPORT.md))**:
  - **`H126` (Fixed `STD` / `KRYPTOS` Tables + Periodic Superencipherment $p \le 12$)**: Rust streaming archive scanner over **61,730 English Gutenberg books** × 92 routes ($\approx 9.5 \times 10^{12}$ settings): **`0` hits (`exact`)**.
  - **`H127` (Arbitrary Monoalphabetic Table $S_{26}$)**: Across $1.716 \times 10^{10}$ 97-character windows, 911 windows satisfy pairwise crib consistency ($\approx 0.053$ hits per million key characters—matching theoretical random expectation and frequency-preserving shuffle controls; none yield coherent English outside the 24 cribs, `statistical`).
  - **`H128` (Word-Initial Acrostic Running Keys)**: First letters of consecutive words across **61,678 Gutenberg books** ($\approx 2.1 \times 10^{12}$ settings) and K1–K3 plaintexts (up to arbitrary $S_{26}$): **`0` solutions (`exact`)**.
- **Targeted Historical & Sculpture Primary Corpora**:
  - Howard Carter *The Tomb of Tut-Ankh-Amen* Vol. 1 (1923 US edition, [`experiments/running_key_followup/symbolic_routes/REPORT.md`](experiments/running_key_followup/symbolic_routes/REPORT.md)), Vols. 2 & 3 ([`H107`](experiments/carter_vol23_rk/)), and 14 Griffith Institute excavation journals/diaries by Carter & Mace ([`H111`](experiments/carter_journals_rk/)).
  - Berlin historical documents (Reagan 1987 Brandenburg Gate, JFK 1963, Schabowski Nov 9, 1989 press conference, Weltzeituhr texts, [`H112`](experiments/berlin_docs_rk/)).
  - K0 entrance Morse code transcripts ([`H114`](experiments/k0_morse_exact/)), K1–K3 operationalized plaintext instructions ([`H129`](experiments/k123_instructions_exact/)), primary corpora coupled with single columnar $w = 2..14$ ([`H123`](experiments/rk_wide_columnar/)), and 1–2 character error/omission-tolerant scans ([`H115`](experiments/rk_error_tolerant_exact/)): all **`0` solutions (`exact`)**.

---

### 4.5 Engraving Error Robustness & Exact `N = 98` (`7 × 14`) Dropped-Character Proofs (`H285`)

- **Single-Character Engraving Errors (`H102`, `H103`, `H106`, `H109`)**:
  - Single columnar ($w = 2..14$) and AMSCO ($w = 3..14$) × periodic ($p = 2..12$) remain **`0`-solution (`exact`)** under any 1-character deletion, insertion, or substitution ([`experiments/ciphertext_error_robustness/REPORT.md`](experiments/ciphertext_error_robustness/REPORT.md)), as well as under any 2-character crib mismatch (`H109`).
  - Single columnar ($w = 2..12$) × `PT/CT-Autokey` ($L = 1..12$, 48 variants) across all 706 single-error hypotheses (4,480,704 exact jobs, `0` cutoffs): **`0` solutions (`exact`)** ([`experiments/ciphertext_error_autokey_columns/REPORT.md`](experiments/ciphertext_error_autokey_columns/REPORT.md)).
- **`H285` — Exact `N = 98` (`7 × 14` Complete Rectangle) 1-Dropped-Character Proof ([`experiments/n98_dropped_char_double_exact/REPORT.md`](experiments/n98_dropped_char_double_exact/REPORT.md))**:
  - Directly tests the long-standing hypothesis combining Ed Scheidt's 2005 WIRED remark (*"I think there are 98 characters left"*), Sanborn's actual omission of 1 letter (`S`) when cutting K2, and the fact that **$N = 98 = 7 \times 14 = 14 \times 7 = 2 \times 49$** forms a **zero-remainder complete rectangle** (making `7×7` double columnar completely balanced with 14 rows per column in both stages, unlike prime $N = 97$).
  - Evaluates **all 98 deletion sites $d \in \{0..97\} \times 3$ crib-shift alignments = 294 drop hypotheses**:
    - **Part A (K3-Lineage Factor-Rectangle Multi-Stage Rotations)**: **6,137** unique 1- to 3-stage 90°/180° rotations, boustrophedon, diagonal, and spiral permutations on `2×49, 7×14, 14×7, 49×2` × ($S_{26}$, homogeneous/heterogeneous periodic $p = 1..14$, all 64 Autokey rules $L = 1..12$ branching over all 26 dropped letters $C^{(98)}_d$, and 13,920 98-char sculpture primary windows).
    - **Part B (Heterogeneous Right-Tableau Single Columnar)**: Outer `STD` × inner `KRYPTOS` periodic ($w = 2..11, p = 2..10$) and all 32 nonlinear cross-axis `PT/CT-Autokey` rules ($w = 2..10, L = 1..10$).
    - **Part C (`Slot98` `u128` Bit-Parallel Double Columnar)**: Exploits the invariant that any periodic key slot across all 98 deletion sites demands at most 3 distinct key values, packing 98 drop sites simultaneously into a 68-byte `Slot98` (`u128`) state in [`n98_solver.rs`](experiments/n98_dropped_char_double_exact/n98_solver.rs). Searches 8 core width pairs **`(6,6), (6,7), (7,6), (6,8), (8,6), (7,7), (7,8), (8,7)`** × all 4 directions × all 3 layers × homogeneous/heterogeneous periodic $p = 2..9$ (**$1.546 \times 10^{11}$ `Slot98` nodes $\approx 15.16$ trillion single-drop nodes**).
  - Result: **`0` solutions on real K4 (`unresolved = 0`, `exact`)**; `6/6` planted 98→97 positive controls (including exact `7×7` middle-sandwich `T1_S_T2`) recovered their exact drop index $d$ and full 98-character plaintexts (`0/0` hits across 5 shuffles).

---

### 4.6 Full-Scale 3D S-Curve Physical Optics, Specular Caustics & `X LAYER TWO` (`H283`–`H284`)

Rather than treating the copper screen as a flat 2D sheet, [`H283`](experiments/s_curve_3d_optics_exact/REPORT.md) and [`H284`](experiments/s_curve_3d_caustic_and_layer2/REPORT.md) model the full-scale **3D S-curved copper sculpture** in the CIA courtyard ($38.9517^\circ\text{N}, 77.1467^\circ\text{W}$):

- **3D Geometric Finding & Godot 4.7 Physics Cross-Validation (`H283`)**:
  - Under the true physical mirror-opposed seam geometry confirmed from CIA photographs ([`experiments/sculpture_tableau_alignment/REPORT.md`](experiments/sculpture_tableau_alignment/REPORT.md)), where Row 15's 32nd-column **`Extra L`** sits immediately adjacent to the center vertical weld ($s \approx 0.515$), **a 3D straight sightline from the raised left-panel letters `YAR (15, 4..7)` through the `Extra L (15, 32)` passes completely unoccluded by the convex left lobe for every S-curve depth amplitude $A > 0$, striking the concave right tableau at `(15, 6..8) = 'L', 'M', 'N'`**.
  - Cross-checked against a 720-segment double-sided 3D triangle mesh in **Godot 4.7.2 headless physics (`intersect_ray`)**: **`0 / 291` ray-hit discrepancies, maximum 3D intersection difference `0.145 mm`**.
- **Exhaustively Ruled-Out 3D Optical & Two-Layer Mechanisms (`0` hits, `unresolved = 0`, `exact`)**:
  - **Direct 3D Rays & V-Folded Shadow Ribbons ([`H283`](experiments/s_curve_3d_optics_exact/REPORT.md))**: Inter-lobe 3D sightline/parallel-ray keying (affine-invariant across curve amplitude $A$); **20,794,967** non-planar V-folded 3D shadow-ribbon & light/dark grille permutations × ($S_{26}$, periodic $p = 1..12$, all 64 Autokey rules $L = 1..8$, and 15,174 primary RK windows); justified-row 3D cylinder rewrapping (39,962 keys); 805,378 3D self-occlusion & petrified-tree shadow-stencil RK windows; and 1,154 shadow-boundary 2-channel periodic masks (`9/9` blind positives recovered).
  - **Concave Specular Caustics, Diurnal Solar Keys & `X LAYER TWO` ([`H284`](experiments/s_curve_3d_caustic_and_layer2/REPORT.md))**:
    - *Mechanism A (Specular Reflection Caustics)*: Treating the concave copper lobes as vertical cylindrical mirrors where reflected azimuth rotates at $2\times$ surface-normal rotation, rays cross and invert at the focal caustic envelope ($R/2$), generating **1,180,790** ground-projection reading orders in which upper K4 rows (`R25–R26`) invert right-to-left past the focal line while the bottom row (`R28`) stays left-to-right—orders provably unreachable by any planar or linear 3D projection.
    - *Mechanism B (Langley Diurnal Solar Trajectory & Terminator Passage)*: **21,759** time-varying 97-character tableau keys across 25 solar declinations (including Nov 3, 1990 dedication, Nov 9 Berlin Wall, Oct 18 Dunin observation, solstices/equinoxes) × 25 installation yaw angles.
    - *Mechanism C (`X LAYER TWO` — Sanborn 3D Visual Layer $\tau$ × Scheidt Matrix Layer $\sigma$)*: Composes 360 representative 3D visual permutations (pure/tilted V-fold ribbons, caustic row-inversions, 3D shadow grilles) with **all $w!$ incomplete columnar permutations for $w = 2..9$** across all 6 composition orders × (homogeneous/heterogeneous periodic $p = 2..12$, $1.016 \times 10^{10}$ CSP nodes, and 15,226 primary RK windows × 20 tableau rules; `7/7` blind positives recovered).

---

### 4.7 Crib Parity, Width-9 Progression, Digraph Couplings & Conditional Equivalences (`H143`–`H278`)

Synthesized in [`notes/anchors_20261219.md`](notes/anchors_20261219.md) and [`notes/width_20261219.md`](notes/width_20261219.md), 136 experiments dissect the structural regularities observed in K4's cribs (such as the mod-2 `(position + CT_index)` parity split [`H143`](experiments/crib_parity_english/REPORT.md), the 9-character `EAST` separation, and repeated ciphertext digraphs):

- **Exact Conditional Forced Letters & Remote Equivalences (`exact`)**:
  - Under a single 1-based digraphic bijection (`align = 0`), ciphertext `SS` repeats at `33..34` and `43..44`, transferring crib `ST` to **`43..44 = ST`** ([`H151`](experiments/position44_digraph/REPORT.md)); under `align = 1`, `43` and `44` split across pairs while forcing **`14 = T`** and **`P[15] = P[35]`**.
  - Under width-9 constant per-column additive progression, known cribs conditionally force **`36 = O`** and **`40..42 = LAN`** (`H185`–`H232`).
  - Under width-9 odd column steps combined with `align = 0` digraph consistency, **`45 = H`**, **`48 = R`**, and the remote triple equality **`P[3] = P[39] = P[75]`** are **mathematically equivalent** ([`H273`](experiments/width_that_remote/REPORT.md), [`H274`](experiments/width_hr/REPORT.md)). Conversely, requiring `align = 1` under width 9 strictly rules out `47 = T` ([`H272`](experiments/width_that/REPORT.md)).
- **Why These Remain Unconfirmed Hypotheses Rather Than Decryptions (`statistical`)**:
  - **Width-9 evidence is concentrated in a single crib**: When one `EAST` repeat is withheld, width-9 posterior weight drops from `93.4%` (under tight step priors $|\Delta| \le 3$) to `~2.4–2.5%`, ranking 11th of 16 widths on the remaining 53 non-crib characters ([`H233`](experiments/width_row_signal/REPORT.md)).
  - **Digraph alignment likelihood ratios reflect distinct-pair counts**: The `5.20×` full-text likelihood preference for `align = 1` over `align = 0` decomposes into `7.94×` from raw distinct-digraph counts (44 vs. 45 distinct pairs, exceeded by `35 / 99` random frequency-preserving shuffles) × `0.655×` from residual structure ([`H264`](experiments/width_repeat_count/REPORT.md), [`H266`](experiments/width_both_counts/REPORT.md)).
  - **`AN` before `ST` matches shuffle noise**: Conditional weight for `41..42 = AN` given `43..44 = ST` (`6.82%–6.87%`) sits identically at the median of 91 parity-preserving shuffles (`6.82%`, [`H269`](experiments/width_four_joint/REPORT.md), [`H270`](experiments/width_st_prefix/REPORT.md)) and ranks 11th (`2.43%`) in an empirical 48-book English corpus scan ([`H271`](experiments/width_st_books/REPORT.md)).

---

### 4.8 Statistical Baselines & Published Literature Audits

- **Monte Carlo Multiple-Comparison Proof ([`H44`](experiments/h44_anomaly_deepdive.py))**: 100,000-trial exact multiset simulation proving that K4's lag-7 autocorrelation spike and `STD`/Beaufort `KKK` key-stream triples occur at $p = 0.06\text{–}0.15$ under multiple testing.
- **Academic Literature Reproductions**: Independent code-level audit and reproduction of Bean (HistoCrypt 2021) Table 3 and crib-parity statistics ([`experiments/bean_east_source_audit/REPORT.md`](experiments/bean_east_source_audit/REPORT.md)), plus cross-checks across 21 English-like overfitted candidates confirming `0` shared 3-grams across independent cipher mechanisms ([`experiments/k4_recovery_crosscheck/REPORT.md`](experiments/k4_recovery_crosscheck/REPORT.md)).

---

### 4.9 Physical Devices, Stateful/Tableau Masking, Effective-Length Nulls, Turning Grilles, Weltzeituhr 24-Gon & Arbitrary $26!$ / Word-Interrupted Closures (`H286`–`H312`)

To eliminate heuristic blind spots left by earlier simulated-annealing explorations (`H33D`, `H38`, `H41`, `H48`, `H55`, `H57`), 27 exact multi-threaded Rust solvers closed the remaining manual device, multi-layer tableau, effective-length null, turning-grille, and Weltzeituhr families across the deduplicated **105,982-route transposition bank**:

- **3-Layer Sandwiches, Stateful Stepping, Cut-and-Paste Strips & Scrambled Plaintext Audits (`H286`–`H300`)**:
  - `PolySub1 → Trans(105,982) → PolySub2` for $p_1 + p_2 \le 21$ ([`H286`](experiments/sandwich_medium_exact/REPORT.md)), reverse `Trans1 → PolySub(p=2..12) → Trans2` over $15,362^2 = 235,991,044$ route pairs & arbitrary per-block shift/mode resets ([`H297`](experiments/block_reset_and_rev_sandwich_exact/REPORT.md)), cut-and-paste paper strips $k = 4..16$ ([`H294`](experiments/cut_and_paste_strips_exact/REPORT.md)), progressive/Autokey × $w = 9..14!$ ([`H295`](experiments/trans_nonperiodic_autokey_prog_exact/REPORT.md)), plaintext/ciphertext-triggered irregular stepping, mod-26 carry arithmetic, & dual-key multiplexers ([`H288`](experiments/stateful_mask_trans_exact/REPORT.md), [`H290`](experiments/reverse_stateful_mux_trans_exact/REPORT.md), [`H291`](experiments/keyed_alpha_stateful_and_affine_trans_exact/REPORT.md)), outer polyalphabetic × all $25!$ Playfair/Four-Square ([`H296`](experiments/vig_digraph_5x5_exact/REPORT.md)), occurrence-consuming sculpture running-homophonic pointers ([`H298`](experiments/sculpture_running_homophonic_exact/REPORT.md)), scrambled-plaintext survivor bounds ([`H299`](experiments/scrambled_plaintext_survivor_audit/REPORT.md)), and gapped/interrupted 41-stream (2.21M-char) primary running keys ([`H300`](experiments/gapped_running_key_primary_exact/REPORT.md)): **`0` solutions (`exact` / `mixed`)**.
- **Hand Cipher Devices & Multi-Layer Right-Tableau (`Extra L`) Operations (`H301`–`H306`)**:
  - US Army M-138-A / Bazeries strip frames, Alberti sliding disks, & 1-rotor ([`H301`](experiments/paper_strip_m138_alberti_trans_exact/REPORT.md)); Chaocipher, dynamic MTF/swap strips, ACA Phillips 8-square, & Wheatstone 27:26 clock ([`H302`](experiments/dynamic_strip_chaocipher_phillips_trans_exact/REPORT.md)); 26-letter visual matrices, all-$26!$ `2×13` & CM-Bifid, and `Extra L` block-cascade fractionation ([`H303`](experiments/visual_matrix_26_fractionation_trans_exact/REPORT.md)); nonlinear/linear tableau chain-addition key expansion ([`H304`](experiments/tableau_chain_addition_trans_exact/REPORT.md)); 2-layer `434 = 434` (`YAR ⇔ Extra L`) cross-tableau keys ([`H305`](experiments/sculpture_two_layer_cross_key_exact/REPORT.md)); and progressive shifted-matrix / sheared-K3 key generators ([`H306`](experiments/progressive_matrix_shift_key_exact/REPORT.md)): all **`0` solutions (`exact` / `mixed`)**.
- **Phantom Word Spaces & Effective-Length Null Removals (`H307`–`H309`)**:
  - Invisible word spaces consuming $+1/+2$ key steps before removal ([`H307`](experiments/phantom_space_key_stepping_exact/REPORT.md)), 6 composite frame/delimiter-stripped cores (`98` with `?`, `96` head/tail-1, `93` `OBKR`-free `3×31`, `92` `5-W`-free `4×23`, [`H308`](experiments/composite_effective_length_nulls_exact/REPORT.md)), and **all 78 single & pair non-crib letter-type null removals** (`86..95` chars) × 4,608 `5×5` digraphs, **all $25! = 1.55\times 10^{25}$ `5×5` Delastelle Bifid squares**, mod-25 Q3/Autokey, and 41-stream primary RK ([`H309`](experiments/rule_driven_null_alphabet_exact/REPORT.md)): **`0` solutions (`exact`)**.
- **Weltzeituhr 24-Gon Cylinder, Fleissner / Folding Turning Grilles & Arbitrary $26!$ / Word-Interrupted Closures (`H292`–`H293`, `H310`–`H312`)**:
  - **Alexanderplatz Weltzeituhr (`97 = 4×24 + 1` & `96 + 1`)** ([`H292`](experiments/weltzeituhr_24facet_exact/REPORT.md), [`H310`](experiments/weltzeituhr_24gon_cylinder_exact/REPORT.md)): 61,348 physical 24-gon routes and **all $24! = 6.20\times 10^{23}$ arbitrary face permutations × all $24^3 = 13,824$ 4-ring rotations** across 1989 pre-renovation Weltzeituhr city names (`CHABAROWSK`, `MAGADAN`, `SACHALIN`, etc.), Autokey, 41-stream RK, and $p \le 6$ (`0` solutions; $p=6..8$ tail audited via exact `24×24` Hungarian global maximum = noise).
  - **Fleissner `10×10` 4-Turn ($4^{25} \approx 1.13\times 10^{15}$) & `180°`/H-Flip/V-Flip 2-Turn ($2^{49} \approx 5.63\times 10^{14}$) Stencils** ([`H293`](experiments/fleissner_turning_grille_exact/REPORT.md), [`H311`](experiments/fleissner_2turn_folding_autokey_rk_exact/REPORT.md)): Exact concentric onion-peeling frontier & 50-bit single-register DP over **$7.59\times 10^{16}$ (75.9 quadrillion) grilles** (including all 98 single dead-cell sites `dead_pos = 0..97`, 3-pinhole/misspelling/`YAR` patterns, `Grille → CT-Autokey` $L \le 12$, and all 41 primary RK streams in both orders): **strictly `0` solutions (`exact`)**.
  - **ACA Word-Boundary Interrupted Keys & Arbitrary $26! = 4.03\times 10^{26}$ Mixed-Alphabet Quagmire III** ([`H312`](experiments/word_interrupted_key_and_s26_q3_exact/REPORT.md)): Exact $\mathbb{Z}_{26} \cong \mathbb{Z}_2 \times \mathbb{Z}_{13}$ cycle-RREF + disjoint bitmask component packing across 107,490 routes (closing `H41` Frontier A & B: `0` solutions across all word-interrupted keys incl. unbounded non-periodic phrase keys $p = \infty$ and all $26!$ Q3 for $p = 2..4$; `26×26` Hungarian global-max audit confirms $p=5..6$ tail is beaten by 7/10 shuffles).

---

## 5. Unfalsified Frontier (What Remains Genuinely Open)

Researchers looking to build on this archive without duplicating proven-empty territory should focus on the following **unfalsified regions**:

1. **Private or Post-1928 Copyrighted Running-Key Sources**: Texts not on the sculpture and absent from pre-1928 English Project Gutenberg, Carter's 3 volumes/14 excavation diaries, and tested Berlin archives—or author-written unpublished drafts/charts.
2. **Non-Contiguous Corpus Extraction Rules + Transposition**: Extraction schemes over large external corpora beyond contiguous windows (`H126`–`H127`), word initials (`H128`), and primary-source fixed strides (`H122`), or external-corpus running keys composed with wide unknown transpositions.
3. **Bespoke Procedural Frequency Masking**: Custom pre-encryption masking or homophonic/null schemes outside the formalized Morse, vowel/consonant split, dynamic 2-channel, tableau-overrun, and 3D shadow-occlusion families tested here. *(Note: testing ad-hoc masking lists against 24 crib chars without an external constraint or blind holdout cannot distinguish "wrong rule" from overfitting.)*
4. **High-Width / Multi-Layer Algebraic Frontiers**:
   - Double incomplete columnar + `PT/CT-Autokey` outside the 9 core thematic width pairs (e.g., `(9, 9)`, `(9, 10)`, or widths $\ge 11$) or primer lengths $L \ge 13$.
   - `X LAYER TWO` 3D-visual × matrix transposition compositions for matrix widths $w \ge 10$ or non-sculpture external running keys.
   - $3 \times 3$ affine Hill under arbitrary non-dictionary $S_{26} \times S_{26}$ letter bijections, or ciphers containing $\ge 2$ simultaneous engraving errors coupled with wide double transpositions.

---

## 6. Repository Architecture & Guide for Non-Japanese Readers

While prose narratives in `experiments/*/REPORT.md`, `SPEC.md`, and `notes/*.md` are written in Japanese (per [`AGENTS.md`](AGENTS.md)), **all Python & Rust source code, CLI flags, JSON result schemas, variable names, mathematical formulas, and machine-readable classification tags are in English/ASCII**.

### Directory Layout

```text
kryptos-k4/
├── k4/                         # Zero-dependency Python core library (canonical data, ciphers, stats, registry)
│   ├── data.py                 # K4_CIPHERTEXT (97 chars), CRIBS, STD_ALPHABET, KRYPTOS_ALPHABET, check_cribs()
│   ├── sculpture_layout.py     # Exact 28-row left cipher panel & right Vigenère tableau coordinates (incl. Extra L)
│   ├── k123.py                 # Full K1–K3 ciphertexts, keys, plaintexts, and round-trip reference implementations
│   ├── ciphers.py              # Vigenère, Beaufort, Variant Beaufort, Autokey, Quagmire III primitives
│   ├── stats.py                # Friedman IoC, periodic IoC, chi-squared, monogram log-likelihood, autocorrelation
│   └── registry.py             # Programmatic loader/updater for experiments/registry.json
├── experiments/                # All 312 experimental directories/scripts + master ledger
│   ├── registry.json           # Master structured index of H00..H312 (status, evidence, crib_best, script, tags)
│   └── <experiment_name>/      # Standard per-experiment reproducible bundle:
│       ├── SPEC.md             # Pre-registered scope, predicted positions, holdout protocol, and thread budget
│       ├── run_experiment.py   # Driver script (compiles any local *.rs solver into OS temp dir, runs controls)
│       ├── *.rs                # Self-contained Rust branch-and-bound / CSP / bit-parallel solver (where applicable)
│       ├── results.json        # Machine-readable counts, Stage-1 holdout scores, Stage-2 witnesses, node counts
│       ├── verify.py           # Zero-shared-code independent 97/98-char re-encryption & control audit
│       ├── verification.json   # Pass/fail audit output from verify.py
│       └── REPORT.md           # Structured report (newly read chars [0 if none], exact boundaries, reproduction)
├── dashboard/                  # Interactive visualizers & local workbench
│   ├── server.py               # Zero-dependency local HTTP dashboard server (http://127.0.0.1:8404)
│   ├── kryptos_3d_optics_v2.html # Standalone browser Three.js 3D S-curve solar/point-light & specular caustic viewer
│   └── godot_kryptos_3d/       # Full-scale Godot 4.7 3D S-curve sculpture & raycast shadow simulator
├── notes/                      # Primary-source evidence audits (verified_clues.md, antipodes_comparison.md, etc.)
├── AGENTS.md                   # Strict experimental protocol, holdout separation, and evidence rules
├── CITATION.cff                # Academic citation metadata (BibTeX / APA support on GitHub)
└── LICENSE                     # MIT License (code) + Third-Party Rights & Non-Commercial Research Notice
```

### Querying `experiments/registry.json` Programmatically (Python)

You can filter and inspect all 313 entries in English without reading Japanese prose:

```python
import json
from collections import Counter

with open("experiments/registry.json", encoding="utf-8") as f:
    reg = json.load(f)
exps = reg["experiments"] if isinstance(reg, dict) else reg

print("Total entries:", len(exps))
print("By evidence:", Counter(e["evidence"] for e in exps))
print("By status:  ", Counter(e["status"] for e in exps))

# List all exact ruled-out experiments implemented in Rust:
rust_exact = [
    (e["id"], e["script"])
    for e in exps
    if e.get("evidence") == "exact" and ".rs" in (e.get("script") or "")
]
for exp_id, script in rust_exact[:10]:
    print(f"  {exp_id}: {script}")
```

---

## 7. Quick Start, Independent Verification & 3D Simulators

### Prerequisites

- **Python 3.10+** — The core [`k4/`](k4/) package, [`dashboard/server.py`](dashboard/server.py), and standalone `verify.py` scripts require **only the Python standard library** (`0` third-party `pip` packages needed). Optional corpus/plotting scripts use `numpy`, `matplotlib`, or `Pillow`.
- **Rust (`rustc` / `cargo` 1.75+)** — Required only when re-running full branch-and-bound / CSP experiments from scratch (solvers compile cleanly into your OS temporary directory and leave no binaries in the repository).
- **Godot Engine 4.7+** *(optional)* — Required only for [`dashboard/godot_kryptos_3d/`](dashboard/godot_kryptos_3d/) or re-running the headless 3D mesh physics cross-check in `H283`.

### 7.1 Verify Canonical K4 Input Data

```bash
python -c "from k4.data import K4_CIPHERTEXT as c, CRIB_CHARS as k; from k4.stats import index_of_coincidence as ioc; print(len(c), len(k), round(ioc(c), 5), c[21:34], c[63:74])"
# Expected output: 97 24 0.03608 FLRVQQPRNGKSS NYPVTTMZFPK
```

### 7.2 Run Fast Independent Verification (`verify.py`) — *Seconds, No Solver Re-Run Needed*

Each `verify.py` audits `results.json`, verifies frequency-preserving shuffle multisets, and independently re-encrypts all planted positive-control witnesses across every character:

```bash
# H285: Exact N=98 (7x14 complete rectangle) 1-dropped-char proofs (re-encrypts all 98->97 positive controls)
python -B -X utf8 -m experiments.n98_dropped_char_double_exact.verify

# H284: 3D concave specular caustics, diurnal solar keys & X LAYER TWO compositions
python -B -X utf8 -m experiments.s_curve_3d_caustic_and_layer2.verify

# H283: Full-scale 3D S-curve shadow ribbons (20.79M orders), sightlines & occlusion masks
python -B -X utf8 -m experiments.s_curve_3d_optics_exact.verify

# H282 & H280: Double incomplete columnar x heterogeneous right-tableau & unknown-primer PT/CT-Autokey
python -B -X utf8 -m experiments.double_col_tableau_hetero_exact.verify
python -B -X utf8 -m experiments.double_col_autokey_exact.verify

# H272-H274: Width-9 + digraph exact algebraic equivalence proofs (45=H <=> 48=R <=> P[3]=P[39]=P[75])
python -B -X utf8 -m experiments.width_that.verify
python -B -X utf8 -m experiments.width_that_remote.verify
python -B -X utf8 -m experiments.width_hr.verify
```

### 7.3 Re-Run Full Exact Solvers from Scratch (Requires `rustc`)

```bash
# Example: Re-run H284 (4 threads, ~18.5 min including startup brute-force oracles & matched controls)
python -B -X utf8 -m experiments.s_curve_3d_caustic_and_layer2.run_experiment

# Example: Re-run H285 Slot98 u128 bit-parallel N=98 solver (4 threads, ~90 min)
python -B -X utf8 -m experiments.n98_dropped_char_double_exact.run_experiment
```

### 7.4 Launch Visual Simulators & Local Workbench

1. **Standalone Browser 3D S-Curve Optics & Caustics Viewer (No Server Required)**:
   - Open [`dashboard/kryptos_3d_optics_v2.html`](dashboard/kryptos_3d_optics_v2.html) directly in any modern WebGL browser to inspect the 3D S-curved copper screen, `YAR → Extra L → Right Tableau` sightline, Langley solar azimuth/elevation, petrified-tree shadow projection, and concave specular caustic focal lines.
2. **Local Experiment Workbench Server**:
   ```bash
   python dashboard/server.py
   # Open http://127.0.0.1:8404 in your browser
   ```
3. **Godot 4.7 Full-Scale 3D Courtyard Physics Simulator**:
   ```bash
   godot --path dashboard/godot_kryptos_3d
   ```

---

## 8. License, Third-Party Rights & Non-Commercial Research Notice

- **Original Code & Solvers**: All original source code, Rust/Python solvers, 3D simulation scripts, and statistical verification tools authored in this repository are licensed under the **[MIT License](LICENSE)**.
- **Kryptos Sculpture & Ciphertext Attribution**: The *Kryptos* sculpture, its carved texts (`K0`–`K4`), and its Vigenère tableau are creative works of **Jim Sanborn** (and associated rights holders). Short quotations of the 97-character ciphertext and published cribs (`EASTNORTHEAST`, `BERLINCLOCK`) are included strictly for **non-commercial cryptanalytic research and academic verification**. This project is independent of and not endorsed by the creators or rights holders of *Kryptos*.
- **External Corpora & Academic Sources**: Third-party papers, American Cryptogram Association specifications, and external book corpora (such as Project Gutenberg texts or Griffith Institute transcripts) are **not bundled** in this repository; acquisition scripts fetch public sources on demand into temporary local directories and verify them via SHA-256 digests.
