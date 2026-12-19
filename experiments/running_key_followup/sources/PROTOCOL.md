# Frozen Experimental Protocol — Independent Historical Source-Key Investigation

**Date Frozen**: 2026-12-07 (prior to any K4 scoring in this directory)  
**Scope**: Hand-applied running-key masks on documented artwork-related or CIA establishment-era texts available by 1990.  
**Write Boundary**: All scripts, manifests, results, and reports are written exclusively under `experiments/running_key_followup/sources/`. External raw texts are cached outside git in `%TEMP%/k4_sources_rk_cache`.

---

## 1. Exact Overlap Audit of Prior Running-Key Work

Before selecting any source, all prior running-key experiments in this repository were audited:

| Prior Experiment | Exact Scope Covered | Overlap Boundary |
|---|---|---|
| `H14` (`h14_running_key_quagmire4.py`) | Book-free Quagmire IV (45+ keyed alphabets); direct 12-mode slide scan on 15 short embedded excerpts (K0 Morse, K1–K3 PT/CT, Carter 1923 breach ~1,100 chars, JFK 1963, Reagan 1987, US Declaration, US Constitution Preamble, Poe *Gold-Bug*, CIA John 8:32). | Short excerpts only; did not test CIA Langley 1959/1961 speeches, Carter full editions, or Sanborn `X`/numeral normalizations. |
| `H28` (`h28_running_key_transposition.py`) | Same H14 short embedded corpus × columnar (`w=2..7` exhaustive + `w=8..14` keywords) & K3 matrix rotations (98/99/100) × 2 orders × 6 modes. | Same short excerpt corpus as H14. |
| `H43` (`h43_k123_lineage_compass.py`) | K1/K2 × K3 double 90° matrix rotations (lengths 96..108) + periodic polyalphabetic (`p=1..15`, 18 keywords); compass bearing/declination digit streams & 32-point compass rose. | No external documentary prose texts. |
| `H95` (`h95_sculpture_self_keying.py`) | K1–K3 window rank-transpositions, physical 28-row copper panel neighbor keying, and K1–K3 PT/CT running keys (672 offsets + cyclic K1) × transpositions (`w=2..6` + K3 rotations). | Sculpture-internal text only (K1–K3). |
| `carter_volume_rk` | Carter & Mace, *The Tomb of Tut-Ankh-Amen* Vol. I (1923): Doran US 1st ed. (`tomboftutankhame00cart_1`, 261,680 clean A–Z chars; raw `djvu.txt` 284,914 chars) and Cassell UK 1st ed. (`in.gov.ignca.17094`, 283,107 raw A–Z chars) + G. Elliot Smith (1923) control. Direct 12 modes, exact contiguous A–Z only. | Did **not** test 3rd independent scan (`tomboftutankhame01cart`), did **not** test Sanborn-style `X`-period / spelled-numeral normalizations, did **not** run indel-tolerant matching or quantify cross-edition OCR error/recovery rates. |
| `carter_rk_routes` | Same Doran 1923 clean A–Z stream × 552 unique physical 4×31 & K3-restricted route models (exact posting-list + 200-shuffle null). | Explicitly flagged OCR indels and edition/editorial differences as unresolved limitations. |
| `german_and_books_rk` | Part 1: book-free DE/FR/LA/EN. Part 2: Carter Vol. II (1927, 2 scans), Vol. III (1933, 2 scans), JFK 1963, Reagan 1987, Berlin Declaration 1945, Weltzeituhr EN/DE, Berlin Wall 1989 EN/DE (12 modes + `42±3` + 1-indel). | Covered Carter Vol. II & III and Berlin speeches; did not cover Carter Vol. I cross-edition/Sanborn representations or CIA Langley 1959/1961 speeches. |
| `pd_corpus_rk` | 98 Project Gutenberg classics (52.6M chars: Poe, Doyle, Verne, Bible, Shakespeare, US Declaration/Constitution/Bill of Rights/Federalist, Clausewitz, Herodotus, Book of the Dead, etc.). | General public-domain classics; no CIA Langley 1959/1961 speeches, no Carter Vol. I. |
| `wave_next_4/exp_c_gov_docs_rk.py` | 26 US Gov / Cold War / Classical Crypto documents (CIA World Factbook 1990–92, National Security Act 1947 / CIA Act 1949, USC Title 50 Ch. 15, Truman Doctrine, Marshall Plan, Churchill 1946, Eisenhower Farewell 1961, JFK Inaugural/Cuba/Berlin, Helsinki 1975, Reagan 1987, Bush 1989–90, Constitution of Berlin, Hitt 1916, Friedman 1922 & 1924, Kerckhoffs 1883, Poe 1841, Bacon 1605, Wilkins 1641, Jefferson Papers). | Already covered NSA 1947, CIA Factbooks, and Friedman/Hitt; did **not** cover Eisenhower's Nov 3, 1959 CIA Langley Cornerstone remarks or JFK's Nov 28, 1961 CIA Langley HQ remarks. |
| `h46` / `h51` | Book-free English Markov running-key detectors (STD/KRYPTOS and Quagmire III/IV). | Corpus-free inference (explicitly avoided here to prevent overlap with the corpus-free worker). |

---

## 2. Preselected Sources & Representations (Frozen Before Scoring; Strict Cap ≤ 3)

Selection is strictly independent of `EASTNORTHEAST` and the two `EAST` blocks, relies exclusively on public-domain pre-1990 texts, and distinguishes direct artist evidence from institutional/site inference:

1. **Candidate 1 (NEW — Establishment-Era CIA Langley Headquarters Presidential Remarks, 1959 & 1961)**
   - **Texts**:
     - `ike_1959`: Dwight D. Eisenhower, *Remarks at the Cornerstone-Laying Ceremony for the Central Intelligence Agency Building, Langley, Virginia* (**November 3, 1959** — exact 31st anniversary of Kryptos's **November 3, 1990** dedication at Langley).
     - `jfk_1961`: John F. Kennedy, *Remarks Upon Presenting an Award to Allen W. Dulles* (**November 28, 1961**, CIA Headquarters, Langley, Virginia).
   - **Status**: Public domain (US Federal Government / *Public Papers of the Presidents*), available decades before 1990; zero overlap with all prior experiments.
   - **Provenance Tier**: **Institutional / site-specific establishment-era document** (NOT direct artist testimony).
   - **Representations tested**: Standard A–Z (`alpha_clean`) and Sanborn `X`-period (`sanborn_x_period`).

2. **Candidate 2 (Existing Strongly Documented Book — NEW 3rd Independent 1923 Scan & Cross-Edition OCR Audit)**
   - **Text**: Howard Carter & A. C. Mace, *The Tomb of Tut-Ankh-Amen*, Vol. I (**1923**, Cassell and Company Ltd., London/New York), University of Toronto / Robarts Library scan (`tomboftutankhame01cart` on Internet Archive).
   - **Status**: Public domain (1923). **Explicitly NOT claimed as a new book** (Carter Vol. I was tested in `carter_volume_rk` via Doran 1923 MIT scan `tomboftutankhame00cart_1` and unfiltered IGNCA Cassell scan `in.gov.ignca.17094`).
   - **Provenance Tier**: **Direct artist / K3 textual source (Tier 1)** — K3 directly paraphrases Chapter V of this volume.
   - **Purpose**: (a) Test the untested 3rd independent 1923 scan (`tomboftutankhame01cart`), and (b) align Doran 1923 (MIT), Cassell 1923 (Toronto), and Cassell 1923 (IGNCA) to quantitatively measure real-world OCR substitution/indel rates and cross-edition editorial divergence.

3. **Candidate 3 (Existing Strongly Documented Book — NEW Sanborn-Convention Hand-Transcription Representations of Carter Vol. I)**
   - **Text**: Clean body text of Carter & Mace Vol. I (1923, Doran MIT XML & Cassell Toronto XML), normalized under three pre-1990 hand-transcription rules directly attested in Sanborn's K2 and K3 plaintexts:
     - `sanborn_x_period`: Sentence-ending `.` / `?` / `!` (excluding standard abbreviations) mapped to `X`, all other non-A–Z stripped.
     - `sanborn_spelled_nums`: Arabic numerals (`0..9999`) spelled out as English words (as in K2's coordinate text), non-A–Z stripped.
     - `sanborn_x_and_nums`: Both `X`-period and spelled-numeral rules combined.
   - **Status**: Public domain (1923). **Explicitly NOT claimed as a new book**; tests genuinely distinct, previously untested hand-applied text representations whose character shifts break exact A–Z-only scans.
   - **Provenance Tier**: **Direct artist / K3 textual source + direct artist K2/K3 transcription conventions (Tier 1)**.

---

## 3. Fixed Cipher Family, Fitting Rule, Tie-Breaking & Diagnostics

- **Ciphertext**: Official 97-char `K4_CIPHERTEXT` (`k4/data.py`).
- **Training Crib (ONLY crib used for fitting/selection)**: `BERLINCLOCK` at 0-based `63..73` (len 11, CT = `NYPVTTMZFPK`).
- **Held-Out Evaluation Target (NEVER used for fitting/selection)**: `EASTNORTHEAST` at 0-based `21..33` (len 13, CT = `FLRVQQPRNGKSS`).
- **Predesignated Diagnostic Blocks (NEVER trained on)**:
  - `EAST_1`: 0-based `21..24` (len 4, CT = `FLRV`, PT = `EAST`).
  - `EAST_2`: 0-based `30..33` (len 4, CT = `GKSS`, PT = `EAST`).
  - `EAST_both`: combined 8 chars (`21..24` + `30..33`).
- **Fixed 12-Mode Cipher Family** (exact order frozen for deterministic tie-breaking):
  - **Primary K1/K2 Tableau (`KRYPTOS = KRYPTOSABCDEFGHIJLMNQUVWXZ`)**:
    0. `KRYPTOS/vigenere/fwd` (exact K1/K2 Quagmire III convention)
    1. `KRYPTOS/vigenere/rev`
    2. `KRYPTOS/beaufort/fwd`
    3. `KRYPTOS/beaufort/rev`
    4. `KRYPTOS/variant/fwd`
    5. `KRYPTOS/variant/rev`
  - **Standard Comparison (`STD = ABCDEFGHIJKLMNOPQRSTUVWXYZ`)**:
    6. `STD/vigenere/fwd`
    7. `STD/vigenere/rev`
    8. `STD/beaufort/fwd`
    9. `STD/beaufort/rev`
    10. `STD/variant/fwd`
    11. `STD/variant/rev`
- **Deterministic Fit & Tie-Breaking Rule**:
  - Score every `(mode_idx, offset)` (`0 <= offset <= L - 97`) strictly by `bc_matches` (`0..11`).
  - Sort by `(-bc_matches, mode_idx, offset)`.
  - **Frozen Top-1 Prediction**: The single highest-ranked `(mode_idx, offset)` under this deterministic order; evaluate its `ENE` (`/13`) and `EAST_1`/`EAST_2`/`EAST_both` (`/4, /4, /8`).
  - **All Top Ties**: Report every `(mode_idx, offset)` achieving `max_bc`, together with `max_ene_among_ties` and `max_east_both_among_ties`.
- **Calibrated Whole-Search Matched Null**:
  - `B = 500` ciphertext-multiplicity-preserving shuffles of `K4_CIPHERTEXT` (fixed deterministic RNG seed `0x534f555243455331`), running the **identical** whole-search optimization over all offsets × all 12 modes for each source/representation.
  - Report empirical plus-one p-values `p = (count(null >= obs) + 1) / (B + 1)` for `max_bc`, `top1_ene`, `max_ene_among_ties`, and `max_east_both_among_ties`.
- **Positive Recovery on Disjoint Passages**:
  - Encrypt synthetic 97-char plaintexts carrying `EASTNORTHEAST` (`21..33`) and `BERLINCLOCK` (`63..73`) using **disjoint** real 97-char passages from each source/representation across all 12 modes; assert 100% exact `(mode, offset)` rank-#1 recovery from `BERLINCLOCK` alone and `13/13` `ENE` + `8/8` `EAST` prediction.
- **Cross-Edition & Ragged-Punctuation / Indel Sensitivity**:
  - Quantify exact empirical recovery when synthetic K4-crib plaintexts encrypted with **Doran 1923** are scanned against **Cassell 1923 (Toronto)** and **Cassell 1923 (IGNCA)** (and under `sanborn_x_period` / `sanborn_spelled_nums` mismatch), both under exact contiguous matching and under **1-indel-tolerant `BERLINCLOCK` matching** (allowing up to 1 insertion/deletion inside `BERLINCLOCK` + gap tolerance `42 ± 3` for `EASTNORTHEAST`).
  - Run the same 1-indel-tolerant `BERLINCLOCK` scan on real K4 with a matched 200-shuffle calibrated null.
- **Epistemic Boundary (Exact Contradiction vs. Heuristic Score)**:
  - `bc_exact_11 == 0`: Mathematical contradiction of that *exact* text string, normalization, and 12 contiguous running-key conventions (with 0 transcription/OCR errors in `BERLINCLOCK`).
  - `bc_indel1_exact_11 == 0`: Rules out up to 1 single-character insertion/deletion inside `BERLINCLOCK` for that exact text/convention.
  - Near-match scores (`BC < 11`) are strictly calibrated against the matched null and never treated as partial plaintext evidence.
- **Compute Budget**: Strictly `<= 2` compute threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).
