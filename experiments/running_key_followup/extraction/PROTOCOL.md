# Pre-Registered Protocol — Hand-Executable Manual Text-Key Extraction

**Date Frozen**: 2026-12-07 (prior to any K4 extraction scoring)  
**Directory**: `experiments/running_key_followup/extraction/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).  
**Epistemic Note**: K3 provides historical evidence that Jim Sanborn reused an outside published text (Carter 1923) for plaintext; K3 does **not** provide evidence that Sanborn used a word- or line-extraction rule for a running key. This protocol tests a clean, hand-executable representational gap left open by all prior contiguous running-key scans.

---

## 1. Overlap Audit of Prior Work

- `H14`, `H28`, `H95`, `carter_volume_rk`, `carter_rk_routes`, `german_and_books_rk`, `pd_corpus_rk`, `wave_next_4/exp_c_gov_docs_rk.py`, and `running_key_followup/sources`: All scanned **contiguous A–Z letter streams** only. None tested word-initial, word-final, word-length, line-initial, or line-final extraction on Carter Vol. I or other historical books.
- `experiments/literary_techniques_lab.py`: Only tested 24-city-name acrostics (last-letter / second-letter of the 24 Weltzeituhr city names), not book/prose extraction.
- `experiments/word_boundary_keys/word_boundary_audit.py`: Tested omitted plaintext word-space rules on periodic keys, not word-length extraction from books.

---

## 2. Pre-Registered Finite List of 5 Hand-Executable Extraction Rules (Independent of `EAST`)

### Tokenization & Line Provenance Rules
- **Word tokenization** (for Rules 0–2):
  1. Extract clean body prose from verified XML/HTML (excluding running headers, covers, TOC, plate leaves, Index).
  2. Rejoin end-of-line hyphens (`[A-Za-z]-\n[A-Za-z]` → joined word), expand ligatures/diacritics to ASCII, strip internal apostrophes (`'`/`’` → `""`, matching Sanborn's K2 `HOWS`/`EARTHS`/`ITS`), and extract alphabetic word tokens via `re.findall(r"[A-Za-z]+", text)`.
- **Physical line provenance** (for Rules 3–4):
  - Strictly limited to **verified 1923 facsimile XML `<LINE>` elements** (`tomboftutankhame00cart_1_djvu.xml` [Doran 1923 NY] and `tomboftutankhame01cart_djvu.xml` [Cassell 1923 London/NY]), excluding running-header lines (`y < header_y_max`) and plate/blank leaves. Not applied to HTML/Project Gutenberg reflowed texts that lack physical pre-1990 line breaks.

### The 5 Rules (Fixed Order for Deterministic Tie-Breaking)
0. **`word_initial`**: 1st letter (`A–Z`) of each word token.
1. **`word_final`**: Last letter (`A–Z`) of each word token.
2. **`word_len_mod26`**: Word length mapped to `STD` alphabet via `chr(65 + ((len(word) - 1) % 26))` (`1→A, 2→B, ..., 26→Z`).
3. **`line_initial`** (Carter 1923 XML editions only): 1st A–Z letter of each verified physical printed body line.
4. **`line_final`** (Carter 1923 XML editions only): Last A–Z letter of each verified physical printed body line.

---

## 3. Corpus Scope & Edition-Variation Policy

Limited strictly to the already-justified corpus from prior assignments (never aggregating duplicate editions as independent):
1. **Primary — Carter & Mace, *The Tomb of Tut-Ankh-Amen*, Vol. I (1923)**:
   - **Doran 1923 US** (`tomboftutankhame00cart_1_djvu.xml`): all 5 rules.
   - **Cassell 1923 UK/NY** (`tomboftutankhame01cart_djvu.xml`): all 5 rules, used specifically to **quantify edition variation** of extracted sequences (`word_*` vs `line_*`, where physical typesetting line breaks differ completely between Doran NY and Cassell London/NY).
2. **Secondary Already-Justified Establishment-Era Texts** (word-level Rules 0–2 only):
   - **CIA Langley 1959 Cornerstone Remarks (Eisenhower)** & **CIA Langley 1961 Dulles/HQ Remarks (Kennedy)**.
3. **Unrelated Matched Control Book** (word-level Rules 0–2 only):
   - **G. Elliot Smith, *Tutankhamen and the Discovery of His Tomb* (1923, PG #59783)**.

---

## 4. Linguistic Transfer Calibration

Quantify whether contiguous-English book-free detectors (e.g., `H46`/`H51` 2nd-order Markov English models) transfer to extracted keys by measuring on Carter Doran 1923:
- Index of Coincidence (IoC), Shannon entropy (bits/letter), monogram KL divergence $D_{\text{KL}}(P_{\text{extracted}} \,\|\, P_{\text{English}})$, and mean **2nd-order English Markov log-likelihood** (trained on held-out G. Elliot Smith 1923 contiguous prose!) for all 5 extracted keystreams vs contiguous English prose and uniform random letters.

---

## 5. Evaluation Protocol, Whole-Family Selection-Aware Nulls, & Planted Fixtures

- **Fixed 12-Mode Family**: `{KRYPTOS, STD} × {vigenere, beaufort, variant} × {fwd, rev}` (identical order to `sources/PROTOCOL.md`).
- **BC-Only Candidate ID & Prediction**:
  - Fit strictly on `BERLINCLOCK` (`63..73`, len 11).
  - Deterministic tie-breaking: `(-bc_matches, rule_idx, mode_idx, offset)`.
  - Report **strictly BC-only predictive `EASTNORTHEAST` (`/13`)** (and predesignated `EAST_both` `/8` diagnostic) **separately** from any joint (`BC + ENE`) or post-hoc score.
- **Whole-Family Selection-Aware Null (`B = 300` shuffles)**:
  - For each multiplicity-preserving shuffle of `K4_CIPHERTEXT`, run the **entire family** (`all applicable rules × 12 modes × all offsets`) and record the whole-family maximum `BC`, deterministic Top-1 `ENE`, and `max_ene_among_ties`.
- **Planted Independent 97-Letter Fixtures & Error Limits**:
  - Clean fixtures: 12 disjoint 97-letter extracted windows per rule (`assert` 100% recovery).
  - Editorial/orthographic perturbation fixtures: (a) 1 hyphenated compound split/join (1-word indel in `word_*`), (b) 1 single-word spelling change affecting `word_final` or `word_len_mod26`, (c) 1 dropped/inserted word inside `BERLINCLOCK` or between `ENE` and `BC`.
  - Derive exact source-exclusion error limits (what single-token/line errors are ruled out when `max_bc <= 6/11`, without claiming rejection of any unknown book).
- **Independent Cross-Check**: Re-decrypt every top-1 and near-match hit directly with `k4.ciphers` and assert exact character equality.
