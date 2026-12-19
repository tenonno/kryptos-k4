# Frozen Protocol — Carter-to-K3 Adaptation Positive Control & Recovery Benchmark

**Date Frozen**: 2026-12-07 (prior to running the recovery benchmark or any K4 gate evaluation)  
**Directory**: `experiments/running_key_followup/adaptation/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).  
**Source Selection**: Strictly independent of K4 and the two `EAST` blocks (uses K3 plaintext verified from `k4/k123.py` and its documented 1923 primary source, Carter & Mace Vol. I).

---

## 1. Historical Positive Control: Carter (1923) → K3 Alignment

- **Verified Sculpture Text**: K3 decoded plaintext (`k4/k123.py`, 336 A–Z letters).
- **Verified Contemporary 1923 Primary Source**: Consensus printed text of Howard Carter & A. C. Mace, *The Tomb of Tut-Ankh-Amen*, Vol. I (1923), Chapter V, cross-verified across two independent 1923 first editions:
  - Cassell & Co. (London/NY, 1923), pp. 95–96 (IA `tomboftutankhame01cart`, leaves 155–156; 100% exact match to consensus).
  - George H. Doran Co. (New York, 1923), pp. 141–142 (IA `tomboftutankhame00cart_1`, leaves 163–164; 1 documented OCR artifact `wTas` for `was` inside an excised sentence, explicitly separated from Sanborn's edits).
- **Quantitative Inventory**: Recorded in `alignment_results.json` across affine-gap alignment (`gap_open=-8, gap_ext=-0.25`), stricter/looser affine alternatives, unit-cost Levenshtein (with co-optimal path multiplicity), and `X`-period normalization.

---

## 2. Frozen Known-Source Recovery Benchmark (K3-as-Running-Key)

### 2.1 Experimental Setup
- **Nominal K4-shaped Geometry**: Within any 97-char window `K3[t : t+97]` (`t ∈ 0..239`):
  - **13-letter holdout snippet**: `K3[t+21 : t+34]` (positions `21..33`, matching `EASTNORTHEAST`).
  - **11-letter retrieval/fit snippet**: `K3[t+63 : t+74]` (positions `63..73`, matching `BERLINCLOCK`).
  - **Signed spacing**: `63 - 21 = +42`.
- **Independent Cipher Operations**: Encrypt a fixed-seed random 97-char plaintext carrying `EASTNORTHEAST` (`21..33`) and `BERLINCLOCK` (`63..73`) with `K3[t : t+97]` under fixed `KRYPTOS/vigenere/fwd` (primary K1/K2 convention) and `STD/vigenere/fwd` (standard comparison).
- **Primary Independent Case vs. Descriptive Sweep**:
  - **Primary single historical case**: `t = 0` (plus the 3 mutually non-overlapping 97-char windows `t ∈ {0, 97, 194}` as a disjoint partition of the single K3 adaptation event — explicitly NOT treated as 3 independent books).
  - **Descriptive sweep**: All `240` overlapping windows `t = 0..239`, explicitly labeled descriptive (not independent replicates).
- **Target Source & Hard Negatives (Identical Search Budget across 12 Fixed Modes)**:
  - **True Source**: Carter & Mace Vol. I (1923, Cassell Toronto clean XML, `273,429` chars; also cross-checked on Doran MIT clean XML, `261,680` chars).
  - **Hard Negative 1 (Same year, same subject)**: G. Elliot Smith, *Tutankhamen and the Discovery of His Tomb* (1923, Project Gutenberg #59783, `102,002` chars).
  - **Hard Negative 2 (Same author & book, wrong chapter)**: Carter Vol. I outside the Chapter V breach span (`~272,460` chars).

### 2.2 Three Predeclared Retrieval Models (Fit ONLY on 11-Letter Snippet; Freeze Before Reveal)
All three models search all 12 fixed modes (`{KRYPTOS, STD} × {vig, beau, var} × {fwd, rev}`) across all valid offsets of each corpus, rank strictly by the 11-letter fit score with deterministic tie-break `(-fit_score, mode_idx, offset)`, freeze the admissible/top candidates BEFORE revealing the 13-letter holdout, and then evaluate the 13-letter holdout under the predeclared alignment policy:

1. **Model 1 — Literal**:
   - **11-letter retrieval**: Exact `11/11` match (`bc_exact == 11`).
   - **13-letter holdout policy**: Exact signed gap `42` (`Δ = 0`), score `/13`.
   - **Success criterion**: True Carter breach offset retrieved at `11/11` AND holdout `>= 10/13` (strictly exceeding max distractor holdout).
2. **Model 2 — OCR-Only**:
   - **11-letter retrieval**: 1-indel-tolerant `BERLINCLOCK` match `>= 10/11` (covers 0 indels + ≤1 sub, or 1 insertion/deletion inside 11 chars).
   - **13-letter holdout policy**: Bounded gap `42 ± 3` (`Δ ∈ [-3, +3]`), score `/13`.
3. **Model 3 — Bounded Editorial-Edit**:
   - **Model 3a (High-precision anchor + Monotonic Excision Gap)**:
     - **11-letter retrieval**: `bc_1indel >= 10/11` (exact or ≤1 local edit inside the 11-letter fit snippet).
     - **13-letter holdout policy**: Monotonic upstream excision gap `gap ∈ [42, 42 + 220]` (i.e., `Δ ∈ [0, +220]`, reflecting left-to-right clause excision without reordering), scoring best exact 13-letter match in `[offset + ene_rel - 220, offset + ene_rel]` (for `fwd`; symmetric for `rev`).
     - **Leakage Disclosure**: The upper bound `220` is informed by K3's measured max excision (`207` chars); therefore K3 results under Model 3a are **in-sample for the gap bound**, and true out-of-sample calibration is measured separately on a held-out disjoint work!
   - **Model 3b (Relaxed anchor `bc_exact >= 8/11` + Monotonic Excision Gap `[42, 262]`)**:
     - Tests whether relaxing the 11-letter anchor to tolerate ≤3 edits (e.g. local paraphrase inside the 11-char fit) remains identifiable against hard negatives or collapses due to false-positive collisions!

---

## 3. Out-of-Sample Calibration on Held-Out Disjoint Work (Zero Leakage)

- **Held-Out Book**: G. Elliot Smith (1923, PG #59783, `102,002` chars) — completely disjoint from K3 and Carter Vol. I.
- **Independently Defined Adaptation Process** (parameterized a priori without K4):
  - Draw `50` mutually disjoint ~450-char prose blocks from G. Elliot Smith (1923).
  - Apply stochastic monotonic editorial adaptation: retain or excise each sentence independently with excision probability `p_cut = 0.45` (excised lengths ~30–180 chars), plus local spelling/word edits at rate `0.015` per char, producing a `>= 97`-char adapted passage.
  - Encrypt `50` synthetic K4-crib plaintexts using the adapted passages and run **Models 1, 2, 3a, and 3b** against the **unmodified original G. Elliot Smith text** (True Positive Rate) AND against **50 matched K4-shuffled null ciphertexts** on the identical corpus (False Positive Rate & score distribution)!

---

## 4. Decision Gate for K4

- **If Model 3a or 3b achieves strong out-of-sample discrimination** (e.g., TPR ≥ 50% at FPR ≤ 1% with admissible K4 anchors): apply that exact frozen budget to previously tested K4 Carter Vol. I streams with a whole-pipeline matched null (leaving trained choices off `EASTNORTHEAST`).
- **If NOT effective** (or if K4 has 0 admissible anchors under the identifiable Model 3a budget, while Model 3b collapses into noise): do **not** run unconstrained fuzzy searching; instead, quantitatively characterize the exact **identifiability cliff** (candidate count, false-positive holdout score distribution, and what additional crib length or gap constraint would be required for reliable recovery).
