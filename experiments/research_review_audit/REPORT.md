# Cold Independent Audit of `notes/nonclock_research_review.md`

**Audited document:** [`notes/nonclock_research_review.md`](../../notes/nonclock_research_review.md) *(not edited by this worker; exact line-level corrections listed below for coordinator application)*  
**Independent verification script:** [`verify_review.py`](verify_review.py)  
**Machine-readable outputs:** [`audit_results.json`](audit_results.json)  
**Compute:** `<= 1` CPU core (`< 1 s`), read-only on finished products/checkpoints, zero pending-calibration claims, no registry edits.

---

## 1. Executive Audit Verdict

The core numerical claims, primary factual citations, and overall conclusions in `notes/nonclock_research_review.md` are **largely sound**, make **zero** pending-calibration claims, and avoid overclaiming examiner-blind status. However, cold verification against raw model specs and 7 fresh pure-Python recomputations identified **6 concrete scope/precision items** where the main summary should be tightened before finalizing:

1. **Line 18 (`h70_route_sandwich` — material scope omission):** Omits `"異なる文字表の"` (non-commuting `STD <-> KRY` cross-alphabet pairs only); same-alphabet sandwiches (`STD->Route->STD`, `KRY->Route->KRY`) were **not** tested.
2. **Lines 15 & 17 (`exact_column_frontier`, `h70_graph_exact` — parameter settings vs. distinct solutions):** Explicitly distinguish compatible **canonical parameter settings** (`7 / 2,624` and `2,190 / 5,000`) from **distinct `(pi, key)` / `(k1, k2)` solutions** (underdetermined settings admit $26^{\text{free\_vars}}$ distinct keys/plaintexts).
3. **Line 37 (`column_ioc_power_results.json` — uncalibrated threshold & non-independent English provenance):** `347 / 2,000` missed holds only at the uncalibrated `z >= 1.8` any-period threshold (where null FPR is `68.4%`); under the **95% family-wise cutoff (`z = 3.5281`)**, **`1,693 / 2,000` (`84.7%`)** are missed (`1,118 / 2,000 = 55.9%` missed at true `p = 26` even at `z >= 1.8`). Also note that the 2,000 trials are overlapping 97-char windows of only **2** Kryptos plaintexts (K2 = 369 chars, K3 = 336 chars), not 2,000 independent English texts.
4. **Line 15 (`exact_column_frontier` — capped null qualification):** Note that the `99/99` shuffle count at `(w=15, p=16)` was evaluated under the `NODE_CAP = 5,000,000` capped search (`388/1,584` shuffle tuples hit cap; uncapped count is $\ge$ capped) and that all 7 K4 witnesses yield uniform-noise IoC (`0.0339–0.0436`).
5. **Line 19 (`block_value_shifts` — redundant count vs. unique topologies):** Clarify that `54,180` includes redundant `var == -vig` sign-equivalents and identical 24-crib partitions (`36,120` non-redundant 4-mode; **`7,784`** unique 24-crib topology × 4-mode cases).
6. **Line 20 (`word_boundary_keys` — boundary-count precision & relaxed-gap soundness):** Clarify that `12` boundary models apply to Part 1 known keys and arbitrary-`p` `reset`/`reset_plus_winc`, whereas arbitrary-`p` `skip1` and `word_caesar_inc` evaluated `4` internal-split models (omitting `EASTNORTHEAST` compound); note that arbitrary-`p` `24/24` UNSAT from relaxed gap constraints is mathematically sound, whereas any SAT witness would require explicit global 97-char word segmentation.

---

## 2. Independent Verification Matrix (Per Major Claim)

Every row below was checked both against the raw finished artifact JSON/SPEC/REPORT and via an independent pure-Python computation in [`verify_review.py`](verify_review.py):

| Review Line | Claim / Model | Independent Check Performed | Verified Result | Status & Correction Needed |
|---:|---|---|---|---|
| **7, 9** | Primary citations (S1–S5) & [`hand_method_evidence.md`](../../notes/hand_method_evidence.md) | Checked URLs, speaker attribution (Stein 1999 vs. Scheidt/Dunin 2003), and verified corrected `hand_method_evidence.md` (336-char K3 `14×24→24×14→42×8→8×42`, separated resource units, corrected cumulative CT feedback). | All URLs & attributions match; `hand_method_evidence.md` already fixed. | **PASS** (no edit needed). |
| **15** | Single ragged columnar + periodic sub (`exact_column_frontier`) | Independently computed disjoint union `G0(1,056) ∪ GA(1,056) ∪ GB(512) = 2,624` canonical (`3,936` w/ Variant) and `w=9..15, p=2..15 ⊂ union`. | Exact union `2,624` (`2,617` empty + `7` witnesses, `0` unresolved). | **TIGHTEN**: Distinguish `7` settings vs. distinct solutions; note 5M cap on `99/99` shuffle & noise IoC (`0.0339–0.0436`). |
| **16** | Single ragged columnar + autokey (`exact_autokey_columns`) | Checked `4,608` settings (`w=5..12, L=1..12 × 48`) and cross-referenced H21 & H38. | Counts exact; H21 (`w=5..7`) disclosed. | **MINOR**: Also mention H38 sampled `w=8..16` via heuristic SA (upgraded to exact proof on `w=8..12`). |
| **17** | Non-commuting double poly (`h70_graph_exact`) | Wrote fresh pure-Python bipartite-graph solver (zero shared code) over all `129 × 8 = 1,032` canonical settings + `p=(10,13)`. | `0 / 1,032` canonical SAT; `STD(Vig)->KRY(Vig) (10,13)` has exact `1` solution. | **TIGHTEN**: Distinguish `2,190` feasible canonical settings from distinct `(k1, k2)` key pairs ($26^{\text{free\_vars}}$). |
| **18** | Route sandwich (`h70_route_sandwich`) | Checked `23,232` canonical (`p1,p2=2..12`, `0` at `p1+p2<=22`, `16` total vs. `18.83` ctrl mean) and `p1,p2=2..16` (`1` at sum `22`). | All numbers exact. | **FIX (Material)**: Add `"異なる文字表の"` (`STD <-> KRY` only; same-alphabet sandwiches not tested). |
| **19** | Arbitrary per-block value shifts (`block_value_shifts`) | Wrote independent BFS bipartite-difference cycle checker on slice `B=7..12, p=2..10` (`2,052` configs). | `0 / 2,052` SAT; `54,180` = `9,030 × 6` exact. | **TIGHTEN**: Note `54,180` collapses to `36,120` non-redundant and `7,784` unique 24-crib topologies. |
| **20** | Omitted word-space rules (`word_boundary_keys`) | Independently checked forced-start `reset` & `reset_plus_winc` BC collisions (`0/6` for all `p>=2`) and JSON model counts. | `0/6` verified; JSON has `12` models for `reset`/`rpw`, `4` for `skip1`/`wcaesar`. | **TIGHTEN**: Note `4` vs. `12` boundary models and relaxed-gap UNSAT soundness vs. SAT global-segmentation requirement. |
| **21** | Carter 1923 Vol. I RK + 24 routes (`carter_rk_routes`) | Verified `261,584 × 92 × 6 = 144,394,368` (`24` unique routes → `92` unique `(c_pos, k_pos)` maps × `6` modes). | Exact match (`0` at `11/11`, max `7/11`, `ENE <= 1/13`). | **MINOR**: Parenthetically note `92写像×6方式=552モデル` to make multiplication transparent. |
| **25** | Local digraph proof `ST -> RV / SS` (`dial_independent`) | Independently verified 1-based `24..25` (`ST->RV`), `33..34` (`ST->SS`), preceding `EA` in both, and unique cross-crib `(P, C)` pair `(27, 65): R->P`. | **100% exact**. | **PASS** (no edit needed). |
| **29** | 1997 *Antipodes* row breaks (`antipodes_comparison.md`) | Verified row sums (`97`) and pairwise disjointness of `{4,35,66}`, `{3,37,72}`, `{14,48,82}`; checked Hirshhorn `98.22` provenance & 1992 retention. | **100% exact**, photographic provenance properly conserved. | **PASS** (no edit needed). |
| **31** | Right tableau overlay (`sculpture_tableau_alignment`) | Independently reconstructed H15 `phys_label_31/flip_h/dr=0,dc=30` vs. STA `A_slide_mirror_dc+1_blank_left_justify` (97/97 chars). | **100% identical** full-97 key vector; `60` H15 duplicates, `258` distinct (`max BC=2/11`, `9` ties, `0/13` det. vs. `2/13` retro max). | **PASS** (no edit needed). |
| **37** | Column IoC power (`column_ioc_power_results.json`) | Independently summed `p=26` miss counts across K2 + K3 (`2,000` trials) and checked `null_hits = 2,736 / 4,000`. | `347/2,000` = `any_period` at `z>=1.8`; **`1,693/2,000` (`84.7%`)** missed at 95% global cut `z=3.5281`; `1,118/2,000` missed at true `p=26`. | **FIX (Material)**: Clarify `347/2,000` is uncalibrated `z>=1.8` (`1,693/2,000` at 95% cut) and note 2,000 trials come from overlapping windows of only 2 texts (K2, K3). |

---

## 3. Cross-Cutting Methodological Checks

1. **Artifact Chronology vs. Genuine Preregistration:** Across the cited studies (`h70_graph_exact`, `h70_route_sandwich`, `block_value_shifts`, `dial_independent`, `antipodes_comparison`, `sculpture_tableau_alignment`), on-disk timestamps establish **local artifact chronology** (writing `SPEC.md` before running the solver in the same worker session), which is **pre-registered simulation**, NOT examiner-blind preregistration. `notes/nonclock_research_review.md` appropriately avoids claiming examiner-blind status.
2. **Pending Calibration & Finished Calibration Artifacts:** `notes/nonclock_research_review.md` makes **zero** claims from the ongoing 80-pair `column_calibration` run. If the coordinator later adds the finished `column_calibration_k4` (`0/9` gates passed, `gate not passed` ≠ `method excluded`, 40 K4-composition shuffles) or `actual_crib_power` (`17/32` exact 97/97 at `rep1`, engineered-sentence caveat), those distinctions are already documented in their respective `REPORT.md` files.
3. **Photographic Sources & Conservation:** CIA courtyard/back photos (`kryptos_sculpture_5_lg.jpg`, `kryptos_sculpture_6_lg.jpg`), Carter 1923 Doran p. 251 scan (`tomboftutankhame00cart_1` leaf 303), and Hirshhorn *Antipodes* (`acc. 98.22`) gallery images are properly cited by URL/crop/date without committing third-party image blobs or full copyrighted texts.
