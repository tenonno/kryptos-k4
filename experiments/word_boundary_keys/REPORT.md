# Omitted Plaintext Word-Space Key Rules: Exact Automaton/DP & Identifiability Audit

Implementation: [`word_boundary_audit.py`](word_boundary_audit.py)  
Machine-readable results: [`results.json`](results.json)  
Runtime: `32.32 s` on `1` CPU core (stdlib + `k4` package only; no registry edits).

---

## Executive Verdict

**Exact rejection across all 4 tested hand-executable omitted-space rules for both known physical K1/K2 keys and arbitrary unknown periodic keys `p = 2..12`, with family-specific identifiability boundaries documented.**
- **Part 1 — Predeclared physical K1/K2 keys** (`PALIMPSEST`, `ABSCISSA`, `KRYPTOS`, `PALIMPSESTABSCISSA`, `KRYPTOSPALIMPSEST` × `STD`/`KRYPTOS` × `Vig`/`Beau`/`Var` × **4 rules** × 12 conditional crib-boundary models = **1,440 exact automaton/DP solves** over word lengths `w_len in [1..16]`): **`0` exact `11/11` `BERLINCLOCK`**, **`0` exact `24/24`**, **global max `BERLINCLOCK` = `5/11`**.
- **Part 2 — Arbitrary unknown periodic keys (`p = 2..12`) across all 4 rules** (`reset`, `skip1`, `word_caesar_inc`, `reset_plus_winc`) with **`B = 999` matched fixed-composition K4 shuffles** (`seed = 0x574f5244424e4431`): **`0` exact `24/24` joint solutions on real K4** across all 4 rules, all `p = 2..12`, all 6 `(alphabet, mode)` variants, and all conditional boundary models (`null_joint24_rate = 0.000` across all `p = 2..12`).
- **Soundness of relaxed gap constraints**: In Part 2, allowing all gap phases (`0..p-1` for `skip1`/`reset_plus_winc`) or all gap shifts (`0..25` for `word_caesar_inc`) is a **strict relaxation** of global word-length placement (`w_len in [1..16]`). Therefore, **UNSAT (`0/6` joint `24/24`) is mathematically valid (sound) for the constrained global problem**, whereas **any SAT witness would require an explicit verified global 97-character word segmentation** (as verified on our `5/5` planted synthetic positives; real K4 produced `0` SAT witnesses).
- **Positive synthetic fixtures**: `5 / 5` planted 97-char English-word plaintexts (covering all 4 rules, including arbitrary-`p` `reset_plus_winc` with `ABSCISSA`, `p = 8`) pass explicit full-97 segmentation (`w_len in [1..16]`), exact re-encryption, and exact `11/11` BC & `24/24` joint recovery.

---

## 1. Overlap Audit vs. H10, H25, and H36

- **H10** ([`experiments/h10_h12_interrupted_mech.py`](../h10_h12_interrupted_mech.py)): Tested unconstrained interrupted-key resets on 43 single thematic keywords (including `KRYPTOS`, `PALIMPSEST`, `ABSCISSA`, max `7/24`) and model-free len-`>=3` repeated crib-keystream substrings (`0` found). Known-key `reset` on those 3 single keys overlaps H10; composites, explicit `w_len in [1..16]` DP, `skip1`, `word_caesar_inc`, `reset_plus_winc`, and `B = 999` BC-only controls are distinct.
- **H25** ([`experiments/h25_nonperiodic_nulls.py`](../h25_nonperiodic_nulls.py)): Tested single-crib consistency (`p = 1..26`), gap shifts `Delta in -15..+15`, and 1..2 skips inside each crib (`Hold`/`Jump`/`Exclude`, `p = 2..14`). Arbitrary-`p` `skip1` (`p = 2..12`) is a special case of H25 Part B1 `Jump`; arbitrary-`p` `reset`, `word_caesar_inc`, `reset_plus_winc`, word-length automaton DP, and BC-only 999-shuffle identifiability analysis are distinct.
- **H36** ([`experiments/h36_affine_poly_ragbaby.py`](../h36_affine_poly_ragbaby.py)): Part B tested letter-triggered (CT/PT) key skips, and Part C3 tested word-boundary-reset Ragbaby (not periodic keywords). Zero periodic-key overlap.

---

## 2. Nonredundant Rules & Conditional Boundary Assumptions

Omitted plaintext word spaces occur between words of length `w_len in [1..16]`; ciphertext contains only the 97 letters:
1. **`reset`**: Omitted space resets key index to `0` at every word start.
2. **`skip1`**: Omitted space advances key index by `+1 mod L` without outputting ciphertext.
3. **`word_caesar_inc`**: Key index advances strictly as `i % L`; each omitted space increments a per-word Caesar shift by `+1 mod 26`.
4. **`reset_plus_winc`**: Omitted space resets key index to `word_num mod L` at the start of word `word_num`.

**Conditional labeling**: The crib strings `EASTNORTHEAST` (`21..33`) and `BERLINCLOCK` (`63..73`) do **not** prove spaces at endpoints (`21, 34, 63, 74`) or internal compound splits. All results are labeled conditional on `BERLIN|CLOCK` vs. `BERLINCLOCK`, `EAST|NORTH|EAST` vs. `EAST|NORTHEAST` vs. `EASTNORTHEAST`, and `endpoints_bounded` vs. `endpoints_free`.

---

## 3. Concise Per-Model Coverage Summary (Keyed to `results.json`)

| `results.json` Key | Rule(s) Covered | Key Space & Modes | Boundary Models | K4 Exact `11/11` BC | K4 Exact `24/24` Joint | Matched Controls (`B`) |
|---|---|---|---|---|---|---|
| `part1_known_keys_dp` | `reset`, `skip1`, `word_caesar_inc`, `reset_plus_winc` | 5 physical keys × 6 modes (120 configs) | All 12 (`2×3×2`) | `0 / 1,440` (max `5/11`) | `0 / 1,440` | Exact DP (`0` hits) |
| `part2_arbitrary_p_reset` | `reset` | Arbitrary `p = 2..12` × 6 modes | All 12 (`2×3×2`) | `0/6` (`p<=10`); `0/6` bounded split & `6/6` free/compound (`p=11..12`) | `0 / 6` (all `p=2..12`) | `B = 999` |
| `part2_arbitrary_p_skip1` | `skip1` | Arbitrary `p = 2..12` × 6 modes | 4 (`2×2` splits; endpoints irrelevant) | `0/6` (`p<=11` split, `p<=10` comp.); `6/6` (`p=12` split, `p=11..12` comp.) | `0 / 6` (all `p=2..12`) | `B = 999` |
| `part2_arbitrary_p_word_caesar_inc` | `word_caesar_inc` | Arbitrary `p = 2..12` × 6 modes | 4 (`2×2` splits; endpoints irrelevant) | `0/6` (`p<=10`); `6/6` (`p=11..12`) | `0 / 6` (all `p=2..12`) | `B = 999` |
| `part2_arbitrary_p_reset_plus_winc` | `reset_plus_winc` | Arbitrary `p = 2..12` × 6 modes | All 12 (`2×3×2`) | `0/6` (`p<=10`); `0/6` bounded split & `6/6` free/compound (`p=11..12`) | `0 / 6` (all `p=2..12`) | `B = 999` |

---

## 4. Arbitrary-`p` Identifiability & BC-Only Results (`p = 2..12`, `B = 999` Controls)

| Rule & Conditional Boundary Model | K4 BC `11/11` (`p = 2..10`) | K4 BC `11/11` (`p = 11`, `p = 12`) | Null BC `11/11` Rate (`p = 10, 11, 12`) | K4 Joint `24/24` (All `p = 2..12`) | K4 Det. BC-Only ENE at `p = 11..12` (Plus-One $p$) |
|---|---|---|---|---:|---|
| `reset` (`ep_bounded=True`, `BERLIN\|CLOCK`) | `0/6` | `0/6`, `0/6` | `0.000, 0.000, 0.000` | **0 / 6** | N/A (`0/6` BC-admissible for all `p`) |
| `reset` (`ep_bounded=False`, `BERLIN\|CLOCK`) | `0/6` | `6/6`, `6/6` | `0.280, 1.000, 1.000` | **0 / 6** | `1–2 / 13` ($p = 0.299$–$0.867$) |
| `reset` (`BERLINCLOCK` compound, bounded or free) | `0/6` | `6/6`, `6/6` | `0.148, 1.000, 1.000` | **0 / 6** | `1–2 / 13` ($p = 0.306$–$0.878$) |
| `reset_plus_winc` (`ep_bounded=True`, `BERLIN\|CLOCK`) | `0/6` | `0/6`, `0/6` | `0.000, 0.000, 0.000` | **0 / 6** | N/A (`0/6` BC-admissible for all `p`) |
| `reset_plus_winc` (`ep_bounded=False`, `BERLIN\|CLOCK`) | `0/6` | `6/6`, `6/6` | `0.280, 1.000, 1.000` | **0 / 6** | `0/6` joint `24/24` (`null_j24 = 0.000`) |
| `reset_plus_winc` (`BERLINCLOCK` compound, bounded or free) | `0/6` | `6/6`, `6/6` | `0.148, 1.000, 1.000` | **0 / 6** | `0/6` joint `24/24` (`null_j24 = 0.000`) |
| `skip1` (`BERLIN\|CLOCK`) | `0/6` | `0/6`, `6/6` | `0.004, 0.148, 1.000` | **0 / 6** | `0/6` joint `24/24` (`null_j24 = 0.000`) |
| `skip1` (`BERLINCLOCK` compound) | `0/6` | `6/6`, `6/6` | `0.148, 1.000, 1.000` | **0 / 6** | `0/6` joint `24/24` (`null_j24 = 0.000`) |
| `word_caesar_inc` (`BERLIN\|CLOCK`) | `0/6` | `6/6`, `6/6` | `0.219, 1.000, 1.000` | **0 / 6** | `0/6` joint `24/24` (`null_j24 = 0.000`) |
| `word_caesar_inc` (`BERLINCLOCK` compound) | `0/6` | `6/6`, `6/6` | `0.148, 1.000, 1.000` | **0 / 6** | `0/6` joint `24/24` (`null_j24 = 0.000`) |

### Family-Specific Identifiability Scope (Exact, Without Overbroad Extrapolation)
- **Forced-start resetting rules remain identifiable for ALL `p >= 2`**: Under `reset` (`ep_bounded=True`, `BERLIN|CLOCK`), `CLOCK` (`key[0..4]`) collides with `BERLIN[0..4]` (`key[0..4]`) at 5 exact positions **regardless of `p`**; similarly under `reset_plus_winc` (`ep_bounded=True`, `BERLIN|CLOCK`), `CLOCK` (`key[1..5]`) collides with `BERLIN[1..5]` (`key[1..5]`) at 5 exact positions **regardless of `p`**, and `EAST|NORTH|EAST` imposes additional fixed-slot collisions for all `p`. Thus universal fit **never** occurs at any `p` for these forced-start resetting models.
- **Non-resetting or free-endpoint / compound models hit universal BC fit at `p >= 11` (or `p >= 12` for split `skip1`)**: Once all 11 BC positions can occupy 11 distinct residue classes mod `p`, `100%` of nulls (`999/999`) trivially fit `11/11` BC, though `0/999` nulls and `0/6` K4 variants fit `24/24` for `p <= 12`. (Universal `24/24` fit at `p >= 24` applies only to non-resetting rules where all 24 crib positions can map to 24 distinct residue classes, not to forced-start resetting models.)

---

## 5. Reproduction

```bash
python experiments/word_boundary_keys/word_boundary_audit.py
```
