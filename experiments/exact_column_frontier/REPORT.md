# Exact Single Ragged Columnar Transposition Frontier (`w = 15..20, p = 2..12` & `w = 9..16, p = 13..16`)

## 1. Predeclared Scope & Methodology (`<= 2` Logical Cores)

Building on `experiments/exact_column_routes/` (which proved **100% empty** across `w = 9..14, p = 2..12`: `1,056 / 1,056` non-redundant tuples, $176 \times \sum_{w=9}^{14} w! = 16,531,367,086,080 \approx 1.65 \times 10^{13}$ non-redundant `(pi, setting)` pairs), this frontier covers two predeclared grids under the identical unpadded row-filled ragged grid convention on $N = 97$, `STD`/`KRY`, `Vig`/`Beau` (Variant Beaufort sign-equivalent), `Sub->Trans`/`Trans->Sub`, and `fwd`/`inv` (`16` non-redundant tuples per `(w, p)`):

- **Grid A**: `w = 15..20`, `p = 2..12` (`66 × 16 = 1,056` non-redundant tuples).
- **Grid B**: `w = 9..16`, `p = 13..16` (`32 × 16 = 512` non-redundant tuples).
- **Total new frontier**: `1,568` non-redundant tuples (`2,352` including Variant). Combined with `exact_column_routes`: **`2,624` non-redundant tuples** (`3,936` including Variant).
- **Two-stage exact resolution**:
  1. Initial pass (`src/main.rs`, `NODE_CAP = 5,000,000` per tuple, `20.32s`): `1,495` proven empty, `7` verified witnesses, `66` unresolved (`Trans->Sub, fwd`).
  2. Exact Forward-Checking + Dynamic MRV pass (`src/bin/resolve_unresolved.rs`, `NODE_CAP = 1,000,000,000` with per-batch JSON checkpointing, `227.00s` on `<= 2` cores): resolved **all `66 / 66` previously unresolved tuples** (plus 2 re-checked `w=19, p=11` tuples = `68 / 68`) as **`PROVEN_EMPTY` (`0` witnesses, `0` unresolved)**.

## 2. Validations & Independent Second-Derivation Audits

- **Planted witness validation (`src/main.rs`)**: **`14 / 14` PASS** (`0.04s`) across every width in Grid A (`w = 15..20`) and Grid B (`w = 9..16, p = 13..16`).
- **FC-MRV planted self-test (`src/bin/resolve_unresolved.rs`)**: **`5 / 5` PASS** on planted `Trans->Sub, fwd` fixtures at `(15, 12), (15, 16), (18, 9), (19, 11), (20, 10)`.
- **Independent alternative constraint formulation audit**: Separate left-to-right rank-by-rank solver (no binary length-pattern enumeration) cross-checked on `w = 10, p = 13..16` (`64` tuples, `0.13s`): **`64 / 64` exact agreement (`0` unresolved, `0` mismatches)**.
- **Independent Python second-derivation witness check (`verify_frozen_witnesses.py`)**: Reconstructed all `7` frozen K4 witnesses from scratch in pure Python against `k4/data.py`: **`7 / 7` PASS** on 24/24 official cribs, 97/97 full re-encryption, `constraints_24`, conditional `BC/ENE` residue overlap, and `IoC`.

## 3. Final Resolved Counts (Zero Unresolved)

| Grid | Total Tuples | Proven Empty | Witness | Unresolved |
|---|---:|---:|---:|---:|
| Prior `exact_column_routes` (`w=9..14, p=2..12`) | 1,056 | 1,056 | 0 | 0 |
| **Grid A** (`w=15..20, p=2..12`, combined with FC-MRV) | 1,056 | **1,055** | **1** | **0** |
| **Grid B** (`w=9..16, p=13..16`, combined with FC-MRV) | 512 | **506** | **6** | **0** |
| **Grand Total (`w=9..20 p=2..12` + `w=9..16 p=13..16`)** | **2,624** | **2,617** | **7** | **0** |

### Exact Width × Period Exclusions Achieved (`0` Unresolved)
- **`w = 9..15, p = 2..15`**: **100% PROVEN EMPTY** (`0` witnesses, `0` unresolved).
- **`w = 15, p = 16`**: `12` proven empty (including all 4 `Trans->Sub, fwd` resolved by FC-MRV), `4` verified witnesses (`Sub->Trans, fwd`), `0` unresolved.
- **`w = 16, p = 2..14`**: **100% PROVEN EMPTY**; `w = 16, p = 15`: `15` empty, `1` witness; `w = 16, p = 16`: `15` empty, `1` witness (`0` unresolved).
- **`w = 17, 18, 20` for `p = 2..12`**: **100% PROVEN EMPTY** (`528 / 528` tuples, `0` unresolved).
- **`w = 19, p = 2..12`**: `175` proven empty, `1` witness (`p = 12, KRY/Vig/Sub->Trans/fwd`), `0` unresolved.

## 4. Verified K4 Witnesses & Calibrated Boundary Null

All `7` K4 witnesses passed independent Python 97/97 re-encryption and 24/24 crib verification:

| Grid | `w` | `p` | Config | `constraints_24` | Conditional `BC/ENE` overlap | `forced_hidden_73` | Full-PT IoC | Python 2nd-Deriv |
|---|---:|---:|---|---:|---:|---:|---:|---|
| A | 19 | 12 | `KRY/Vig/Sub->Trans/fwd` | 12 | 12/13 | 51/73 | `0.0410` | PASS |
| B | 15 | 16 | `STD/Vig/Sub->Trans/fwd` | 8 | 8/13 | 73/73 | `0.0367` | PASS |
| B | 15 | 16 | `STD/Beau/Sub->Trans/fwd` | 8 | 8/13 | 73/73 | `0.0419` | PASS |
| B | 15 | 16 | `KRY/Vig/Sub->Trans/fwd` | 8 | 8/13 | 73/73 | `0.0391` | PASS |
| B | 15 | 16 | `KRY/Beau/Sub->Trans/fwd` | 8 | 8/13 | 73/73 | `0.0436` | PASS |
| B | 16 | 15 | `STD/Vig/Sub->Trans/fwd` | 9 | 9/13 | 73/73 | `0.0374` | PASS |
| B | 16 | 16 | `STD/Vig/Trans->Sub/fwd` | 8 | 6/13 | 73/73 | `0.0339` | PASS |

### Methodological Qualifications
1. **Expected count vs. deterministic guarantee**: A large ratio $w! / 26^{24-p}$ indicates a high heuristic expected number of formal fits under an independence approximation, **not** a deterministic guarantee that a fit must exist.
2. **Conditional overlap vs. out-of-sample prediction**: Because each witness permutation $\pi$ was selected using **both** `BERLINCLOCK` and `EASTNORTHEAST`, the column `Conditional BC/ENE overlap` measures joint residue-constraint overlap conditional on both cribs—it is **not** an out-of-sample prediction of `ENE` from `BC`. All 7 witnesses produce uniform-noise full-plaintext IoC (`0.0339–0.0436` vs. English `~0.066`).
3. **Scope of the calibrated boundary null (`w = 15, p = 16`)**: The `B = 99` fixed-composition shuffle calibration (`exact_column_frontier_results.json`, denominator `= 100`, `52.85s`) tests the **capped existence-search statistic** (`NODE_CAP = 5,000,000` per tuple) on **`(w = 15, p = 16)` only**, where K4 had `4/16` witnesses (`4/16` unresolved under the 5M cap) and `99/99` shuffles had `>= 2` witnesses (`min = 2`, `median = 4`, `mean = 3.63`, `max = 6`, `388/1,584` unresolved; `null >= K4(4) = 64/99`, **`p = 0.650`**). Subsequent exact FC-MRV resolution proved K4's 4 capped `(w = 15, p = 16)` tuples empty (leaving K4's exact witness count at `4/16`), while the `p = 0.650` value specifically calibrates the original `5M`-capped search statistic on `(w = 15, p = 16)`.
