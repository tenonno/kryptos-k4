# AMSCO Exact Recovery Protocol (`experiments/amsco_exact_recovery`)

## 1. Scope & Motivation
Prior experiment `H33` (`experiments/h33_irregular_transpositions.py`) tested AMSCO transposition exhaustively only for widths `w = 3..7` (`w!` column orders) plus a small set of Kryptos keywords for `w = 7..14`. Arbitrary column permutations for `w = 8..11` (`8! = 40,320` to `11! = 39,916,800`) were untested.

This experiment performs an **exact branch-and-bound / column-by-column CSP existence search** over arbitrary column orders for `w = 8..11` on K4 (`N = 97`, 24 public cribs: `21..33 = EASTNORTHEAST`, `63..73 = BERLINCLOCK`).

## 2. Parameter Space (Frozen)
- **Widths**: `w in {8, 9, 10, 11}` (arbitrary column orders, all `w!` permutations).
- **AMSCO Cell Conventions**:
  - `start_size in {1, 2}`: size of cell `(0, 0)`.
  - `mode`:
    - `chk` (standard ACA checkerboard): cell `(r, c)` has capacity `1` if `(r + c + (start_size - 1)) % 2 == 0` else `2`.
    - `seq` (continuous sequential 1-2 alternation across rows): distinct from `chk` only for even `w` (`w = 8, 10`); identical for odd `w` (`w = 9, 11`).
  - **Odd-last-cell handling on `N = 97`**: `take = min(cap, 97 - pos)` (no padding; if the last cell has capacity 2 and 1 character remains, it takes 1 character).
- **Transposition Direction**:
  - `fwd`: write plaintext into AMSCO grid row-by-row, read columns top-to-bottom in `col_order` (`C[j] = P[enc[j]]`).
  - `inv`: inverse permutation (`C[enc[j]] = P[j]`, i.e., write by columns in `col_order`, read row-by-row).
- **Composition Order**:
  - `Sub->Trans`: periodic substitution on plaintext index `i % p`, then AMSCO transposition.
  - `Trans->Sub`: AMSCO transposition, then periodic substitution on ciphertext index `j % p`.
- **Periodic Substitution**:
  - Alphabets: `STD` (`A..Z`), `KRYPTOS` (`KRYPTOSABCDEFGHIJLMNQUVWXZ`).
  - Families: `Vigenere` (mathematically equivalent to `Variant Beaufort` over free periodic keys via `K' = -K mod 26`) and `Beaufort`.
  - Periods: `p in {2, 3, ..., 12}` with free key residues `K[0..p-1] in {0..25}`.

Total tuples:
- `w = 8`: `4 grids × 2 dirs × 2 orders × 2 alphas × 2 modes × 11 periods = 704` tuples
- `w = 9`: `2 grids × 2 dirs × 2 orders × 2 alphas × 2 modes × 11 periods = 352` tuples
- `w = 10`: `4 grids × 2 dirs × 2 orders × 2 alphas × 2 modes × 11 periods = 704` tuples
- `w = 11`: `2 grids × 2 dirs × 2 orders × 2 alphas × 2 modes × 11 periods = 352` tuples
- **Grand total**: `2,112` `(w, start_size, grid_mode, dir, comp_order, alphabet, sub_mode, period)` tuples.

## 3. Verification Requirements (Before Accepting K4 Results)
1. **Tiny-width independent brute-force oracle (`w = 3..5`)**: verify 100% exact match of SAT/UNSAT and exact solution counts between the Rust CSP solver and an independent naive Python enumerator across all combinations of `(start_size, grid_mode, dir, comp_order, alphabet, sub_mode, p)`.
2. **Off-identity planted 97-char English controls (`w = 8, 9, 10`)**: independently encrypt held-out natural English 97-char passages containing the 24 K4 cribs using off-identity column orders and periodic keys, run the Rust CSP solver, confirm exact recovery of the planted solution, and independently regenerate the 97-char ciphertext.

## 4. Ranking, Regeneration & Timeout Policy
- Any exact 24/24 K4 solution is decrypted (for any unconstrained key residue, all 26 values are evaluated or flagged explicitly as underdetermined) and scored strictly on the **73 non-crib positions** using the disjoint 14-book English 4-gram/5-gram language model (`%TEMP%/k4_gromark_tmp/`).
- Every surviving candidate's 97-char ciphertext is independently re-encrypted in Python and verified to match `K4_CIPHERTEXT` character-for-character.
- If a `w = 11` tuple exceeds its per-tuple time/node budget, it is explicitly recorded as `UNKNOWN` (never conflated with `UNSAT`).
- Compute limit: strictly `<= 2` threads (`cargo build -j 2`, `--threads 2`).
