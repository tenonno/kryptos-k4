# Exact Ragged Columnar Transposition × PT/CT Autokey (`w = 5..12`, `L = 1..12`)

## 1. Scope & Explicit Overlap Disclosure vs. Prior Experiments

- **Model tested**: Single unpadded row-filled ragged columnar transposition of unknown column order $\pi \in S_w$ ($w \in \{5, \dots, 12\}$ on $N = 97$) composed with standard **plaintext-autokey (PT)** or **ciphertext-autokey (CT)** with arbitrary unknown primer $K \in \mathbb{Z}_{26}^L$ ($L \in \{1, \dots, 12\}$).
  - Alphabets: `STD`, `KRYPTOS`.
  - Modes (all 3 tested with exact signs, since unknown primer does **not** equate `Vig` and `Var` under autokey feedback $+X_{i-L}$ vs. $-X_{i-L}$): `Vig` ($y = x + s$), `Beau` ($y = s - x$), `Var` ($y = x - s$) mod 26.
  - Composition orders: `Sub->Trans` and `Trans->Sub`.
  - Route directions: `fwd` (row-write / col-read) and `inv` (col-write / row-read).
  - **Distinct settings per `(w, L)`**: $2 \times 3 \times 2 \times 2 \times 2 = \mathbf{48}$ (`576` per width `w`; `2,880` for `w = 5..9`; `1,728` for `w = 10..12`; **`4,608` total**).
  - **Raw `(pi, setting)` route tuples** (each covering all $26^L$ arbitrary primers via exact inversion):
    - `w = 5..9`: $576 \times \sum_{w=5}^{9} w! = 576 \times 409,080 = \mathbf{235,630,080}$.
    - `w = 10..12`: $576 \times \sum_{w=10}^{12} w! = 576 \times 522,547,200 = \mathbf{300,987,187,200}$ ($\approx 3.01 \times 10^{11}$).
    - **Combined `w = 5..12`**: $576 \times 522,956,280 = \mathbf{301,222,817,280}$ ($\approx 3.01 \times 10^{11}$).
- **Explicit overlap disclosure**:
  - `H02` (`experiments/h02_keystreams.py`): autokey **without** unknown-order ragged columnar transposition (no overlap).
  - `H07` (`experiments/h07_extended_gromark_lfsr.py`): Gromark/LFSR keystreams, not columnar × autokey (no overlap).
  - `Mode 6` (`experiments/goal_lab/k4_rust_lab/src/sandwich_autokey.rs`): 3-stage `Autokey(PT/CT, L=1..8) -> Trans(w=2..7 + Weltzeituhr 48) -> PolySub2(720 outer)`. Overlaps **only** at `w = 5..7, L = 1..8, Sub->Trans` when the outer layer is identity; **strictly new** for `w = 8..12`, `L = 9..12`, and all `Trans->Sub` (`w = 5..12, L = 1..12`).
  - `exact_column_routes` / `exact_column_frontier`: **periodic** substitution ($p = 2..16$), not autokey (no overlap).

## 2. Exact Constraint Derivations (Fixed Route Permits Exact Inversion)

Let `pt_to_ct[i]` be the bijection defined by `(w, pi, dir)` and `S[i]` the autokey keystream (`K[i]` for $i < L$, else `X[i-L]` for PT-autokey or `Y[i-L]` for CT-autokey):

1. **`Trans -> Sub`, CT-autokey**: For every $j \ge L$, $X[j] = \text{dec}(C[j], C[j-L])$ is a precomputed constant independent of $\pi$. Any crib $(i, P_i)$ landing at $j = \text{pt\_to\_ct}[i] \ge L$ must satisfy $X[j] = P_i$ ($O(1)$ per-slot filter); $j < L$ is freely absorbed by $K[j]$.
2. **`Trans -> Sub`, PT-autokey**: Because $C[0..96]$ is fixed, along each residue class $r \in \{0..L-1\}$, $X[r + tL]$ is a bijection of $K[r]$. Precomputing `primer_req[j][x]` reduces every crib landing at $j$ to an exact $O(1)$ equality `primer[j % L] == primer_req[j][P_i]`.
3. **`Sub -> Trans`, CT-autokey**: $Y[i] = C[\text{pt\_to\_ct}[i]]$. Every crib $i \ge L$ (all 24 K4 cribs since $\min(\text{CRIBS}) = 21 > 12$) imposes $Y[i] = \text{enc}(P_i, Y[i-L])$, triggered immediately once the units controlling $i$ and $i - L$ are both placed.
4. **`Sub -> Trans`, PT-autokey**: $Y[i] = C[\text{pt\_to\_ct}[i]]$. Along every residue class $r \in \{0..L-1\}$, consecutive cribs $i_1 < i_2$ ($i_1 \equiv i_2 \pmod L$) impose an exact forward chain $x_{i_1} = P_{i_1}$, $x_{q} = \text{dec}(Y[q], x_{q-L})$ for $q = i_1 + L, \dots, i_2$, requiring $x_{i_2} = P_{i_2}$. Triggering each chain as soon as all units controlling $\{i_1+L, \dots, i_2\}$ are placed resolves all 4,608 tuples in `0.75s` (e.g., at $w = L = 12$ `fwd`, every chain lies inside a single column and fires at depth 0).

## 3. Validations & Exact K4 Results (`<= 2` Logical Cores)

- **Small-modulus brute-force oracle (`M = 5`, `N = 18`, `w = 4`, `L = 1..3`)**: **`72 / 72` exact route-count matches (`0` mismatches)** against full brute-force enumeration of all $4! \times 5^L$ `(pi, primer)` pairs across all 24 `(mode, autokey, order, dir)` combinations.
- **Independent synthetic K4-length positives (`N = 97`, `M = 26`)**: **`24 / 24` PASS** across all 24 `(mode, autokey, order, dir)` combinations (`w = 5..10`, `L = 1..10`), each passing full 97-char re-encryption and 24/24 crib checks.
- **Exact K4 counts (`0.75s` total on `<= 2` cores, `0` timeouts)**:

| Width `w` | Tuples (`L=1..12 × 48`) | Proven Empty | Witness | Unresolved | Total DFS Nodes |
|---:|---:|---:|---:|---:|---:|
| 5 | 576 | 576 | 0 | 0 | 7,989 |
| 6 | 576 | 576 | 0 | 0 | 5,983 |
| 7 | 576 | 576 | 0 | 0 | 13,179 |
| 8 | 576 | 576 | 0 | 0 | 17,752 |
| 9 | 576 | 576 | 0 | 0 | 98,492 |
| 10 | 576 | 576 | 0 | 0 | 342,427 |
| 11 | 576 | 576 | 0 | 0 | 1,133,617 |
| 12 | 576 | 576 | 0 | 0 | 13,112,759 |
| **Total (`w=5..12`)** | **4,608** | **4,608** | **0** | **0** | **14,732,198** |

- **Exact exclusion scope**: Mathematically rules out **all** single unpadded row-filled ragged columnar transpositions of width `w = 5..12` (both `fwd` and `inv`) composed in either order (`Sub->Trans` or `Trans->Sub`) with standard PT-autokey or CT-autokey of **any** primer length `L = 1..12` (`26^L` primers) in `STD` or `KRYPTOS` alphabets under `Vig`, `Beau`, or `Variant`. Because **0** witnesses exist across the entire range, no paired-shuffle calibration of a witness transition is triggered. Does **not** cover widths `w >= 13`, primer lengths `L >= 13`, double columnar transposition, Quagmire III/IV with unknown mixed alphabets, or padded/null-masked grids.
