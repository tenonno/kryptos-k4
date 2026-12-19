# Exact Ragged Columnar Routes × Periodic Substitution (`w = 9..14`, `p = 2..12`)

## 1. Preregistered Model & Parameter Space

- **Grid & padding/end convention**: Standard unpadded row-filled ragged grid of length $N = 97$ and width $w$. Let $q = \lfloor 97 / w \rfloor$ and $r = 97 \bmod w$. Columns $0 \dots r-1$ are **long** (length $q + 1$); columns $r \dots w-1$ are **short** (length $q$). No padding characters are added.
- **Route directions** (for unknown column order $\pi \in S_w$, with segment offsets $\text{off}_k = \sum_{j < k} \text{len}(\pi_j)$):
  - `fwd` (row-write, column-read): plaintext index $i_{\text{pt}} = \text{row}\cdot w + \pi_k$ pairs with ciphertext index $i_{\text{ct}} = \text{off}_k + \text{row}$.
  - `inv` (column-write, row-read): plaintext index $i_{\text{pt}} = \text{off}_k + \text{row}$ pairs with ciphertext index $i_{\text{ct}} = \text{row}\cdot w + \pi_k$.
- **Composition orders** (unknown periodic key $k \in \mathbb{Z}_{26}^p$, $p \in \{2, \dots, 12\}$):
  - `Sub->Trans`: key residue is $i_{\text{pt}} \bmod p$.
  - `Trans->Sub`: key residue is $i_{\text{ct}} \bmod p$.
- **Alphabets & modes**: `STD` and `KRYPTOS`, modes `Vig` and `Beau` (`Variant Beaufort` is exact sign-equivalent to `Vig` under $k \mapsto -k \bmod 26$ since $k$ is wholly unknown).
- **Unique parameter settings**:
  - Per width $w$: $11 \text{ (periods)} \times 2 \text{ (alphabets)} \times 2 \text{ (non-redundant modes)} \times 2 \text{ (orders)} \times 2 \text{ (directions)} = \mathbf{176}$ non-redundant settings ($\mathbf{264}$ including Variant).
  - Across $w \in \{9, 10, 11, 12\}$: **$704$** non-redundant settings ($1,056$ with Variant), $\sum_{w=9}^{12} w! = 522,910,080$ raw column orders across widths, giving $176 \times \sum_{w=9}^{12} w! = \mathbf{92,032,174,080}$ ($\approx 9.20 \times 10^{10}$) non-redundant `(pi, setting)` pairs ($264 \times 522,910,080 = 138,048,261,120 \approx 1.38 \times 10^{11}$ with Variant).
  - Across $w \in \{9, 10, 11, 12, 13, 14\}$: **$1,056$** non-redundant settings ($1,584$ with Variant), $\sum_{w=9}^{14} w! = 93,928,222,080$ raw column orders across widths, giving $176 \times \sum_{w=9}^{14} w! = \mathbf{16,531,367,086,080}$ ($\approx 1.65 \times 10^{13}$) non-redundant `(pi, setting)` pairs ($264 \times 93,928,222,080 = 24,797,050,629,120 \approx 2.48 \times 10^{13}$ with Variant).

## 2. Exact Recursive Algorithm (Length-Pattern Decomposition + MRV Backtracking)

1. Enumerate all $\binom{w}{r}$ binary length patterns $b \in \{0, 1\}^w$ specifying which ranks hold long vs. short columns ($\binom{9}{7}=36$, $\binom{10}{7}=120$, $\binom{11}{9}=55$, $\binom{12}{1}=12$, $\binom{13}{6}=1716$, $\binom{14}{13}=14$).
2. Fixing $b$ uniquely determines every segment offset $\text{off}_k$ and segment length $\text{len}_k$:
   - For `fwd`, assign crib-bearing columns $c$ (sorted descending by crib count) to unused ranks $k$ of matching length.
   - For `inv`, assign crib-bearing ranks $k$ (sorted descending by crib count) to unused columns $c$ of matching length.
3. Assigning a column/rank immediately fixes the required key value $k_{\text{req}}$ at every covered crib residue; any conflict prunes immediately.
4. Any leaf with $m_L$ remaining crib-free long columns and $m_S$ remaining crib-free short columns accounts for exactly $m_L!\cdot m_S!$ full column orders without enumerating degenerate permutations of crib-free columns.

## 3. Verification & K4 Results (`<= 2` Logical Cores)

- **Brute-force oracle (`w = 5, 6, 7`, all `176` settings/width)**: **`528 / 528`** exact count matches (`0` mismatches, `0.11s`).
- **Positive synthetic fixtures (`w = 9..12`, all 4 `(order, dir)` combinations)**: **`16 / 16`** recovered (`0` missed).
- **K4 exact exhaustive result (`w = 9..14`, `p = 2..12`, `0.68s`, `30,369,429` DFS nodes, `0` timeouts)**:
  - **`0 / 1,056`** non-redundant settings (`0 / 1,584` including Variant) have any valid column order (`0` valid orders across all $16,531,367,086,080 \approx 1.65 \times 10^{13}$ non-redundant `(pi, setting)` configurations).
  - In particular, H09's single ragged columnar transposition × periodic substitution gap is **100% mathematically closed** for all widths `w = 9..14` and periods `p = 2..12`.
- **Fixed-composition null calibration (`B = 199` shuffles of `K4_CIPHERTEXT` across full `w = 9..12`, `3.06s`, denominator `= 200`)**:
  - `0 / 199` shuffles had any valid order (`min = median = max = 0`, `p = 1.0`), consistent with the exact expectation $12! / 26^{24-12} \approx 5 \times 10^{-9}$ per setting.
