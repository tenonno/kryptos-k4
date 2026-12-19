# Whole-Volume Carter & Mace (1923) Running-Key + Fixed Transposition Routes

## Executive Verdict

**Exact rejection achieved (`0` passes at 11/11 `BERLINCLOCK`, `0` passes at 24/24 both cribs; indeed `0` windows reach even 8/11) and near-match peak fully calibrated as null.** Across the frozen cleaned US first edition of Carter & Mace, *The Tomb of Tut-Ankh-Amen*, Vol. I (1923, 261,680 A–Z chars, SHA-256 `c92f284252490b67dac39e16fba6e769da249e4ed683f9126869491cd1726073`) combined with **552 unique cipher-route models** (`24` unique routes from `30` named definitions × `2` composition orders × `2` key orientations deduplicated to `92` unique `(c_pos, k_pos)` maps × `6` alphabet/mode variants = **144,394,368** evaluations):

- **Exact posting-list rejection** (supporting arbitrary noncontiguous key-character constraints): **0** passing 11/11 `BERLINCLOCK` and **0** passing 24/24 (`470,198` probes in `< 1 ms`, **307× fewer** than brute force; 100% agreement with full scan `bc_hist[11] == 0`).
- **Verified synthetic positives**: **12 / 12** independent Python-encrypted synthetic K4-crib positives (spanning both route families, both orders, both key orientations, and all 6 variants) are recovered at their exact `(map_id, variant, window_offset)` with 11/11 and 24/24 in `5 ms`.
- **Calibrated near-match peak** (ranked strictly by `BERLINCLOCK`, calibrated with **200 matched ciphertext-multiplicity-preserving shuffles** on 2 threads, `< 25 MB` RAM):
  - Global `max_bc = 7/11` (`ragged_4_31x3 = 7/11`, `k3_restricted = 6/11`), **2** top ties, best `EASTNORTHEAST` among ties = **1/13**.
  - $p_{\text{emp}}(\max\text{BC} \ge 7) = (197 + 1)/201 = \mathbf{0.9851}$ (184/200 shuffles reach 7, 13/200 reach 8).
  - $p_{\text{emp}}(\text{lex BC}=7, \text{ENE}_{\text{ties}} \ge 1) = (157 + 1)/201 = \mathbf{0.7861}$.
  - Secondary unranked diagnostic `max_total_24 = 11/24` ($p_{\text{emp}} = 9/201 = 0.0448$; exploratory only, both blocks known).

---

## 1. Frozen Fixed Route Set (Defined Before Scoring) & Duplicate Audit

All routes are defined in [routes.py](routes.py) strictly before scoring. Every permutation `r` (length 97) uses the repository's decryption read-route convention (`r[p]` is the ciphertext index feeding plaintext index `p`, matching `ct = raw[r]` in [k3_window_order.py](../k3_window_order.py#L46)). Both `fwd` (`r`) and `inv` (`invert_perm(r)`) are included for every route.

### Family A: Physical Kryptos Ragged Last 4 Rows (`4 / 31 / 31 / 31`, Right-Aligned Leading 4)
Verified directly from [k4/sculpture_layout.py](../../k4/sculpture_layout.py#L53-L56): `(row, col) = divmod(i + 27, 31)` places K4's leading `"OBKR"` at row 0 cols 27–30 and the remaining 93 characters on rows 1–3 cols 0–30.
- 11 geometric reading orders × (`fwd`, `inv`) = **22 named routes**: `identity` (baseline), `col_tb_lr`, `col_bt_lr`, `col_tb_rl`, `col_bt_rl`, `col_snake_lr`, `col_snake_rl`, `row_rl_tb`, `row_lr_bt`, `row_rl_bt`, `row_snake_tb`.

### Family B: Canonical K3 Decryption Route Restricted to First / Last 97 Source / Target Ranks
Verified directly against [k4/k123.py](../../k4/k123.py) (`decrypt_k3_steps()`) and [experiments/k3_window_order.py](../k3_window_order.py#L20-L31):
- `order = [v["orig"] for row in k3["steps"][-1]["grid"] for v in row]` (length 336; `k3["plaintext"][p] == k3["ciphertext"][order[p]]`), `inv_order = invert_perm(order)`.
- `k3_cipher_window` (source ranks): `[j - start for j in order if start <= j < start + 97]` for `start = 0` (`first97`) and `start = 239` (`last97`), each `fwd` (`read`) and `inv` (`write`).
- `k3_plain_window` (target ranks): `[j - start for j in inv_order if start <= j < start + 97]` for `start = 0` (`first97`) and `start = 239` (`last97`), each `fwd` (`read`) and `inv` (`write`).
- 4 restrictions × (`fwd`, `inv`) = **8 named routes**. All 8 were asserted to exist identically in `experiments.k3_window_order.routes()`.

### Duplicated Routes & Model-Level Collisions (Explicitly Audited)
1. **Route-level duplicates (`30 → 24` unique permutations; 6 removed)**:
   - 4 self-inverse involutions (`inv == fwd`): `ragged_4_31x3/identity`, `ragged_4_31x3/row_rl_tb`, `ragged_4_31x3/row_rl_bt`, `ragged_4_31x3/row_snake_tb`.
   - **2 structural K3 duplicates**: `k3_cipher_window/last97/fwd == k3_cipher_window/first97/fwd` and `k3_cipher_window/last97/inv == k3_cipher_window/first97/inv`. Because K3's double-rotation (`24×14` then `8×42`) has a periodic stride structure on `0..335`, restricting `order` to `[239, 336)` induces the exact same relative order as restricting to `[0, 97)` (whereas `k3_plain_window/first97` and `k3_plain_window/last97` are distinct).
2. **Model-level `(c_pos, k_pos)` duplicates (`96 → 92` unique decryption maps; 4 removed)**:
   - Under `identity`, `trans_then_rk` equals `rk_then_trans` for both `fwd` and `rev` keys (2 duplicates).
   - Under `row_rl_bt` (`r[p] = 96 - p`), `(trans_then_rk, fwd)` equals `(rk_then_trans, rev)` and `(trans_then_rk, rev)` equals `(rk_then_trans, fwd)` (2 duplicates).
3. **Final unique cipher models**: `92` unique `(c_pos, k_pos)` maps × `6` variants (`{STD, KRYPTOS} × {vigenere, beaufort, variant}`) = **552 unique cipher models**.

---

## 2. Independent Reference Verification & Synthetic Positives

1. **552/552 Reference Roundtrip Checks** ([routes.py](routes.py)): Independent forward encryption (`encrypt_direct`) and decryption (`decrypt_direct`) using `k4.ciphers` and explicit array permutation were roundtrip-tested on all 552 unique models and verified to match the pointwise `(c_pos, k_pos)` constraint formulation character-for-character across all 97 positions.
2. **12/12 Verified Synthetic Positives** ([run_experiment.py](run_experiment.py)): Twelve random 97-char plaintexts carrying official `EASTNORTHEAST` (21..33) and `BERLINCLOCK` (63..73) were encrypted in Python via `encrypt_direct` using real Carter Vol. I windows across both families (`identity`, `col_tb_lr`, `col_bt_rl`, `col_snake_lr`, `col_snake_rl`, `row_lr_bt`, `row_snake_tb`, `k3_cipher_window/first97`, `k3_plain_window/first97`, `k3_plain_window/last97`), both composition orders (`rk_then_trans`, `trans_then_rk`), both key orientations (`fwd`, `rev`), and all 6 cipher variants. The Rust posting-list scanner recovered **12/12** at their exact `(map_id, variant, offset)` with `11/11` and `24/24` in `5 ms`.

---

## 3. Exact Rejection & Calibrated Near-Match Results

### Exact Rejection (Posting-List Search for Noncontiguous Key Constraints)
- Precomputed posting list `postings[A..Z]` over `carter_vol1_clean.alpha` (~1.05 MB RAM, built in `< 1 ms`).
- For each of the 552 models, the scanner anchors on the training constraint (among the 11 `BERLINCLOCK` key offsets, contiguous or noncontiguous) with the shortest posting list and checks the remaining 10 offsets in $O(1)$.
- **Total posting probes**: `470,198` (vs. `144,394,368` brute-force evaluations; **307× speedup**, `< 1 ms`).
- **Exact passing `11/11` `BERLINCLOCK`**: **0** (verified identical to full brute-force scan `bc_hist[11] = 0`).
- **Exact passing `24/24` both cribs**: **0**.

### Full `BERLINCLOCK` Histogram Across All 144,394,368 Evaluations

| BC Matches | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Count | 94,438,841 | 40,885,421 | 8,051,793 | 941,917 | 72,440 | 3,813 | 141 | **2** | **0** | **0** | **0** | **0** |

### Top Near-Match Ties (`BC = 7/11`, Both Independently Verified via `decrypt_direct`)
1. **Tie #1**: `ragged_4_31x3/col_bt_rl/inv|trans_then_rk|fwd`, `KRYPTOS/vigenere`, offset `77042` (Ch. II, pp. 89–90, leaves 99–100) — **BC = 7/11** (`KFALINCLOCI`), **ENE = 1/13** (`QWZCIFSIXAGSH`), total `8/24`.
2. **Tie #2**: `ragged_4_31x3/row_lr_bt/inv|rk_then_trans|rev`, `KRYPTOS/vigenere`, offset `149463` (Ch. VII, p. 161, leaf 189) — **BC = 7/11** (`BERMINKLKOK`), **ENE = 0/13** (`WNYOOTZVJDLMC`), total `7/24`.

### Negative-Control Calibration (200 Matched Ciphertext-Multiplicity-Preserving Shuffles)
- Identical 552-model × 261,584-window optimization run on 200 seeded shuffles of `K4_CIPHERTEXT` (seed `0x4b34202619230002`, 2 threads, 143.5 s, `< 25 MB` RAM):
  - `shuf_max_bc` histogram: `6`: 3, `7`: 184, `8`: 13.
  - $p_{\text{emp}}(\max\text{BC} \ge 7) = \mathbf{0.9851}$; $p_{\text{emp}}(\text{lex BC}=7, \text{ENE}_{\text{ties}} \ge 1) = \mathbf{0.7861}$.
  - `shuf_max_total_24` histogram: `9`: 57, `10`: 135, `11`: 8 ($p_{\text{emp}}(\max\text{tot}_{24} \ge 11) = 0.0448$, unranked exploratory diagnostic).

---

## 4. OCR Limitations

1. **Substitution OCR errors are largely ruled out up to 3 errors inside `BERLINCLOCK`**: Because `bc_hist[8..11] = [0, 0, 0, 0]`, any true 97-char window suffering 1, 2, or even 3 single-letter OCR substitutions inside the 11 constrained `BERLINCLOCK` positions would still score 10/11, 9/11, or 8/11 — and zero such windows exist anywhere in the volume.
2. **Insertion / deletion (indel) OCR errors remain a real limitation for exact-offset matching**: A single dropped character (such as a missed ornamental drop-cap like `HE history` at Chapter V, leaf 149) or spurious inserted character shifts all subsequent indices by $\pm 1$. Under `rk_then_trans`, an indel only disrupts if it lands inside the 11-character contiguous training span; under `trans_then_rk`, however, the 11 constrained key offsets are scattered across the 97-character window, so any indel between the minimum and maximum constrained offset shifts downstream positions and can collapse an 11/11 match below 7/11.
3. **Editorial / source boundaries**: Excluded front/back matter (TOC, plate captions, Index), Carter's unpublished Griffith Institute excavation journals, and Volumes II–III are outside this frozen Vol. I corpus.

---

## 5. Reproduction

Reuses [prepare_corpus.py](../carter_volume_rk/prepare_corpus.py) (no copied corpus code) and compiles [route_rk_scan.rs](route_rk_scan.rs) into `--cache-dir` outside git (`<= 2` cores, `< 50 MB` peak RAM):

```bash
python experiments/carter_rk_routes/run_experiment.py --shuffles 200 --threads 2
```

All structured outputs are saved in [results.json](results.json).
