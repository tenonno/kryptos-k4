# Preregistered Continuation Specification: Sharded Exact Closure of `(9,10)` Remaining 30 Settings & `(10,11)` Low-`p` (`p=5, 6`)

**Status:** FROZEN BEFORE IMPLEMENTATION & EXECUTION (without reading `column_constraint_crosscheck`; no recalibration)  
**Compute Budget:** Strictly $\le 2$ logical threads (`MAX_THREADS = 2`), global wall-clock guard `44 min` (`< 50 min` budget).

---

## 1. Exact Scope & Avoidance of Redundant Work
Reading our prior completed matrix [results.json](results.json):
- Already closed (`exact_zero`, **NOT re-run**):
  - `(7, 8)` outer: `128 / 128` canonical (`192 / 192` schedules)
  - `(8, 9)` outer: `128 / 128` canonical (`192 / 192` schedules)
  - `(9, 10)` outer: `98 / 128` canonical (`148 / 192` schedules)
  - `7/8` & `8/9` mixed/middle extension: `896 / 896` canonical (`1,344 / 1,344` schedules)
- **Priority 1 (Direct Outstanding Scientific Uncertainty):**
  - The exact **30** unresolved non-redundant `(9, 10)` outer-layer settings (`44 / 192` schedules, all in `p = 9..12`).
  - Per-setting time cap: `120s` (with shard-level checkpointing so any timeout is strictly resumable).
- **Priority 2 (Predeclared Low-`p` Focus on `(10, 11)`):**
  - **2A:** `(10, 11)` outer `p = 5` (`16` non-redundant settings = `24` schedules), per-setting time cap `90s`.
  - **2B:** `(10, 11)` outer `p = 6` (`16` non-redundant settings = `24` schedules), per-setting time cap `90s`.
  - Remaining `(10, 11)` `p = 7..12` (`96` non-redundant settings = `144` schedules) remain explicitly `unresolved` (not run in this low-`p` continuation).

---

## 2. Sharded Algorithm & Per-Tuple Continuation Checkpoints
1. **Prefix-Pair Sharding on the Small Axis $w_{\text{small}}$:**
   - Partition $S_{w_{\text{small}}}$ into $S = w_{\text{small}}(w_{\text{small}} - 1)$ disjoint shards indexed by ordered prefix pair $(a, b)$ with $a \neq b \in \{0..w_{\text{small}}-1\}$:
     - For `(9, 10)` ($w_{\text{small}} = 9$): **72 shards** of $7! = 5{,}040$ permutations each ($72 \times 5{,}040 = 362{,}880 = 9!$).
     - For `(10, 11)` ($w_{\text{small}} = 10$): **90 shards** of $8! = 40{,}320$ permutations each ($90 \times 40{,}320 = 3{,}628{,}800 = 10!$).
2. **Algorithmic Optimization (Exact Self-Consistency Bitmask Pruning):**
   - For `fwd` stages, precompute a `u128` bitmask `valid_base[col]` over all offsets `base in 0..=N-len(col)` indicating whether `col`'s internal cribs are self-consistent (0 internal key-residue conflicts). Any `(col, rank)` failing `(valid_base[col] & (1u128 << off[rank])) == 0` is pruned in 1 cycle before touching `key[]`.
3. **Resumable Per-Tuple Checkpoints:**
   - Each unique non-redundant tuple `(w1, w2, dir, layer, alpha, mode, p)` writes its completed shards incrementally (flushed per shard) to `experiments/exact_calibration_routes/checkpoints/{w1}_{w2}_{dir}_{layer}_{alpha}_{mode}_p{p}.jsonl`.
   - A tuple is certified `exact_zero` **if and only if** all `72/72` (for `(9,10)`) or `90/90` (for `(10,11)`) shards complete with `0` witnesses.
   - Any tuple hitting its per-setting cap or the global wall-clock guard is labeled `unresolved_partial` with exact certified shard count (`k / 72` or `k / 90`), certified outer permutation count, and percentage coverage — never conflated with complete exclusion.

---

## 3. 97-Letter Planted Controls (at Each Period Range & Time Cap)
Before running K4, verify **6 planted 97-char K4-crib controls** through the exact sharded solver under the **exact same per-setting time caps** (with planted permutations placed in mid/late shards so recovery is non-trivial):
- `(9, 10)` at `p = 9` (`fwd_fwd`, `S_T1_T2`), `p = 10` (`inv_inv`, `S_T1_T2`), `p = 11` (`fwd_fwd`, `T1_T2_S`), `p = 12` (`fwd_fwd`, `S_T1_T2`).
- `(10, 11)` at `p = 5` (`fwd_fwd`, `S_T1_T2`) and `p = 6` (`inv_inv`, `T1_T2_S`).
