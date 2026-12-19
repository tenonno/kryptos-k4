# Targeted `(10, 11) invert=True, P = 12` Exact Search Specification

## 1. Convention Mapping: `H70` vs. Frozen `double_col` (`(10, 11) invert=True, P = 12`)

| Dimension | `H70` (`experiments/h70_graph_exact/`) | Frozen `double_col` (`column_constraint_crosscheck` / `p12_targeted`) |
| :--- | :--- | :--- |
| **Cipher Family** | Two non-commuting periodic polyalphabetic substitutions (`STD <-> KRY`), **no** transposition | Double irregular columnar transposition `(w1=10, w2=11)` with `invert=True` composed with **one** periodic polyalphabetic substitution of period `P=12` |
| **Route Direction (`invert=True`)** | N/A | Plaintext index `pos -> m = col_a_start[pos % 10] + pos // 10 -> j = col_b_start[m % 11] + m // 11` (ciphertext index `j`), with column lengths `L1 = [10]*7 + [9]*3`, `L2 = [9]*9 + [8]*2` |
| **Alphabets & Modes** | `8` canonical (`STD/KRY x Vig/Beau x order`) covering `18` sign-equivalent modes (`Var == Vig` with negated key) | `8` canonical (`STD/KRY x Vig/Beau x sub_on_ct in {0,1}`) covering `12` full-grid schedules (`Var == Vig` with negated key) |
| **Key Slot Mapping (`P = 12`)** | `(pos % p1, pos % p2)` bipartite graph | `sub_on_ct = False` (inner periodic): fixed `slot = pos % 12` on the 24 crib positions (`10` pairs + `1` triple at slot 9 `{21, 33, 69}` + `1` unconstrained singleton at slot 2 `{26}`). `sub_on_ct = True` (outer periodic): `slot = j % 12` depends on ciphertext index `j = offset + row_b`. |

## 2. Targeted Execution Plan & Caps (`<= 2` cores, `< 18 min`, before `22:57 UTC`)

1. **Subgroup 1 (`sub_on_ct = False`, inner periodic `P = 12`, 4 canonical = 6 full schedules):**
   - Exact forward-checking solver [`fast_p12_exact.rs`](fast_p12_exact.rs) exploiting fixed mod-12 BC/ENE slot pairings via `shift_off_mask[t][rb][v]: u128` + `future_masks` pruning (`71.15x` wall-clock speedup / `304.8x` fewer nodes vs. `fast_inv1_p7_12.exe` on K4 shard `(0,1)`).
   - Target: full `90/90` shards (`100%` exact global closure) into `p12_sub0.jsonl`.
2. **Subgroup 2A (`sub_on_ct = True`, outer periodic `P = 12`, `STD` alphabet: `STD-Vig`, `STD-Beau`, 2 canonical = 3 full schedules):**
   - Exact forward-checking solver [`fast_p12_sub1.rs`](fast_p12_sub1.rs) using L1 `slot_off_mask[rb][s]` + L2 `shift_off_mask[t][rb][v]` (`1.52x` wall-clock / `5.27x` fewer nodes vs. `fast_inv1_p7_12.exe`).
   - Target: full `90/90` shards (`100%` exact global closure) into `p12_sub1_std.jsonl` (cap `540 s`).
3. **Subgroup 2B (`sub_on_ct = True`, outer periodic `P = 12`, `KRYPTOS` alphabet: `KRY-Vig`, `KRY-Beau`, 2 canonical = 3 full schedules):**
   - Run with remaining time strictly capped to finish by `22:54 UTC` into resumable `p12_sub1_kry.jsonl`.
   - Any setting with `< 90/90` shards is reported strictly as `UNKNOWN` (never treated as global `UNSAT`).
4. **Validation & Verification:**
   - Independent planted positive controls for both `sub_on_ct = 0` and `sub_on_ct = 1` verifying `SAT`, exact 24-crib projection, full 97-char re-encryption, and adjacent-shard `UNSAT`, plus exact shard `(0,1)` cross-check against `fast_inv1_p7_12.exe`.
