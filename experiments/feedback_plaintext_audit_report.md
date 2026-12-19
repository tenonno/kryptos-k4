# Independent Audit: Feedback Table Schedules & Prior-Plaintext Switching

## 1. Audit of `experiments/feedback_table_schedules.py`

- **Scope**: 54 ciphertext-driven rule-instances (9 rules x n in 3..8), causal post-update.
- **Independent pair-conflict recomputation**: 54/54 exact match with `feedback_table_schedules_results.json` (`train_c2_compatible`: 23/54, `holdout_c1_compatible`: 0/54, `joint_compatible`: 0/54, excluded: 54/54).
- **Update-order check**: Post-update (`use phase`, then `phase = (phase + step[i]) % n`) is the unique causal order for ciphertext-driven encryption (`C[i]` is unknown until after encrypting `P[i]`). Note that `*-direction-*` sets `step[0]=0` and `step[i]=cmp(C[i], C[i-1])`, so with post-update `phase[1]` is always 0 and comparisons lag by 1 position. Under non-causal pre-update, `joint_compatible` is 0/54.
- **Holdout loophole**: `feedback_table_schedules.py` scores holdout using only backward lookup `trained.get((table, ct))`, which ignores both within-holdout conflicts and forward `(table, pt) -> ct` conflicts. Consequently, both rules that produce `observed = 1` (`morse-dashes, n=4` and `standard-direction--1, n=8`) are actually **jointly incompatible** (`joint_compatible = False`):
  - `morse-dashes` (n=4): `covered=1, correct=1`, yet `joint_compatible=False` (holdout conflicts=2, cross conflicts=1); witness: pos 71 (O->F) vs pos 26 (O->Q) at table 1 (forward_pt_collision).
  - `standard-direction--1` (n=8): `covered=1, correct=1`, yet `joint_compatible=False` (holdout conflicts=1, cross conflicts=0); witness: pos 32 (S->S) vs pos 33 (T->S) at table 0 (backward_ct_collision).
- **Shuffled null interpretation**: Reproduced exact null histogram `{0: 883, 1: 113, 2: 3}` (seed=721043, trials=999, empirical p=0.117). When joint bijection consistency is enforced, K4 has `observed = 0` (0/54 survivors), while 792/999 shuffled-K4 trials have at least one jointly compatible rule.

## 2. Prior-Plaintext Vowel/Consonant Step-Switching Family

- **Definition**: Causal post-update `phase[i+1] = (phase[i] + step(P[i])) mod n`, where `step(P[i]) = step_v` if `P[i] in {A,E,I,O,U}` else `step_c`, for `(step_v, step_c) in {(1,0), (0,1), (2,1), (1,2)}` and `n in 2..8` (28 rule-instances; 24 for `n in 3..8`).
- **Unknown plaintext handling**: Because `P[0:21]` and `P[34:63]` are unknown, we allow independent unknown initial phases `(phi1, phi2) in {0..n-1}^2` at positions 21 and 63 and check all `n^2` alignments without guessing missing text.
- **Synthetic positives**: 280/280 round-trip OK, 280/280 true alignments survived across all 28 cases (zero false exclusions).
- **K4 results**: **27/28 excluded** (23/24 for `n in 3..8`), **1/28 surviving**.
- **Structural theorem from K4 ciphertext doublets**: K4 contains three adjacent ciphertext doublets with distinct crib plaintexts: `pos 25:N->Q, 26:O->Q`, `pos 32:S->S, 33:T->S`, and `pos 67:I->T, 68:N->T`. Any prior-plaintext post-update rule with `step(N) == 0 (mod n)`, `step(S) == 0 (mod n)`, or `step(I) == 0 (mod n)` is immediately excluded for all alignments. This unconditionally excludes `pt-vowel-1-cons-0` and `pt-vowel-0-cons-1` for **every** `n >= 2`.
- **Sole survivor**: `pt-vowel-2-cons-1` at `n = 8` survives on 24/64 alignments (3/8 relative offsets `delta = (phi2 - phi1) mod 8`). However, on 200 shuffled-K4 null trials, 131/200 also survive on `pt-vowel-2-cons-1` at `n = 8` (189/200 have at least one survivor across the family), so this single `n=8` survival is consistent with chance given 8 unconstrained 26-letter tables.

### Exact Counts & Collision Witnesses (Prior-Plaintext Family)

| Rule | n | Surviving / Total | Status | Reason / Witness |
|---|---:|---:|---|---|
| `pt-vowel-1-cons-0` | 2 | 0/4 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 0 (backward_ct_collision) |
| `pt-vowel-1-cons-0` | 3 | 0/9 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-1-cons-0` | 4 | 0/16 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 2 (backward_ct_collision) |
| `pt-vowel-1-cons-0` | 5 | 0/25 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 2 (backward_ct_collision) |
| `pt-vowel-1-cons-0` | 6 | 0/36 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 2 (backward_ct_collision) |
| `pt-vowel-1-cons-0` | 7 | 0/49 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 2 (backward_ct_collision) |
| `pt-vowel-1-cons-0` | 8 | 0/64 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 2 (backward_ct_collision) |
| `pt-vowel-0-cons-1` | 2 | 0/4 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-0-cons-1` | 3 | 0/9 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-0-cons-1` | 4 | 0/16 | EXCLUDED | within_crib1_conflict: pos 23(S->R) vs pos 28(T->R) @ tbl 0 (backward_ct_collision) |
| `pt-vowel-0-cons-1` | 5 | 0/25 | EXCLUDED | within_crib2_conflict: pos 65(R->P) vs pos 72(C->P) @ tbl 1 (backward_ct_collision) |
| `pt-vowel-0-cons-1` | 6 | 0/36 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-0-cons-1` | 7 | 0/49 | EXCLUDED | within_crib2_conflict: pos 67(I->T) vs pos 68(N->T) @ tbl 3 (backward_ct_collision) |
| `pt-vowel-0-cons-1` | 8 | 0/64 | EXCLUDED | within_crib2_conflict: pos 67(I->T) vs pos 68(N->T) @ tbl 3 (backward_ct_collision) |
| `pt-vowel-2-cons-1` | 2 | 0/4 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-2-cons-1` | 3 | 0/9 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-2-cons-1` | 4 | 0/16 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-2-cons-1` | 5 | 0/25 | EXCLUDED | within_crib1_conflict: pos 24(T->V) vs pos 28(T->R) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-2-cons-1` | 6 | 0/36 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-2-cons-1` | 7 | 0/49 | EXCLUDED | within_crib1_conflict: pos 28(T->R) vs pos 33(T->S) @ tbl 3 (forward_pt_collision) |
| `pt-vowel-2-cons-1` | 8 | 24/64 | SURVIVES | survives deltas=[0, 2, 4] |
| `pt-vowel-1-cons-2` | 2 | 0/4 | EXCLUDED | within_crib1_conflict: pos 25(N->Q) vs pos 26(O->Q) @ tbl 0 (backward_ct_collision) |
| `pt-vowel-1-cons-2` | 3 | 0/9 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-1-cons-2` | 4 | 0/16 | EXCLUDED | within_crib1_conflict: pos 28(T->R) vs pos 33(T->S) @ tbl 3 (forward_pt_collision) |
| `pt-vowel-1-cons-2` | 5 | 0/25 | EXCLUDED | within_crib1_conflict: pos 21(E->F) vs pos 30(E->G) @ tbl 0 (forward_pt_collision) |
| `pt-vowel-1-cons-2` | 6 | 0/36 | EXCLUDED | within_crib2_conflict: pos 65(R->P) vs pos 72(C->P) @ tbl 3 (backward_ct_collision) |
| `pt-vowel-1-cons-2` | 7 | 0/49 | EXCLUDED | within_crib1_conflict: pos 24(T->V) vs pos 28(T->R) @ tbl 4 (forward_pt_collision) |
| `pt-vowel-1-cons-2` | 8 | 0/64 | EXCLUDED | within_crib1_conflict: pos 28(T->R) vs pos 33(T->S) @ tbl 3 (forward_pt_collision) |
