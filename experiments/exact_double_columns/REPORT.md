# Exact Exhaustive Double Ragged Columnar Transposition × Periodic Substitution (`experiments/exact_double_columns`)

**Specification:** [SPEC.md](SPEC.md)  
**Rust Solver:** [src/main.rs](src/main.rs), [Cargo.toml](Cargo.toml)  
**Independent Python Audit:** [audit_branch.py](audit_branch.py), [audit_results.json](audit_results.json)  
**Raw Results:** [results.json](results.json)  
**Compute:** Strictly $\le 2$ threads (`MAX_THREADS = 2`), **17.45 s** total wall-clock runtime (including brute oracle, 24 synthetic power checks, full 2,112-setting K4 scan, and 99 matched shuffles).

---

## 1. Executive Verdict

**Exact mathematical elimination — zero survivors (`0 / 2,112` non-redundant settings; `0 / 3,168` including Variant Beaufort; `0` unresolved timeouts).**

Across all **8 ordered rectangular width pairs** `(5,8), (8,5), (6,8), (8,6), (5,9), (9,5), (6,9), (9,6)` with ragged unpadded last rows ($N = 97$), **both unknown column orders** $(\pi_1, \pi_2) \in S_{w_1} \times S_{w_2}$, **both canonical route directions** (`fwd_fwd` and `inv_inv`), **all 3 substitution layer locations** (`S_T1_T2`, **`T1_S_T2` between transpositions**, and `T1_T2_S`), **2 alphabets** (`STD`, `KRYPTOS`), **2 non-redundant modes** (`Vig`, `Beau`, with `Variant Beaufort` exact sign-equivalent to `Vig`), and **11 periods** (`p = 2..12`):
- **Total search space exhaustively closed:** **$1.79 \times 10^{11}$** non-redundant `(pi1, pi2, setting)` configurations (**$2.68 \times 10^{11}$** counting Variant Beaufort).
- **Exact solutions on K4:** **0** (`120,783,160` MRV DFS nodes in **5.80 s** on 2 threads, **0** timeouts/unresolved settings).

---

## 2. Prior-Work Overlap Notes

- `experiments/h09_nicodemus_wide_col.py`: Part C tested only 30 Kryptos keywords ($900$ keyword pairs) for double columnar (`Sub->Trans`, `Trans->Sub`); never searched arbitrary unknown $(\pi_1, \pi_2)$ and never tested `T1 -> Sub -> T2`.
- `experiments/h70_rust_noncomm_double_poly`: Double polyalphabetic substitution only (`STD <-> KRYPTOS`), zero transposition.
- `experiments/exact_column_routes`: Exhaustive single ragged columnar ($w = 9..14$) $\times$ periodic sub ($p = 2..12$); single transposition only.
- `notes/goal_research_log.md` (`k4_rust_lab` Stage 2-2 `double_col` & Stage 4 `guided`): Heuristic Simulated Annealing only (blind test recovered 4/10 planted cases) and never tested `T1 -> Sub -> T2`.

---

## 3. Verification & Independent Branch Audits

1. **Brute-Force Small-Analog Oracle (`N = 29` prime, ragged for `(3,4)` and `(4,3)`, all 240 settings across `fwd_fwd`/`inv_inv`, all 3 layers, `STD`/`KRY`, `Vig`/`Beau`, `p = 2..6`):**
   - **240 / 240** exact solution-count matches against independent $3! \times 4! = 144$ brute-force enumeration (`0` mismatches, `0.004 s`).
2. **Synthetic 97-Char Power Checks (24 planted K4-crib ciphertexts covering all 8 ordered width pairs, both `fwd_fwd` & `inv_inv`, all 3 layers `S_T1_T2`/`T1_S_T2`/`T1_T2_S`, `p = 2..12`):**
   - **24 / 24** exact recovery with verified roundtrip crib decryption (`0.103 s`).
3. **Independent Pure-Python Audit (`audit_branch.py`, zero shared code with Rust):**
   - **Positive branch (`(5,8)` `T1_S_T2` between-transpositions synthetic fixture):** Independent Python re-encryption matched Rust ciphertext identically; witness decrypted **24 / 24** cribs; `BERLINCLOCK`-only trained forced `EASTNORTHEAST` accuracy = **13 / 13 (100%)**.
   - **Zero branch (`K4 (5,8) fwd_fwd T1_S_T2 STD Vig pi1=[0,1,2,3,4]`):** Independent Python brute-force over all $8! = 40{,}320$ permutations $\pi_2 \in S_8$ confirmed **0** solutions for both `p = 2` and `p = 7`.

---

## 4. Exact K4 Exhaustive Scan Breakdown (`2,112` Settings, 2 Threads)

| Ordered Width Pair | Perm Pairs ($w_1! \cdot w_2!$) | Settings | Exact | Unresolved | Solutions | DFS Nodes | Sum Setting Time (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `(5, 8)` | 4,838,400 | 264 | 264 | 0 | **0** | 932,924 | 27 |
| `(8, 5)` | 4,838,400 | 264 | 264 | 0 | **0** | 457,564 | 18 |
| `(6, 8)` | 29,030,400 | 264 | 264 | 0 | **0** | 4,694,923 | 564 |
| `(8, 6)` | 29,030,400 | 264 | 264 | 0 | **0** | 2,699,048 | 457 |
| `(5, 9)` | 43,545,600 | 264 | 264 | 0 | **0** | 8,547,321 | 581 |
| `(9, 5)` | 43,545,600 | 264 | 264 | 0 | **0** | 8,314,783 | 572 |
| `(6, 9)` | 261,273,600 | 264 | 264 | 0 | **0** | 49,368,072 | 4,430 |
| `(9, 6)` | 261,273,600 | 264 | 264 | 0 | **0** | 45,768,525 | 3,934 |
| **Total** | **677,376,000** | **2,112** | **2,112** | **0** | **0** | **120,783,160** | **5.80 s wall** |

*(No K4 survivors exist, so BC-only forced ENE holdout scoring on K4 survivors is vacuous; positive-fixture BC-only forced ENE was verified at 13/13 in `audit_branch.py`.)*

---

## 5. Matched Fixed-Composition Shuffled Null Calibration

- **Scope:** **99** fixed-composition shuffles of `K4_CIPHERTEXT` (seed `2026120799`) run through the identical exact solver across all **528** settings of `(5, 8)` and `(8, 5)` (`11.54 s` on 2 threads).
- **Result:** **0 / 99** shuffles produced any feasible survivor (consistent with the theoretical random expectation $\le 26^{-(24-12)} \approx 10^{-17}$ per `(pi1, pi2)` pair at $p = 12$).
- *(Note: The larger pairs `(6,8)..(9,6)` had 0 K4 survivors and were not separately shuffled 99×; their theoretical random false-positive expectation at $p = 12$ is $< 4 \times 10^{-7}$ across the entire $2.61 \times 10^8 \times 264$ space.)*
