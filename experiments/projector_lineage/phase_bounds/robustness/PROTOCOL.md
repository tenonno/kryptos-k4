# Frozen Protocol: Auditable Error-Distance & Robustness Companion (`phase_bounds/robustness`)

- **Frozen Date**: 2026-12-07
- **Thread Cap**: Strictly `<= 2` compute threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`).
- **Scope**: Corr's `p = 6` **no-slip** and **one `delta = 3` jump** (all 96 break positions in 1-based coordinates `2..97`, grouped into canonical equivalence classes on the 24 official K4 crib positions `22..34` [`EASTNORTHEAST`] and `64..74` [`BERLINCLOCK`]).

---

## 1. Two Strictly Separated Model Hypotheses

1. **Model M1 — `six_independent_bijections` ($\pi_0, \dots, \pi_5 \in S_{26}$)**:
   - Each mod-6 residue class $r \in \{0..5\}$ has its own completely independent arbitrary monoalphabetic bijection $\pi_r \in S_{26}$ ($C_i = \pi_{r(i)}(p_i)$).
   - A subset $S \subseteq I$ is M1-feasible iff within every residue class $r$, $(p_i = p_j) \iff (C_i = C_j)$ for all $i, j \in S$ with $r(i) = r(j)$.
2. **Model M2 — `one_cyclic_output_alphabet` (Quagmire II, $\pi \in S_{26}, k \in \mathbb{Z}_{26}^6$)**:
   - Single fixed arbitrary output bijection $\pi \in S_{26}$ with periodic source key $k_0=0, k_1, \dots, k_5 \in \mathbb{Z}_{26}^6$: $C_i = \pi((k_{r(i)} + p_i) \bmod 26)$ (which by exact sign isomorphism $\pi_{\text{rev}}(x) = \pi((-x)\bmod 26)$ is algebraically identical to Beaufort $C_i = \pi((k_{r(i)} - p_i) \bmod 26)$).
   - Strictly stronger than M1: $\text{MFS}(M2) \subseteq \text{MFS}(M1)$ and $d^*(M2) \ge d^*(M1)$.

---

## 2. Three Strictly Distinguished Perturbation Mechanisms

1. **`delete_constraint` (Arbitrary Constraint Deletion)**: Remove $d$ official crib pairs $(i, p_i, C_i)$ from the 24-crib constraint set without altering any phase or other ciphertext position. Yields exact Maximum Feasible Subset (MFS) size $24 - d^*$ and minimum removal distance $d^*$.
2. **`letter_substitution` (Single-Letter Substitution)**: Keep all 24 positions and phases intact, and replace 1 published CT letter $C_i \mapsto C_i'$ (or 1 PT letter $p_i \mapsto p_i'$) across all $24 \times 25 = 600$ single-letter changes. Directly tests whether **any single wrong published letter** can rescue M1 or M2.
3. **`ct_deletion_phase_shift` (Actual Ciphertext Letter Deletion)**: Physically delete 1 ciphertext letter at 1-based position $d_{\text{del}} \in \{1..97\}$, shifting all subsequent ciphertext characters leftward by 1 (simultaneously shifting aligned CT characters AND key phase by `±1 mod 6`).

---

## 3. Verification, Bounds, and Controls

- **Independent Lower Bound**: Maximum vertex-disjoint conflict packing (vertex-disjoint contradicting pairs / minimal infeasible subsets) proves $d^* \ge L$ independently of the MFS search.
- **Concrete Minimal Set & Retained Witness**: Exhibit a concrete minimal removal set of size $d^*$, total count of minimal sets, and a verified witness `(k_0..k_5, partial pi)` re-encrypting 100% of the $24 - d^*$ retained positions.
- **Targeted Block Tests**: Explicitly test whether deleting `EAST_1` (`22..25`) alone, `EAST_2` (`31..34`) alone, or `BC` (`64..74`) subsets suffices.
- **Planted 1-Error Synthetic Tests**: Plant 1 single-letter error in true `p = 6` no-slip and `delta = 3` one-slip ciphers and verify exact recovery of $d^* = 1$ and the planted position.
- **Small Exhaustive Brute-Force Oracle**: `A = 6, p = 3, N = 8`, verifying exact $d^*(M1)$ and $d^*(M2)$ against all $2^8 = 256$ subsets × all $25,920$ `(k, pi)` pairs.
- **Composition Shuffles (`N = 100`)**: Distribution of $d^*(M1)$ and $d^*(M2)$ across 100 matched unigram-preserving shuffles of K4 CT.
- **Sourced K1 & Cyrillic Projector Controls**: K1 (verified `KRYPTOS`/`PALIMPSEST` Quagmire III) and documented *Cyrillic Projector* typos (`ВЫСОЧАЙЪИМ`, `СПИТАЕТСЯ`) vs `777..780` `+3 mod 6` phase shift.
