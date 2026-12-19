# Independent Audit of `feedback_dial.py`, Held-Out Direct-Lookup Bound, and Hand-Operated Displacement Families

**Files (all under `experiments/dial_independent/`):**
- [SPEC.md](SPEC.md) — fixed finite preregistered menu (written before K4 evaluation)
- [verify_theory.py](verify_theory.py) & [theory_verification.json](theory_verification.json) — independent proofs, scope counterexamples, bug check, and held-out lookup bound
- [run_displacement_families.py](run_displacement_families.py) & [displacement_results.json](displacement_results.json) — 80 synthetic validations, 71,104-config K4 scan, and 1,000 matched fixed-composition shuffled controls

---

## 1. Review of `experiments/feedback_dial.py` & Independent Proof of `ST -> RV / SS`

### 1.1 Independent Proof (Shared AND Separate Arbitrary Alphabets)
Consider any additive-displacement plaintext-symbol stepping dial:
$$r_C(C_i) \equiv f(P_i) + s_i \pmod{26}, \qquad s_{i+1} \equiv s_i + w(P_i) \pmod{26}$$
where $r_C : \Sigma \xrightarrow{\sim} \mathbb{Z}_{26}$ is **any** bijective ciphertext rank map, $f : \Sigma \to \mathbb{Z}_{26}$ is **any** function of $P_i$ (in particular $f(P_i) = \sigma \cdot r_P(P_i)$ for **any** separate arbitrary plaintext alphabet $r_P$ and any constant $\sigma \in \mathbb{Z}_{26}$, or even any constant multiplicative unit $a \in \mathbb{Z}_{26}^\times$), and $w : \Sigma \to \mathbb{Z}_{26}$ is **any** per-letter step function.

For any adjacent pair $(i, i+1)$, subtracting $r_C(C_i)$ from $r_C(C_{i+1})$ yields:
$$r_C(C_{i+1}) - r_C(C_i) \equiv f(P_{i+1}) - f(P_i) + w(P_i) \pmod{26}.$$
In K4's `EASTNORTHEAST` crib, the plaintext digraph `ST` appears twice:
- Positions `23..24`: `(P_23, P_24) = (S, T)`, `(C_23, C_24) = (R, V)`.
- Positions `32..33`: `(P_32, P_33) = (S, T)`, `(C_32, C_33) = (S, S)`.

Because $(P_i, P_{i+1}) = (\text{S}, \text{T})$ at both $i = 23$ and $i = 32$, the right-hand side is identical, forcing:
$$r_C(\text{V}) - r_C(\text{R}) \equiv r_C(\text{S}) - r_C(\text{S}) \equiv 0 \pmod{26} \implies r_C(\text{V}) = r_C(\text{R}),$$
contradicting injectivity of $r_C$ since $\text{R} \neq \text{V}$.

**Verdict on `feedback_dial.py`:** Its claim `"excluded even with separate arbitrary input/output alphabets"` (lines 115–118) is **mathematically sound** and even slightly stronger than stated (it holds for any pre-stepping $s_i = s_{i-1} + w(P_i)$, any constant multiplicative unit $a$, and any finite abelian group).

### 1.2 Exact Scope Boundaries (Proved Extensions & Verified Counterexamples)
Verified in [verify_theory.py](verify_theory.py):

| Mechanism Extension | Still Excluded by `ST -> RV / SS`? | Reason / Verified Counterexample |
|---|---|---|
| Separate arbitrary input/output alphabets ($\pi_P \neq \pi_C$) | **YES (Excluded)** | $f(\text{T}) - f(\text{S})$ cancels regardless of $\pi_P$; only injectivity of $r_C$ is used. |
| Pre-stepping ($s_i = s_{i-1} + w(P_i)$) | **YES (Excluded)** | $s_{i+1} - s_i = w(\text{T})$ is still identical at $i=23$ and $i=32$. |
| Order-2 & Order-3 plaintext-history stepping $w(P_{i-1}, P_i)$ and $w(P_{i-2}, P_{i-1}, P_i)$ | **YES (Excluded)** | In K4, `ST` is embedded inside the repeated 4-gram `EAST` (`21..24 -> FLRV`, `30..33 -> GKSS`), so order-2 (`AS`) and order-3 (`EAS`) histories are **also identical** at $i=23$ and $i=32$! |
| Order-4 plaintext-history stepping $w(P_{i-3}..P_i)$ | **EVADES** (iff $P_{20} \neq \text{H}$) | Preceding char at $i=32$ is $P_{29} = \text{H}$, whereas $P_{20}$ is unknown. |
| **Nonlinear readout** $C_i = \Phi(P_i, s_i)$ (e.g., 1-rotor conjugation $C_i = (R[(P_i + s_i)\bmod 26] - s_i)\bmod 26$) | **EVADES** | Explicit bijection $R$ constructed in `verify_theory.py` with $s_{23}=0, s_{32}=1, w(\text{S})=1$ satisfying `ST->RV` and `ST->SS`. |
| **State-dependent stepping** $w(P_i, s_i)$ | **EVADES** | Since $s_{23} \neq s_{32}$ (as $C_{23}=\text{R} \neq \text{S}=C_{32}$), $w(\text{S}, s_{23})$ can differ from $w(\text{S}, s_{32})$. |
| **Ciphertext-mixed stepping** $w(P_i, C_i)$ | **EVADES** | $C_{23}=\text{R} \neq \text{S}=C_{32}$; explicit linear counterexample $w_P(\text{S})=0, w_C(\text{R})=3, w_C(\text{S})=25$. |
| **Alternating multiplicative unit** $C_i = a_{i \bmod 2} P_i + s_i$ | **EVADES** | 11 explicit unit pairs $(a_0, a_1) \in (\mathbb{Z}_{26}^\times)^2$ satisfy `ST->RV/SS` (e.g. `(1, 3)` with $w(\text{S})=13$). |
| **Periodic-key / periodic-sign dial** ($p \nmid 9$) | **EVADES** | Since $32 - 23 = 9$, any $p \nmid 9$ allows differing offsets/signs; explicit $p=2$ counterexample $k_0=2, k_1=0, w(\text{S})=1$. (Note: $p \mid 9$ still fails!) |

### 1.3 Code-Review Finding in `experiments/feedback_dial.py`
In `feedback_dial.py` lines 97 and 114–119, `pairs` only compares `rows[0]` against each `rows[1:]`, never comparing `rows[j]` against `rows[k]` for $1 \le j < k$. On K4's `S` event (which occurs only twice, at pos 23 and 32), this happens to find `(23, 32)`. However, for any 3-occurrence event where `rows[0]` has a different following plaintext letter while `rows[1]` and `rows[2]` form an `ST -> RV / SS` contradiction, `feedback_dial.py` returns `"unknown"` instead of `"excluded"` (verified by explicit synthetic counterexample in `verify_theory.py`).

---

## 2. Independent Check: At-Most-1-of-13 Held-Out Direct Lookup Upper Bound

**Theorem (Verified in `verify_theory.py`):** *For **every** jointly compatible unconstrained-table selector $t : \{0..96\} \to \{0..M-1\}$ (any $M \ge 1$, arbitrary bijections $T_0, \dots, T_{M-1} \in S_{26}$), ordinary direct lookup trained on `BERLINCLOCK` (`63..73`) can predict **at most 1 of the 13** held-out `EASTNORTHEAST` (`21..33`) letters.*

**Proof:** Under ordinary direct lookup at held-out position $i \in [21..33]$ with table $m = t(i)$, a prediction $\hat{P}_i = (T_m^{\text{BC}})^{-1}(C_i)$ exists iff there is some training position $j \in [63..73]$ with $t(j) = m$ and $C_j = C_i$. Because $t$ is **jointly compatible** with all 24 cribs, injectivity of $T_m$ forces $P_j = P_i$. Exhaustive check over all $13 \times 11 = 143$ cross-crib pairs $(i, j) \in [21..33] \times [63..73]$ shows **exactly ONE** pair with $(P_i, C_i) = (P_j, C_j)$:
$$(i = 27, \; j = 65): \quad \text{R} \mapsto \text{P}.$$
Thus ordinary direct lookup predicts **1/13** iff $t(27) = t(65)$, and **0/13** otherwise. (Symmetrically, training on `EASTNORTHEAST` predicts at most **1/11** of `BERLINCLOCK`.)

**Distinction from Unseen-Letter Bijection Constraints and Higher-Order Language:**
1. **Final unseen-letter bijection constraints (elimination / pigeonhole):** Training on `BERLINCLOCK` forbids unseen ciphertext letters in table $m$ from mapping to any plaintext letter already in $\text{Dom}(T_m^{\text{BC}})$. By exact maximum-independent-set calculation on `BERLINCLOCK`'s 11-vertex conflict graph (`verify_theory.py`), **at most 8** `BERLINCLOCK` entries can coexist in any single consistent table (`L` at 66/70, `C` at 69/72, and `T` at 67/68 conflict). Therefore $|\text{Dom}(T_m^{\text{BC}})| \le 8$, leaving **at least $26 - 8 = 18$ unseen plaintext letters** per table. Pigeonhole exhaustion (which requires 25 known entries to force the 26th) can **never** uniquely determine an unseen letter from `BERLINCLOCK` alone; it only reduces the candidate pool from 26 to $\ge 18$.
2. **Higher-order language / parametric table structure:** English n-gram/word constraints or structured parametric tables (affine, Vigenère/Beaufort, keyed alphabets) couple unseen letters across positions and tables, enabling >1/13 predictions — which is precisely why structured, testable hand-operated families must be evaluated directly (Section 3).

---

**Follow-up.** The pair comparison now checks every pair of occurrences. The three-occurrence regression fixture identifies the second and third events at one-based starts 6 and 11. The original K4 witness is unchanged.

## 3. Preregistered Hand-Operated Displacement Families Evading `ST -> RV / SS`

All four families in [SPEC.md](SPEC.md) were validated on **80 planted synthetic 97-char encryptions** (20 per family: **80/80 PASS**), then evaluated on K4 and benchmarked against **1,000 matched fixed-composition shuffles** of `K4_CIPHERTEXT` (seed `20261207`, runtime 27.4 s on 1 core):

| Family | Description | Configs | Synthetic Recovery | K4 Best | K4 Survivors | Null Mean / Med / p95 / Max | Null Survivors | $p(\text{ctrl} \ge \text{K4})$ |
|---|---|---:|---:|---:|---:|---|---:|---:|
| **F1** | Periodic-key dial ($p \in \{2,4,5,6,7,8\}$) + binary PT trigger | 3,000 | **20/20** | **14 / 24** | **0** | 13.70 / 14 / 15 / 17 | 0 / 1,000 | **0.63237** |
| **F2** | Alternating unit $a_{i \bmod 2}$ + unrestricted $26^{26}$ $w(P_i)$ | 288 | **20/20** | **3 / 10** eqs | **0** | 2.72 / 3 / 4 / 5 | 0 / 1,000 | **0.64036** |
| **F3** | Periodic sign $\sigma_{i \bmod p}$ ($p \in \{2,4,5,6\}$) + unrestricted $26^{26}$ $w(P_i)$ | 216 | **20/20** | **3 / 10** eqs | **0** | 2.43 / 2 / 4 / 5 | 0 / 1,000 | **0.43257** |
| **F4** | Linear PT+CT dial $s_{i+1} = s_i + \alpha P_i + \beta C_i + \gamma$ ($\beta \neq 0$) | 67,600 | **20/20** | **7 / 22** trans | **0** | 6.57 / 7 / 8 / 9 | 0 / 1,000 | **0.51349** |

### Verdict
**Zero survivors across all 71,104 preregistered configurations (and all $26^{26}$ unrestricted weight tables in F2 and F3).** Every family's best K4 score lies right at the median of the 1,000-shuffle null ($p \in [0.43, 0.64]$), ruling out all four `ST -> RV / SS`-evading hand-operated displacement families on K4 over `STD` and `KRYPTOS`.
