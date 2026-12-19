# Preregistered Specification: Hand-Operated Displacement Families Evading the `ST -> RV / SS` Contrast

**Status:** FIXED BEFORE COMPUTING K4 RESULTS (no cherry-picking, no post-hoc grid expansion)  
**Scope:** Public Kryptos K4 ciphertext (97 letters) and public cribs (`EASTNORTHEAST` at `21..33`, `BERLINCLOCK` at `63..73`) over `STD` (`A..Z`) and `KRYPTOS` (`KRYPTOSABCDEFGHIJLMNQUVWXZ`).

---

## 1. Motivation
In `experiments/feedback_dial.py`, plaintext-symbol stepping $C_i \equiv \sigma P_i + s_i$, $s_{i+1} \equiv s_i + w(P_i) \pmod{26}$ is excluded for all alphabets (even separate arbitrary input/output alphabets) by `ST -> RV` (pos 23..24) vs. `ST -> SS` (pos 32..33). Our independent verification (`verify_theory.py`) confirmed that this impossibility extends to order-2 and order-3 plaintext-history stepping (`EAS` repeats at `21..23` and `30..32`), but is **mathematically evaded** by four compact, real hand-operated displacement families below, each of which remains strongly overdetermined and testable on K4's 24 cribs.

---

## 2. Fixed Finite Preregistered Menu (4 Families)

All families are evaluated over **2 alphabets** (`STD`, `KRYPTOS`).

### Family F1: Periodic-Key Dial + Binary Plaintext-Trigger Stepping
- **Cipher law:** $C_i \equiv \sigma P_i + k_{i \bmod p} + s_i \pmod{26}$, $s_{i+1} \equiv s_i + \Delta(P_i) \pmod{26}$.
- **Parameters:**
  - $\sigma \in \{+1, -1\}$ (Vigenère/Variant and Beaufort).
  - Period $p \in \{2, 4, 5, 6, 7, 8\}$ (all $p \nmid 9$, evading `ST -> RV/SS`).
  - Binary trigger rule $\Delta(P_i) = \delta$ if $P_i \in T$ else $0$, for 5 hand-executable trigger sets:
    `T in {AEIOU, AEIOUY, KRYPTOS, A..M (rank < 13), even-rank (rank % 2 == 0)}`,
    and $\delta \in \{1..25\}$.
  - Exact optimization over all $26 \times 26^p$ combinations of gap-shift $g = (s_{63} - s_{21}) \bmod 26$ and periodic key $k_0..k_{p-1} \in \mathbb{Z}_{26}$.
- **Config count:** $2 \times 2 \times 6 \times 5 \times 25 = 3{,}000$ exact configurations.
- **Survivor criterion:** `max_cribs == 24` (followed by exact gap-reachability DP check over `0..20` and `34..62` and `BERLINCLOCK -> EASTNORTHEAST` holdout check).

### Family F2: Alternating Multiplicative Unit $a_{i \bmod 2}$ + Unrestricted Plaintext-Symbol Stepping
- **Cipher law:** $C_i \equiv a_{i \bmod 2} P_i + s_i \pmod{26}$, $s_{i+1} \equiv s_i + w(P_i) \pmod{26}$, where $w : \Sigma \to \mathbb{Z}_{26}$ is **completely unrestricted** ($26^{26}$ weight tables).
- **Parameters:** All ordered pairs $(a_0, a_1) \in (\mathbb{Z}_{26}^\times)^2$ with $a_0 \neq a_1$ ($12 \times 11 = 132$ pairs; we evaluate all $12^2 = 144$ pairs including $a_0 = a_1$ as a built-in negative control).
- **Exact local test:** Across K4's 22 adjacent crib transitions, 9 plaintext letters (`E, A, S, T, N, O, R, L, C`) appear $\ge 2$ times as $P_i$, generating **10 exact local consistency equations** where $w(P_i)$ cancels:
  $w_i = (C_{i+1} - a_{(i+1)\bmod 2} P_{i+1}) - (C_i - a_{i \bmod 2} P_i) \pmod{26}$ must agree across all occurrences of the same $P_i$.
- **Config count:** $2 \times 144 = 288$ exact configurations (covering all $26^{26}$ unrestricted weight functions $w$).

### Family F3: Periodic-Sign Dial ($\sigma_{i \bmod p} \in \{+1, -1\}$) + Unrestricted Plaintext-Symbol Stepping
- **Cipher law:** $C_i \equiv \sigma_{i \bmod p} P_i + s_i \pmod{26}$, $s_{i+1} \equiv s_i + w(P_i) \pmod{26}$, with completely unrestricted $w : \Sigma \to \mathbb{Z}_{26}$.
- **Parameters:** All non-constant sign masks $\sigma \in \{+1, -1\}^p$ for $p \in \{2, 4, 5, 6\}$ ($2 + 14 + 30 + 62 = 108$ masks per alphabet).
- **Exact local test:** Same 10 exact repeated-event local consistency equations over all $26^{26}$ unrestricted weight functions $w$.
- **Config count:** $2 \times 108 = 216$ exact configurations.

### Family F4: Linear Plaintext+Ciphertext Feedback Dial
- **Cipher law:** $C_i \equiv \sigma P_i + s_i \pmod{26}$, $s_{i+1} \equiv s_i + \alpha P_i + \beta C_i + \gamma \pmod{26}$.
- **Parameters:** $\sigma \in \{+1, -1\}$, $\alpha \in \{0..25\}$, $\beta \in \{1..25\}$ ($\beta \neq 0$ evades `ST -> RV/SS`), $\gamma \in \{0..25\}$.
- **Exact local test:** All 22 consecutive within-crib transitions (`21..32` in `EASTNORTHEAST` and `63..72` in `BERLINCLOCK`) have known $\Delta s_i = (C_{i+1} - \sigma P_{i+1}) - (C_i - \sigma P_i) \pmod{26}$; exact match requires all 22/22 transitions to satisfy $\Delta s_i \equiv \alpha P_i + \beta C_i + \gamma \pmod{26}$ (followed by full 97-char trajectory check from `s_21` to `s_63`!).
- **Config count:** $2 \times 2 \times 26 \times 25 \times 26 = 67{,}600$ exact configurations.

---

## 3. Validation & Null Protocol
1. **Synthetic Generated-Text Validation:** Generate 20 planted 97-char ciphertexts per family (80 total, containing K4's exact crib strings at `21..33` and `63..73`) and verify **100% recovery** (`max_cribs == 24` for F1, `10/10` local equations for F2 & F3, `22/22` transitions + full-gap consistency for F4).
2. **Matched Null Controls:** If **any** family has a K4 survivor (or to benchmark K4's best partial score in every family), run **1,000 fixed-composition shuffled controls** of `K4_CIPHERTEXT` (seed `20261207`) through the identical family evaluator and report empirical $p(\text{ctrl} \ge \text{K4})$.
