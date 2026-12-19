# Frozen Protocol: Free-Two-Alphabet Classic Gromark Crib Dragging (`gromark_crib_drag`)

- **Frozen Date**: 2026-12-07 (independent of free-table SA and per-letter domain lanes)
- **Thread Cap**: Strictly `<= 2` compute threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`).

---

## 1. Exact Bipartite Algebraic Closure (Zero Alphabet Hill-Climbing)

For any surviving classic base-10 L=5 Gromark primer $k = (k_0, \dots, k_{96})$ and two **completely free** unknown bijections $p, c \in S_{26}$ satisfying $c(C_i) - p(P_i) \equiv k_i \pmod{26}$:

1. **Exact Constraint Graph**: Every known or hypothesized crib `(i, P_i, C_i)` adds a directed weighted edge `p(P_i) -> c(C_i)` of weight $+k_i \pmod{26}$.
2. **Exact Consistency Check**: Feasible iff (a) every cycle sums to $0 \pmod{26}$ and (b) within every connected component, all `P_nodes` have distinct ranks mod 26 and all `C_nodes` have distinct ranks mod 26 (plus exact backtracking over component root offsets when checking full global bijection feasibility).
3. **Exact Distant Logical Forcing**: For any unseen position $u \notin \text{ENE} \cup \text{BC} \cup \text{dragged}$, if $C_u$ lies in component $\mathcal{C}$ and there exists a plaintext letter $a \in \mathcal{C}$ with $p(a) \equiv c(C_u) - k_u \pmod{26}$, then $P_u = a$ is **100% logically forced** across EVERY valid $(p, c)$ completion!

---

## 2. Frozen Modest Word/Phrase List & Placement Rules

- **Tier 1 (K1–K3 narrative English & general natural prose, 24 words, len 5–11)**:
  `BETWEEN`, `SHADOW`, `LIGHT`, `SLOWLY`, `INVISIBLE`, `BURIED`, `UNDERGROUND`, `PASSAGE`, `CHAMBER`, `DOORWAY`, `THROUGH`, `NOTHING`, `SOMETHING`, `ANYTHING`, `BECAUSE`, `HOWEVER`, `WITHOUT`, `ANOTHER`, `BEFORE`, `AROUND`, `AGAINST`, `PRESENT`, `MESSAGE`, `SECRET`.
- **Tier 2 (Generic high-frequency English 3/4/5-grams, 16 items)**:
  `THE`, `AND`, `ING`, `TION`, `THAT`, `WITH`, `FROM`, `THIS`, `HAVE`, `WERE`, `THEY`, `WHICH`, `THERE`, `THEIR`, `ABOUT`, `WOULD`.
- **Strict Non-Adjacent Placement**: Exclude all positions overlapping `ENE (21..33)` or `BC (63..73)` AND exclude immediately crib-adjacent placements (`pos + len(W) == 21`, `pos == 34`, `pos + len(W) == 63`, `pos == 74`).
- **Strict Distant-Only Scoring**: Score **ONLY** newly forced distant positions outside `ENE`, `BC`, and the dragged word `W` using held-out English unigram + adjacent-bigram log-likelihood ratio (trained on 6 disjoint Gutenberg books). Never score `W` itself or the 24 public cribs!

---

## 3. Planted Controls, Re-Filtered Matched Null, and Predeclared Gate

- **Planted Synthetic Controls (`N = 12` independent passages)**: Natural English passages from held-out Gutenberg books (never used to design the word list) containing at least 1 Tier 1/2 word at a valid non-crib-adjacent position, encrypted with surviving classic `B10 L=5` primers and two independent random bijections $p, c \in S_{26}$.
- **Matched Composition Null (`N = 20` K4 CT shuffles with re-filtered primers)**: Each null shuffles the 97 K4 CT letters and **re-filters** classic `B10 L=5` primers satisfying all 24-crib bipartite consistency constraints on that shuffled CT (so null and real K4 have matched primer-survival conditioning!).
- **Pair / Repeated-Anchor Extension**: Test chaining a second mutually reinforcing fragment strictly outside all closures of the first drag, verifying exact 24-crib and ciphertext re-encryption.
- **Predeclared Blind Power Gate**: Real-K4 claims are reported **ONLY** if blind predictive power on planted controls vs matched null exceeds `AUROC >= 0.80` and Top-5 blind localization `>= 25%`; otherwise we omit real-K4 claims and report bounded uncertainty honestly.
