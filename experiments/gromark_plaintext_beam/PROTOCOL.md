# Frozen Protocol: Incremental-Graph Plaintext Beam Search for Free-Two-Alphabet Gromark (`gromark_plaintext_beam`)

- **Frozen Date**: 2026-12-07 (complementary to alphabet-space replica exchange; zero narrative-specific words)
- **Thread Cap**: Strictly `<= 2` compute threads (`OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `NUMEXPR_NUM_THREADS=2`).

---

## 1. Algorithm: Incremental Bipartite Component-Graph Plaintext Beam

Given ciphertext $C_0\dots C_{96}$, candidate classic `B=10, L=5` Gromark primer $k_0\dots k_{96}$, and initial 24 public crib edges (`ENE 21..33`, `BC 63..73`):

- **Exact Incremental State**: Each beam state maintains the 52-node bipartite component forest (`0..25` plaintext, `26..51` ciphertext) with exact relative offsets `mod 26` and 26-bit rank occupancy masks `(p_mask[root], c_mask[root])`.
- **O(1) Edge Feasibility**: Adding `(p_ch, c_ch, k_t)` checks same-component offset agreement or cross-component bitmask overlap (`rot26(mask, shift) & mask == 0`) in O(1), pruning infeasible letters immediately.
- **State Deduplication**: At every step $t$, deduplicate beam entries sharing `(prev2, prev1, canonical_component_signature)` keeping the maximum score.
- **Disjoint Language Model (Zero Narrative Words)**: Smoothed character Order-2 (trigram) log-likelihood trained strictly on 6 local Gutenberg books (`stoker`, `dickens`, `twain`, `shelley`, `wilde`, `verne`), completely disjoint from held-out evaluation prose (`carroll`, `conrad`). Secondary rerank uses held-out unigram word segmentation trained on the same 6 books.
- **Global Completion & Re-Encryption**: Complete any remaining disconnected components via exact backtracking over component root offsets, verify **97/97 exact forward re-encryption**, and explicitly distinguish **logically forced (determined) letters** from free-component completions.

---

## 2. Evaluation Design & Predeclared Gate

1. **Planted Held-Out Natural Prose (`N = 6` passages from Carroll & Conrad, free random $p, c \in S_{26}$)**:
   - Measure hidden-73 character accuracy (strictly excluding the 24 public cribs), held-out region predictive accuracy (freezing the beam on `0..62` and checking logically forced letters in `74..96`), and stability across beam widths (`W = 48` vs `W = 128`) and 2 random tie-break/completion seeds.
   - **Complete Primer Uncertainty**: Evaluate each planted passage over an 8-primer pool (true primer + 7 re-filtered surviving primers on that CT) to measure blind primer identification and hidden-73 recovery.
2. **Equal-Budget Matched Composition Shuffles (`N = 10` K4 CT shuffles with re-filtered primers)**:
   - Run the exact same beam width `W` and disjoint scorer to calibrate the null distribution of hidden-73 trigram & word-segmentation scores (quantifying free-alphabet beam overfitting!).
3. **Real K4 Application (39 Surviving Primers, Strictly Gated)**:
   - Apply the exact same beam to K4's 39 surviving primers. Promote K4 output **ONLY** if planted blind recovery is genuine AND K4 exceeds the equal-budget matched-null distribution; otherwise document exact failure modes and bounded uncertainty without promoting K4 plaintext.
