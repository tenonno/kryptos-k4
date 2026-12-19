# Frozen Protocol — Open-Alphabet Full-97 Two-Text HMM MCMC & Clue-Placement Study (`open_alphabet`)

**Date Frozen**: 2026-12-07 (strictly prior to any K4 run)  
**Directory**: `experiments/running_key_followup/open_alphabet/`  
**Compute Budget**: Strictly `<= 2` threads (`OMP_NUM_THREADS=2`, `MAX_THREADS=2`).

---

## 1. Exact Prefix-Space Prior & Reversible Parallel-Tempered MCMC

- **Scoring Oracle**: Exact 26-state Full-97 Two-Text Order-1 Forward-Backward HMM (`log P(C_0..96, BC | table, mode, delta)`) trained solely on the 6 training authors (`token_prior` train split; zero Carter/CIA, zero eval authors). `EASTNORTHEAST` (`21..33`) is **completely untouched** during inference.
- **Prefix-Space Representation & Exact Multiplicity**:
  - State: distinct-letter prefix $\pi = (a_1, \dots, a_L)$ ($L \in \{0..12\}$), mode $m \in \{0,1,2\}$, indicator $\delta \in \{0..25\}$.
  - Canonical table $A(\pi)$: prefix $\pi$ followed by unused letters in ascending alphabetical order, rotated so `'A'` is at index 0.
  - Prior $P(\pi) = P(L) \prod_{r=1}^{L} \frac{q(a_r)}{1 - \sum_{u<r} q(a_u)}$ trained on the 6 training authors' deduplicated word prefixes (zero K4 leakage). Running reversible MH directly on prefix space $\pi$ automatically assigns each canonical table $T$ its exact alias-multiplicity-weighted prior mass $\sum_{\pi: A(\pi)=T} P(\pi)$.
- **Reversible Proposal Kernel (5 Moves + Exact Hastings Ratios)**:
  1. Prefix adjacent swap ($L \ge 2$, symmetric, HR $= 1$).
  2. Prefix arbitrary swap ($L \ge 2$, symmetric, HR $= 1$).
  3. Prefix letter replace ($L \ge 1$, uniform or $q$-weighted unused letter, exact HR).
  4. Reversible birth/death insert/delete ($0 \le L \le 12$, exact HR including $L=0$ and $L=12$ boundary factors).
  5. Indicator $\delta$ / mode $m$ proposal (symmetric, HR $= 1$).
- **Parallel Tempering**: `B = 16` parallel chains ($\beta \in [0.15, 1.0]$, 4 cold chains at $\beta=1.0$ + 12 tempered chains, replica-exchange swaps every 5 steps).
- **Proposal Ablation (Simulation Only)**:
  - `A_semirandom`: uniform unused-letter proposals.
  - `B_freq_informed`: $q$-weighted unused-letter proposals (with exact Hastings correction).
  - `C_delayed_acceptance`: Christen-Fox two-stage delayed-acceptance MH (Stage 1 fast BC trigram pre-screen → Stage 2 exact full-97 HMM correction).
- **5-Letter Brute-Force Oracle**: Verify exact detailed balance and posterior convergence of the reversible prefix MCMC on a 5-letter alphabet (`A..E`, $5!=120$) before any 26-letter run.

---

## 2. Stage 1: Simulation-First Blinded Power Screen (Zero K4 Peeking!)

- **4 Hard Regimes (Disjoint Natural English PT [Wells/Stevenson] & RK [Smith/Buchan])**:
  1. `bin_moved_edit`: distance-3 moved entry from a known center.
  2. `bin_unseen_keyword`: unseen ordinary English keyword ($L_{\text{pref}} \in 6..9$).
  3. `bin_two_word_phrase`: unseen two-word English key phrase ($L_{\text{pref}} \in 9..12$).
  4. `bin_random_perm`: uniform random permutation in $S_{26}$ (misspecified control).
- **Controls**: Matched whole-pipeline shuffled CT nulls + periodic Vigenère (`p=5..12`) + plaintext autokey (`primer=5..10`).
- **Metrics**: Exact canonical table ID, posterior mass within $d_{\text{full}} \le 2$, residual missed-mode gap (`log_marg97(true) - log_marg97(best_found)`), untouched ENE per-letter cross-entropy (`bits/letter`) & MAP accuracy (`/13`), `ESS`, unique tables visited, and wall time.

---

## 3. Simulation-Driven Decision Gate & Stage 2 Synthetic Clue-Placement Study

- **Gate**: Only run an expanded real K4 MCMC evaluation if Stage 1 demonstrates ≥ 40% detection power (or ≥ 25% exact/near-table recovery) on unseen English keywords at reasonable compute. Never claim exclusion of arbitrary tables from approximate MCMC failure.
- **Stage 2 (Predeclared Synthetic Clue-Placement Study — Executed if Gate Fails OR as Complementary Value-of-Information Study)**:
  - Strictly synthetic natural-prose ciphers (NEVER K4; NEVER using ENE or queried positions as validation targets!).
  - Vary **`0, 4, 8, 12` extra revealed plaintext positions** outside `BERLINCLOCK` (`63..73`) and `EASTNORTHEAST` (`21..33`).
  - Compare 3 placement strategies: `random`, `contiguous`, and `adaptive_entropy` (greedily querying the unrevealed position with highest posterior entropy $H(P_i \mid C, \text{BC}, \text{revealed})$ under the exact 26-state HMM!).
  - Evaluate across all 4 held-out author clusters (`smith_tut`, `wells_worlds`, `stevenson_treasure`, `buchan_39steps`), distinguishing **table identification** from **local letter prediction** on untouched `EASTNORTHEAST`!
