"""Experiment H36: Remaining ACA & Nonlinear Manual Suite.

Tests three untouched classical/ACA manual cipher families against Kryptos K4:

  Part A — Periodic Affine Polyalphabetic:
    C_i = (a_{i mod p} * P_i + b_{i mod p}) mod 26
    where a_r in {1,3,5,7,9,11,15,17,19,21,23,25} (12 units mod 26) and b_r in 0..25.
    Each residue class r in 0..p-1 is independent with 12 * 26 = 312 affine functions,
    enabling exact exhaustive evaluation over ALL 312^p ciphers for p = 1..20 across:
      - (STD, STD), (KRYPTOS, KRYPTOS) [primary]
      - (STD, KRYPTOS), (KRYPTOS, STD) [cross-alphabet bonus]
    When 24/24 crib consistency is feasible (underdetermined large p), we also
    globally optimize English monogram log-likelihood per residue class over all
    crib-consistent affine maps and report IoC + English fitness.

  Part B — Arbitrary Short Periodic Key (p = 2..12) with Conditional Key-Skip:
    Key pointer j advances conditionally at each position i:
      - Pause rules (adv = 0 on trigger, 1 otherwise):
          * vowel / consonant (AEIOU and AEIOUY) on CT or PT
          * single-letter trigger CT == ch or PT == ch for all 26 letters ch
      - Double-step / skip rules (adv = 2 on trigger, 1 otherwise):
          * single-letter trigger CT == ch or PT == ch for all 26 letters ch
    Tested across (STD, KRYPTOS) x (Vigenere, Beaufort, Variant Beaufort) x p = 2..12.
    For CT-triggered rules, the key-phase trajectory is deterministic (tested in both
    post-advance and pre-advance conventions), giving an exact max crib score over all
    26^p keys. For PT-triggered rules, the crib blocks fix all within-crib advances,
    so enumerating all p^2 phase pairs (s1, s2) at pos 21 and pos 63 gives an exact
    consistency test, followed by exact gap-reachability DP over pos 0..20 and 34..62.

  Part C — 26-Letter Extended Ragbaby Cipher:
    Tested over STD, KRYPTOS, and 60+ Kryptos/historical keyed alphabets (both STD-base
    and KRYPTOS-base, plus reversed), across +shift (standard), -shift (reverse), and
    Beaufort modes:
      - C1: Continuous Ragbaby shift_i = (s0 + d * i) mod 26 (all s0 in 0..25, d in 1..25)
      - C2: Periodic-reset Ragbaby (fixed word length L = 2..25, both reset-to-s0 and
            ACA incrementing-word-start s0 + (i mod L) + (i // L))
      - C3: Word-boundary-reset Ragbaby aligned to EASTNORTHEAST and BERLINCLOCK
            under all natural word splits:
              (i)   EAST | NORTH | EAST + BERLIN | CLOCK
              (ii)  EAST | NORTHEAST + BERLIN | CLOCK
              (iii) EASTNORTHEAST + BERLINCLOCK
            testing reset-to-1, ACA incrementing-word-start, and unconstrained per-word
            starting shifts.

All solvers are verified via synthetic roundtrip tests before scanning K4.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

N = len(K4_CIPHERTEXT)
TOTAL_CRIBS = len(CRIB_CHARS)
CRIB_POSITIONS: tuple[int, ...] = tuple(sorted(CRIB_CHARS.keys()))
CRIB_BLOCK1_POS: tuple[int, ...] = tuple(range(21, 34))  # EASTNORTHEAST (13)
CRIB_BLOCK2_POS: tuple[int, ...] = tuple(range(63, 74))  # BERLINCLOCK   (11)

AFFINE_A: tuple[int, ...] = (1, 3, 5, 7, 9, 11, 15, 17, 19, 21, 23, 25)
AFFINE_INV: dict[int, int] = {a: pow(a, -1, 26) for a in AFFINE_A}
VOWELS = frozenset("AEIOU")
VOWELS_Y = frozenset("AEIOUY")

LOG_FREQ: dict[str, float] = {
    ch: math.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET
}

KRYPTOS_KEYWORDS: tuple[str, ...] = (
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "BERLIN",
    "CLOCK",
    "EAST",
    "NORTH",
    "NORTHEAST",
    "MENGENLEHREUHR",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "VIRGINIA",
    "CIA",
    "SHADOW",
    "LIGHT",
    "YAR",
    "RAY",
    "HILL",
    "LAYERTWO",
    "DYAHR",
    "ENDYAHR",
    "EGYPT",
    "CARTER",
    "TUTANKHAMUN",
    "DESPERATELY",
    "SLOWLY",
    "LUCID",
    "MEMORY",
    "IQLUSION",
    "ILLUSION",
    "UNDERGRUUND",
    "UNDERGROUND",
    "INVISIBLE",
    "MAGNETIC",
    "FIELD",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "CIPHER",
    "SECRET",
    "SCULPTURE",
    "COPPER",
    "GRANITE",
    "MORSE",
    "VIRTUALLY",
    "TISYOURPOSITION",
    "WEBSTER",
    "SHADOWFORCES",
    "DIGITAL",
    "INTERPRETATU",
    "INTERPRETATION",
    "WHATSTHEPOINT",
    "COORDINATES",
    "LATITUDE",
    "LONGITUDE",
    "CHECKPOINT",
    "CHARLIE",
    "PHARAOH",
    "CHAMBER",
    "WONDERFUL",
    "RAGBABY",
    "KRYPTOSPALIMPSEST",
    "KRYPTOSABSCISSA",
)


def _alpha_index(alphabet: str) -> dict[str, int]:
    return {ch: i for i, ch in enumerate(alphabet)}


# =============================================================================
# Part A: Periodic Affine Polyalphabetic (p = 1..20)
# =============================================================================

@dataclass
class AffinePeriodResult:
    alpha_label: str
    period: int
    max_cribs: int
    exact_solutions: int
    best_pt: str
    best_ioc: float
    best_ll: float
    best_chi2: float
    params: list[tuple[int, int]]


def solve_periodic_affine(
    ciphertext: str,
    crib_chars: dict[int, str],
    pt_alpha: str,
    ct_alpha: str,
    alpha_label: str,
    max_period: int = 20,
) -> tuple[list[AffinePeriodResult], int]:
    """Exact solver over all 312^p periodic affine ciphers for p = 1..max_period.

    Returns (results_per_period, affine_evaluations).
    """
    p_idx = _alpha_index(pt_alpha)
    c_idx = _alpha_index(ct_alpha)
    ct_vals = [c_idx[ch] for ch in ciphertext]
    ll_by_pidx = [LOG_FREQ[ch] for ch in pt_alpha]

    # Precompute all 312 affine functions: (a, b, inv_a)
    affine_maps: list[tuple[int, int, int]] = [
        (a, b, AFFINE_INV[a]) for a in AFFINE_A for b in range(26)
    ]

    crib_pairs = [(pos, p_idx[pch], ct_vals[pos]) for pos, pch in sorted(crib_chars.items())]
    results: list[AffinePeriodResult] = []
    evals = 0

    for p in range(1, max_period + 1):
        # Partition cribs and ciphertext indices by residue class r = pos % p
        crib_by_r: list[list[tuple[int, int]]] = [[] for _ in range(p)]
        for pos, pv, cv in crib_pairs:
            crib_by_r[pos % p].append((pv, cv))

        ct_by_r: list[list[int]] = [ct_vals[r::p] for r in range(p)]

        total_cribs = 0
        exact_solutions = 1
        chosen_params: list[tuple[int, int]] = []
        pt_chars = [""] * len(ciphertext)

        for r in range(p):
            c_pairs = crib_by_r[r]
            coset_ct = ct_by_r[r]
            n_crib_r = len(c_pairs)

            best_matches_r = -1
            exact_r = 0
            best_ll_r = float("-inf")
            best_ab_r = (1, 0)

            for a, b, inv_a in affine_maps:
                evals += 1
                if n_crib_r:
                    m = 0
                    for pv, cv in c_pairs:
                        if (a * pv + b) % 26 == cv:
                            m += 1
                else:
                    m = 0

                if m == n_crib_r:
                    exact_r += 1

                if m > best_matches_r:
                    best_matches_r = m
                    ll = 0.0
                    for cv in coset_ct:
                        ll += ll_by_pidx[(inv_a * (cv - b)) % 26]
                    best_ll_r = ll
                    best_ab_r = (a, b)
                elif m == best_matches_r:
                    ll = 0.0
                    for cv in coset_ct:
                        ll += ll_by_pidx[(inv_a * (cv - b)) % 26]
                    if ll > best_ll_r:
                        best_ll_r = ll
                        best_ab_r = (a, b)

            total_cribs += best_matches_r
            exact_solutions *= exact_r
            chosen_params.append(best_ab_r)

            a_sel, b_sel = best_ab_r
            inv_sel = AFFINE_INV[a_sel]
            for pos in range(r, len(ciphertext), p):
                pt_chars[pos] = pt_alpha[(inv_sel * (ct_vals[pos] - b_sel)) % 26]

        pt = "".join(pt_chars)
        # Verify crib score directly on decrypted plaintext
        actual_hits = sum(1 for pos, ch in crib_chars.items() if pt[pos] == ch)
        assert actual_hits == total_cribs, f"Mismatch {actual_hits} != {total_cribs}"

        results.append(
            AffinePeriodResult(
                alpha_label=alpha_label,
                period=p,
                max_cribs=total_cribs,
                exact_solutions=exact_solutions if total_cribs == len(crib_chars) else 0,
                best_pt=pt,
                best_ioc=index_of_coincidence(pt),
                best_ll=monogram_log_likelihood(pt),
                best_chi2=chi_squared_english(pt),
                params=chosen_params,
            )
        )

    return results, evals


# =============================================================================
# Part B: Arbitrary Short Periodic Key (p = 2..12) with Conditional Key-Skip
# =============================================================================

@dataclass
class KeySkipCandidate:
    cribs: int
    ioc: float
    ll: float
    label: str
    pt: str
    key_str: str


def _req_key(c_val: int, p_val: int, mode: str) -> int:
    if mode == "vig":
        return (c_val - p_val) % 26
    if mode == "beau":
        return (c_val + p_val) % 26
    # variant beaufort: P = (C + K) mod 26 => K = (P - C) mod 26
    return (p_val - c_val) % 26


def _dec_val(c_val: int, k_val: int, mode: str) -> int:
    if mode == "vig":
        return (c_val - k_val) % 26
    if mode == "beau":
        return (k_val - c_val) % 26
    return (c_val + k_val) % 26


def _build_trigger_rules() -> list[tuple[str, frozenset[str], int]]:
    """Return list of (rule_name, trigger_set, trigger_step).

    When letter in trigger_set: advance by trigger_step (0 = pause, 2 = double-step).
    Otherwise: advance by 1.
    """
    rules: list[tuple[str, frozenset[str], int]] = [
        ("adv_consonant(pause_AEIOU)", VOWELS, 0),
        ("adv_consonant(pause_AEIOUY)", VOWELS_Y, 0),
        ("adv_vowel(pause_nonAEIOU)", frozenset(STD_ALPHABET) - VOWELS, 0),
        ("adv_vowel(pause_nonAEIOUY)", frozenset(STD_ALPHABET) - VOWELS_Y, 0),
    ]
    for ch in STD_ALPHABET:
        rules.append((f"pause_{ch}", frozenset((ch,)), 0))
    for ch in STD_ALPHABET:
        rules.append((f"skip2_{ch}", frozenset((ch,)), 2))
    return rules


def _decrypt_ct_keyskip(
    ct_vals: list[int],
    adv_seq: list[int],
    key: list[int],
    alpha: str,
    mode: str,
    pre_advance: bool = False,
) -> str:
    p = len(key)
    j = 0
    out: list[str] = []
    for i, cv in enumerate(ct_vals):
        if pre_advance:
            j = (j + adv_seq[i]) % p
            out.append(alpha[_dec_val(cv, key[j], mode)])
        else:
            out.append(alpha[_dec_val(cv, key[j], mode)])
            j = (j + adv_seq[i]) % p
    return "".join(out)


def _decrypt_pt_keyskip(
    ct_vals: list[int],
    trigger_idx_set: frozenset[int],
    trigger_step: int,
    key: list[int],
    alpha: str,
    mode: str,
) -> str:
    p = len(key)
    j = 0
    out: list[str] = []
    for cv in ct_vals:
        pv = _dec_val(cv, key[j], mode)
        out.append(alpha[pv])
        j = (j + (trigger_step if pv in trigger_idx_set else 1)) % p
    return "".join(out)


def _dp_reachable_gap(
    ct_vals: list[int],
    start_pos: int,
    end_pos: int,
    start_phase: int,
    target_phase: int,
    fixed_key: dict[int, int],
    p: int,
    trigger_idx_set: frozenset[int],
    trigger_step: int,
    mode: str,
) -> bool:
    """Exact/relaxed reachability DP from (start_pos, start_phase) to (end_pos, target_phase).

    - If slot j is in fixed_key, transition is deterministic.
    - If slot j is free, allow any step achievable by some k in 0..25 at ct_vals[pos].
    Note: Since a free slot has a single fixed key value across visits, this DP is an
    exact necessary condition (zero false negatives). When all slots are fixed, it is
    exact necessary & sufficient.
    """
    states = 1 << start_phase
    for pos in range(start_pos, end_pos):
        cv = ct_vals[pos]
        next_states = 0
        for j in range(p):
            if not (states & (1 << j)):
                continue
            if j in fixed_key:
                pv = _dec_val(cv, fixed_key[j], mode)
                step = trigger_step if pv in trigger_idx_set else 1
                next_states |= 1 << ((j + step) % p)
            else:
                # Free slot: any plaintext letter in 0..25 is achievable by some k
                if trigger_idx_set:
                    next_states |= 1 << ((j + trigger_step) % p)
                if len(trigger_idx_set) < 26:
                    next_states |= 1 << ((j + 1) % p)
        states = next_states
        if states == 0:
            return False
    return bool(states & (1 << target_phase))


def solve_conditional_keyskip(
    ciphertext: str,
    crib_chars: dict[int, str],
    periods: range = range(2, 13),
) -> tuple[list[KeySkipCandidate], dict[str, int]]:
    """Test CT-triggered and PT-triggered conditional key-skip periodic ciphers."""
    rules = _build_trigger_rules()
    alphabets = (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET))
    modes = ("vig", "beau", "var")

    crib_pos = sorted(crib_chars.keys())
    block1 = [pos for pos in crib_pos if pos < 50]
    block2 = [pos for pos in crib_pos if pos >= 50]

    # Precompute per-alphabet data
    alpha_data = {}
    for aname, alpha in alphabets:
        idx = _alpha_index(alpha)
        ct_v = [idx[ch] for ch in ciphertext]
        ll_v = [LOG_FREQ[ch] for ch in alpha]
        req_by_mode = {
            mode: {pos: _req_key(ct_v[pos], idx[crib_chars[pos]], mode) for pos in crib_pos}
            for mode in modes
        }
        alpha_data[aname] = (alpha, idx, ct_v, ll_v, req_by_mode)

    top_ct: list[KeySkipCandidate] = []
    top_pt: list[KeySkipCandidate] = []
    ct_configs = 0
    pt_configs = 0
    pt_phase_pairs = 0
    pt_exact_24_raw = 0
    pt_exact_24_dp_pass = 0
    ct_exact_24 = 0

    def _keep_top(buf: list[KeySkipCandidate], cand: KeySkipCandidate, limit: int = 10) -> None:
        buf.append(cand)
        buf.sort(key=lambda c: (c.cribs, c.ll, c.ioc), reverse=True)
        if len(buf) > limit:
            del buf[limit:]

    # --- B1: CT-triggered rules (post-advance AND pre-advance) ---
    for rname, trig_set, trig_step in rules:
        adv_seq = [trig_step if ch in trig_set else 1 for ch in ciphertext]
        for pre_adv in (False, True):
            conv = "pre" if pre_adv else "post"
            for p in periods:
                # Deterministic phase sequence j_0..j_{N-1}
                phases = [0] * len(ciphertext)
                j = 0
                for i in range(len(ciphertext)):
                    if pre_adv:
                        j = (j + adv_seq[i]) % p
                        phases[i] = j
                    else:
                        phases[i] = j
                        j = (j + adv_seq[i]) % p

                crib_by_slot: list[list[int]] = [[] for _ in range(p)]
                for pos in crib_pos:
                    crib_by_slot[phases[pos]].append(pos)
                pos_by_slot: list[list[int]] = [[] for _ in range(p)]
                for i, s in enumerate(phases):
                    pos_by_slot[s].append(i)

                for aname, _ in alphabets:
                    alpha, _, ct_v, ll_v, req_by_mode = alpha_data[aname]
                    for mode in modes:
                        ct_configs += 1
                        req = req_by_mode[mode]
                        key = [0] * p
                        total_hits = 0
                        for s in range(p):
                            c_positions = crib_by_slot[s]
                            if c_positions:
                                cnt = Counter(req[pos] for pos in c_positions)
                                max_c = max(cnt.values())
                                total_hits += max_c
                                # Break ties by English monogram LL on slot positions
                                best_k = 0
                                best_ll = float("-inf")
                                for k_cand, c_val in cnt.items():
                                    if c_val == max_c:
                                        ll_s = sum(
                                            ll_v[_dec_val(ct_v[i], k_cand, mode)]
                                            for i in pos_by_slot[s]
                                        )
                                        if ll_s > best_ll:
                                            best_ll = ll_s
                                            best_k = k_cand
                                key[s] = best_k
                            else:
                                # Unconstrained slot: pick best English LL
                                best_k = 0
                                best_ll = float("-inf")
                                for k_cand in range(26):
                                    ll_s = sum(
                                        ll_v[_dec_val(ct_v[i], k_cand, mode)]
                                        for i in pos_by_slot[s]
                                    )
                                    if ll_s > best_ll:
                                        best_ll = ll_s
                                        best_k = k_cand
                                key[s] = best_k

                        if total_hits == len(crib_chars):
                            ct_exact_24 += 1

                        if len(top_ct) < 10 or total_hits >= top_ct[-1].cribs:
                            pt = _decrypt_ct_keyskip(ct_v, adv_seq, key, alpha, mode, pre_adv)
                            actual_hits = sum(1 for pos, ch in crib_chars.items() if pt[pos] == ch)
                            assert actual_hits == total_hits
                            _keep_top(
                                top_ct,
                                KeySkipCandidate(
                                    cribs=actual_hits,
                                    ioc=index_of_coincidence(pt),
                                    ll=monogram_log_likelihood(pt),
                                    label=f"CT:{rname}:{conv}:p={p} [{aname}/{mode}]",
                                    pt=pt,
                                    key_str="".join(alpha[k] for k in key),
                                ),
                            )

    # --- B2: PT-triggered rules (exact phase-pair enumeration + gap reachability DP) ---
    for rname, trig_set, trig_step in rules:
        # Relative advances inside block1 and block2 are 100% known from crib plaintext!
        rel1 = [0]
        for pos in block1[:-1]:
            rel1.append(rel1[-1] + (trig_step if crib_chars[pos] in trig_set else 1))
        end1_rel = rel1[-1] + (trig_step if crib_chars[block1[-1]] in trig_set else 1)

        rel2 = [0]
        for pos in block2[:-1]:
            rel2.append(rel2[-1] + (trig_step if crib_chars[pos] in trig_set else 1))

        for p in periods:
            r1_mod = [x % p for x in rel1]
            r2_mod = [x % p for x in rel2]
            end1_delta = end1_rel % p

            for aname, _ in alphabets:
                alpha, idx, ct_v, ll_v, req_by_mode = alpha_data[aname]
                trig_idx_set = frozenset(idx[ch] for ch in trig_set)

                for mode in modes:
                    pt_configs += 1
                    req = req_by_mode[mode]
                    req1 = [req[pos] for pos in block1]
                    req2 = [req[pos] for pos in block2]

                    best_pair_hits = -1
                    best_pair_info: tuple[int, int, list[int]] | None = None

                    for s1 in range(p):
                        # Precompute block1 slot counts for this s1
                        b1_slots = [(s1 + off) % p for off in r1_mod]
                        for s2 in range(p):
                            pt_phase_pairs += 1
                            b2_slots = [(s2 + off) % p for off in r2_mod]

                            # Check consistency / max crib hits for (s1, s2)
                            slot_reqs: list[list[int]] = [[] for _ in range(p)]
                            for sl, rk in zip(b1_slots, req1):
                                slot_reqs[sl].append(rk)
                            for sl, rk in zip(b2_slots, req2):
                                slot_reqs[sl].append(rk)

                            hits = 0
                            fixed_key: dict[int, int] = {}
                            for sl in range(p):
                                rlist = slot_reqs[sl]
                                if not rlist:
                                    continue
                                if len(rlist) == 1:
                                    hits += 1
                                    fixed_key[sl] = rlist[0]
                                else:
                                    cnt = Counter(rlist)
                                    k_top, c_top = cnt.most_common(1)[0]
                                    hits += c_top
                                    fixed_key[sl] = k_top

                            if hits == len(crib_chars):
                                pt_exact_24_raw += 1
                                # Verify gap reachability via DP!
                                ok1 = _dp_reachable_gap(
                                    ct_v, 0, block1[0], 0, s1,
                                    fixed_key, p, trig_idx_set, trig_step, mode,
                                )
                                if ok1:
                                    phase_after_b1 = (s1 + end1_delta) % p
                                    ok2 = _dp_reachable_gap(
                                        ct_v, block1[-1] + 1, block2[0], phase_after_b1, s2,
                                        fixed_key, p, trig_idx_set, trig_step, mode,
                                    )
                                    if ok2:
                                        pt_exact_24_dp_pass += 1
                                        # Try to fill free slots (if any) and run full decryption
                                        key = [fixed_key.get(sl, 0) for sl in range(p)]
                                        pt = _decrypt_pt_keyskip(
                                            ct_v, trig_idx_set, trig_step, key, alpha, mode
                                        )
                                        actual_hits = sum(
                                            1 for pos, ch in crib_chars.items() if pt[pos] == ch
                                        )
                                        _keep_top(
                                            top_pt,
                                            KeySkipCandidate(
                                                cribs=actual_hits,
                                                ioc=index_of_coincidence(pt),
                                                ll=monogram_log_likelihood(pt),
                                                label=(
                                                    f"PT:{rname}:p={p}:s=({s1},{s2})"
                                                    f":free={p - len(fixed_key)} [{aname}/{mode}]"
                                                ),
                                                pt=pt,
                                                key_str="".join(
                                                    alpha[fixed_key[sl]] if sl in fixed_key else "?"
                                                    for sl in range(p)
                                                ),
                                            ),
                                        )

                            if hits > best_pair_hits:
                                best_pair_hits = hits
                                key_guess = [fixed_key.get(sl, 0) for sl in range(p)]
                                best_pair_info = (s1, s2, key_guess)

                    # Also evaluate actual full-ciphertext decryption of best phase-pair
                    if best_pair_info is not None:
                        s1_b, s2_b, key_b = best_pair_info
                        # Only bother decrypting if it could enter top_pt
                        if len(top_pt) < 10 or best_pair_hits >= top_pt[-1].cribs:
                            pt = _decrypt_pt_keyskip(
                                ct_v, trig_idx_set, trig_step, key_b, alpha, mode
                            )
                            actual_hits = sum(
                                1 for pos, ch in crib_chars.items() if pt[pos] == ch
                            )
                            _keep_top(
                                top_pt,
                                KeySkipCandidate(
                                    cribs=actual_hits,
                                    ioc=index_of_coincidence(pt),
                                    ll=monogram_log_likelihood(pt),
                                    label=f"PT:{rname}:p={p}:s=({s1_b},{s2_b}) [{aname}/{mode}]",
                                    pt=pt,
                                    key_str="".join(alpha[k] for k in key_b),
                                ),
                            )

    stats = {
        "ct_configs": ct_configs,
        "ct_exact_24": ct_exact_24,
        "pt_configs": pt_configs,
        "pt_phase_pairs": pt_phase_pairs,
        "pt_exact_24_raw": pt_exact_24_raw,
        "pt_exact_24_dp_pass": pt_exact_24_dp_pass,
    }
    combined = sorted(top_ct + top_pt, key=lambda c: (c.cribs, c.ll, c.ioc), reverse=True)
    return combined[:15], stats


# =============================================================================
# Part C: 26-Letter Extended Ragbaby Cipher
# =============================================================================

@dataclass
class RagbabyCandidate:
    cribs: int
    ioc: float
    ll: float
    label: str
    pt: str


def _build_ragbaby_alphabets() -> list[tuple[str, str]]:
    """Build deduplicated list of 26-letter keyed alphabets (STD, KRYPTOS, 60+ keywords)."""
    seen: set[str] = set()
    out: list[tuple[str, str]] = []

    def add(name: str, alpha: str) -> None:
        if alpha not in seen:
            seen.add(alpha)
            out.append((name, alpha))

    add("STD", STD_ALPHABET)
    add("KRYPTOS", KRYPTOS_ALPHABET)
    add("STD_REV", STD_ALPHABET[::-1])
    add("KRYPTOS_REV", KRYPTOS_ALPHABET[::-1])

    for kw in KRYPTOS_KEYWORDS:
        add(f"STD:{kw}", make_keyed_alphabet(kw, STD_ALPHABET))
        add(f"KRY:{kw}", make_keyed_alphabet(kw, KRYPTOS_ALPHABET))

    return out


def solve_ragbaby_26(
    ciphertext: str,
    crib_chars: dict[int, str],
) -> tuple[list[RagbabyCandidate], dict[str, int]]:
    """Test continuous, periodic-reset, and word-boundary-reset 26-letter Ragbaby."""
    alphabets = _build_ragbaby_alphabets()
    crib_pos = sorted(crib_chars.keys())
    modes = ("std", "rev", "beau")  # dec: C - shift, C + shift, shift - C

    # Word-boundary splits for EASTNORTHEAST (21..33) and BERLINCLOCK (63..73)
    word_splits: dict[str, tuple[tuple[range, ...], tuple[range, ...]]] = {
        "EAST|NORTH|EAST+BERLIN|CLOCK": (
            (range(21, 25), range(25, 30), range(30, 34)),
            (range(63, 69), range(69, 74)),
        ),
        "EAST|NORTHEAST+BERLIN|CLOCK": (
            (range(21, 25), range(25, 34)),
            (range(63, 69), range(69, 74)),
        ),
        "EASTNORTHEAST+BERLINCLOCK": (
            (range(21, 34),),
            (range(63, 74),),
        ),
    }

    top_cont: list[RagbabyCandidate] = []
    top_per: list[RagbabyCandidate] = []
    top_word: list[RagbabyCandidate] = []

    cont_tested = 0
    per_tested = 0
    word_tested = 0

    def _keep(buf: list[RagbabyCandidate], cand: RagbabyCandidate, limit: int = 8) -> None:
        buf.append(cand)
        buf.sort(key=lambda c: (c.cribs, c.ll, c.ioc), reverse=True)
        if len(buf) > limit:
            del buf[limit:]

    for aname, alpha in alphabets:
        idx = _alpha_index(alpha)
        ct_v = [idx[ch] for ch in ciphertext]
        crib_c = [ct_v[pos] for pos in crib_pos]
        crib_p = [idx[crib_chars[pos]] for pos in crib_pos]

        # Precompute required shift at each crib position for each mode:
        # std:  P = (C - sh) % 26 => sh = (C - P) % 26
        # rev:  P = (C + sh) % 26 => sh = (P - C) % 26
        # beau: P = (sh - C) % 26 => sh = (P + C) % 26
        req_shifts = {
            "std": [(c - p) % 26 for c, p in zip(crib_c, crib_p)],
            "rev": [(p - c) % 26 for c, p in zip(crib_c, crib_p)],
            "beau": [(p + c) % 26 for c, p in zip(crib_c, crib_p)],
        }
        req_by_pos = {
            m: {pos: sh for pos, sh in zip(crib_pos, req_shifts[m])}
            for m in modes
        }

        for mode in modes:
            rsh = req_shifts[mode]
            rsh_pos = req_by_pos[mode]

            # --- C1: Continuous Ragbaby: shift_i = (s0 + d * i) % 26 ---
            # For each d in 1..25, required s0 at pos i is (rsh[i] - d * pos) % 26
            for d in range(1, 26):
                cont_tested += 26
                cnt = Counter((sh - d * pos) % 26 for pos, sh in zip(crib_pos, rsh))
                s0_best, hits = cnt.most_common(1)[0]
                if len(top_cont) < 8 or hits >= top_cont[-1].cribs:
                    if mode == "std":
                        pt = "".join(alpha[(cv - (s0_best + d * i)) % 26] for i, cv in enumerate(ct_v))
                    elif mode == "rev":
                        pt = "".join(alpha[(cv + (s0_best + d * i)) % 26] for i, cv in enumerate(ct_v))
                    else:
                        pt = "".join(alpha[((s0_best + d * i) - cv) % 26] for i, cv in enumerate(ct_v))
                    _keep(
                        top_cont,
                        RagbabyCandidate(
                            cribs=hits,
                            ioc=index_of_coincidence(pt),
                            ll=monogram_log_likelihood(pt),
                            label=f"C1_cont:d={d}:s0={s0_best} [{aname}/{mode}]",
                            pt=pt,
                        ),
                    )

            # --- C2: Periodic-reset Ragbaby (L = 2..25, fixed-reset & ACA-incrementing) ---
            for L in range(2, 26):
                # Fixed reset: shift_i = (s0 + (i % L)) % 26
                per_tested += 26
                cnt_fix = Counter((sh - (pos % L)) % 26 for pos, sh in zip(crib_pos, rsh))
                s0_f, hits_f = cnt_fix.most_common(1)[0]
                if len(top_per) < 8 or hits_f >= top_per[-1].cribs:
                    if mode == "std":
                        pt = "".join(alpha[(cv - (s0_f + (i % L))) % 26] for i, cv in enumerate(ct_v))
                    elif mode == "rev":
                        pt = "".join(alpha[(cv + (s0_f + (i % L))) % 26] for i, cv in enumerate(ct_v))
                    else:
                        pt = "".join(alpha[((s0_f + (i % L)) - cv) % 26] for i, cv in enumerate(ct_v))
                    _keep(
                        top_per,
                        RagbabyCandidate(
                            cribs=hits_f,
                            ioc=index_of_coincidence(pt),
                            ll=monogram_log_likelihood(pt),
                            label=f"C2_per_fix:L={L}:s0={s0_f} [{aname}/{mode}]",
                            pt=pt,
                        ),
                    )

                # ACA incrementing-start: shift_i = (s0 + (i % L) + (i // L)) % 26
                per_tested += 26
                cnt_inc = Counter(
                    (sh - (pos % L) - (pos // L)) % 26 for pos, sh in zip(crib_pos, rsh)
                )
                s0_i, hits_i = cnt_inc.most_common(1)[0]
                if len(top_per) < 8 or hits_i >= top_per[-1].cribs:
                    if mode == "std":
                        pt = "".join(
                            alpha[(cv - (s0_i + (i % L) + (i // L))) % 26]
                            for i, cv in enumerate(ct_v)
                        )
                    elif mode == "rev":
                        pt = "".join(
                            alpha[(cv + (s0_i + (i % L) + (i // L))) % 26]
                            for i, cv in enumerate(ct_v)
                        )
                    else:
                        pt = "".join(
                            alpha[((s0_i + (i % L) + (i // L)) - cv) % 26]
                            for i, cv in enumerate(ct_v)
                        )
                    _keep(
                        top_per,
                        RagbabyCandidate(
                            cribs=hits_i,
                            ioc=index_of_coincidence(pt),
                            ll=monogram_log_likelihood(pt),
                            label=f"C2_per_inc:L={L}:s0={s0_i} [{aname}/{mode}]",
                            pt=pt,
                        ),
                    )

            # --- C3: Word-boundary-reset Ragbaby against EASTNORTHEAST & BERLINCLOCK ---
            for sname, (words1, words2) in word_splits.items():
                # 3a) Reset-to-1 at every word boundary (1-based: 1, 2, 3, ... or 0-based: 0, 1, 2, ...)
                for base_s in (0, 1):
                    word_tested += 1
                    hits = 0
                    for w in words1 + words2:
                        for offset, pos in enumerate(w):
                            if rsh_pos[pos] == (base_s + offset) % 26:
                                hits += 1
                    if len(top_word) < 8 or hits >= top_word[-1].cribs:
                        _keep(
                            top_word,
                            RagbabyCandidate(
                                cribs=hits,
                                ioc=0.0,
                                ll=0.0,
                                label=f"C3_reset{base_s}:{sname} [{aname}/{mode}]",
                                pt="(word-boundary crib-only evaluation)",
                            ),
                        )

                # 3b) ACA incrementing word-start: consecutive words in block1 have starts
                #     s1, s1+1, s1+2; consecutive words in block2 have starts s2, s2+1
                word_tested += 26 * 26
                cnt1 = Counter()
                for w_idx, w in enumerate(words1):
                    for offset, pos in enumerate(w):
                        cnt1[(rsh_pos[pos] - w_idx - offset) % 26] += 1
                s1_best, h1 = cnt1.most_common(1)[0]

                cnt2 = Counter()
                for w_idx, w in enumerate(words2):
                    for offset, pos in enumerate(w):
                        cnt2[(rsh_pos[pos] - w_idx - offset) % 26] += 1
                s2_best, h2 = cnt2.most_common(1)[0]
                hits_aca = h1 + h2
                if len(top_word) < 8 or hits_aca >= top_word[-1].cribs:
                    _keep(
                        top_word,
                        RagbabyCandidate(
                            cribs=hits_aca,
                            ioc=0.0,
                            ll=0.0,
                            label=f"C3_aca_inc:{sname}:s=({s1_best},{s2_best}) [{aname}/{mode}]",
                            pt="(word-boundary crib-only evaluation)",
                        ),
                    )

                # 3c) Unconstrained per-word starting shift (upper bound over ANY word numbering)
                word_tested += 26 * (len(words1) + len(words2))
                hits_free = 0
                starts_free = []
                for w in words1 + words2:
                    cnt_w = Counter((rsh_pos[pos] - offset) % 26 for offset, pos in enumerate(w))
                    sw, hw = cnt_w.most_common(1)[0]
                    hits_free += hw
                    starts_free.append(sw)
                if len(top_word) < 8 or hits_free >= top_word[-1].cribs:
                    _keep(
                        top_word,
                        RagbabyCandidate(
                            cribs=hits_free,
                            ioc=0.0,
                            ll=0.0,
                            label=f"C3_free_starts:{sname}:s={starts_free} [{aname}/{mode}]",
                            pt="(word-boundary crib-only upper bound)",
                        ),
                    )

    stats = {
        "alphabets": len(alphabets),
        "cont_tested": cont_tested,
        "per_tested": per_tested,
        "word_tested": word_tested,
        "total_tested": cont_tested + per_tested + word_tested,
    }
    return top_cont + top_per + top_word, stats


# =============================================================================
# Synthetic Roundtrip Verification
# =============================================================================

def run_roundtrip_tests() -> None:
    """Verify all three solvers recover 24/24 on synthetic 97-char K4-crib plaintexts."""
    rng = random.Random(20260436)
    base_pt = [rng.choice(STD_ALPHABET) for _ in range(N)]
    for pos, ch in CRIB_CHARS.items():
        base_pt[pos] = ch
    syn_pt = "".join(base_pt)

    # 1) Part A roundtrip: p = 7 periodic affine over KRYPTOS_ALPHABET
    idx_k = _alpha_index(KRYPTOS_ALPHABET)
    params = [(AFFINE_A[i % len(AFFINE_A)], (i * 5 + 3) % 26) for i in range(7)]
    ct_a = "".join(
        KRYPTOS_ALPHABET[(params[i % 7][0] * idx_k[ch] + params[i % 7][1]) % 26]
        for i, ch in enumerate(syn_pt)
    )
    res_a, _ = solve_periodic_affine(
        ct_a, CRIB_CHARS, KRYPTOS_ALPHABET, KRYPTOS_ALPHABET, "KRYPTOS", max_period=8
    )
    assert res_a[6].period == 7 and res_a[6].max_cribs == 24, (
        f"Part A roundtrip failed: {res_a[6]}"
    )

    # 2) Part B roundtrip (CT pause on 'X', p=5, Vig/STD)
    key_b1 = [idx_k[c] for c in "KRYPT"]
    idx_s = _alpha_index(STD_ALPHABET)
    ct_b1_chars = []
    j = 0
    for ch in syn_pt:
        c_ch = STD_ALPHABET[(idx_s[ch] + key_b1[j]) % 26]
        ct_b1_chars.append(c_ch)
        if c_ch != "X":
            j = (j + 1) % 5
    ct_b1 = "".join(ct_b1_chars)
    cands_b1, stats_b1 = solve_conditional_keyskip(ct_b1, CRIB_CHARS, periods=range(5, 6))
    assert stats_b1["ct_exact_24"] >= 1 and cands_b1[0].cribs == 24, (
        f"Part B (CT) roundtrip failed: {stats_b1}"
    )

    # 3) Part B roundtrip (PT advance on consonants only, p=6, Beau/KRYPTOS)
    key_b2 = [idx_k[c] for c in "BERLIN"]
    ct_b2_chars = []
    j = 0
    for ch in syn_pt:
        # Beau: C = (K - P) mod 26
        c_ch = KRYPTOS_ALPHABET[(key_b2[j] - idx_k[ch]) % 26]
        ct_b2_chars.append(c_ch)
        if ch not in VOWELS:
            j = (j + 1) % 6
    ct_b2 = "".join(ct_b2_chars)
    cands_b2, stats_b2 = solve_conditional_keyskip(ct_b2, CRIB_CHARS, periods=range(6, 7))
    assert stats_b2["pt_exact_24_dp_pass"] >= 1, f"Part B (PT) roundtrip failed: {stats_b2}"

    # 4) Part C roundtrip (continuous Ragbaby over PALIMPSEST-keyed STD alphabet)
    alpha_c1 = make_keyed_alphabet("PALIMPSEST", STD_ALPHABET)
    idx_c1 = _alpha_index(alpha_c1)
    ct_c1 = "".join(alpha_c1[(idx_c1[ch] + (7 + i)) % 26] for i, ch in enumerate(syn_pt))
    cands_c1, _ = solve_ragbaby_26(ct_c1, CRIB_CHARS)
    assert max(c.cribs for c in cands_c1) == 24, "Part C (continuous) roundtrip failed"

    # 5) Part C roundtrip (word-boundary ACA incrementing Ragbaby over KRYPTOS)
    # Assign shifts for EAST|NORTH|EAST (word starts 5,6,7) and BERLIN|CLOCK (word starts 14,15)
    ct_c2_list = list(syn_pt)
    for w_idx, w in enumerate((range(21, 25), range(25, 30), range(30, 34))):
        for off, pos in enumerate(w):
            ct_c2_list[pos] = KRYPTOS_ALPHABET[(idx_k[syn_pt[pos]] + (5 + w_idx + off)) % 26]
    for w_idx, w in enumerate((range(63, 69), range(69, 74))):
        for off, pos in enumerate(w):
            ct_c2_list[pos] = KRYPTOS_ALPHABET[(idx_k[syn_pt[pos]] + (14 + w_idx + off)) % 26]
    ct_c2 = "".join(ct_c2_list)
    cands_c2, _ = solve_ragbaby_26(ct_c2, CRIB_CHARS)
    assert max(c.cribs for c in cands_c2) == 24, "Part C (word-boundary) roundtrip failed"

    print("[OK] All 5 synthetic roundtrip tests passed (24/24 recovered).")


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H36: Periodic Affine Polyalphabetic, Conditional Key-Skip DP,")
    print("                and 26-Letter Extended Ragbaby")
    print("=" * 78)

    run_roundtrip_tests()
    t_verify = time.perf_counter() - t0
    print(f"Roundtrip verification time: {t_verify:.2f}s\n")

    # -------------------------------------------------------------------------
    # Part A: Periodic Affine Polyalphabetic (p = 1..20)
    # -------------------------------------------------------------------------
    ta0 = time.perf_counter()
    print("-" * 78)
    print("PART A: Periodic Affine Polyalphabetic (p = 1..20, 312 affine maps/coset)")
    print("-" * 78)

    alpha_pairs = [
        ("STD->STD", STD_ALPHABET, STD_ALPHABET),
        ("KRY->KRY", KRYPTOS_ALPHABET, KRYPTOS_ALPHABET),
        ("STD->KRY", STD_ALPHABET, KRYPTOS_ALPHABET),
        ("KRY->STD", KRYPTOS_ALPHABET, STD_ALPHABET),
    ]
    all_a_results: list[AffinePeriodResult] = []
    total_a_evals = 0
    for label, pa, ca in alpha_pairs:
        res_list, evals = solve_periodic_affine(
            K4_CIPHERTEXT, CRIB_CHARS, pa, ca, label, max_period=20
        )
        all_a_results.extend(res_list)
        total_a_evals += evals

        impossible_max_p = max((r.period for r in res_list if r.max_cribs < 24), default=0)
        feasible_ps = [r.period for r in res_list if r.max_cribs == 24]
        print(f"\n[{label}] Exact impossibility periods (<24/24): {[r.period for r in res_list if r.max_cribs < 24]}")
        print(f"[{label}] 24/24 feasible periods (underdetermined): {feasible_ps}")
        print(f"  {'p':>2} | {'crib':>5} | {'exact_sols':>12} | {'IoC':>6} | {'LL':>7} | {'chi2':>6} | plaintext[:42]")
        for r in res_list:
            sol_str = f"{r.exact_solutions:.2e}" if r.exact_solutions > 999999 else str(r.exact_solutions)
            print(
                f"  {r.period:2d} | {r.max_cribs:2d}/24 | {sol_str:>12} | "
                f"{r.best_ioc:.4f} | {r.best_ll:7.3f} | {r.best_chi2:6.1f} | {r.best_pt[:42]}"
            )

    ta = time.perf_counter() - ta0
    # Summary for primary STD->STD and KRY->KRY
    primary_a = [r for r in all_a_results if r.alpha_label in ("STD->STD", "KRY->KRY")]
    best_a_under_14 = max(
        (r for r in all_a_results if r.max_cribs < 24),
        key=lambda r: (r.max_cribs, r.best_ll),
    )
    feasible_a = [r for r in all_a_results if r.max_cribs == 24]
    best_a_feasible = max(feasible_a, key=lambda r: (r.best_ll, r.best_ioc)) if feasible_a else None
    print(f"\nPart A time: {ta:.2f}s | affine coset evals: {total_a_evals:,}")
    if best_a_feasible:
        print(
            f"Best 24/24 (overfitted large p) candidate: {best_a_feasible.alpha_label} "
            f"p={best_a_feasible.period} IoC={best_a_feasible.best_ioc:.4f} "
            f"LL={best_a_feasible.best_ll:.3f} chi2={best_a_feasible.best_chi2:.1f}"
        )
        print(f"  PT: {best_a_feasible.best_pt}")

    # -------------------------------------------------------------------------
    # Part B: Conditional Key-Skip Periodic (p = 2..12)
    # -------------------------------------------------------------------------
    tb0 = time.perf_counter()
    print("\n" + "-" * 78)
    print("PART B: Arbitrary Short Periodic Key (p = 2..12) with Conditional Key-Skip")
    print("-" * 78)
    cands_b, stats_b = solve_conditional_keyskip(K4_CIPHERTEXT, CRIB_CHARS, periods=range(2, 13))
    tb = time.perf_counter() - tb0

    print(
        f"CT configs: {stats_b['ct_configs']:,} (exact 24/24: {stats_b['ct_exact_24']}) | "
        f"PT configs: {stats_b['pt_configs']:,} | PT phase-pairs: {stats_b['pt_phase_pairs']:,} "
        f"(raw 24/24: {stats_b['pt_exact_24_raw']}, DP-reachable 24/24: {stats_b['pt_exact_24_dp_pass']})"
    )
    print("Top Part B candidates (full 97-char decrypted score):")
    for c in cands_b[:10]:
        print(
            f"  crib={c.cribs:2d}/24 IoC={c.ioc:.4f} LL={c.ll:6.3f} "
            f"key={c.key_str:<12} {c.label}"
        )
        print(f"    PT: {c.pt[:65]}...")
    print(f"Part B time: {tb:.2f}s")

    # -------------------------------------------------------------------------
    # Part C: 26-Letter Extended Ragbaby Cipher
    # -------------------------------------------------------------------------
    tc0 = time.perf_counter()
    print("\n" + "-" * 78)
    print("PART C: 26-Letter Extended Ragbaby Cipher")
    print("-" * 78)
    cands_c, stats_c = solve_ragbaby_26(K4_CIPHERTEXT, CRIB_CHARS)
    tc = time.perf_counter() - tc0

    print(
        f"Alphabets: {stats_c['alphabets']} | "
        f"C1_cont: {stats_c['cont_tested']:,} | "
        f"C2_per: {stats_c['per_tested']:,} | "
        f"C3_word: {stats_c['word_tested']:,} | "
        f"Total: {stats_c['total_tested']:,}"
    )

    c1_cands = [c for c in cands_c if c.label.startswith("C1_")]
    c2_cands = [c for c in cands_c if c.label.startswith("C2_")]
    c3_cands = [c for c in cands_c if c.label.startswith("C3_")]

    print("Top C1 (Continuous Ragbaby):")
    for c in sorted(c1_cands, key=lambda x: (x.cribs, x.ll), reverse=True)[:5]:
        print(f"  crib={c.cribs:2d}/24 IoC={c.ioc:.4f} LL={c.ll:6.3f} {c.label} | {c.pt[:45]}")

    print("Top C2 (Periodic-Reset Ragbaby):")
    for c in sorted(c2_cands, key=lambda x: (x.cribs, x.ll), reverse=True)[:5]:
        print(f"  crib={c.cribs:2d}/24 IoC={c.ioc:.4f} LL={c.ll:6.3f} {c.label} | {c.pt[:45]}")

    print("Top C3 (Word-Boundary-Reset Ragbaby):")
    for c in sorted(c3_cands, key=lambda x: (x.cribs, x.ll), reverse=True)[:8]:
        print(f"  crib={c.cribs:2d}/24 {c.label}")

    print(f"Part C time: {tc:.2f}s")

    # -------------------------------------------------------------------------
    # Overall Summary
    # -------------------------------------------------------------------------
    total_time = time.perf_counter() - t0
    total_tested = (
        total_a_evals
        + stats_b["ct_configs"]
        + stats_b["pt_phase_pairs"]
        + stats_c["total_tested"]
    )
    print("\n" + "=" * 78)
    print("SUMMARY (H36)")
    print("=" * 78)
    print(f"Total runtime: {total_time:.2f}s")
    print(f"Total explicit evaluations: {total_tested:,}")
    print(
        f"  Part A: {total_a_evals:,} affine coset evals "
        f"(exact over all 312^p for p=1..20 x 4 alpha pairs)"
    )
    print(
        f"  Part B: {stats_b['ct_configs']:,} CT configs + "
        f"{stats_b['pt_phase_pairs']:,} PT phase-pairs (exact over 26^p for p=2..12)"
    )
    print(f"  Part C: {stats_c['total_tested']:,} Ragbaby candidates ({stats_c['alphabets']} alphabets)")
    print(
        f"Best non-overfit crib scores: "
        f"Part A (impossible p)={best_a_under_14.max_cribs}/24 | "
        f"Part B={cands_b[0].cribs}/24 (IoC={cands_b[0].ioc:.4f}) | "
        f"Part C_cont/per={max(c.cribs for c in c1_cands + c2_cands)}/24 | "
        f"Part C_word={max(c.cribs for c in c3_cands)}/24"
    )


if __name__ == "__main__":
    main()
