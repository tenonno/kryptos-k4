"""Experiment B: 26-Card Dynamic Alphabet (Move-to-Front / Self-Organizing Substitution) on Kryptos K4.

Rigorous verification across 3 parts:
  - Part B1: 1-list dynamic alphabet (CT-driven and causal PT-driven PT-A / PT-B) directly decrypting all 97 chars.
  - Part B2: 1-list CT-driven dynamic alphabet + periodic key shift (p = 1..16, Vig/Beau/Var) exact over all 26^p keys.
  - Part B3: 2-list linked card substitution (PT deck + CT deck both updated by same rule, with shift 0..25 & sign +/-1).

Includes:
  - Planted synthetic positive tests (asserting IoC flattening & 100% exact recovery) for all 3 parts.
  - 200-shuffle negative controls preserving K4 unigram frequencies.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs
from k4.stats import ENGLISH_FREQ, index_of_coincidence, monogram_log_likelihood

# ---------------------------------------------------------------------------
# Constants & Scoring Helpers
# ---------------------------------------------------------------------------

N = 97
A_LEN = 26
N_SHUFFLES = 200
RNG_SEED = 20261206

RULES: list[str] = [
    "MTF",
    "MTB",
    "SWAP_LEFT",
    "SWAP_RIGHT",
    "MOVE_MID",
    "CUT_ROTATE",
    "CUT_AFTER",
]

CRIB_POSITIONS: np.ndarray = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_TARGETS: np.ndarray = np.array(
    [ord(CRIB_CHARS[int(p)]) - 65 for p in CRIB_POSITIONS], dtype=np.uint8
)
CRIB_POS_SET: set[int] = set(int(p) for p in CRIB_POSITIONS)
NON_CRIB_POSITIONS: list[int] = [i for i in range(N) if i not in CRIB_POS_SET]
MAX_CRIB_POS: int = int(CRIB_POSITIONS.max()) + 1  # 74

# Top-50 common English bigrams (Peter Norvig / standard English corpus)
TOP50_BIGRAMS: frozenset[str] = frozenset({
    "TH", "HE", "IN", "ER", "AN", "RE", "ON", "AT", "EN", "ND",
    "TI", "ES", "OR", "TE", "OF", "ED", "IS", "IT", "AL", "AR",
    "ST", "TO", "NT", "NG", "SE", "HA", "AS", "OU", "IO", "LE",
    "VE", "CO", "ME", "DE", "HI", "RI", "RO", "IC", "NE", "EA",
    "RA", "CE", "LI", "CH", "LL", "BE", "MA", "SI", "OM", "UR",
})


def text_to_arr(text: str) -> np.ndarray:
    return np.array([ord(c) - 65 for c in text.upper()], dtype=np.uint8)


def arr_to_text(arr: np.ndarray) -> str:
    return "".join(chr(int(v) + 65) for v in arr)


def non_crib_ioc(text: str) -> float:
    nc = "".join(text[i] for i in NON_CRIB_POSITIONS)
    return index_of_coincidence(nc)


def bigram_hits(text: str) -> int:
    return sum(1 for i in range(len(text) - 1) if text[i : i + 2] in TOP50_BIGRAMS)


def score_plaintext_details(pt: str) -> dict[str, Any]:
    matches, total = check_cribs(pt)
    nc_ioc = non_crib_ioc(pt)
    f_ioc = index_of_coincidence(pt)
    bg = bigram_hits(pt)
    m_ll = monogram_log_likelihood(pt)
    return {
        "crib_matches": int(matches),
        "crib_total": int(total),
        "non_crib_ioc": round(nc_ioc, 5),
        "full_ioc": round(f_ioc, 5),
        "bigram_hits": int(bg),
        "bigram_rate": round(bg / (len(pt) - 1), 4),
        "monogram_ll": round(m_ll, 4),
        "plaintext": pt,
    }


# ---------------------------------------------------------------------------
# Permutation Tables for the 7 Self-Organizing Deck Rules
# ---------------------------------------------------------------------------


def apply_rule_ref(deck: list[int], pos: int, rule: str) -> list[int]:
    """Reference pure-Python implementation of the 7 card-update rules."""
    d = list(deck)
    if rule == "MTF":
        v = d.pop(pos)
        d.insert(0, v)
    elif rule == "MTB":
        v = d.pop(pos)
        d.insert(25, v)
    elif rule == "SWAP_LEFT":
        if pos > 0:
            d[pos], d[pos - 1] = d[pos - 1], d[pos]
    elif rule == "SWAP_RIGHT":
        if pos < 25:
            d[pos], d[pos + 1] = d[pos + 1], d[pos]
    elif rule == "MOVE_MID":
        v = d.pop(pos)
        d.insert(13, v)
    elif rule == "CUT_ROTATE":
        d = d[pos:] + d[:pos]
    elif rule == "CUT_AFTER":
        d = d[pos + 1 :] + d[: pos + 1]
    else:
        raise ValueError(f"Unknown rule: {rule}")
    return d


def build_rule_tables() -> tuple[np.ndarray, np.ndarray]:
    """Return (PERM_TABLES, INV_PERM_TABLES) each of shape (7, 26, 26), uint8.

    For a deck L and trigger index `pos`:
      L_new[j] = L[PERM_TABLES[r, pos, j]]
      L_inv_new[ch] = INV_PERM_TABLES[r, pos, L_inv[ch]]
    """
    perm = np.zeros((len(RULES), A_LEN, A_LEN), dtype=np.uint8)
    inv_perm = np.zeros((len(RULES), A_LEN, A_LEN), dtype=np.uint8)
    base = list(range(A_LEN))
    for r_idx, rule in enumerate(RULES):
        for pos in range(A_LEN):
            new_order = apply_rule_ref(base, pos, rule)
            perm[r_idx, pos] = new_order
            for new_j, old_k in enumerate(new_order):
                inv_perm[r_idx, pos, old_k] = new_j
    return perm, inv_perm


PERM_TABLES, INV_PERM_TABLES = build_rule_tables()

# Quick self-test of PERM_TABLES and INV_PERM_TABLES
for _r_idx, _rule in enumerate(RULES):
    _test_deck = list(range(25, -1, -1))
    _test_inv = [0] * 26
    for _j, _ch in enumerate(_test_deck):
        _test_inv[_ch] = _j
    for _pos in (0, 1, 7, 13, 24, 25):
        _ref = apply_rule_ref(_test_deck, _pos, _rule)
        _vec = np.array(_test_deck, dtype=np.uint8)[PERM_TABLES[_r_idx, _pos]].tolist()
        assert _vec == _ref, f"PERM mismatch for {_rule} pos={_pos}"
        _inv_vec = INV_PERM_TABLES[_r_idx, _pos, np.array(_test_inv, dtype=np.uint8)]
        for _j, _ch in enumerate(_ref):
            assert int(_inv_vec[_ch]) == _j, f"INV_PERM mismatch for {_rule} pos={_pos}"


# ---------------------------------------------------------------------------
# Keyword Alphabets (~60 keywords + reverses = ~120 unique alphabets)
# ---------------------------------------------------------------------------

CORE_KEYWORDS_10: list[str] = [
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SHADOW",
    "LUCID",
    "MEMORY",
    "WEBSTER",
    "SANBORN",
    "SCHEIDT",
]

EXTRA_KEYWORDS: list[str] = [
    "LANGLEY",
    "ANTIPODES",
    "WORLDCLOCK",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "CARTER",
    "TUTANKHAMUN",
    "EGYPT",
    "CAIRO",
    "VALLEY",
    "TOMB",
    "UNDERGROUND",
    "INVISIBLE",
    "ILLUSION",
    "NUANCE",
    "IQLUSION",
    "DESPARATLY",
    "LAYERTWO",
    "IDBYROWS",
    "VIRTUALLY",
    "MAGNETIC",
    "COMPASS",
    "LODESTONE",
    "COPPER",
    "GRANITE",
    "PETRIFIED",
    "CYRILLIC",
    "MORSE",
    "ENIGMA",
    "QUAGMIRE",
    "VIGENERE",
    "BEAUFORT",
    "CHAOCIPHER",
    "SOLITAIRE",
    "PONTIFEX",
    "BERLIN",
    "CLOCK",
    "NORTH",
    "EAST",
    "WEST",
    "SOUTH",
    "NORTHEAST",
    "SLOWLY",
    "REMAINS",
    "PASSAGE",
    "DEBRIS",
    "CHAMBER",
    "CANDLE",
    "FLICKER",
    "MIST",
]

B3_KEYWORDS_14: list[str] = CORE_KEYWORDS_10 + [
    "LANGLEY",
    "ANTIPODES",
    "WORLDCLOCK",
    "CARTER",
]


def build_alphabet_bank() -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[tuple[str, str]]]:
    """Return (all_120, core_24, b3_16) lists of (name, 26-char alphabet)."""
    seen: set[str] = set()
    all_list: list[tuple[str, str]] = []

    def add_pair(name: str, alpha: str) -> None:
        if alpha not in seen:
            seen.add(alpha)
            all_list.append((name, alpha))
        rev = alpha[::-1]
        if rev not in seen:
            seen.add(rev)
            all_list.append((f"{name}_REV", rev))

    add_pair("STD", STD_ALPHABET)
    add_pair("KRYPTOS", KRYPTOS_ALPHABET)
    for kw in CORE_KEYWORDS_10:
        add_pair(kw, make_keyed_alphabet(kw))
    core_24 = list(all_list)

    for kw in EXTRA_KEYWORDS:
        add_pair(kw, make_keyed_alphabet(kw))

    # B3: 16 alphabets (STD, KRYPTOS + 14 keywords) -> 16x16 = 256 pairs
    b3_list: list[tuple[str, str]] = [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]
    b3_seen = {STD_ALPHABET, KRYPTOS_ALPHABET}
    for kw in B3_KEYWORDS_14:
        a = make_keyed_alphabet(kw)
        if a not in b3_seen:
            b3_seen.add(a)
            b3_list.append((kw, a))

    return all_list, core_24, b3_list


def alphas_to_arrays(alpha_list: list[tuple[str, str]]) -> tuple[np.ndarray, np.ndarray]:
    """Convert list of (name, alpha) to (L_arr, L_inv_arr) of shape (M, 26), uint8."""
    m = len(alpha_list)
    arr = np.zeros((m, A_LEN), dtype=np.uint8)
    inv = np.zeros((m, A_LEN), dtype=np.uint8)
    for idx, (_, a) in enumerate(alpha_list):
        vals = text_to_arr(a)
        arr[idx] = vals
        for pos, ch in enumerate(vals):
            inv[idx, int(ch)] = pos
    return arr, inv


STD_ARR = text_to_arr(STD_ALPHABET)
STD_INV = np.argsort(STD_ARR).astype(np.uint8)
KRY_ARR = text_to_arr(KRYPTOS_ALPHABET)
KRY_INV = np.argsort(KRY_ARR).astype(np.uint8)


# ---------------------------------------------------------------------------
# Reference Pure-Python Encrypt / Decrypt (for Synthetic Tests & Verification)
# ---------------------------------------------------------------------------


def encrypt_b1_ct(pt: str, l0: str, rule: str, out_alpha: str, sign: int, shift: int) -> str:
    """Part B1 CT-driven: L holds CT cards, O is fixed PT alphabet, update L by CT card."""
    deck = [ord(c) - 65 for c in l0]
    o_inv = {ord(c) - 65: i for i, c in enumerate(out_alpha)}
    ct_out: list[str] = []
    for ch in pt:
        p_val = ord(ch) - 65
        out_idx = o_inv[p_val]
        idx = (sign * (out_idx - shift)) % 26
        c_val = deck[idx]
        ct_out.append(chr(c_val + 65))
        deck = apply_rule_ref(deck, idx, rule)
    return "".join(ct_out)


def decrypt_b1_ct(ct: str, l0: str, rule: str, out_alpha: str, sign: int, shift: int) -> str:
    deck = [ord(c) - 65 for c in l0]
    o_arr = [ord(c) - 65 for c in out_alpha]
    pt_out: list[str] = []
    for ch in ct:
        c_val = ord(ch) - 65
        idx = deck.index(c_val)
        p_val = o_arr[(sign * idx + shift) % 26]
        pt_out.append(chr(p_val + 65))
        deck = apply_rule_ref(deck, idx, rule)
    return "".join(pt_out)


def encrypt_b1_pta(pt: str, l0: str, rule: str, out_alpha: str, sign: int, shift: int) -> str:
    """Part B1 PT-A: L holds PT cards, O is fixed CT alphabet, update L by PT card."""
    deck = [ord(c) - 65 for c in l0]
    o_arr = [ord(c) - 65 for c in out_alpha]
    ct_out: list[str] = []
    for ch in pt:
        p_val = ord(ch) - 65
        idx = deck.index(p_val)
        c_val = o_arr[(sign * idx + shift) % 26]
        ct_out.append(chr(c_val + 65))
        deck = apply_rule_ref(deck, idx, rule)
    return "".join(ct_out)


def decrypt_b1_pta(ct: str, l0: str, rule: str, out_alpha: str, sign: int, shift: int) -> str:
    deck = [ord(c) - 65 for c in l0]
    o_inv = {ord(c) - 65: i for i, c in enumerate(out_alpha)}
    pt_out: list[str] = []
    for ch in ct:
        c_val = ord(ch) - 65
        out_idx = o_inv[c_val]
        idx = (sign * (out_idx - shift)) % 26
        p_val = deck[idx]
        pt_out.append(chr(p_val + 65))
        deck = apply_rule_ref(deck, idx, rule)
    return "".join(pt_out)


def encrypt_b1_ptb(pt: str, l0: str, rule: str, out_alpha: str, sign: int, shift: int) -> str:
    """Part B1 PT-B: L holds CT cards, O is fixed PT alphabet, update L using PT letter label."""
    deck = [ord(c) - 65 for c in l0]
    o_inv = {ord(c) - 65: i for i, c in enumerate(out_alpha)}
    ct_out: list[str] = []
    for ch in pt:
        p_val = ord(ch) - 65
        out_idx = o_inv[p_val]
        idx = (sign * (out_idx - shift)) % 26
        c_val = deck[idx]
        ct_out.append(chr(c_val + 65))
        pos_p = deck.index(p_val)
        deck = apply_rule_ref(deck, pos_p, rule)
    return "".join(ct_out)


def decrypt_b1_ptb(ct: str, l0: str, rule: str, out_alpha: str, sign: int, shift: int) -> str:
    deck = [ord(c) - 65 for c in l0]
    o_arr = [ord(c) - 65 for c in out_alpha]
    pt_out: list[str] = []
    for ch in ct:
        c_val = ord(ch) - 65
        idx = deck.index(c_val)
        p_val = o_arr[(sign * idx + shift) % 26]
        pt_out.append(chr(p_val + 65))
        pos_p = deck.index(p_val)
        deck = apply_rule_ref(deck, pos_p, rule)
    return "".join(pt_out)


def encrypt_b2_periodic(
    pt: str, l0: str, rule: str, out_alpha: str, mode: str, key_shifts: list[int]
) -> str:
    """Part B2: CT-driven dynamic list L + periodic shift key (vig/beau/var)."""
    deck = [ord(c) - 65 for c in l0]
    o_inv = {ord(c) - 65: i for i, c in enumerate(out_alpha)}
    p_len = len(key_shifts)
    ct_out: list[str] = []
    for i, ch in enumerate(pt):
        p_val = o_inv[ord(ch) - 65]
        k = key_shifts[i % p_len]
        if mode == "vig":
            idx = (p_val + k) % 26
        elif mode == "beau":
            idx = (k - p_val) % 26
        elif mode == "var":
            idx = (p_val - k) % 26
        else:
            raise ValueError(mode)
        c_val = deck[idx]
        ct_out.append(chr(c_val + 65))
        deck = apply_rule_ref(deck, idx, rule)
    return "".join(ct_out)


def decrypt_b2_periodic(
    ct: str, l0: str, rule: str, out_alpha: str, mode: str, key_shifts: list[int]
) -> str:
    deck = [ord(c) - 65 for c in l0]
    o_arr = [ord(c) - 65 for c in out_alpha]
    p_len = len(key_shifts)
    pt_out: list[str] = []
    for i, ch in enumerate(ct):
        c_val = ord(ch) - 65
        idx = deck.index(c_val)
        k = key_shifts[i % p_len]
        if mode == "vig":
            p_idx = (idx - k) % 26
        elif mode == "beau":
            p_idx = (k - idx) % 26
        elif mode == "var":
            p_idx = (idx + k) % 26
        else:
            raise ValueError(mode)
        pt_out.append(chr(o_arr[p_idx] + 65))
        deck = apply_rule_ref(deck, idx, rule)
    return "".join(pt_out)


def encrypt_b3_two_list(
    pt: str, p0: str, c0: str, rule: str, sign: int, shift: int
) -> str:
    """Part B3: 2-list linked card substitution (PT deck + CT deck both updated)."""
    l_pt = [ord(c) - 65 for c in p0]
    l_ct = [ord(c) - 65 for c in c0]
    ct_out: list[str] = []
    for ch in pt:
        p_val = ord(ch) - 65
        idx_p = l_pt.index(p_val)
        idx_c = (sign * idx_p + shift) % 26
        c_val = l_ct[idx_c]
        ct_out.append(chr(c_val + 65))
        l_pt = apply_rule_ref(l_pt, idx_p, rule)
        l_ct = apply_rule_ref(l_ct, idx_c, rule)
    return "".join(ct_out)


def decrypt_b3_two_list(
    ct: str, p0: str, c0: str, rule: str, sign: int, shift: int
) -> str:
    l_pt = [ord(c) - 65 for c in p0]
    l_ct = [ord(c) - 65 for c in c0]
    pt_out: list[str] = []
    for ch in ct:
        c_val = ord(ch) - 65
        idx_c = l_ct.index(c_val)
        idx_p = (sign * (idx_c - shift)) % 26
        p_val = l_pt[idx_p]
        pt_out.append(chr(p_val + 65))
        l_pt = apply_rule_ref(l_pt, idx_p, rule)
        l_ct = apply_rule_ref(l_ct, idx_c, rule)
    return "".join(pt_out)


# ---------------------------------------------------------------------------
# Vectorized Trajectory & Scoring Engines
# ---------------------------------------------------------------------------


def simulate_ct_trajectories(
    ct_batch: np.ndarray, l0_inv_arr: np.ndarray, steps: int = MAX_CRIB_POS
) -> np.ndarray:
    """Compute CT-driven index trajectories at CRIB_POSITIONS for all (ct, rule, L0).

    Args:
        ct_batch: shape (K, N), uint8
        l0_inv_arr: shape (M, 26), uint8
    Returns:
        idx_crib: shape (K, 7, M, 24), uint8
    """
    k_cnt = ct_batch.shape[0]
    m_cnt = l0_inv_arr.shape[0]
    b_cnt = k_cnt * m_cnt
    rows = np.arange(b_cnt)

    # Expand ct_batch to (K, M, steps) -> (B, steps)
    ct_exp = np.broadcast_to(ct_batch[:, None, :steps], (k_cnt, m_cnt, steps)).reshape(b_cnt, steps)
    init_inv = np.broadcast_to(l0_inv_arr[None, :, :], (k_cnt, m_cnt, A_LEN)).reshape(b_cnt, A_LEN)

    crib_map = {int(p): j for j, p in enumerate(CRIB_POSITIONS)}
    out = np.empty((len(RULES), b_cnt, len(CRIB_POSITIONS)), dtype=np.uint8)

    for r_idx in range(len(RULES)):
        inv_perm = INV_PERM_TABLES[r_idx]
        l_inv = init_inv.copy()
        for i in range(steps):
            idx = l_inv[rows, ct_exp[:, i]]
            if i in crib_map:
                out[r_idx, :, crib_map[i]] = idx
            l_inv = inv_perm[idx[:, None], l_inv]

    # Reshape to (K, 7, M, 24)
    return out.reshape(len(RULES), k_cnt, m_cnt, len(CRIB_POSITIONS)).transpose(1, 0, 2, 3)


def max_mode_count_26(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Given integer array `vals` of shape (..., L) in 0..25, return (max_count, argmax_val)."""
    # One-hot count via broadcasting over 26 values
    best_cnt = np.zeros(vals.shape[:-1], dtype=np.uint8)
    best_val = np.zeros(vals.shape[:-1], dtype=np.uint8)
    for v in range(A_LEN):
        cnt = np.sum(vals == v, axis=-1, dtype=np.uint8)
        better = cnt > best_cnt
        best_cnt = np.where(better, cnt, best_cnt)
        best_val = np.where(better, np.uint8(v), best_val)
    return best_cnt, best_val


def score_b1_ct_batch(
    ct_batch: np.ndarray,
    l0_inv_arr: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Run Part B1 CT-driven exact scan on ct_batch (K, N).

    Returns:
        max_scores: shape (K,), int — maximum crib match per ciphertext across all (L0, rule, O, sign, s).
        k0_details: if K == 1, detailed top candidates dict; else None.
    """
    k_cnt = ct_batch.shape[0]
    m_cnt = l0_inv_arr.shape[0]
    idx_crib = simulate_ct_trajectories(ct_batch, l0_inv_arr, steps=MAX_CRIB_POS)  # (K, 7, M, 24)

    # Target indices under O in {STD, KRYPTOS, L0}
    # For STD: shape (1, 1, 1, 24)
    tgt_std = STD_INV[CRIB_TARGETS][None, None, None, :]
    tgt_kry = KRY_INV[CRIB_TARGETS][None, None, None, :]
    tgt_self = l0_inv_arr[:, CRIB_TARGETS][None, None, :, :]  # (1, 1, M, 24)

    targets = [
        ("STD", tgt_std),
        ("KRYPTOS", tgt_kry),
        ("SELF", tgt_self),
    ]

    max_scores = np.zeros(k_cnt, dtype=np.int32)
    top_entries: list[tuple[int, int, int, str, int, int]] = []  # (score, r_idx, m_idx, o_name, sign, shift)

    for o_name, tgt in targets:
        for sign in (1, -1):
            # req_s = (tgt - sign * idx_crib) % 26
            if sign == 1:
                req_s = (tgt.astype(np.int16) - idx_crib.astype(np.int16)) % 26
            else:
                req_s = (tgt.astype(np.int16) + idx_crib.astype(np.int16)) % 26
            cnt, best_s = max_mode_count_26(req_s.astype(np.uint8))  # (K, 7, M)
            batch_max = cnt.reshape(k_cnt, -1).max(axis=1)
            max_scores = np.maximum(max_scores, batch_max)

            if k_cnt == 1:
                # Collect top candidates for K4 / synthetic
                c0 = cnt[0]  # (7, M)
                s0 = best_s[0]
                flat_idx = np.argsort(c0.ravel())[::-1][:15]
                for fi in flat_idx:
                    r_idx = int(fi // m_cnt)
                    m_idx = int(fi % m_cnt)
                    top_entries.append((int(c0[r_idx, m_idx]), r_idx, m_idx, o_name, sign, int(s0[r_idx, m_idx])))

    details = {"top_entries": sorted(top_entries, key=lambda x: x[0], reverse=True)[:15]} if k_cnt == 1 else None
    return max_scores, details


def score_b1_pta_fixed_O_batch(
    ct_batch: np.ndarray,
    l0_inv_arr: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Run Part B1 PT-A (O in {STD, KRYPTOS}) exact scan using algebraic factorization.

    In PT-A: idx_i = (sign * (O_inv[c_i] - s)) % 26, p_i = L0[T_i[idx_i]].
    So T_i[idx_i] depends ONLY on (ct, rule, O, sign, s), independent of L0!
    """
    k_cnt = ct_batch.shape[0]
    m_cnt = l0_inv_arr.shape[0]
    l0_crib_targets = l0_inv_arr[:, CRIB_TARGETS]  # (M, 24)

    crib_map = {int(p): j for j, p in enumerate(CRIB_POSITIONS)}
    max_scores = np.zeros(k_cnt, dtype=np.int32)
    top_entries: list[tuple[int, int, int, str, int, int]] = []

    o_list = [("STD", STD_INV), ("KRYPTOS", KRY_INV)]
    shifts = np.arange(A_LEN, dtype=np.int16)

    for o_name, o_inv in o_list:
        ct_o = o_inv[ct_batch[:, :MAX_CRIB_POS]].astype(np.int16)  # (K, 74)
        for sign in (1, -1):
            # idx_stream shape: (K, 26, 74)
            if sign == 1:
                idx_stream = ((ct_o[:, None, :] - shifts[None, :, None]) % 26).astype(np.uint8)
            else:
                idx_stream = ((shifts[None, :, None] - ct_o[:, None, :]) % 26).astype(np.uint8)

            b_cnt = k_cnt * A_LEN
            idx_flat = idx_stream.reshape(b_cnt, MAX_CRIB_POS)
            rows = np.arange(b_cnt)
            rows_col = rows[:, None]
            base_T = np.broadcast_to(np.arange(A_LEN, dtype=np.uint8)[None, :], (b_cnt, A_LEN))

            for r_idx in range(len(RULES)):
                perm = PERM_TABLES[r_idx]
                T = base_T.copy()
                t_crib = np.empty((b_cnt, len(CRIB_POSITIONS)), dtype=np.uint8)
                for i in range(MAX_CRIB_POS):
                    pos = idx_flat[:, i]
                    if i in crib_map:
                        t_crib[:, crib_map[i]] = T[rows, pos]
                    T = T[rows_col, perm[pos]]

                # Compare t_crib (K*26, 24) against l0_crib_targets (M, 24)
                # Chunk over K to keep memory small
                t_crib_3d = t_crib.reshape(k_cnt, A_LEN, len(CRIB_POSITIONS))
                for ki in range(k_cnt):
                    # (26, 1, 24) == (1, M, 24) -> (26, M)
                    matches = np.sum(
                        t_crib_3d[ki, :, None, :] == l0_crib_targets[None, :, :],
                        axis=-1,
                        dtype=np.uint8,
                    )
                    m_best = int(matches.max())
                    if m_best > max_scores[ki]:
                        max_scores[ki] = m_best
                    if k_cnt == 1:
                        flat_idx = np.argsort(matches.ravel())[::-1][:10]
                        for fi in flat_idx:
                            s_val = int(fi // m_cnt)
                            m_idx = int(fi % m_cnt)
                            top_entries.append((int(matches[s_val, m_idx]), r_idx, m_idx, o_name, sign, s_val))

    details = {"top_entries": sorted(top_entries, key=lambda x: x[0], reverse=True)[:15]} if k_cnt == 1 else None
    return max_scores, details


def score_b1_pta_self_O_single(
    ct_arr: np.ndarray,
    l0_inv_arr: np.ndarray,
    collect_top: bool = False,
) -> tuple[int, list[tuple[int, int, int, str, int, int]]]:
    """Run Part B1 PT-A with O = L0 on a single ciphertext (N,).

    Uses T-permutation with idx_i = (sign * (L0_inv[c_i] - s)) % 26.
    """
    m_cnt = l0_inv_arr.shape[0]
    ct_l0 = l0_inv_arr[:, ct_arr[:MAX_CRIB_POS]].astype(np.int16)  # (M, 74)
    l0_crib_targets = l0_inv_arr[:, CRIB_TARGETS]  # (M, 24)
    shifts = np.arange(A_LEN, dtype=np.int16)
    crib_map = {int(p): j for j, p in enumerate(CRIB_POSITIONS)}

    b_cnt = m_cnt * A_LEN
    rows = np.arange(b_cnt)
    rows_col = rows[:, None]
    base_T = np.broadcast_to(np.arange(A_LEN, dtype=np.uint8)[None, :], (b_cnt, A_LEN))
    tgt_flat = np.broadcast_to(l0_crib_targets[:, None, :], (m_cnt, A_LEN, len(CRIB_POSITIONS))).reshape(b_cnt, -1)

    best_score = 0
    top_entries: list[tuple[int, int, int, str, int, int]] = []

    for sign in (1, -1):
        if sign == 1:
            idx_stream = ((ct_l0[:, None, :] - shifts[None, :, None]) % 26).astype(np.uint8)
        else:
            idx_stream = ((shifts[None, :, None] - ct_l0[:, None, :]) % 26).astype(np.uint8)
        idx_flat = idx_stream.reshape(b_cnt, MAX_CRIB_POS)

        for r_idx in range(len(RULES)):
            perm = PERM_TABLES[r_idx]
            T = base_T.copy()
            matches = np.zeros(b_cnt, dtype=np.uint8)
            for i in range(MAX_CRIB_POS):
                pos = idx_flat[:, i]
                if i in crib_map:
                    matches += (T[rows, pos] == tgt_flat[:, crib_map[i]])
                T = T[rows_col, perm[pos]]
            m_best = int(matches.max())
            if m_best > best_score:
                best_score = m_best
            if collect_top:
                flat_idx = np.argsort(matches)[::-1][:10]
                for fi in flat_idx:
                    m_idx = int(fi // A_LEN)
                    s_val = int(fi % A_LEN)
                    top_entries.append((int(matches[fi]), r_idx, m_idx, "SELF", sign, s_val))

    return best_score, sorted(top_entries, key=lambda x: x[0], reverse=True)[:15]


def score_b1_ptb_single(
    ct_arr: np.ndarray,
    l0_arr: np.ndarray,
    l0_inv_arr: np.ndarray,
    collect_top: bool = False,
) -> tuple[int, list[tuple[int, int, int, str, int, int]]]:
    """Run Part B1 PT-B on a single ciphertext (N,) using fast inv_perm updates.

    In PT-B:
      idx = L_inv[c_i]
      p_i = O[(sign * idx + s) % 26]
      pos_p = L_inv[p_i]
      L_inv = inv_perm[pos_p, L_inv]
    """
    m_cnt = l0_arr.shape[0]
    crib_map = {int(p): int(CRIB_TARGETS[j]) for j, p in enumerate(CRIB_POSITIONS)}

    b_cnt = m_cnt * A_LEN  # M * 26 shifts
    rows = np.arange(b_cnt)
    init_inv = np.broadcast_to(l0_inv_arr[:, None, :], (m_cnt, A_LEN, A_LEN)).reshape(b_cnt, A_LEN)
    idx_grid = np.arange(A_LEN, dtype=np.int16)[None, :]  # (1, 26)
    shifts_col = np.arange(A_LEN, dtype=np.int16)[:, None]  # (26, 1)

    best_score = 0
    top_entries: list[tuple[int, int, int, str, int, int]] = []

    o_sources = [
        ("STD", np.broadcast_to(STD_ARR[None, :], (m_cnt, A_LEN))),
        ("KRYPTOS", np.broadcast_to(KRY_ARR[None, :], (m_cnt, A_LEN))),
        ("SELF", l0_arr),
    ]

    for o_name, o_mat in o_sources:
        for sign in (1, -1):
            # Precompute out_map of shape (M, 26_shifts, 26_idx) -> (B, 26)
            if sign == 1:
                pos_map = (idx_grid + shifts_col) % 26  # (26_s, 26_idx)
            else:
                pos_map = (shifts_col - idx_grid) % 26  # (26_s, 26_idx)
            out_map = o_mat[:, pos_map].reshape(b_cnt, A_LEN)  # (B, 26)

            for r_idx in range(len(RULES)):
                inv_perm = INV_PERM_TABLES[r_idx]
                l_inv = init_inv.copy()
                matches = np.zeros(b_cnt, dtype=np.uint8)
                for i in range(MAX_CRIB_POS):
                    c_i = int(ct_arr[i])
                    idx = l_inv[:, c_i]
                    p_i = out_map[rows, idx]
                    if i in crib_map:
                        matches += (p_i == crib_map[i])
                    pos_p = l_inv[rows, p_i]
                    l_inv = inv_perm[pos_p[:, None], l_inv]

                m_best = int(matches.max())
                if m_best > best_score:
                    best_score = m_best
                if collect_top:
                    flat_idx = np.argsort(matches)[::-1][:10]
                    for fi in flat_idx:
                        m_idx = int(fi // A_LEN)
                        s_val = int(fi % A_LEN)
                        top_entries.append((int(matches[fi]), r_idx, m_idx, o_name, sign, s_val))

    return best_score, sorted(top_entries, key=lambda x: x[0], reverse=True)[:15]


def score_b2_periodic_batch(
    ct_batch: np.ndarray,
    l0_inv_arr: np.ndarray,
    periods: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, list[dict[str, Any]]] | None]:
    """Run Part B2 (CT-driven dynamic alphabet + periodic key shift) exact over ALL 26^p keys.

    Note: Over all 26^p keys, Vigenere (k = idx - p) and Variant Beaufort (k = p - idx)
    have the exact same maximum crib match count (keys are negations mod 26).
    Beaufort (k = idx + p) is distinct. We evaluate both Vig/Var and Beau!
    """
    k_cnt = ct_batch.shape[0]
    m_cnt = l0_inv_arr.shape[0]
    idx_crib = simulate_ct_trajectories(ct_batch, l0_inv_arr, steps=MAX_CRIB_POS)  # (K, 7, M, 24)

    tgt_std = STD_INV[CRIB_TARGETS][None, None, None, :]
    tgt_kry = KRY_INV[CRIB_TARGETS][None, None, None, :]
    tgt_self = l0_inv_arr[:, CRIB_TARGETS][None, None, :, :]

    targets = [("STD", tgt_std), ("KRYPTOS", tgt_kry), ("SELF", tgt_self)]

    # Precompute residue groupings for each period p
    period_groups: dict[int, list[tuple[int, np.ndarray]]] = {}
    for p in periods:
        groups = []
        for r in range(p):
            pos_indices = np.where((CRIB_POSITIONS % p) == r)[0]
            if len(pos_indices) > 0:
                groups.append((r, pos_indices))
        period_groups[p] = groups

    max_by_p: dict[int, np.ndarray] = {p: np.zeros(k_cnt, dtype=np.int32) for p in periods}
    top_by_p: dict[int, list[dict[str, Any]]] | None = {p: [] for p in periods} if k_cnt == 1 else None

    for o_name, tgt in targets:
        for mode in ("vig_var", "beau"):
            if mode == "vig_var":
                req_k = ((idx_crib.astype(np.int16) - tgt.astype(np.int16)) % 26).astype(np.uint8)
            else:
                req_k = ((idx_crib.astype(np.int16) + tgt.astype(np.int16)) % 26).astype(np.uint8)

            # req_k has shape (K, 7, M, 24)
            for p in periods:
                groups = period_groups[p]
                total_score = np.zeros((k_cnt, len(RULES), m_cnt), dtype=np.uint8)
                if k_cnt == 1:
                    best_keys = np.zeros((len(RULES), m_cnt, p), dtype=np.uint8)
                for r, pos_idx in groups:
                    sub = req_k[..., pos_idx]  # (K, 7, M, len(pos_idx))
                    if len(pos_idx) == 1:
                        total_score += 1
                        if k_cnt == 1:
                            best_keys[:, :, r] = sub[0, :, :, 0]
                    else:
                        cnt_r, val_r = max_mode_count_26(sub)
                        total_score += cnt_r
                        if k_cnt == 1:
                            best_keys[:, :, r] = val_r[0]

                batch_max = total_score.reshape(k_cnt, -1).max(axis=1)
                max_by_p[p] = np.maximum(max_by_p[p], batch_max)

                if k_cnt == 1 and top_by_p is not None:
                    sc0 = total_score[0]  # (7, M)
                    flat_idx = np.argsort(sc0.ravel())[::-1][:5]
                    for fi in flat_idx:
                        r_idx = int(fi // m_cnt)
                        m_idx = int(fi % m_cnt)
                        key_vec = [int(v) for v in best_keys[r_idx, m_idx]]
                        top_by_p[p].append({
                            "score": int(sc0[r_idx, m_idx]),
                            "rule_idx": r_idx,
                            "l0_idx": m_idx,
                            "out_name": o_name,
                            "mode": "vig" if mode == "vig_var" else "beau",
                            "key_shifts": key_vec,
                            "period": p,
                        })

    if top_by_p is not None:
        for p in periods:
            top_by_p[p] = sorted(top_by_p[p], key=lambda x: x["score"], reverse=True)[:5]

    return max_by_p, top_by_p


def score_b3_two_list_batch(
    ct_batch: np.ndarray,
    p0_inv_arr: np.ndarray,
    c0_inv_arr: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any] | None]:
    """Run Part B3 (2-list linked card substitution) exact scan using algebraic factorization.

    Step 1: L_ct depends ONLY on (ct, C0, rule) -> idx_c[0..73].
    Step 2: idx_p = (sign * (idx_c - s)) % 26 -> simulate T on idx_p -> t_crib[0..23].
    Step 3: Compare t_crib against P0_inv[CRIB_TARGETS] for all P0 simultaneously!
    """
    k_cnt = ct_batch.shape[0]
    mc = c0_inv_arr.shape[0]
    mp = p0_inv_arr.shape[0]
    p0_crib_targets = p0_inv_arr[:, CRIB_TARGETS]  # (Mp, 24)
    crib_map = {int(p): j for j, p in enumerate(CRIB_POSITIONS)}
    shifts = np.arange(A_LEN, dtype=np.int16)

    max_scores = np.zeros(k_cnt, dtype=np.int32)
    top_entries: list[tuple[int, int, int, int, int, int]] = []  # (score, r_idx, p0_idx, c0_idx, sign, shift)

    # Process per rule to keep memory compact and cache-hot
    b_ct = k_cnt * mc
    rows_ct = np.arange(b_ct)
    ct_exp = np.broadcast_to(ct_batch[:, None, :MAX_CRIB_POS], (k_cnt, mc, MAX_CRIB_POS)).reshape(b_ct, MAX_CRIB_POS)
    init_c_inv = np.broadcast_to(c0_inv_arr[None, :, :], (k_cnt, mc, A_LEN)).reshape(b_ct, A_LEN)

    b_pt = b_ct * A_LEN
    rows_pt = np.arange(b_pt)
    rows_pt_col = rows_pt[:, None]
    base_T = np.broadcast_to(np.arange(A_LEN, dtype=np.uint8)[None, :], (b_pt, A_LEN))

    for r_idx in range(len(RULES)):
        inv_perm = INV_PERM_TABLES[r_idx]
        perm = PERM_TABLES[r_idx]

        # Step 1: L_ct trajectories -> idx_c of shape (b_ct, MAX_CRIB_POS)
        l_inv = init_c_inv.copy()
        idx_c = np.empty((b_ct, MAX_CRIB_POS), dtype=np.uint8)
        for i in range(MAX_CRIB_POS):
            idx = l_inv[rows_ct, ct_exp[:, i]]
            idx_c[:, i] = idx
            l_inv = inv_perm[idx[:, None], l_inv]

        # Step 2: For each sign, simulate T across all 26 shifts
        idx_c_i16 = idx_c.astype(np.int16)
        for sign in (1, -1):
            if sign == 1:
                idx_p = ((idx_c_i16[:, None, :] - shifts[None, :, None]) % 26).astype(np.uint8)
            else:
                idx_p = ((shifts[None, :, None] - idx_c_i16[:, None, :]) % 26).astype(np.uint8)
            idx_p_flat = idx_p.reshape(b_pt, MAX_CRIB_POS)

            T = base_T.copy()
            t_crib = np.empty((b_pt, len(CRIB_POSITIONS)), dtype=np.uint8)
            for i in range(MAX_CRIB_POS):
                pos = idx_p_flat[:, i]
                if i in crib_map:
                    t_crib[:, crib_map[i]] = T[rows_pt, pos]
                T = T[rows_pt_col, perm[pos]]

            # Step 3: Compare against all P0_inv[CRIB_TARGETS]
            t_crib_4d = t_crib.reshape(k_cnt, mc, A_LEN, len(CRIB_POSITIONS))
            for ki in range(k_cnt):
                # (Mc, 26, 1, 24) == (1, 1, Mp, 24) -> (Mc, 26, Mp)
                matches = np.sum(
                    t_crib_4d[ki, :, :, None, :] == p0_crib_targets[None, None, :, :],
                    axis=-1,
                    dtype=np.uint8,
                )
                m_best = int(matches.max())
                if m_best > max_scores[ki]:
                    max_scores[ki] = m_best
                if k_cnt == 1:
                    flat_idx = np.argsort(matches.ravel())[::-1][:10]
                    for fi in flat_idx:
                        c0_idx = int(fi // (A_LEN * mp))
                        rem = int(fi % (A_LEN * mp))
                        s_val = int(rem // mp)
                        p0_idx = int(rem % mp)
                        top_entries.append((int(matches[c0_idx, s_val, p0_idx]), r_idx, p0_idx, c0_idx, sign, s_val))

    details = {"top_entries": sorted(top_entries, key=lambda x: x[0], reverse=True)[:15]} if k_cnt == 1 else None
    return max_scores, details


# ---------------------------------------------------------------------------
# Planted Synthetic Positive Tests
# ---------------------------------------------------------------------------


def build_synthetic_plaintext() -> str:
    """Build a 97-char English plaintext containing official K4 cribs at 21..33 and 63..73."""
    prefix = "BETWEENSUBTLESHADINGA"  # 21 chars (0..20)
    crib1 = "EASTNORTHEAST"           # 13 chars (21..33)
    middle = "THEILLUSIONOFINVISIBLETEXTAND"  # 29 chars (34..62)
    crib2 = "BERLINCLOCK"             # 11 chars (63..73)
    suffix = "ISREVEALEDUNDERGROUNDIN"  # 23 chars (74..96)
    pt = prefix + crib1 + middle + crib2 + suffix
    assert len(pt) == 97
    assert check_cribs(pt) == (24, 24)
    return pt


def run_synthetic_tests(
    all_120: list[tuple[str, str]],
    l0_arr_120: np.ndarray,
    l0_inv_120: np.ndarray,
    b3_16: list[tuple[str, str]],
    b3_inv_16: np.ndarray,
) -> dict[str, Any]:
    """Run planted synthetic positive tests across all 3 parts and assert 100% recovery."""
    pt = build_synthetic_plaintext()
    pt_ioc = index_of_coincidence(pt)
    assert pt_ioc > 0.055, f"Synthetic PT IoC too low: {pt_ioc}"

    name_to_120 = {name: i for i, (name, _) in enumerate(all_120)}
    name_to_16 = {name: i for i, (name, _) in enumerate(b3_16)}
    results: dict[str, Any] = {"plaintext_ioc": round(pt_ioc, 5), "cases": []}

    # --- Case 1: Part B1 CT-driven ---
    c1_l0_name = "KRYPTOS"
    c1_l0 = all_120[name_to_120[c1_l0_name]][1]
    c1_rule = "MTF"
    c1_ct = encrypt_b1_ct(pt, c1_l0, c1_rule, STD_ALPHABET, sign=1, shift=7)
    c1_ioc = index_of_coincidence(c1_ct)
    assert c1_ioc < 0.050, f"B1-CT ciphertext IoC not flattened: {c1_ioc}"
    assert decrypt_b1_ct(c1_ct, c1_l0, c1_rule, STD_ALPHABET, sign=1, shift=7) == pt
    c1_scores, c1_det = score_b1_ct_batch(text_to_arr(c1_ct)[None, :], l0_inv_120)
    assert int(c1_scores[0]) == 24, f"B1-CT scanner failed: {c1_scores[0]}"
    best1 = c1_det["top_entries"][0]
    rec1 = decrypt_b1_ct(
        c1_ct,
        all_120[best1[2]][1],
        RULES[best1[1]],
        STD_ALPHABET if best1[3] == "STD" else (KRYPTOS_ALPHABET if best1[3] == "KRYPTOS" else all_120[best1[2]][1]),
        best1[4],
        best1[5],
    )
    assert rec1 == pt, "B1-CT exact 97-char plaintext recovery failed"
    results["cases"].append({
        "name": "B1_CT_driven",
        "config": {"L0": c1_l0_name, "rule": c1_rule, "O": "STD", "sign": 1, "shift": 7},
        "ct_ioc": round(c1_ioc, 5),
        "detected_cribs": int(c1_scores[0]),
        "exact_97_recovered": True,
    })

    # --- Case 2: Part B1 PT-A (O = KRYPTOS) ---
    c2_l0_name = "PALIMPSEST"
    c2_l0 = all_120[name_to_120[c2_l0_name]][1]
    c2_rule = "CUT_AFTER"
    c2_ct = encrypt_b1_pta(pt, c2_l0, c2_rule, KRYPTOS_ALPHABET, sign=1, shift=11)
    c2_ioc = index_of_coincidence(c2_ct)
    assert c2_ioc < 0.050, f"B1-PTA ciphertext IoC not flattened: {c2_ioc}"
    assert decrypt_b1_pta(c2_ct, c2_l0, c2_rule, KRYPTOS_ALPHABET, sign=1, shift=11) == pt
    c2_scores, c2_det = score_b1_pta_fixed_O_batch(text_to_arr(c2_ct)[None, :], l0_inv_120)
    assert int(c2_scores[0]) == 24, f"B1-PTA scanner failed: {c2_scores[0]}"
    best2 = c2_det["top_entries"][0]
    rec2 = decrypt_b1_pta(
        c2_ct,
        all_120[best2[2]][1],
        RULES[best2[1]],
        STD_ALPHABET if best2[3] == "STD" else KRYPTOS_ALPHABET,
        best2[4],
        best2[5],
    )
    assert rec2 == pt, "B1-PTA exact 97-char plaintext recovery failed"
    results["cases"].append({
        "name": "B1_PT_A",
        "config": {"L0": c2_l0_name, "rule": c2_rule, "O": "KRYPTOS", "sign": 1, "shift": 11},
        "ct_ioc": round(c2_ioc, 5),
        "detected_cribs": int(c2_scores[0]),
        "exact_97_recovered": True,
    })

    # --- Case 3: Part B1 PT-B (L holds CT, updated by PT letter) ---
    c3_l0_name = "BERLINCLOCK"
    c3_l0 = all_120[name_to_120[c3_l0_name]][1]
    c3_rule = "MOVE_MID"
    c3_ct = encrypt_b1_ptb(pt, c3_l0, c3_rule, STD_ALPHABET, sign=-1, shift=5)
    c3_ioc = index_of_coincidence(c3_ct)
    assert c3_ioc < 0.050, f"B1-PTB ciphertext IoC not flattened: {c3_ioc}"
    assert decrypt_b1_ptb(c3_ct, c3_l0, c3_rule, STD_ALPHABET, sign=-1, shift=5) == pt
    c3_best, c3_top = score_b1_ptb_single(text_to_arr(c3_ct), l0_arr_120, l0_inv_120, collect_top=True)
    assert c3_best == 24, f"B1-PTB scanner failed: {c3_best}"
    best3 = c3_top[0]
    rec3 = decrypt_b1_ptb(
        c3_ct,
        all_120[best3[2]][1],
        RULES[best3[1]],
        STD_ALPHABET if best3[3] == "STD" else (KRYPTOS_ALPHABET if best3[3] == "KRYPTOS" else all_120[best3[2]][1]),
        best3[4],
        best3[5],
    )
    assert rec3 == pt, "B1-PTB exact 97-char plaintext recovery failed"
    results["cases"].append({
        "name": "B1_PT_B",
        "config": {"L0": c3_l0_name, "rule": c3_rule, "O": "STD", "sign": -1, "shift": 5},
        "ct_ioc": round(c3_ioc, 5),
        "detected_cribs": int(c3_best),
        "exact_97_recovered": True,
    })

    # --- Case 4: Part B2 (Dynamic CT-driven + Periodic Key p=8 "ABSCISSA") ---
    c4_l0_name = "KRYPTOS"
    c4_l0 = all_120[name_to_120[c4_l0_name]][1]
    c4_rule = "MTF"
    c4_key = [ord(c) - 65 for c in "ABSCISSA"]
    c4_ct = encrypt_b2_periodic(pt, c4_l0, c4_rule, STD_ALPHABET, "vig", c4_key)
    c4_ioc = index_of_coincidence(c4_ct)
    assert c4_ioc < 0.050, f"B2 ciphertext IoC not flattened: {c4_ioc}"
    assert decrypt_b2_periodic(c4_ct, c4_l0, c4_rule, STD_ALPHABET, "vig", c4_key) == pt
    c4_max, c4_top = score_b2_periodic_batch(text_to_arr(c4_ct)[None, :], l0_inv_120, periods=[8])
    assert int(c4_max[8][0]) == 24, f"B2 scanner failed: {c4_max[8][0]}"
    best4 = c4_top[8][0]
    assert best4["key_shifts"] == c4_key, f"B2 key mismatch: {best4['key_shifts']} vs {c4_key}"
    rec4 = decrypt_b2_periodic(
        c4_ct,
        all_120[best4["l0_idx"]][1],
        RULES[best4["rule_idx"]],
        STD_ALPHABET if best4["out_name"] == "STD" else (KRYPTOS_ALPHABET if best4["out_name"] == "KRYPTOS" else all_120[best4["l0_idx"]][1]),
        best4["mode"],
        best4["key_shifts"],
    )
    assert rec4 == pt, "B2 exact 97-char plaintext recovery failed"
    results["cases"].append({
        "name": "B2_Dynamic_Periodic",
        "config": {"L0": c4_l0_name, "rule": c4_rule, "O": "STD", "mode": "vig", "key": "ABSCISSA", "period": 8},
        "ct_ioc": round(c4_ioc, 5),
        "detected_cribs": int(c4_max[8][0]),
        "exact_key_recovered": True,
        "exact_97_recovered": True,
    })

    # --- Case 5: Part B3 (2-list linked card substitution) ---
    c5_p0_name, c5_c0_name = "STD", "KRYPTOS"
    c5_p0 = b3_16[name_to_16[c5_p0_name]][1]
    c5_c0 = b3_16[name_to_16[c5_c0_name]][1]
    c5_rule = "MTF"
    c5_ct = encrypt_b3_two_list(pt, c5_p0, c5_c0, c5_rule, sign=1, shift=3)
    c5_ioc = index_of_coincidence(c5_ct)
    assert c5_ioc < 0.050, f"B3 ciphertext IoC not flattened: {c5_ioc}"
    assert decrypt_b3_two_list(c5_ct, c5_p0, c5_c0, c5_rule, sign=1, shift=3) == pt
    c5_scores, c5_det = score_b3_two_list_batch(text_to_arr(c5_ct)[None, :], b3_inv_16, b3_inv_16)
    assert int(c5_scores[0]) == 24, f"B3 scanner failed: {c5_scores[0]}"
    best5 = c5_det["top_entries"][0]
    rec5 = decrypt_b3_two_list(
        c5_ct,
        b3_16[best5[2]][1],
        b3_16[best5[3]][1],
        RULES[best5[1]],
        best5[4],
        best5[5],
    )
    assert rec5 == pt, "B3 exact 97-char plaintext recovery failed"
    results["cases"].append({
        "name": "B3_TwoList_Linked",
        "config": {"P0": c5_p0_name, "C0": c5_c0_name, "rule": c5_rule, "sign": 1, "shift": 3},
        "ct_ioc": round(c5_ioc, 5),
        "detected_cribs": int(c5_scores[0]),
        "exact_97_recovered": True,
    })

    results["all_passed"] = True
    return results


# ---------------------------------------------------------------------------
# Statistics Helper
# ---------------------------------------------------------------------------


def summarize_control(k4_best: int, shuf_scores: np.ndarray) -> dict[str, Any]:
    arr = np.asarray(shuf_scores, dtype=np.float64)
    ge_count = int(np.sum(arr >= k4_best))
    p_val = (ge_count + 1) / (len(arr) + 1)
    return {
        "k4_best": int(k4_best),
        "n_shuffles": int(len(arr)),
        "shuffle_mean": round(float(np.mean(arr)), 4),
        "shuffle_std": round(float(np.std(arr)), 4),
        "shuffle_median": round(float(np.median(arr)), 2),
        "shuffle_p95": round(float(np.percentile(arr, 95)), 2),
        "shuffle_max": int(np.max(arr)),
        "shuffle_ge_k4": ge_count,
        "empirical_p_value": round(p_val, 5),
    }


# ---------------------------------------------------------------------------
# Main Experiment
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 72)
    print("Experiment B: 26-Card Dynamic Alphabet (MTF / Self-Organizing) on K4")
    print("=" * 72)

    all_120, core_24, b3_16 = build_alphabet_bank()
    l0_arr_120, l0_inv_120 = alphas_to_arrays(all_120)
    l0_arr_24, l0_inv_24 = alphas_to_arrays(core_24)
    b3_arr_16, b3_inv_16 = alphas_to_arrays(b3_16)

    print(f"Alphabet banks: B1/B2 full={len(all_120)}, B1/B2 core={len(core_24)}, B3={len(b3_16)} ({len(b3_16)**2} pairs)")

    # 1. Synthetic Positive Tests
    t0 = time.perf_counter()
    synth_res = run_synthetic_tests(all_120, l0_arr_120, l0_inv_120, b3_16, b3_inv_16)
    print(f"[Synthetic Positive Tests] ALL 5 PASSED in {time.perf_counter() - t0:.2f}s (PT IoC={synth_res['plaintext_ioc']})")
    for c in synth_res["cases"]:
        print(f"  - {c['name']}: CT IoC={c['ct_ioc']} -> detected {c['detected_cribs']}/24, exact 97-char recovered!")

    # Prepare K4 and 200 Shuffled Negative Controls
    k4_arr = text_to_arr(K4_CIPHERTEXT)
    rng = np.random.default_rng(RNG_SEED)
    shuf_batch = np.empty((N_SHUFFLES, N), dtype=np.uint8)
    for s_idx in range(N_SHUFFLES):
        shuf_batch[s_idx] = rng.permutation(k4_arr)

    # -----------------------------------------------------------------------
    # PART B1: 1-List Dynamic Alphabet (CT-driven, PT-A, PT-B)
    # -----------------------------------------------------------------------
    print("\n--- Part B1: 1-List Dynamic Alphabet ---")
    t_b1 = time.perf_counter()

    # B1a: CT-driven (all 120 L0 x 7 rules x 3 O x 2 sign x 26 s = 131,040 configs)
    b1_ct_k4_sc, b1_ct_k4_det = score_b1_ct_batch(k4_arr[None, :], l0_inv_120)
    b1_ct_shuf_sc, _ = score_b1_ct_batch(shuf_batch, l0_inv_120)
    b1_ct_ctrl = summarize_control(int(b1_ct_k4_sc[0]), b1_ct_shuf_sc)

    b1_ct_top = []
    for sc, r_idx, m_idx, o_name, sign, shift in b1_ct_k4_det["top_entries"][:10]:
        l0_name, l0_str = all_120[m_idx]
        o_str = STD_ALPHABET if o_name == "STD" else (KRYPTOS_ALPHABET if o_name == "KRYPTOS" else l0_str)
        pt = decrypt_b1_ct(K4_CIPHERTEXT, l0_str, RULES[r_idx], o_str, sign, shift)
        info = score_plaintext_details(pt)
        assert info["crib_matches"] == sc
        info.update({"L0": l0_name, "rule": RULES[r_idx], "O": o_name, "sign": sign, "shift": shift})
        b1_ct_top.append(info)

    print(
        f"  [B1-CT] configs={len(all_120)*7*3*2*26:,} | K4 best={b1_ct_ctrl['k4_best']}/24 | "
        f"200-shuf mean={b1_ct_ctrl['shuffle_mean']}±{b1_ct_ctrl['shuffle_std']} max={b1_ct_ctrl['shuffle_max']} "
        f"p={b1_ct_ctrl['empirical_p_value']}"
    )

    # B1b: PT-A (O in {STD, KRYPTOS}: 120 L0 x 7 x 2 x 2 x 26 = 87,360; O=SELF: 120 x 7 x 1 x 2 x 26 = 43,680)
    b1_pta_fix_k4_sc, b1_pta_fix_k4_det = score_b1_pta_fixed_O_batch(k4_arr[None, :], l0_inv_120)
    b1_pta_fix_shuf_sc, _ = score_b1_pta_fixed_O_batch(shuf_batch, l0_inv_120)
    b1_pta_fix_ctrl = summarize_control(int(b1_pta_fix_k4_sc[0]), b1_pta_fix_shuf_sc)

    # PT-A O=SELF: full 120 on K4 + 24 core on K4 & 200 shuffles (exact apples-to-apples)
    b1_pta_self_k4_120, b1_pta_self_top_120 = score_b1_pta_self_O_single(k4_arr, l0_inv_120, collect_top=True)
    b1_pta_self_k4_24, _ = score_b1_pta_self_O_single(k4_arr, l0_inv_24, collect_top=False)
    b1_pta_self_shuf_24 = np.array(
        [score_b1_pta_self_O_single(shuf_batch[i], l0_inv_24, collect_top=False)[0] for i in range(N_SHUFFLES)],
        dtype=np.int32,
    )
    b1_pta_self_ctrl_24 = summarize_control(b1_pta_self_k4_24, b1_pta_self_shuf_24)

    b1_pta_all_entries = sorted(
        b1_pta_fix_k4_det["top_entries"] + b1_pta_self_top_120,
        key=lambda x: x[0],
        reverse=True,
    )[:10]
    b1_pta_top = []
    for sc, r_idx, m_idx, o_name, sign, shift in b1_pta_all_entries:
        l0_name, l0_str = all_120[m_idx]
        o_str = STD_ALPHABET if o_name == "STD" else (KRYPTOS_ALPHABET if o_name == "KRYPTOS" else l0_str)
        pt = decrypt_b1_pta(K4_CIPHERTEXT, l0_str, RULES[r_idx], o_str, sign, shift)
        info = score_plaintext_details(pt)
        assert info["crib_matches"] == sc
        info.update({"L0": l0_name, "rule": RULES[r_idx], "O": o_name, "sign": sign, "shift": shift})
        b1_pta_top.append(info)

    print(
        f"  [B1-PTA fixed O] configs={len(all_120)*7*2*2*26:,} | K4 best={b1_pta_fix_ctrl['k4_best']}/24 | "
        f"200-shuf mean={b1_pta_fix_ctrl['shuffle_mean']}±{b1_pta_fix_ctrl['shuffle_std']} max={b1_pta_fix_ctrl['shuffle_max']} "
        f"p={b1_pta_fix_ctrl['empirical_p_value']}"
    )
    print(
        f"  [B1-PTA self O]  K4 full-120={b1_pta_self_k4_120}/24 | core-24 K4={b1_pta_self_k4_24}/24 | "
        f"200-shuf(core-24) mean={b1_pta_self_ctrl_24['shuffle_mean']} max={b1_pta_self_ctrl_24['shuffle_max']} "
        f"p={b1_pta_self_ctrl_24['empirical_p_value']}"
    )

    # B1c: PT-B (L holds CT, updated by decrypted PT letter): full 120 on K4, plus exact 200-shuffle on core-24
    b1_ptb_k4_120, b1_ptb_top_120 = score_b1_ptb_single(k4_arr, l0_arr_120, l0_inv_120, collect_top=True)
    b1_ptb_k4_24, _ = score_b1_ptb_single(k4_arr, l0_arr_24, l0_inv_24, collect_top=False)
    b1_ptb_shuf_24 = np.array(
        [score_b1_ptb_single(shuf_batch[i], l0_arr_24, l0_inv_24, collect_top=False)[0] for i in range(N_SHUFFLES)],
        dtype=np.int32,
    )
    b1_ptb_ctrl_24 = summarize_control(b1_ptb_k4_24, b1_ptb_shuf_24)

    b1_ptb_top = []
    for sc, r_idx, m_idx, o_name, sign, shift in b1_ptb_top_120[:10]:
        l0_name, l0_str = all_120[m_idx]
        o_str = STD_ALPHABET if o_name == "STD" else (KRYPTOS_ALPHABET if o_name == "KRYPTOS" else l0_str)
        pt = decrypt_b1_ptb(K4_CIPHERTEXT, l0_str, RULES[r_idx], o_str, sign, shift)
        info = score_plaintext_details(pt)
        assert info["crib_matches"] == sc
        info.update({"L0": l0_name, "rule": RULES[r_idx], "O": o_name, "sign": sign, "shift": shift})
        b1_ptb_top.append(info)

    print(
        f"  [B1-PTB] K4 full-120 ({len(all_120)*7*3*2*26:,} configs)={b1_ptb_k4_120}/24 | "
        f"core-24 ({len(core_24)*7*3*2*26:,}) K4={b1_ptb_k4_24}/24 | "
        f"200-shuf(core-24) mean={b1_ptb_ctrl_24['shuffle_mean']} max={b1_ptb_ctrl_24['shuffle_max']} "
        f"p={b1_ptb_ctrl_24['empirical_p_value']}"
    )
    b1_elapsed = time.perf_counter() - t_b1
    print(f"  Part B1 done in {b1_elapsed:.2f}s")

    # -----------------------------------------------------------------------
    # PART B2: Dynamic Alphabet + Periodic Key Shift (p = 1..16, all 26^p keys)
    # -----------------------------------------------------------------------
    print("\n--- Part B2: Dynamic Alphabet + Periodic Key Shift (p=1..16) ---")
    t_b2 = time.perf_counter()
    periods = list(range(1, 17))

    # Run on ALL 120 alphabets (superset of STD/KRYPTOS/10 keywords) AND 200 shuffles!
    b2_k4_max, b2_k4_top = score_b2_periodic_batch(k4_arr[None, :], l0_inv_120, periods=periods)
    b2_shuf_max, _ = score_b2_periodic_batch(shuf_batch, l0_inv_120, periods=periods)

    # Also compute exact stats on the 12 core alphabets (STD, KRYPTOS, 10 keywords — non-reversed)
    core_12_idx = [i for i in range(0, len(core_24), 2)]
    l0_inv_12 = l0_inv_24[core_12_idx]
    b2_k4_max_12, _ = score_b2_periodic_batch(k4_arr[None, :], l0_inv_12, periods=periods)
    b2_shuf_max_12, _ = score_b2_periodic_batch(shuf_batch, l0_inv_12, periods=periods)

    b2_period_summary = {}
    for p in periods:
        ctrl_120 = summarize_control(int(b2_k4_max[p][0]), b2_shuf_max[p])
        ctrl_12 = summarize_control(int(b2_k4_max_12[p][0]), b2_shuf_max_12[p])
        # Unique occupied residue classes for cribs at period p
        occ = len(set(int(pos % p) for pos in CRIB_POSITIONS))
        top_cand = b2_k4_top[p][0]
        l0_name, l0_str = all_120[top_cand["l0_idx"]]
        o_name = top_cand["out_name"]
        o_str = STD_ALPHABET if o_name == "STD" else (KRYPTOS_ALPHABET if o_name == "KRYPTOS" else l0_str)
        pt = decrypt_b2_periodic(
            K4_CIPHERTEXT, l0_str, RULES[top_cand["rule_idx"]], o_str, top_cand["mode"], top_cand["key_shifts"]
        )
        pt_info = score_plaintext_details(pt)
        assert pt_info["crib_matches"] == top_cand["score"]
        b2_period_summary[str(p)] = {
            "period": p,
            "occupied_residues": occ,
            "independent_constraints": 24 - occ,
            "full_120_control": ctrl_120,
            "core_12_control": ctrl_12,
            "best_candidate": {
                "L0": l0_name,
                "rule": RULES[top_cand["rule_idx"]],
                "O": o_name,
                "mode": top_cand["mode"],
                "key_str": "".join(chr(v + 65) for v in top_cand["key_shifts"]),
                **pt_info,
            },
        }
        print(
            f"  p={p:2d} (dof={24-occ:2d}): K4(120)={ctrl_120['k4_best']:2d}/24 "
            f"[shuf={ctrl_120['shuffle_mean']:5.2f} max={ctrl_120['shuffle_max']:2d} p={ctrl_120['empirical_p_value']:.4f}] | "
            f"K4(12)={ctrl_12['k4_best']:2d}/24 [p={ctrl_12['empirical_p_value']:.4f}] | "
            f"ncIoC={pt_info['non_crib_ioc']:.4f} bg={pt_info['bigram_hits']}"
        )
    b2_elapsed = time.perf_counter() - t_b2
    print(f"  Part B2 done in {b2_elapsed:.2f}s")

    # -----------------------------------------------------------------------
    # PART B3: 2-List Linked Card Substitution (16x16=256 pairs x 7 x 2 x 26 = 93,184)
    # -----------------------------------------------------------------------
    print("\n--- Part B3: 2-List Linked Card Substitution ---")
    t_b3 = time.perf_counter()

    b3_k4_sc, b3_k4_det = score_b3_two_list_batch(k4_arr[None, :], b3_inv_16, b3_inv_16)
    b3_shuf_sc, _ = score_b3_two_list_batch(shuf_batch, b3_inv_16, b3_inv_16)
    b3_ctrl = summarize_control(int(b3_k4_sc[0]), b3_shuf_sc)

    b3_top = []
    for sc, r_idx, p0_idx, c0_idx, sign, shift in b3_k4_det["top_entries"][:10]:
        p0_name, p0_str = b3_16[p0_idx]
        c0_name, c0_str = b3_16[c0_idx]
        pt = decrypt_b3_two_list(K4_CIPHERTEXT, p0_str, c0_str, RULES[r_idx], sign, shift)
        info = score_plaintext_details(pt)
        assert info["crib_matches"] == sc
        info.update({
            "P0": p0_name,
            "C0": c0_name,
            "rule": RULES[r_idx],
            "sign": sign,
            "shift": shift,
        })
        b3_top.append(info)

    b3_elapsed = time.perf_counter() - t_b3
    print(
        f"  [B3] configs={len(b3_16)**2 * 7 * 2 * 26:,} | K4 best={b3_ctrl['k4_best']}/24 | "
        f"200-shuf mean={b3_ctrl['shuffle_mean']}±{b3_ctrl['shuffle_std']} max={b3_ctrl['shuffle_max']} "
        f"p={b3_ctrl['empirical_p_value']} ({b3_elapsed:.2f}s)"
    )

    total_elapsed = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print(f"ALL PARTS COMPLETED in {total_elapsed:.2f}s")
    print("=" * 72)

    # Save JSON results
    out_path = Path(__file__).resolve().parent / "exp_b_results.json"
    payload = {
        "experiment": "exp_b_mtf_dynamic_alphabet",
        "elapsed_seconds": round(total_elapsed, 2),
        "rng_seed": RNG_SEED,
        "n_shuffles": N_SHUFFLES,
        "rules": RULES,
        "alphabet_counts": {
            "full_120": len(all_120),
            "core_24": len(core_24),
            "core_12": len(core_12_idx),
            "b3_16": len(b3_16),
            "b3_pairs": len(b3_16) ** 2,
        },
        "synthetic_positive_tests": synth_res,
        "part_b1": {
            "elapsed_seconds": round(b1_elapsed, 2),
            "total_k4_configs_evaluated": len(all_120) * 7 * 3 * 2 * 26 * 3,
            "ct_driven": {
                "configs": len(all_120) * 7 * 3 * 2 * 26,
                "control": b1_ct_ctrl,
                "top10": b1_ct_top,
            },
            "pt_a": {
                "configs_fixed_O": len(all_120) * 7 * 2 * 2 * 26,
                "control_fixed_O": b1_pta_fix_ctrl,
                "configs_self_O_k4": len(all_120) * 7 * 1 * 2 * 26,
                "k4_best_self_O_120": int(b1_pta_self_k4_120),
                "control_self_O_core24": b1_pta_self_ctrl_24,
                "top10": b1_pta_top,
            },
            "pt_b": {
                "configs_k4_120": len(all_120) * 7 * 3 * 2 * 26,
                "k4_best_120": int(b1_ptb_k4_120),
                "configs_core24": len(core_24) * 7 * 3 * 2 * 26,
                "control_core24": b1_ptb_ctrl_24,
                "top10": b1_ptb_top,
            },
        },
        "part_b2": {
            "elapsed_seconds": round(b2_elapsed, 2),
            "base_trajectories_full120": len(all_120) * 7 * 3 * 3,
            "base_trajectories_core12": len(core_12_idx) * 7 * 3 * 3,
            "periods": b2_period_summary,
        },
        "part_b3": {
            "elapsed_seconds": round(b3_elapsed, 2),
            "configs": (len(b3_16) ** 2) * 7 * 2 * 26,
            "control": b3_ctrl,
            "top10": b3_top,
        },
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
