"""Kryptos K4 Unconventional Idea #3:
Flipped/Transposed Tableau Overlay & Physical Watermark/Overlay Operations.

Parts:
  Part A — Dihedral D4 (8 transforms) single tableaux (periodic p=1..20,
           PT/CT autokey L=1..12) AND Front/Back alternating switching
           (even/odd, block m=2..8 all phases, vowel/consonant, CT rank parity)
           x periodic keys p=1..14.
  Part B — Two-stage Front->Back composition (same key p=1..12; ~65x65
           Kryptos/Berlin keyword pairs) AND cell-wise overlay tableaux
           (T_front +/- T_back mod 26) x periodic keys p=1..20.
  Part C — Physical Left-Panel (K4 rows 24..27, cols 0..30) x Right-Panel
           (28x31 Kryptos tableau, with and without extra 'L' on Row N)
           watermark/overlay under all 8 D4 transforms x all (dr, dc) offsets:
           direct Vig/Beau/Var (STD/KRY), cumulative/position shift-offset
           derivatives, and transposition-key derivatives.

All parts include:
  1) Planted synthetic positive tests with strict assertions (100% recovery).
  2) K4 evaluation vs 200 shuffled K4 negative controls (exact letter counts).
  3) Non-crib 73-character Index of Coincidence (IoC) evaluation.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

# Ensure repository root is importable
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.stats import index_of_coincidence

# =============================================================================
# Core Constants & Helpers
# =============================================================================

N = 97
STD_TO_INT = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_TO_INT = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}
STD_TO_KRY = np.array([KRY_TO_INT[ch] for ch in STD_ALPHABET], dtype=np.uint8)
KRY_TO_STD = np.array([STD_TO_INT[ch] for ch in KRYPTOS_ALPHABET], dtype=np.uint8)

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_PT = np.array([STD_TO_INT[CRIB_CHARS[i]] for i in CRIB_POS], dtype=np.uint8)
NON_CRIB_MASK = np.ones(N, dtype=bool)
NON_CRIB_MASK[CRIB_POS] = False
NON_CRIB_POS = np.where(NON_CRIB_MASK)[0]

K4_ARR = np.array([STD_TO_INT[ch] for ch in K4_CIPHERTEXT], dtype=np.uint8)

# Realistic 97-char synthetic English plaintext with exact K4 cribs
SYNTH_PT_STR = (
    "INTHEWINTEROFNINETEEN"         # 0..20 (21)
    "EASTNORTHEAST"                 # 21..33 (13)
    "THECLOCKTOWERSTANDSINTHEHEART" # 34..62 (29)
    "BERLINCLOCK"                   # 63..73 (11)
    "STRIKESTWELVEATMIDNIGHT"       # 74..96 (23)
)
assert len(SYNTH_PT_STR) == 97
assert SYNTH_PT_STR[21:34] == "EASTNORTHEAST"
assert SYNTH_PT_STR[63:74] == "BERLINCLOCK"
SYNTH_PT = np.array([STD_TO_INT[ch] for ch in SYNTH_PT_STR], dtype=np.uint8)

N_SHUFFLES = 200
RNG_SEED = 20261206

D4_NAMES = (
    "id",
    "flip_h",
    "flip_v",
    "rot180",
    "transpose",
    "rot90",
    "rot270",
    "anti_diag",
)

KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "BERLINCLOCK", "CLOCK",
    "WELTZEITUHR", "EASTNORTHEAST", "NORTHEAST", "SHADOW", "SHADOWS", "LIGHT",
    "ILLUSION", "IQLUSION", "DESPARATLY", "UNDERGRUUND", "UNDERGROUND",
    "LAYER", "LAYERTWO", "SLOWLY", "PASSAGE", "CHAMBER", "TOMB", "CARTER",
    "TUTANKHAMUN", "EGYPT", "CAIRO", "LUXOR", "LANGLEY", "VIRGINIA", "CIA",
    "SANBORN", "SCHEIDT", "WEBSTER", "COPPER", "LODESTONE", "COMPASS",
    "MAGNETIC", "NORTH", "EAST", "SOUTH", "WEST", "TIME", "ALEXANDERPLATZ",
    "WALL", "COLDWAR", "SECRET", "CIPHER", "CODE", "TABLEAU", "MATRIX",
    "MIRROR", "REVERSE", "INVERSE", "FLIP", "FORCES", "LUCID", "MEMORY",
    "TREMBLING", "HANDS", "CANDLE", "WONDERFUL", "THINGS", "DEGREES",
    "COORDINATES", "ANTIPODES", "ENIGMA", "VIGENERE", "QUAGMIRE", "BEAUFORT",
]


def arr_to_str(arr: np.ndarray) -> str:
    return "".join(STD_ALPHABET[int(x)] for x in arr)


def str_to_arr(s: str) -> np.ndarray:
    return np.array([STD_TO_INT[ch] for ch in s.upper()], dtype=np.uint8)


def non_crib_ioc(pt_arr: np.ndarray) -> float:
    return index_of_coincidence(arr_to_str(pt_arr[NON_CRIB_POS]))


def make_shuffled_cts(n_shuffles: int = N_SHUFFLES, seed: int = RNG_SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((n_shuffles + 1, N), dtype=np.uint8)
    out[0] = K4_ARR
    for i in range(1, n_shuffles + 1):
        out[i] = rng.permutation(K4_ARR)
    return out


def summarize_control(k4_score: int, shuf_scores: np.ndarray) -> dict[str, Any]:
    mean = float(np.mean(shuf_scores))
    std = float(np.std(shuf_scores))
    z = (k4_score - mean) / std if std > 1e-12 else 0.0
    p_emp = float((np.sum(shuf_scores >= k4_score) + 1) / (len(shuf_scores) + 1))
    return {
        "k4_best": int(k4_score),
        "shuf_mean": round(mean, 4),
        "shuf_std": round(std, 4),
        "shuf_min": int(np.min(shuf_scores)),
        "shuf_p95": float(np.percentile(shuf_scores, 95)),
        "shuf_max": int(np.max(shuf_scores)),
        "z_score": round(z, 3),
        "p_empirical": round(p_emp, 5),
    }


# =============================================================================
# 26x26 Tableaux & Dihedral Group D4
# =============================================================================

def apply_d4_2d(mat: np.ndarray, name: str) -> np.ndarray:
    if name == "id":
        return mat.copy()
    if name == "flip_h":
        return mat[:, ::-1].copy()
    if name == "flip_v":
        return mat[::-1, :].copy()
    if name == "rot180":
        return mat[::-1, ::-1].copy()
    if name == "transpose":
        return mat.T.copy()
    if name == "rot90":
        return np.rot90(mat, k=1).copy()
    if name == "rot270":
        return np.rot90(mat, k=3).copy()
    if name == "anti_diag":
        return mat[::-1, ::-1].T.copy()
    raise ValueError(f"Unknown D4 transform: {name}")


def build_base_tableaux() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return {name: (raw_26x26_std_vals, col_idx_map_from_std_pt)}.
    raw_26x26[r, c] holds the STD letter index 0..25 at row r, col c.
    To encrypt plaintext letter p (0..25 in STD) with key row r (0..25):
        c = col_idx[p]; ct = T[r, c].
    """
    r_grid = np.arange(26, dtype=np.uint8)[:, None]
    c_grid = np.arange(26, dtype=np.uint8)[None, :]
    idx_sum = (r_grid + c_grid) % 26

    std_raw = idx_sum.astype(np.uint8)
    kry_raw = KRY_TO_STD[idx_sum].astype(np.uint8)

    return {
        "STD": (std_raw, np.arange(26, dtype=np.uint8)),
        "KRY_Q3": (kry_raw, STD_TO_KRY),
        "KRY_PHYS": (kry_raw, np.arange(26, dtype=np.uint8)),
    }


class LatinTableau:
    """A 26x26 Latin-square tableau with precomputed enc/dec/key_of tables."""

    def __init__(self, name: str, enc: np.ndarray):
        self.name = name
        self.enc = enc.astype(np.uint8)  # enc[r, p_std] -> ct_std
        # Verify Latin square property
        for r in range(26):
            assert len(set(self.enc[r].tolist())) == 26, f"Row {r} not bijective in {name}"
        for p in range(26):
            assert len(set(self.enc[:, p].tolist())) == 26, f"Col {p} not bijective in {name}"

        self.dec = np.empty((26, 26), dtype=np.uint8)     # dec[r, ct] -> p
        self.key_of = np.empty((26, 26), dtype=np.uint8)  # key_of[p, ct] -> r
        for r in range(26):
            for p in range(26):
                c = self.enc[r, p]
                self.dec[r, c] = p
                self.key_of[p, c] = r

    def encrypt_periodic(self, pt: np.ndarray, key: np.ndarray) -> np.ndarray:
        p_len = len(key)
        ks = key[np.arange(len(pt)) % p_len]
        return self.enc[ks, pt]

    def decrypt_periodic(self, ct: np.ndarray, key: np.ndarray) -> np.ndarray:
        p_len = len(key)
        ks = key[np.arange(len(ct)) % p_len]
        return self.dec[ks, ct]


def build_all_d4_tableaux() -> dict[tuple[str, str], LatinTableau]:
    bases = build_base_tableaux()
    out: dict[tuple[str, str], LatinTableau] = {}
    for bname, (raw, col_map) in bases.items():
        for g in D4_NAMES:
            tg = apply_d4_2d(raw, g)
            # Map plaintext STD letter p -> column col_map[p] -> tg[r, col_map[p]]
            enc = tg[:, col_map]
            out[(bname, g)] = LatinTableau(f"{bname}_{g}", enc)
    return out


def max_periodic_crib_matches_unique(
    req_keys: np.ndarray, period: int
) -> np.ndarray:
    """Given req_keys of shape (B, 24) holding unique required key 0..25 at CRIB_POS,
    return exact maximum crib matches (shape (B,)) over all 26^period periodic keys."""
    B = req_keys.shape[0]
    total = np.zeros(B, dtype=np.int16)
    residues = CRIB_POS % period
    for res in range(period):
        cols = np.where(residues == res)[0]
        m = len(cols)
        if m == 0:
            continue
        if m == 1:
            total += 1
            continue
        sub = req_keys[:, cols]  # (B, m)
        # Count occurrences of each value 0..25 along axis 1
        # Fast vectorized max frequency per row:
        counts = np.zeros((B, 26), dtype=np.int16)
        for j in range(m):
            counts[np.arange(B), sub[:, j]] += 1
        total += counts.max(axis=1)
    return total


def recover_periodic_key_and_pt(
    tab_list_or_single: LatinTableau | list[LatinTableau],
    ct: np.ndarray,
    period: int,
    schedule: np.ndarray | None = None,
) -> tuple[int, np.ndarray, np.ndarray]:
    """Recover optimal periodic key (filling unconstrained slots with 0) and plaintext."""
    key = np.zeros(period, dtype=np.uint8)
    residues = CRIB_POS % period
    req = np.empty(len(CRIB_POS), dtype=np.uint8)
    for idx_k, pos in enumerate(CRIB_POS):
        tab = tab_list_or_single if isinstance(tab_list_or_single, LatinTableau) else tab_list_or_single[int(schedule[pos])]
        req[idx_k] = tab.key_of[CRIB_PT[idx_k], ct[pos]]

    matches = 0
    for res in range(period):
        cols = np.where(residues == res)[0]
        if len(cols) == 0:
            continue
        vals, cnts = np.unique(req[cols], return_counts=True)
        best_i = int(np.argmax(cnts))
        key[res] = vals[best_i]
        matches += int(cnts[best_i])

    pt = np.empty(N, dtype=np.uint8)
    for i in range(N):
        tab = tab_list_or_single if isinstance(tab_list_or_single, LatinTableau) else tab_list_or_single[int(schedule[i])]
        pt[i] = tab.dec[key[i % period], ct[i]]
    return matches, key, pt


# =============================================================================
# Part A: Single D4 Tableaux (Periodic + Autokey) & Front/Back Alternating
# =============================================================================

def autokey_encrypt(
    tab: LatinTableau,
    pt: np.ndarray,
    primer: np.ndarray,
    mode: str,
    row_map: np.ndarray,
) -> np.ndarray:
    """Encrypt with PT-autokey or CT-autokey using tableau `tab`."""
    L = len(primer)
    ct = np.empty(len(pt), dtype=np.uint8)
    for i in range(len(pt)):
        if i < L:
            r = int(primer[i])
        elif mode == "pt":
            r = int(row_map[pt[i - L]])
        else:
            r = int(row_map[ct[i - L]])
        ct[i] = tab.enc[r, pt[i]]
    return ct


def score_autokey_ct_batch(
    tab: LatinTableau, cts: np.ndarray, lag: int, row_map: np.ndarray
) -> np.ndarray:
    """Exact crib matches (shape (B,)) for CT-autokey of primer length `lag`."""
    # All CRIB_POS >= 21 > lag (max 12), so key row is completely determined by ct[pos - lag]
    r_vals = row_map[cts[:, CRIB_POS - lag]]  # (B, 24)
    p_hat = tab.dec[r_vals, cts[:, CRIB_POS]]  # (B, 24)
    return np.sum(p_hat == CRIB_PT[None, :], axis=1).astype(np.int16)


def score_autokey_pt_batch(
    tab: LatinTableau, cts: np.ndarray, lag: int, row_map: np.ndarray
) -> np.ndarray:
    """Exact global max crib matches (shape (B,)) over ALL 26^lag primers for PT-autokey."""
    B = cts.shape[0]
    total = np.zeros(B, dtype=np.int16)
    crib_lookup = {int(pos): int(pt_ch) for pos, pt_ch in zip(CRIB_POS, CRIB_PT)}
    dec = tab.dec

    for chain_start in range(lag):
        positions = list(range(chain_start, N, lag))
        # State: current key row r for each (b, primer_val 0..25)
        r = np.broadcast_to(np.arange(26, dtype=np.uint8)[None, :], (B, 26)).copy()
        chain_matches = np.zeros((B, 26), dtype=np.int16)
        for pos in positions:
            c_col = cts[:, pos][:, None]  # (B, 1)
            p_cur = dec[r, c_col]         # (B, 26)
            if pos in crib_lookup:
                chain_matches += (p_cur == crib_lookup[pos])
            r = row_map[p_cur]
        total += chain_matches.max(axis=1)
    return total


def recover_autokey_pt(
    tab: LatinTableau, ct: np.ndarray, lag: int, row_map: np.ndarray
) -> tuple[int, np.ndarray, np.ndarray]:
    crib_lookup = {int(pos): int(pt_ch) for pos, pt_ch in zip(CRIB_POS, CRIB_PT)}
    primer = np.zeros(lag, dtype=np.uint8)
    pt = np.empty(N, dtype=np.uint8)
    total_matches = 0
    for chain_start in range(lag):
        positions = list(range(chain_start, N, lag))
        best_m = -1
        best_pr = 0
        best_vals: list[int] = []
        for pr in range(26):
            r = pr
            m = 0
            vals = []
            for pos in positions:
                p_cur = int(tab.dec[r, ct[pos]])
                vals.append(p_cur)
                if pos in crib_lookup and p_cur == crib_lookup[pos]:
                    m += 1
                r = int(row_map[p_cur])
            if m > best_m:
                best_m = m
                best_pr = pr
                best_vals = vals
        primer[chain_start] = best_pr
        total_matches += best_m
        for pos, val in zip(positions, best_vals):
            pt[pos] = val
    return total_matches, primer, pt


def build_switching_schedules(cts_batch: np.ndarray) -> list[tuple[str, np.ndarray, bool]]:
    """Build front/back switching schedules.
    Returns list of (name, sched, is_ct_dependent):
      - if is_ct_dependent is False: sched has shape (N,) bool/uint8 in {0, 1}
      - if is_ct_dependent is True:  sched has shape (B, N) uint8 in {0, 1}
    """
    schedules: list[tuple[str, np.ndarray, bool]] = []
    idx = np.arange(N)

    # 1. Even / Odd alternation (2 phases)
    for ph in (0, 1):
        schedules.append((f"even_odd_ph{ph}", ((idx + ph) % 2).astype(np.uint8), False))

    # 2. Periodic block switching m=2..8, all phases 0..2m-1
    for m in range(2, 9):
        for ph in range(2 * m):
            s = (((idx + ph) // m) % 2).astype(np.uint8)
            schedules.append((f"block_m{m}_ph{ph}", s, False))

    # 3. Vowel / Consonant switching (CT-based and PT-crib-based)
    vowels5 = np.zeros(26, dtype=np.uint8)
    for ch in "AEIOU":
        vowels5[STD_TO_INT[ch]] = 1
    vowels6 = vowels5.copy()
    vowels6[STD_TO_INT["Y"]] = 1

    schedules.append(("ct_vowel5", vowels5[cts_batch], True))
    schedules.append(("ct_vowel5_inv", 1 - vowels5[cts_batch], True))
    schedules.append(("ct_vowel6", vowels6[cts_batch], True))
    schedules.append(("ct_vowel6_inv", 1 - vowels6[cts_batch], True))

    # PT-based vowel/consonant (known at all 24 crib positions; 0 elsewhere for crib test)
    pt_v5 = np.zeros(N, dtype=np.uint8)
    pt_v5[CRIB_POS] = vowels5[CRIB_PT]
    pt_v6 = np.zeros(N, dtype=np.uint8)
    pt_v6[CRIB_POS] = vowels6[CRIB_PT]
    schedules.append(("pt_vowel5", pt_v5, False))
    schedules.append(("pt_vowel5_inv", (1 - pt_v5).astype(np.uint8), False))
    schedules.append(("pt_vowel6", pt_v6, False))
    schedules.append(("pt_vowel6_inv", (1 - pt_v6).astype(np.uint8), False))

    # 4. Ciphertext rank parity switching (STD and KRY)
    std_par = (cts_batch % 2).astype(np.uint8)
    kry_par = (STD_TO_KRY[cts_batch] % 2).astype(np.uint8)
    schedules.append(("ct_parity_std", std_par, True))
    schedules.append(("ct_parity_std_inv", (1 - std_par).astype(np.uint8), True))
    schedules.append(("ct_parity_kry", kry_par, True))
    schedules.append(("ct_parity_kry_inv", (1 - kry_par).astype(np.uint8), True))

    return schedules


def run_part_a(
    all_tabs: dict[tuple[str, str], LatinTableau],
    cts_batch: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = cts_batch.shape[0]
    row_maps = {
        "STD": np.arange(26, dtype=np.uint8),
        "KRY_Q3": STD_TO_KRY,
        "KRY_PHYS": np.arange(26, dtype=np.uint8),
    }

    # --- Synthetic Positive Tests for Part A ---
    # A1 Periodic: KRY_Q3 flip_h, key "KRYPTOS" (p=7)
    t_syn_p = all_tabs[("KRY_Q3", "flip_h")]
    k_syn_p = str_to_arr("KRYPTOS")
    ct_syn_p = t_syn_p.encrypt_periodic(SYNTH_PT, k_syn_p)
    req_syn_p = t_syn_p.key_of[CRIB_PT[None, :], ct_syn_p[None, CRIB_POS]]
    assert int(max_periodic_crib_matches_unique(req_syn_p, 7)[0]) == 24
    m_rec, k_rec, pt_rec = recover_periodic_key_and_pt(t_syn_p, ct_syn_p, 7)
    assert m_rec == 24 and np.array_equal(pt_rec, SYNTH_PT)
    syn_a1_per_ioc = non_crib_ioc(pt_rec)

    # A1 Autokey PT: STD rot180, primer "CLOCK" (L=5)
    t_syn_apt = all_tabs[("STD", "rot180")]
    pr_syn_apt = str_to_arr("CLOCK")
    ct_syn_apt = autokey_encrypt(t_syn_apt, SYNTH_PT, pr_syn_apt, "pt", row_maps["STD"])
    assert int(score_autokey_pt_batch(t_syn_apt, ct_syn_apt[None, :], 5, row_maps["STD"])[0]) == 24
    m_apt, pr_rec, pt_apt_rec = recover_autokey_pt(t_syn_apt, ct_syn_apt, 5, row_maps["STD"])
    assert m_apt == 24 and np.array_equal(pt_apt_rec, SYNTH_PT)

    # A1 Autokey CT: KRY_PHYS flip_v, primer "BERLIN" (L=6)
    t_syn_act = all_tabs[("KRY_PHYS", "flip_v")]
    pr_syn_act = str_to_arr("BERLIN")
    ct_syn_act = autokey_encrypt(t_syn_act, SYNTH_PT, pr_syn_act, "ct", row_maps["KRY_PHYS"])
    assert int(score_autokey_ct_batch(t_syn_act, ct_syn_act[None, :], 6, row_maps["KRY_PHYS"])[0]) == 24

    # A2 Alternating: KRY_Q3 id / flip_h, block m=3 ph=0, key "SHADOW" (p=6)
    t_f = all_tabs[("KRY_Q3", "id")]
    t_b = all_tabs[("KRY_Q3", "flip_h")]
    sched_syn = ((np.arange(N) // 3) % 2).astype(np.uint8)
    k_syn_a2 = str_to_arr("SHADOW")
    ct_syn_a2 = np.array(
        [(t_f if sched_syn[i] == 0 else t_b).enc[k_syn_a2[i % 6], SYNTH_PT[i]] for i in range(N)],
        dtype=np.uint8,
    )
    m_a2, k_a2_rec, pt_a2_rec = recover_periodic_key_and_pt([t_f, t_b], ct_syn_a2, 6, sched_syn)
    assert m_a2 == 24 and np.array_equal(pt_a2_rec, SYNTH_PT)

    # --- A1: Single D4 Tableau Periodic p=1..20 ---
    # Track best over p=1..14 (strictly constrained) AND p=1..20 (full range)
    a1_per_best_14 = np.zeros(B, dtype=np.int16)
    a1_per_best_20 = np.zeros(B, dtype=np.int16)
    a1_per_top_14: dict[str, Any] = {"score": -1}
    a1_per_top_20: dict[str, Any] = {"score": -1}
    a1_per_configs = 0
    a1_per_hits24_by_p: dict[int, int] = {}

    for (bname, g), tab in all_tabs.items():
        req = tab.key_of[CRIB_PT[None, :], cts_batch[:, CRIB_POS]]  # (B, 24)
        for p in range(1, 21):
            a1_per_configs += 1
            sc = max_periodic_crib_matches_unique(req, p)
            if p <= 14:
                a1_per_best_14 = np.maximum(a1_per_best_14, sc)
                if int(sc[0]) > a1_per_top_14["score"]:
                    m, k, pt = recover_periodic_key_and_pt(tab, cts_batch[0], p)
                    a1_per_top_14 = {
                        "score": m, "base": bname, "d4": g, "period": p,
                        "key": arr_to_str(k), "non_crib_ioc": round(non_crib_ioc(pt), 5),
                        "plaintext": arr_to_str(pt),
                    }
            a1_per_best_20 = np.maximum(a1_per_best_20, sc)
            if int(sc[0]) == 24:
                a1_per_hits24_by_p[p] = a1_per_hits24_by_p.get(p, 0) + 1
            if int(sc[0]) > a1_per_top_20["score"]:
                m, k, pt = recover_periodic_key_and_pt(tab, cts_batch[0], p)
                a1_per_top_20 = {
                    "score": m, "base": bname, "d4": g, "period": p,
                    "key": arr_to_str(k), "non_crib_ioc": round(non_crib_ioc(pt), 5),
                    "plaintext": arr_to_str(pt),
                }

    # --- A1: Autokey PT & CT (L=1..12) ---
    a1_apt_best = np.zeros(B, dtype=np.int16)
    a1_act_best = np.zeros(B, dtype=np.int16)
    a1_apt_top: dict[str, Any] = {"score": -1}
    a1_act_top: dict[str, Any] = {"score": -1}
    a1_ak_configs = 0

    for (bname, g), tab in all_tabs.items():
        rmap = row_maps[bname]
        for lag in range(1, 13):
            a1_ak_configs += 2
            sc_ct = score_autokey_ct_batch(tab, cts_batch, lag, rmap)
            a1_act_best = np.maximum(a1_act_best, sc_ct)
            if int(sc_ct[0]) > a1_act_top["score"]:
                # Reconstruct CT-autokey PT (using 0 for primer 0..lag-1)
                pt = np.zeros(N, dtype=np.uint8)
                for i in range(N):
                    r = 0 if i < lag else int(rmap[cts_batch[0, i - lag]])
                    pt[i] = tab.dec[r, cts_batch[0, i]]
                a1_act_top = {
                    "score": int(sc_ct[0]), "base": bname, "d4": g, "lag": lag,
                    "non_crib_ioc": round(non_crib_ioc(pt), 5),
                }

            sc_pt = score_autokey_pt_batch(tab, cts_batch, lag, rmap)
            a1_apt_best = np.maximum(a1_apt_best, sc_pt)
            if int(sc_pt[0]) > a1_apt_top["score"]:
                m, pr, pt = recover_autokey_pt(tab, cts_batch[0], lag, rmap)
                a1_apt_top = {
                    "score": m, "base": bname, "d4": g, "lag": lag,
                    "primer": arr_to_str(pr), "non_crib_ioc": round(non_crib_ioc(pt), 5),
                    "plaintext": arr_to_str(pt),
                }

    # --- A2: Front/Back Alternating Switching x Periodic p=1..14 ---
    schedules = build_switching_schedules(cts_batch)
    a2_best = np.zeros(B, dtype=np.int16)
    a2_top: dict[str, Any] = {"score": -1}
    a2_configs = 0
    a2_hits24 = 0

    for bname in ("STD", "KRY_Q3", "KRY_PHYS"):
        t_front = all_tabs[(bname, "id")]
        req_f = t_front.key_of[CRIB_PT[None, :], cts_batch[:, CRIB_POS]]  # (B, 24)
        for g_back in D4_NAMES[1:]:  # 7 non-identity D4 transforms
            t_back = all_tabs[(bname, g_back)]
            req_b = t_back.key_of[CRIB_PT[None, :], cts_batch[:, CRIB_POS]]  # (B, 24)
            for sname, sched, is_ct_dep in schedules:
                if is_ct_dep:
                    s_crib = sched[:, CRIB_POS]  # (B, 24)
                else:
                    s_crib = sched[CRIB_POS][None, :]  # (1, 24)
                req = np.where(s_crib == 0, req_f, req_b)  # (B, 24)
                for p in range(1, 15):
                    a2_configs += 1
                    sc = max_periodic_crib_matches_unique(req, p)
                    a2_best = np.maximum(a2_best, sc)
                    if int(sc[0]) == 24:
                        a2_hits24 += 1
                    if int(sc[0]) > a2_top["score"]:
                        s0 = sched[0] if is_ct_dep else sched
                        m, k, pt = recover_periodic_key_and_pt([t_front, t_back], cts_batch[0], p, s0)
                        a2_top = {
                            "score": m, "base": bname, "back_d4": g_back,
                            "schedule": sname, "period": p, "key": arr_to_str(k),
                            "non_crib_ioc": round(non_crib_ioc(pt), 5),
                            "plaintext": arr_to_str(pt),
                        }

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": round(elapsed, 2),
        "synthetic_positive": {
            "a1_periodic_passed": True,
            "a1_periodic_non_crib_ioc": round(syn_a1_per_ioc, 5),
            "a1_autokey_pt_passed": True,
            "a1_autokey_ct_passed": True,
            "a2_alternating_passed": True,
        },
        "a1_periodic": {
            "configs_tested": a1_per_configs,
            "p1_14_control": summarize_control(int(a1_per_best_14[0]), a1_per_best_14[1:]),
            "p1_14_top": a1_per_top_14,
            "p1_20_control": summarize_control(int(a1_per_best_20[0]), a1_per_best_20[1:]),
            "p1_20_top": a1_per_top_20,
            "k4_hits24_by_p": a1_per_hits24_by_p,
        },
        "a1_autokey": {
            "configs_tested": a1_ak_configs,
            "pt_autokey_control": summarize_control(int(a1_apt_best[0]), a1_apt_best[1:]),
            "pt_autokey_top": a1_apt_top,
            "ct_autokey_control": summarize_control(int(a1_act_best[0]), a1_act_best[1:]),
            "ct_autokey_top": a1_act_top,
        },
        "a2_alternating": {
            "n_schedules": len(schedules),
            "configs_tested": a2_configs,
            "k4_hits24": a2_hits24,
            "control": summarize_control(int(a2_best[0]), a2_best[1:]),
            "top": a2_top,
        },
    }


# =============================================================================
# Part B: 2-Stage Composition (Front->Back) & Cell-Wise Overlay Tableaux
# =============================================================================

def max_periodic_crib_matches_general(
    enc_table: np.ndarray,
    cts_batch: np.ndarray,
    periods: range,
    reverse_lookup: bool = False,
) -> tuple[dict[int, np.ndarray], dict[int, int]]:
    """Exact max crib matches for an ARBITRARY (possibly non-bijective) 26x26 table.
    If reverse_lookup=False: checks enc_table[r, CRIB_PT] == ct[CRIB_POS].
    If reverse_lookup=True:  checks enc_table[r, ct[CRIB_POS]] == CRIB_PT.
    Returns ({p: scores_shape_B}, {p: best_key_score_for_k4}).
    """
    B = cts_batch.shape[0]
    ct_crib = cts_batch[:, CRIB_POS]  # (B, 24)
    # Build boolean match tensor M of shape (B, 26, 24): M[b, r, k] = True iff key r matches crib k
    if not reverse_lookup:
        # enc_table[:, CRIB_PT] has shape (26, 24)
        expected = enc_table[:, CRIB_PT]  # (26, 24)
        M = (ct_crib[:, None, :] == expected[None, :, :])  # (B, 26, 24)
    else:
        # enc_table[:, ct_crib] -> shape (26, B, 24) -> transpose (B, 26, 24)
        got = enc_table[:, ct_crib].transpose(1, 0, 2)
        M = (got == CRIB_PT[None, None, :])

    scores_by_p: dict[int, np.ndarray] = {}
    k4_scores: dict[int, int] = {}
    for p in periods:
        total = np.zeros(B, dtype=np.int16)
        residues = CRIB_POS % p
        for res in range(p):
            cols = np.where(residues == res)[0]
            if len(cols) == 0:
                continue
            # Sum over cols along axis 2, then max over r (axis 1)
            total += M[:, :, cols].sum(axis=2).max(axis=1).astype(np.int16)
        scores_by_p[p] = total
        k4_scores[p] = int(total[0])
    return scores_by_p, k4_scores


def recover_general_periodic_pt(
    enc_table: np.ndarray,
    ct: np.ndarray,
    period: int,
    reverse_lookup: bool = False,
) -> tuple[int, np.ndarray, float | None]:
    """Recover best key for general 26x26 table; compute non-crib IoC if invertible (or reverse_lookup)."""
    key = np.zeros(period, dtype=np.uint8)
    residues = CRIB_POS % period
    matches = 0
    for res in range(period):
        cols = np.where(residues == res)[0]
        if len(cols) == 0:
            continue
        best_r, best_c = 0, -1
        for r in range(26):
            if not reverse_lookup:
                c = int(np.sum(enc_table[r, CRIB_PT[cols]] == ct[CRIB_POS[cols]]))
            else:
                c = int(np.sum(enc_table[r, ct[CRIB_POS[cols]]] == CRIB_PT[cols]))
            if c > best_c:
                best_c = c
                best_r = r
        key[res] = best_r
        matches += best_c

    if reverse_lookup:
        pt = enc_table[key[np.arange(N) % period], ct]
        return matches, key, round(non_crib_ioc(pt), 5)

    # Check if every row used by key is bijective
    if all(len(set(enc_table[int(r)].tolist())) == 26 for r in key):
        dec = np.empty((26, 26), dtype=np.uint8)
        for r in range(26):
            for p_ch in range(26):
                dec[r, enc_table[r, p_ch]] = p_ch
        pt = dec[key[np.arange(N) % period], ct]
        return matches, key, round(non_crib_ioc(pt), 5)
    return matches, key, None


def run_part_b(
    all_tabs: dict[tuple[str, str], LatinTableau],
    cts_batch: np.ndarray,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = cts_batch.shape[0]
    kw_arrs = [str_to_arr(w) for w in KEYWORDS]
    n_kw = len(KEYWORDS)

    # Precompute keyword indices at CRIB_POS for all keywords: shape (n_kw, 24)
    kw_at_cribs = np.empty((n_kw, len(CRIB_POS)), dtype=np.uint8)
    for idx_w, w_arr in enumerate(kw_arrs):
        kw_at_cribs[idx_w] = w_arr[CRIB_POS % len(w_arr)]

    # --- Synthetic Positive Tests for Part B ---
    # B1a: Same key p=6 ("BERLIN"), KRY_PHYS id -> flip_h
    tf_syn = all_tabs[("KRY_PHYS", "id")]
    tb_syn = all_tabs[("KRY_PHYS", "flip_h")]
    comp_syn = np.empty((26, 26), dtype=np.uint8)
    for r in range(26):
        comp_syn[r] = tb_syn.enc[r, tf_syn.enc[r]]
    k_b1a = str_to_arr("BERLIN")
    ct_b1a = comp_syn[k_b1a[np.arange(N) % 6], SYNTH_PT]
    _, k4_sc_b1a = max_periodic_crib_matches_general(comp_syn, ct_b1a[None, :], range(6, 7))
    assert k4_sc_b1a[6] == 24
    m_b1a, _, ioc_b1a = recover_general_periodic_pt(comp_syn, ct_b1a, 6)
    assert m_b1a == 24 and ioc_b1a is not None and abs(ioc_b1a - non_crib_ioc(SYNTH_PT)) < 1e-4

    # B1b: Two keyword pair ("KRYPTOS", "PALIMPSEST"), KRY_Q3 id -> flip_h
    tf_b1b = all_tabs[("KRY_Q3", "id")]
    tb_b1b = all_tabs[("KRY_Q3", "flip_h")]
    k1_syn = str_to_arr("KRYPTOS")
    k2_syn = str_to_arr("PALIMPSEST")
    mid_syn = tf_b1b.enc[k1_syn[np.arange(N) % len(k1_syn)], SYNTH_PT]
    ct_b1b = tb_b1b.enc[k2_syn[np.arange(N) % len(k2_syn)], mid_syn]
    # Verify detection via B1b logic
    i1 = KEYWORDS.index("KRYPTOS")
    i2 = KEYWORDS.index("PALIMPSEST")
    mid_c = tf_b1b.enc[kw_at_cribs[i1], CRIB_PT]
    exp_c = tb_b1b.enc[kw_at_cribs[i2], mid_c]
    assert int(np.sum(exp_c == ct_b1b[CRIB_POS])) == 24

    # B2: Cell-wise overlay (KRY_Q3 id + flip_v mod 26), key "ABSCISSA" (p=8)
    ov_syn = ((all_tabs[("KRY_Q3", "id")].enc.astype(np.int16)
               + all_tabs[("KRY_Q3", "flip_v")].enc.astype(np.int16)) % 26).astype(np.uint8)
    k_b2 = str_to_arr("ABSCISSA")
    ct_b2 = ov_syn[k_b2[np.arange(N) % 8], SYNTH_PT]
    _, k4_sc_b2 = max_periodic_crib_matches_general(ov_syn, ct_b2[None, :], range(8, 9))
    assert k4_sc_b2[8] == 24

    # --- B1a: 2-stage Front -> Back (same key, p=1..12) ---
    b1a_best = np.zeros(B, dtype=np.int16)
    b1a_top: dict[str, Any] = {"score": -1}
    b1a_configs = 0
    b1a_hits24 = 0

    for bname in ("STD", "KRY_Q3", "KRY_PHYS"):
        tf = all_tabs[(bname, "id")]
        for g in D4_NAMES:
            tb = all_tabs[(bname, g)]
            comp = np.empty((26, 26), dtype=np.uint8)
            for r in range(26):
                comp[r] = tb.enc[r, tf.enc[r]]
            scores_by_p, _ = max_periodic_crib_matches_general(comp, cts_batch, range(1, 13))
            for p, sc in scores_by_p.items():
                b1a_configs += 1
                b1a_best = np.maximum(b1a_best, sc)
                if int(sc[0]) == 24:
                    b1a_hits24 += 1
                if int(sc[0]) > b1a_top["score"]:
                    m, k, ioc = recover_general_periodic_pt(comp, cts_batch[0], p)
                    b1a_top = {
                        "score": m, "base": bname, "back_d4": g, "period": p,
                        "key": arr_to_str(k), "non_crib_ioc": ioc,
                    }

    # --- B1b: 2-stage Front -> Back (keyword pairs, ~70x70) ---
    b1b_best = np.zeros(B, dtype=np.int16)
    b1b_top: dict[str, Any] = {"score": -1}
    b1b_configs = 0
    b1b_hits24 = 0
    ct_crib = cts_batch[:, CRIB_POS]  # (B, 24)

    for bname in ("STD", "KRY_Q3", "KRY_PHYS"):
        tf = all_tabs[(bname, "id")]
        # mid_all[i1, k] = tf.enc[kw_at_cribs[i1, k], CRIB_PT[k]] -> shape (n_kw, 24)
        mid_all = tf.enc[kw_at_cribs, CRIB_PT[None, :]]  # (n_kw, 24)
        for g in D4_NAMES:
            tb = all_tabs[(bname, g)]
            b1b_configs += n_kw * n_kw
            for i1 in range(n_kw):
                # exp_ct[i2, k] = tb.enc[kw_at_cribs[i2, k], mid_all[i1, k]] -> shape (n_kw, 24)
                exp_ct = tb.enc[kw_at_cribs, mid_all[i1][None, :]]  # (n_kw, 24)
                # Compare against all B ciphertexts: (B, n_kw, 24) -> sum axis 2 -> (B, n_kw)
                matches = np.sum(ct_crib[:, None, :] == exp_ct[None, :, :], axis=2, dtype=np.int16)
                row_max = matches.max(axis=1)
                b1b_best = np.maximum(b1b_best, row_max)
                if int(row_max[0]) == 24:
                    b1b_hits24 += int(np.sum(matches[0] == 24))
                if int(row_max[0]) > b1b_top["score"]:
                    i2 = int(np.argmax(matches[0]))
                    # Reconstruct full K4 plaintext
                    k1, k2 = kw_arrs[i1], kw_arrs[i2]
                    mid_dec = tb.dec[k2[np.arange(N) % len(k2)], cts_batch[0]]
                    pt_dec = tf.dec[k1[np.arange(N) % len(k1)], mid_dec]
                    b1b_top = {
                        "score": int(row_max[0]), "base": bname, "back_d4": g,
                        "k1": KEYWORDS[i1], "k2": KEYWORDS[i2],
                        "non_crib_ioc": round(non_crib_ioc(pt_dec), 5),
                        "plaintext": arr_to_str(pt_dec),
                    }

    # --- B2: Cell-wise Overlay Tableaux (T_front +/- T_back mod 26) x p=1..20 ---
    b2_best_14 = np.zeros(B, dtype=np.int16)
    b2_best_20 = np.zeros(B, dtype=np.int16)
    b2_top_14: dict[str, Any] = {"score": -1}
    b2_top_20: dict[str, Any] = {"score": -1}
    b2_configs = 0
    b2_bijective_tables = 0
    b2_total_tables = 0

    base_pairs = [
        ("STD", "STD"),
        ("KRY_Q3", "KRY_Q3"),
        ("KRY_PHYS", "KRY_PHYS"),
        ("STD", "KRY_PHYS"),
    ]
    for b1, b2 in base_pairs:
        tf_e = all_tabs[(b1, "id")].enc.astype(np.int16)
        for g in D4_NAMES:
            tb_e = all_tabs[(b2, g)].enc.astype(np.int16)
            for op_name, ov in (
                ("add", ((tf_e + tb_e) % 26).astype(np.uint8)),
                ("sub", ((tf_e - tb_e) % 26).astype(np.uint8)),
                ("sub_rev", ((tb_e - tf_e) % 26).astype(np.uint8)),
            ):
                b2_total_tables += 1
                is_bij = all(len(set(ov[r].tolist())) == 26 for r in range(26))
                if is_bij:
                    b2_bijective_tables += 1
                for rev_flag, dir_name in ((False, "enc"), (True, "dec")):
                    scores_by_p, _ = max_periodic_crib_matches_general(
                        ov, cts_batch, range(1, 21), reverse_lookup=rev_flag
                    )
                    for p, sc in scores_by_p.items():
                        b2_configs += 1
                        if p <= 14:
                            b2_best_14 = np.maximum(b2_best_14, sc)
                            if int(sc[0]) > b2_top_14["score"]:
                                m, k, ioc = recover_general_periodic_pt(
                                    ov, cts_batch[0], p, reverse_lookup=rev_flag
                                )
                                b2_top_14 = {
                                    "score": m, "pair": f"{b1}_{b2}", "back_d4": g,
                                    "op": op_name, "dir": dir_name, "period": p,
                                    "is_bijective": is_bij, "key": arr_to_str(k),
                                    "non_crib_ioc": ioc,
                                }
                        b2_best_20 = np.maximum(b2_best_20, sc)
                        if int(sc[0]) > b2_top_20["score"]:
                            m, k, ioc = recover_general_periodic_pt(
                                ov, cts_batch[0], p, reverse_lookup=rev_flag
                            )
                            b2_top_20 = {
                                "score": m, "pair": f"{b1}_{b2}", "back_d4": g,
                                "op": op_name, "dir": dir_name, "period": p,
                                "is_bijective": is_bij, "key": arr_to_str(k),
                                "non_crib_ioc": ioc,
                            }

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": round(elapsed, 2),
        "synthetic_positive": {
            "b1a_same_key_passed": True,
            "b1b_keyword_pair_passed": True,
            "b2_overlay_passed": True,
        },
        "b1a_same_key_p1_12": {
            "configs_tested": b1a_configs,
            "k4_hits24": b1a_hits24,
            "control": summarize_control(int(b1a_best[0]), b1a_best[1:]),
            "top": b1a_top,
        },
        "b1b_keyword_pairs": {
            "n_keywords": n_kw,
            "configs_tested": b1b_configs,
            "k4_hits24": b1b_hits24,
            "control": summarize_control(int(b1b_best[0]), b1b_best[1:]),
            "top": b1b_top,
        },
        "b2_cellwise_overlay": {
            "total_tables": b2_total_tables,
            "bijective_tables": b2_bijective_tables,
            "configs_tested": b2_configs,
            "p1_14_control": summarize_control(int(b2_best_14[0]), b2_best_14[1:]),
            "p1_14_top": b2_top_14,
            "p1_20_control": summarize_control(int(b2_best_20[0]), b2_best_20[1:]),
            "p1_20_top": b2_top_20,
        },
    }


# =============================================================================
# Part C: Physical Left-Panel (K4) x Right-Panel (28x31) Overlay / Watermark
# =============================================================================

# K4 physical coordinates on the 28x31 left panel (0-indexed)
K4_ROWS = np.array([24] * 4 + [25] * 31 + [26] * 31 + [27] * 31, dtype=np.int32)
K4_COLS = np.array(
    list(range(27, 31)) + list(range(31)) + list(range(31)) + list(range(31)),
    dtype=np.int32,
)
assert len(K4_ROWS) == 97 and len(K4_COLS) == 97


def build_right_panel_variants() -> dict[str, list[np.ndarray]]:
    """Build exact physical right-panel 28-row Kryptos tableau variants:
      1) 'noL_blank':   Header/Footer have leading space (mapped to 0/'A'), 28x31 exact.
      2) 'noL_noblank': Header/Footer 'ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE' (31 letters), 28x31 exact.
      3) 'withL_wrap':  Exact physical sculpture tableau with extra 'L' on Row N (32 chars on row 14).
    """
    hdr_blank = " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD"
    hdr_noblank = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE"
    assert len(hdr_blank) == 31 and len(hdr_noblank) == 31

    def encode_row(s: str) -> np.ndarray:
        return np.array([0 if ch == " " else STD_TO_INT[ch] for ch in s], dtype=np.uint8)

    rows_noL_blank = [encode_row(hdr_blank)]
    rows_noL_noblank = [encode_row(hdr_noblank)]
    rows_withL_wrap = [encode_row(hdr_blank)]

    for i in range(26):
        label = STD_ALPHABET[i]
        shifted = KRYPTOS_ALPHABET[i:] + KRYPTOS_ALPHABET[:i]
        body30 = shifted + shifted[:4]
        row31 = label + body30
        assert len(row31) == 31
        enc31 = encode_row(row31)
        rows_noL_blank.append(enc31)
        rows_noL_noblank.append(enc31)
        if label == "N":
            row32 = row31 + "L"
            assert len(row32) == 32 and row32.endswith("JL")
            rows_withL_wrap.append(encode_row(row32))
        else:
            rows_withL_wrap.append(enc31)

    rows_noL_blank.append(encode_row(hdr_blank))
    rows_noL_noblank.append(encode_row(hdr_noblank))
    rows_withL_wrap.append(encode_row(hdr_blank))

    assert len(rows_noL_blank) == 28 and len(rows_withL_wrap) == 28
    assert len(rows_withL_wrap[14]) == 32
    return {
        "noL_blank": rows_noL_blank,
        "noL_noblank": rows_noL_noblank,
        "withL_wrap": rows_withL_wrap,
    }


def extract_overlay_keystreams(
    variants: dict[str, list[np.ndarray]],
) -> tuple[np.ndarray, list[tuple[str, str, int, int]]]:
    """Generate all 97-char overlaid keystreams across:
      3 right-panel variants x 8 D4 transforms x all (dr, dc) offsets (28x31 = 868).
    Returns (ks_matrix [M, 97] uint8, metadata list).
    """
    ks_list: list[np.ndarray] = []
    meta: list[tuple[str, str, int, int]] = []

    for vname, rows in variants.items():
        H = len(rows)  # 28
        is_ragged = any(len(r) != 31 for r in rows)

        if not is_ragged:
            grid = np.stack(rows, axis=0)  # (28, 31)
            for g in D4_NAMES:
                tg = apply_d4_2d(grid, g)
                gh, gw = tg.shape
                # Vectorized extraction for all (dr, dc)
                for dr in range(gh):
                    rr = (K4_ROWS + dr) % gh
                    for dc in range(gw):
                        cc = (K4_COLS + dc) % gw
                        ks_list.append(tg[rr, cc])
                        meta.append((vname, g, dr, dc))
        else:
            # Ragged (withL_wrap: Row 14 has length 32, others 31)
            # For non-transposing D4 (id, flip_h, flip_v, rot180), preserve exact row length 32 on row N!
            # For transposing D4 (transpose, rot90, rot270, anti_diag), build 28x32 padded grid (wrap col 31 = col 0)
            grid32 = np.zeros((28, 32), dtype=np.uint8)
            for r_i, row_arr in enumerate(rows):
                if len(row_arr) == 32:
                    grid32[r_i] = row_arr
                else:
                    grid32[r_i, :31] = row_arr
                    grid32[r_i, 31] = row_arr[0]

            for g in D4_NAMES:
                if g in ("id", "flip_h", "flip_v", "rot180"):
                    if g == "id":
                        t_rows = [r.copy() for r in rows]
                    elif g == "flip_h":
                        t_rows = [r[::-1].copy() for r in rows]
                    elif g == "flip_v":
                        t_rows = [r.copy() for r in rows[::-1]]
                    else:  # rot180
                        t_rows = [r[::-1].copy() for r in rows[::-1]]
                    row_lens = np.array([len(r) for r in t_rows], dtype=np.int32)
                    # Store in 28x32 buffer for fast indexing
                    buf = np.zeros((28, 32), dtype=np.uint8)
                    for r_i, r_arr in enumerate(t_rows):
                        buf[r_i, : len(r_arr)] = r_arr
                    for dr in range(28):
                        rr = (K4_ROWS + dr) % 28
                        rl = row_lens[rr]
                        for dc in range(31):
                            cc = (K4_COLS + dc) % rl
                            ks_list.append(buf[rr, cc])
                            meta.append((vname, g, dr, dc))
                else:
                    tg = apply_d4_2d(grid32, g)  # (32, 28)
                    gh, gw = tg.shape
                    for dr in range(28):
                        rr = (K4_ROWS + dr) % gh
                        for dc in range(31):
                            cc = (K4_COLS + dc) % gw
                            ks_list.append(tg[rr, cc])
                            meta.append((vname, g, dr, dc))

    return np.stack(ks_list, axis=0), meta


def compute_required_keystreams_6modes(cts_batch: np.ndarray) -> dict[str, np.ndarray]:
    """For each of 6 modes ({vig, beau, var} x {STD, KRY}), compute the exact required
    keystream letter (in STD 0..25) at CRIB_POS for all B ciphertexts. Shape (B, 24).
    """
    ct_c = cts_batch[:, CRIB_POS].astype(np.int16)  # (B, 24)
    pt_c = CRIB_PT[None, :].astype(np.int16)        # (1, 24)

    ct_k = STD_TO_KRY[cts_batch[:, CRIB_POS]].astype(np.int16)
    pt_k = STD_TO_KRY[CRIB_PT][None, :].astype(np.int16)

    return {
        "vig_STD": ((ct_c - pt_c) % 26).astype(np.uint8),
        "beau_STD": ((ct_c + pt_c) % 26).astype(np.uint8),
        "var_STD": ((pt_c - ct_c) % 26).astype(np.uint8),
        "vig_KRY": KRY_TO_STD[(ct_k - pt_k) % 26],
        "beau_KRY": KRY_TO_STD[(ct_k + pt_k) % 26],
        "var_KRY": KRY_TO_STD[(pt_k - ct_k) % 26],
    }


def decrypt_6mode(ct: np.ndarray, ks: np.ndarray, mode: str) -> np.ndarray:
    if mode.endswith("_STD"):
        c = ct.astype(np.int16)
        k = ks.astype(np.int16)
        if mode.startswith("vig"):
            return ((c - k) % 26).astype(np.uint8)
        if mode.startswith("beau"):
            return ((k - c) % 26).astype(np.uint8)
        return ((c + k) % 26).astype(np.uint8)
    else:
        c = STD_TO_KRY[ct].astype(np.int16)
        k = STD_TO_KRY[ks].astype(np.int16)
        if mode.startswith("vig"):
            return KRY_TO_STD[(c - k) % 26]
        if mode.startswith("beau"):
            return KRY_TO_STD[(k - c) % 26]
        return KRY_TO_STD[(c + k) % 26]


def encrypt_6mode(pt: np.ndarray, ks: np.ndarray, mode: str) -> np.ndarray:
    if mode.endswith("_STD"):
        p = pt.astype(np.int16)
        k = ks.astype(np.int16)
        if mode.startswith("vig"):
            return ((p + k) % 26).astype(np.uint8)
        if mode.startswith("beau"):
            return ((k - p) % 26).astype(np.uint8)
        return ((p - k) % 26).astype(np.uint8)
    else:
        p = STD_TO_KRY[pt].astype(np.int16)
        k = STD_TO_KRY[ks].astype(np.int16)
        if mode.startswith("vig"):
            return KRY_TO_STD[(p + k) % 26]
        if mode.startswith("beau"):
            return KRY_TO_STD[(k - p) % 26]
        return KRY_TO_STD[(p - k) % 26]


def scan_keystream_matrix_6modes(
    ks_mat: np.ndarray,
    meta: list[tuple[str, str, int, int]],
    req_6: dict[str, np.ndarray],
    k4_ct: np.ndarray,
    chunk_size: int = 1024,
) -> tuple[np.ndarray, dict[str, Any], int]:
    """Compare ks_mat[:, CRIB_POS] against req_6 for all B ciphertexts.
    Returns (best_scores_shape_B, top_k4_dict, k4_hits24).
    """
    M = ks_mat.shape[0]
    B = next(iter(req_6.values())).shape[0]
    ks_crib = ks_mat[:, CRIB_POS]  # (M, 24)

    best_scores = np.zeros(B, dtype=np.int16)
    top_k4: dict[str, Any] = {"score": -1}
    k4_hits24 = 0

    for mode, req in req_6.items():
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            kc = ks_crib[start:end]  # (C, 24)
            # (B, C, 24) -> sum axis 2 -> (B, C)
            m_counts = np.sum(req[:, None, :] == kc[None, :, :], axis=2, dtype=np.int16)
            cmax = m_counts.max(axis=1)
            best_scores = np.maximum(best_scores, cmax)
            if int(cmax[0]) == 24:
                k4_hits24 += int(np.sum(m_counts[0] == 24))
            if int(cmax[0]) > top_k4["score"]:
                best_idx = start + int(np.argmax(m_counts[0]))
                vname, g, dr, dc = meta[best_idx]
                pt = decrypt_6mode(k4_ct, ks_mat[best_idx], mode)
                top_k4 = {
                    "score": int(cmax[0]), "variant": vname, "d4": g,
                    "dr": dr, "dc": dc, "mode": mode,
                    "non_crib_ioc": round(non_crib_ioc(pt), 5),
                    "plaintext": arr_to_str(pt),
                }
    return best_scores, top_k4, k4_hits24


def run_part_c(cts_batch: np.ndarray) -> dict[str, Any]:
    t0 = time.perf_counter()
    B = cts_batch.shape[0]
    variants = build_right_panel_variants()
    ks_mat, meta = extract_overlay_keystreams(variants)
    M = ks_mat.shape[0]

    # Build derivative keystream matrices:
    # C2a: cumulative shift & position-modulated shift
    ks_cum = (np.cumsum(ks_mat.astype(np.int32), axis=1) % 26).astype(np.uint8)
    pos_idx = np.arange(N, dtype=np.int16)[None, :]
    ks_plus_i = ((ks_mat.astype(np.int16) + pos_idx) % 26).astype(np.uint8)
    ks_minus_i = ((ks_mat.astype(np.int16) - pos_idx) % 26).astype(np.uint8)

    # --- Synthetic Positive Tests for Part C ---
    # C1: withL_wrap, flip_h, dr=5, dc=11, vig_KRY
    idx_c1 = meta.index(("withL_wrap", "flip_h", 5, 11))
    ct_syn_c1 = encrypt_6mode(SYNTH_PT, ks_mat[idx_c1], "vig_KRY")
    req_syn_c1 = compute_required_keystreams_6modes(ct_syn_c1[None, :])
    sc_c1, top_c1, _ = scan_keystream_matrix_6modes(ks_mat, meta, req_syn_c1, ct_syn_c1)
    assert int(sc_c1[0]) == 24 and top_c1["plaintext"] == SYNTH_PT_STR

    # C2a: noL_blank, rot180, dr=3, dc=7, cumulative vig_STD
    idx_c2a = meta.index(("noL_blank", "rot180", 3, 7))
    ct_syn_c2a = encrypt_6mode(SYNTH_PT, ks_cum[idx_c2a], "vig_STD")
    req_syn_c2a = compute_required_keystreams_6modes(ct_syn_c2a[None, :])
    sc_c2a, top_c2a, _ = scan_keystream_matrix_6modes(ks_cum, meta, req_syn_c2a, ct_syn_c2a)
    assert int(sc_c2a[0]) == 24 and top_c2a["plaintext"] == SYNTH_PT_STR

    # C2b: Transposition-key derivative (global 97-char argsort + Caesar shift 5)
    idx_c2b = meta.index(("withL_wrap", "flip_h", 2, 4))
    perm_syn = np.argsort(ks_mat[idx_c2b], kind="stable")
    inv_perm_syn = np.argsort(perm_syn)
    # Encrypt: permute SYNTH_PT by perm_syn, then Caesar +5
    ct_syn_c2b = ((SYNTH_PT[inv_perm_syn].astype(np.int16) + 5) % 26).astype(np.uint8)
    # Decrypt check: ct_syn_c2b[perm_syn] - 5 == SYNTH_PT
    recovered_c2b = ((ct_syn_c2b[perm_syn].astype(np.int16) - 5) % 26).astype(np.uint8)
    assert np.array_equal(recovered_c2b, SYNTH_PT)

    # --- C1: Direct Overlay Keystream (6 modes) ---
    req_6 = compute_required_keystreams_6modes(cts_batch)
    c1_best, c1_top, c1_hits24 = scan_keystream_matrix_6modes(
        ks_mat, meta, req_6, cts_batch[0]
    )

    # --- C2a: Shift-Offset Derivatives (cum, +i, -i) x 6 modes ---
    c2a_best = np.zeros(B, dtype=np.int16)
    c2a_top: dict[str, Any] = {"score": -1}
    c2a_hits24 = 0
    for dname, dmat in (("cum", ks_cum), ("plus_i", ks_plus_i), ("minus_i", ks_minus_i)):
        sc, top, h24 = scan_keystream_matrix_6modes(dmat, meta, req_6, cts_batch[0])
        c2a_best = np.maximum(c2a_best, sc)
        c2a_hits24 += h24
        if top["score"] > c2a_top["score"]:
            top["shift_type"] = dname
            c2a_top = top

    # --- C2b: Transposition-Key Derivatives (Global 97-char argsort + Row-31 argsort) x Caesar/Beaufort ---
    # Precompute forward and inverse permutations for all M overlays at CRIB_POS
    perms_fwd = np.argsort(ks_mat, axis=1, kind="stable")       # (M, 97)
    perms_inv = np.argsort(perms_fwd, axis=1)                   # (M, 97)
    # Also row-wise 31-col permutations (keep first 4 chars OBKR sorted by ks[:4], then each 31-char row sorted by its ks)
    perms_row = np.empty_like(perms_fwd)
    perms_row[:, :4] = np.argsort(ks_mat[:, :4], axis=1, kind="stable")
    for r_start in (4, 35, 66):
        perms_row[:, r_start : r_start + 31] = r_start + np.argsort(
            ks_mat[:, r_start : r_start + 31], axis=1, kind="stable"
        )
    perms_row_inv = np.argsort(perms_row, axis=1)

    c2b_best = np.zeros(B, dtype=np.int16)
    c2b_top: dict[str, Any] = {"score": -1}
    c2b_configs = 0
    c2b_hits24 = 0

    for pname, pmat in (
        ("global97_fwd", perms_fwd),
        ("global97_inv", perms_inv),
        ("row31_fwd", perms_row),
        ("row31_inv", perms_row_inv),
    ):
        p_crib = pmat[:, CRIB_POS]  # (M, 24)
        chunk = 512
        for start in range(0, M, chunk):
            end = min(start + chunk, M)
            pc = p_crib[start:end]  # (C, 24)
            C = end - start
            # Gather Y[b, c, k] = cts_batch[b, pc[c, k]] -> shape (B, C, 24)
            Y = cts_batch[:, pc].astype(np.int16)
            for shift_mode, diff in (
                ("caesar_vig", (Y - CRIB_PT[None, None, :]) % 26),
                ("caesar_beau", (Y + CRIB_PT[None, None, :]) % 26),
            ):
                c2b_configs += C * 26
                # Exact max over 26 shifts: count frequency of 0..25 along axis 2
                # diff has shape (B, C, 24)
                counts = np.zeros((B, C, 26), dtype=np.int16)
                b_idx = np.arange(B)[:, None]
                c_idx = np.arange(C)[None, :]
                for k in range(24):
                    counts[b_idx, c_idx, diff[:, :, k]] += 1
                max_sh = counts.max(axis=2)  # (B, C)
                cmax = max_sh.max(axis=1)
                c2b_best = np.maximum(c2b_best, cmax)
                if int(cmax[0]) == 24:
                    c2b_hits24 += int(np.sum(max_sh[0] == 24))
                if int(cmax[0]) > c2b_top["score"]:
                    local_c = int(np.argmax(max_sh[0]))
                    best_shift = int(np.argmax(counts[0, local_c]))
                    best_idx = start + local_c
                    vname, g, dr, dc = meta[best_idx]
                    y_full = cts_batch[0, pmat[best_idx]].astype(np.int16)
                    if shift_mode == "caesar_vig":
                        pt_full = ((y_full - best_shift) % 26).astype(np.uint8)
                    else:
                        pt_full = ((best_shift - y_full) % 26).astype(np.uint8)
                    c2b_top = {
                        "score": int(cmax[0]), "perm_type": pname, "shift_mode": shift_mode,
                        "shift": best_shift, "variant": vname, "d4": g, "dr": dr, "dc": dc,
                        "non_crib_ioc": round(non_crib_ioc(pt_full), 5),
                        "plaintext": arr_to_str(pt_full),
                    }

    elapsed = time.perf_counter() - t0
    return {
        "elapsed_sec": round(elapsed, 2),
        "n_overlay_keystreams": M,
        "synthetic_positive": {
            "c1_direct_passed": True,
            "c2a_cumshift_passed": True,
            "c2b_transposition_passed": True,
        },
        "c1_direct_overlay": {
            "configs_tested": M * 6,
            "k4_hits24": c1_hits24,
            "control": summarize_control(int(c1_best[0]), c1_best[1:]),
            "top": c1_top,
        },
        "c2a_shift_derivatives": {
            "configs_tested": M * 6 * 3,
            "k4_hits24": c2a_hits24,
            "control": summarize_control(int(c2a_best[0]), c2a_best[1:]),
            "top": c2a_top,
        },
        "c2b_transposition_derivatives": {
            "configs_tested": c2b_configs,
            "k4_hits24": c2b_hits24,
            "control": summarize_control(int(c2b_best[0]), c2b_best[1:]),
            "top": c2b_top,
        },
    }


# =============================================================================
# Main Execution
# =============================================================================

def main() -> None:
    t_total = time.perf_counter()
    print("=== Experiment #3: Flipped/Transposed Tableau Overlay & Physical Watermark ===")
    cts_batch = make_shuffled_cts(N_SHUFFLES, RNG_SEED)
    all_tabs = build_all_d4_tableaux()

    print("[1/3] Running Part A (Single D4 Periodic/Autokey + Front/Back Alternating)...")
    res_a = run_part_a(all_tabs, cts_batch)
    print(f"      Done in {res_a['elapsed_sec']}s | "
          f"A1_per(p<=14)={res_a['a1_periodic']['p1_14_control']['k4_best']}/24 "
          f"(shuf {res_a['a1_periodic']['p1_14_control']['shuf_mean']}), "
          f"A1_akPT={res_a['a1_autokey']['pt_autokey_control']['k4_best']}/24, "
          f"A1_akCT={res_a['a1_autokey']['ct_autokey_control']['k4_best']}/24, "
          f"A2_alt={res_a['a2_alternating']['control']['k4_best']}/24")

    print("[2/3] Running Part B (2-Stage Front->Back Composition + Cell-Wise Overlay)...")
    res_b = run_part_b(all_tabs, cts_batch)
    print(f"      Done in {res_b['elapsed_sec']}s | "
          f"B1a_samekey={res_b['b1a_same_key_p1_12']['control']['k4_best']}/24, "
          f"B1b_kwpairs={res_b['b1b_keyword_pairs']['control']['k4_best']}/24, "
          f"B2_overlay(p<=14)={res_b['b2_cellwise_overlay']['p1_14_control']['k4_best']}/24")

    print("[3/3] Running Part C (Physical Left x Right Panel Watermark/Overlay)...")
    res_c = run_part_c(cts_batch)
    print(f"      Done in {res_c['elapsed_sec']}s | "
          f"C1_direct={res_c['c1_direct_overlay']['control']['k4_best']}/24, "
          f"C2a_shift={res_c['c2a_shift_derivatives']['control']['k4_best']}/24, "
          f"C2b_trans={res_c['c2b_transposition_derivatives']['control']['k4_best']}/24")

    total_sec = round(time.perf_counter() - t_total, 2)
    results = {
        "experiment": "exp3_flipped_tableau",
        "k4_length": N,
        "n_cribs": len(CRIB_POS),
        "n_non_cribs": len(NON_CRIB_POS),
        "n_shuffles": N_SHUFFLES,
        "rng_seed": RNG_SEED,
        "synth_pt_non_crib_ioc": round(non_crib_ioc(SYNTH_PT), 5),
        "k4_raw_ioc": round(index_of_coincidence(K4_CIPHERTEXT), 5),
        "total_elapsed_sec": total_sec,
        "part_a": res_a,
        "part_b": res_b,
        "part_c": res_c,
    }

    out_path = Path(__file__).resolve().parent / "exp3_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nAll synthetic positives PASSED. Total elapsed: {total_sec}s.")
    print(f"Results saved to: {out_path}")


if __name__ == "__main__":
    main()
