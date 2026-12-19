"""Experiment H09: Nicodemus Cipher & Wide Columnar (w=9..14) / Double Columnar for K4.

Tests three transposition + polyalphabetic substitution families:
  A. ACA Nicodemus Cipher:
     - Write plaintext into `w` columns, apply periodic substitution (Vigenere /
       Beaufort / Variant Beaufort over STD or KRYPTOS) with width-`w` key (1 constant
       key letter per column), reorder columns by keyword order, then read off
       `block_size` rows at a time down each column.
     - A1: 75+ Kryptos/historical keywords (widths 4..16) with block_size in
       (3, 4, 5, 6, 7, 8, 10, 14), testing both exact keyword decryption and
       analytical O(24) column-shift consistency (both STD and KRYPTOS key ordering).
     - A2: Exhaustive ALL w! permutations for w = 3..7 (5,910 perms) with
       block_size in (3, 4, 5, 6, 7), checked analytically in O(24) time.
  B. Wide Columnar Transposition (w = 9..14) + Periodic Substitution (p = 1..15):
     - B1: 120+ Kryptos/historical/English/German/Egyptian keywords of length 9..14
       (both incomplete/pad-end and complete/pad-start, fwd & inv, Sub->Trans & Trans->Sub).
     - B2: 10,000 structured + seeded-random column permutations for w = 9..14
       (both Sub->Trans and Trans->Sub, p = 1..15).
  C. Double Columnar Transposition with Non-Standard / Kryptos Keywords:
     - 30 core Kryptos/historical keywords -> 900 ordered pairs (fwd & inv = 1,800
       transpositions) + periodic substitution p = 1..15 (both Sub->Trans & Trans->Sub).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations
import math
from pathlib import Path
import random
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    monogram_log_likelihood,
    variant_beaufort_decrypt,
    vigenere_decrypt,
    vigenere_encrypt,
)

N = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
NUM_CRIBS = len(CRIB_POS)
WIDE_PERIODS = tuple(range(1, 16))

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}

# Precompute integer arrays for CT and crib PT under each alphabet
CT_INT: dict[str, np.ndarray] = {}
PT_CRIB_INT: dict[str, np.ndarray] = {}
for _aname, _alpha in ALPHABETS.items():
    _idx = {ch: i for i, ch in enumerate(_alpha)}
    CT_INT[_aname] = np.array([_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    PT_CRIB_INT[_aname] = np.array(
        [_idx[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16
    )

# Precompute residue groupings for Sub->Trans for periods 1..16
SUB_TRANS_GROUPS: dict[int, list[np.ndarray]] = {}
for _p in range(1, 17):
    _groups: list[np.ndarray] = []
    for _r in range(_p):
        _idxs = np.where((CRIB_POS % _p) == _r)[0]
        if len(_idxs) > 0:
            _groups.append(_idxs)
    SUB_TRANS_GROUPS[_p] = _groups


@dataclass
class Hit:
    family: str
    desc: str
    order: str        # "Sub->Trans" or "Trans->Sub"
    alphabet: str     # "STD" or "KRYPTOS"
    mode: str         # "vigenere/variant" or "beaufort" or exact mode
    period: int
    matches: int
    occupied_residues: int
    excess: int
    sigma: list[int]  # M[i] = C[sigma[i]]
    fixed_key: str | None = None


def invert_perm(perm: list[int]) -> list[int]:
    """Return inverse permutation inv such that inv[perm[j]] = j."""
    inv = [0] * len(perm)
    for j, i in enumerate(perm):
        inv[i] = j
    return inv


def compose_pi(pi2: list[int], pi1: list[int]) -> list[int]:
    """Compose two gather permutations: apply pi1 first, then pi2."""
    return [pi1[j] for j in pi2]


def keyword_to_col_order(keyword: str, alphabet: str = STD_ALPHABET) -> tuple[int, ...]:
    """Return column read-off order for keyword (ties broken left-to-right)."""
    rank = {ch: i for i, ch in enumerate(alphabet)}
    return tuple(sorted(range(len(keyword)), key=lambda c: (rank[keyword[c]], c)))


def nicodemus_pi(
    width: int,
    col_order: tuple[int, ...],
    block_size: int,
    length: int = N,
) -> list[int]:
    """Build gather permutation pi for ACA Nicodemus take-off.

    Plaintext is written row-by-row into `width` columns, columns are reordered
    by `col_order`, and `block_size` rows are read down each column in turn.
    Output[j] = Input[pi[j]].
    """
    num_rows = (length + width - 1) // width
    pi: list[int] = []
    for r0 in range(0, num_rows, block_size):
        r1 = min(r0 + block_size, num_rows)
        for col in col_order:
            for r in range(r0, r1):
                pos = r * width + col
                if pos < length:
                    pi.append(pos)
    return pi


def columnar_pi(
    width: int,
    col_order: tuple[int, ...],
    length: int = N,
    pad_start: bool = False,
) -> list[int]:
    """Build gather permutation pi for columnar transposition.

    - pad_start=False: standard incomplete columnar (pad at end, strip nulls).
    - pad_start=True: complete columnar padded at start, strip nulls.
    Output[j] = Input[pi[j]].
    """
    if not pad_start:
        q, r = divmod(length, width)
        pi: list[int] = []
        for col in col_order:
            col_len = q + (1 if col < r else 0)
            for row in range(col_len):
                pi.append(row * width + col)
        return pi

    pad = (width - (length % width)) % width
    total = length + pad
    rows = total // width
    pi = []
    for col in col_order:
        for row in range(rows):
            cell = row * width + col - pad
            if 0 <= cell < length:
                pi.append(cell)
    return pi


def decrypt_candidate(
    sigma: list[int],
    order: str,
    alphabet_name: str,
    mode: str,
    period: int,
    fixed_key: str | None = None,
) -> tuple[str, str, str]:
    """Reconstruct best-fit periodic key (or use fixed_key) and decrypt K4."""
    alpha = ALPHABETS[alphabet_name]
    idx_map = {ch: i for i, ch in enumerate(alpha)}
    ct = K4_CIPHERTEXT

    if fixed_key is not None:
        key_str = fixed_key
        if mode == "beaufort":
            decrypt_fn = beaufort_decrypt
            concrete_mode = "beaufort"
        elif mode == "variant":
            decrypt_fn = variant_beaufort_decrypt
            concrete_mode = "variant"
        else:
            decrypt_fn = vigenere_decrypt
            concrete_mode = "vigenere"
    else:
        votes: list[list[int]] = [[0] * 26 for _ in range(period)]
        for pos, p_ch in CRIB_CHARS.items():
            c_ch = ct[sigma[pos]]
            c_val = idx_map[c_ch]
            p_val = idx_map[p_ch]
            if mode == "beaufort":
                k_val = (c_val + p_val) % 26
            else:
                k_val = (c_val - p_val) % 26
            res = (pos % period) if order == "Sub->Trans" else (sigma[pos] % period)
            votes[res][k_val] += 1

        key_str = "".join(alpha[int(np.argmax(v))] for v in votes)
        decrypt_fn = beaufort_decrypt if mode == "beaufort" else vigenere_decrypt
        concrete_mode = "beaufort" if mode == "beaufort" else "vigenere"

    if order == "Sub->Trans":
        m_text = "".join(ct[sigma[i]] for i in range(N))
        pt = decrypt_fn(m_text, key_str, alphabet=alpha)
    else:
        m_text = decrypt_fn(ct, key_str, alphabet=alpha)
        pt = "".join(m_text[sigma[i]] for i in range(N))

    return key_str, pt, concrete_mode


def score_sub_then_trans_batch(
    keys_batch: np.ndarray,
    period: int,
) -> tuple[np.ndarray, int]:
    """Compute max crib matches for each row in keys_batch (B, 24) under Sub->Trans."""
    groups = SUB_TRANS_GROUPS[period]
    B = keys_batch.shape[0]
    total = np.zeros(B, dtype=np.int16)
    for g in groups:
        k = len(g)
        if k == 1:
            total += 1
        elif k == 2:
            total += 1 + (keys_batch[:, g[0]] == keys_batch[:, g[1]])
        else:
            sub = keys_batch[:, g]  # (B, k)
            eq_counts = (sub[:, :, None] == sub[:, None, :]).sum(axis=2)
            total += eq_counts.max(axis=1)
    return total, len(groups)


def score_trans_then_sub_batch(
    keys_batch: np.ndarray,
    sigmas_crib: np.ndarray,
    period: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute max crib matches and occupied residue count for Trans->Sub."""
    B = keys_batch.shape[0]
    if period == 1:
        eq_counts = (keys_batch[:, :, None] == keys_batch[:, None, :]).sum(axis=2)
        return eq_counts.max(axis=1).astype(np.int16), np.ones(B, dtype=np.int16)

    R = (sigmas_crib % period).astype(np.int16)
    codes = R * 26 + keys_batch
    code_counts = (codes[:, :, None] == codes[:, None, :]).sum(axis=2)

    total = np.zeros(B, dtype=np.int16)
    occupied = np.zeros(B, dtype=np.int16)
    for r in range(period):
        mask = R == r
        has_r = mask.any(axis=1)
        occupied += has_r
        r_max = np.where(mask, code_counts, 0).max(axis=1)
        total += r_max
    return total, occupied


class Tracker:
    """Tracks best overall hits, well-constrained hits (p<=12), excess, and 24/24 hits."""

    def __init__(self) -> None:
        self.best_overall: Hit | None = None
        self.best_p12: Hit | None = None
        self.best_excess: Hit | None = None
        self.perfect_hits: list[Hit] = []
        self.family_best: dict[str, Hit] = {}
        self.family_best_p12: dict[str, Hit] = {}
        self.total_transpositions_tested: int = 0
        self.total_configs_tested: int = 0

    def _is_better(self, cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.matches, cand.excess, -cand.period) > (
            cur.matches,
            cur.excess,
            -cur.period,
        )

    def _is_better_excess(self, cand: Hit, cur: Hit | None) -> bool:
        if cur is None:
            return True
        return (cand.excess, cand.matches, -cand.period) > (
            cur.excess,
            cur.matches,
            -cur.period,
        )

    def update(self, hit: Hit) -> None:
        if self._is_better(hit, self.best_overall):
            self.best_overall = hit
        if hit.period <= 12 and self._is_better(hit, self.best_p12):
            self.best_p12 = hit
        if self._is_better_excess(hit, self.best_excess):
            self.best_excess = hit
        if self._is_better(hit, self.family_best.get(hit.family)):
            self.family_best[hit.family] = hit
        if hit.period <= 12 and self._is_better(hit, self.family_best_p12.get(hit.family)):
            self.family_best_p12[hit.family] = hit
        if hit.matches == NUM_CRIBS and len(self.perfect_hits) < 50:
            self.perfect_hits.append(hit)


def evaluate_batch(
    family: str,
    descs: list[str],
    sigmas_full: list[list[int]],
    periods: tuple[int, ...],
    tracker: Tracker,
    test_trans_then_sub: bool = True,
) -> None:
    """Evaluate a batch of transpositions across alphabets, modes, orders, and periods."""
    B = len(sigmas_full)
    if B == 0:
        return
    tracker.total_transpositions_tested += B
    n_orders = 2 if test_trans_then_sub else 1
    # 2 alphabets * 3 modes (vig/var/beau) * n_orders * len(periods)
    tracker.total_configs_tested += B * 2 * 3 * n_orders * len(periods)

    sigmas_arr = np.array(sigmas_full, dtype=np.int32)
    sigmas_crib = sigmas_arr[:, CRIB_POS]  # (B, 24)

    for alpha_name in ("STD", "KRYPTOS"):
        c_mapped = CT_INT[alpha_name][sigmas_crib]
        p_crib = PT_CRIB_INT[alpha_name]
        keys_vig = (c_mapped - p_crib) % 26
        keys_beau = (c_mapped + p_crib) % 26

        for mode_name, keys_batch in (
            ("vigenere/variant", keys_vig),
            ("beaufort", keys_beau),
        ):
            # --- Sub -> Trans ---
            for period in periods:
                matches, occ = score_sub_then_trans_batch(keys_batch, period)
                best_idx = int(np.argmax(matches))
                best_m = int(matches[best_idx])
                tracker.update(
                    Hit(
                        family=family,
                        desc=descs[best_idx],
                        order="Sub->Trans",
                        alphabet=alpha_name,
                        mode=mode_name,
                        period=period,
                        matches=best_m,
                        occupied_residues=occ,
                        excess=best_m - occ,
                        sigma=sigmas_full[best_idx],
                    )
                )
                if best_m == NUM_CRIBS:
                    for idx in np.where(matches == NUM_CRIBS)[0]:
                        i_int = int(idx)
                        if i_int != best_idx:
                            tracker.update(
                                Hit(
                                    family=family,
                                    desc=descs[i_int],
                                    order="Sub->Trans",
                                    alphabet=alpha_name,
                                    mode=mode_name,
                                    period=period,
                                    matches=NUM_CRIBS,
                                    occupied_residues=occ,
                                    excess=NUM_CRIBS - occ,
                                    sigma=sigmas_full[i_int],
                                )
                            )

            # --- Trans -> Sub ---
            if test_trans_then_sub:
                for period in periods:
                    matches, occ_arr = score_trans_then_sub_batch(
                        keys_batch, sigmas_crib, period
                    )
                    excess_arr = matches - occ_arr
                    best_idx = int(np.argmax(matches * 32 + excess_arr))
                    best_m = int(matches[best_idx])
                    best_occ = int(occ_arr[best_idx])
                    tracker.update(
                        Hit(
                            family=family,
                            desc=descs[best_idx],
                            order="Trans->Sub",
                            alphabet=alpha_name,
                            mode=mode_name,
                            period=period,
                            matches=best_m,
                            occupied_residues=best_occ,
                            excess=best_m - best_occ,
                            sigma=sigmas_full[best_idx],
                        )
                    )
                    best_ex_idx = int(np.argmax(excess_arr * 32 + matches))
                    if best_ex_idx != best_idx:
                        em = int(matches[best_ex_idx])
                        eocc = int(occ_arr[best_ex_idx])
                        tracker.update(
                            Hit(
                                family=family,
                                desc=descs[best_ex_idx],
                                order="Trans->Sub",
                                alphabet=alpha_name,
                                mode=mode_name,
                                period=period,
                                matches=em,
                                occupied_residues=eocc,
                                excess=em - eocc,
                                sigma=sigmas_full[best_ex_idx],
                            )
                        )
                    if best_m == NUM_CRIBS:
                        for idx in np.where(matches == NUM_CRIBS)[0]:
                            i_int = int(idx)
                            if i_int != best_idx:
                                tracker.update(
                                    Hit(
                                        family=family,
                                        desc=descs[i_int],
                                        order="Trans->Sub",
                                        alphabet=alpha_name,
                                        mode=mode_name,
                                        period=period,
                                        matches=NUM_CRIBS,
                                        occupied_residues=int(occ_arr[i_int]),
                                        excess=NUM_CRIBS - int(occ_arr[i_int]),
                                        sigma=sigmas_full[i_int],
                                    )
                                )


# =============================================================================
# Keyword Corpora (Pure Cryptanalysis / Historical / Kryptos / German / Egyptian)
# =============================================================================

NICODEMUS_KEYWORDS: list[str] = sorted(
    {
        # Core Kryptos / K1-K3 / Sculpture
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "SHADOWFORCES",
        "ILLUSION", "IQLUSION", "NUANCE", "UNDERGROUND", "VIRTUALLY", "INVISIBLE",
        "DESPARATLY", "LUCID", "MEMORY", "DIGETAL", "INTERPRETATU", "IDBYROWS",
        "LAYERTWO", "ANTIPODES", "WHIRLPOOL", "LODESTONE", "MAGNETIC", "COMPASS",
        "COPPER", "GRANITE", "QUARTZ", "PETRIFIED", "SCULPTURE", "COORDINATES",
        "LATITUDE", "LONGITUDE", "MORSE", "CODE", "CIPHER", "ENIGMA", "SECRET",
        # Official Crib-related / Berlin / Cold War / CIA
        "EAST", "NORTH", "NORTHEAST", "EASTNORTHEAST", "BERLIN", "CLOCK",
        "BERLINCLOCK", "WELTZEITUHR", "ALEXANDERPLATZ", "CHECKPOINT", "CHARLIE",
        "BERLINWALL", "COLDWAR", "WALL", "FALL", "NOVEMBER", "LANGLEY", "AGENCY",
        "HEADQUARTERS", "INTELLIGENCE", "SANBORN", "SCHEIDT", "WEBSTER",
        "WILLIAMWEBSTER", "JIMSANBORN", "EDSCHEIDT", "ESPIONAGE", "CLANDESTINE",
        # Egypt / Howard Carter / K3 Context
        "EGYPT", "CARTER", "HOWARDCARTER", "TUTANKHAMUN", "PHARAOH", "PYRAMID",
        "LUXOR", "THEBES", "CAIRO", "SPHINX", "OBELISK", "ROSETTA", "CHAMPOLLION",
        "HIEROGLYPH", "ARCHAEOLOGY", "EXCAVATION", "TREASURE", "CANDLE", "FLAME",
        "CHAMBER", "TOMB", "PASSAGE", "BURIED", "CONCEALED", "HIDDEN", "MYSTERY",
        # Cipher / Nicodemus specific
        "NICODEMUS", "KRYPTON", "KRYPTOLOGY", "VIGENERE", "BEAUFORT", "QUAGMIRE",
        "COLUMNAR", "PERIODIC", "TRANSPOSE", "KEYSTONE",
    }
)

WIDE_KEYWORDS_9_14: list[str] = sorted(
    {
        kw
        for kw in [
            # Kryptos & Sculpture (9..14)
            "PALIMPSEST", "BERLINCLOCK", "EASTNORTHEAST", "NORTHEAST",
            "UNDERGROUND", "INVISIBLE", "VIRTUALLY", "DESPARATLY",
            "COORDINATES", "LONGITUDE", "LODESTONE", "LODESTONES",
            "ANTIPODES", "SCULPTURE", "PETRIFIED", "WHIRLPOOL",
            "INTERPRETATU", "SHADOWFORCES", "HEADQUARTERS", "INTELLIGENCE",
            "HOWARDCARTER", "WILLIAMWEBSTER", "JIMSANBORN", "EDSCHEIDT",
            "EDWARDMSCHEIDT", "JAMESMSANBORN", "NORTHWEST", "SOUTHEAST",
            "SOUTHWEST", "NORTHEASTERLY", "SUBTLETY", "SUBTLETIES",
            "MAGNETISM", "GEOMAGNETIC", "DECLINATION", "INCLINATION",
            "DIRECTIONAL", "AZIMUTHAL", "ELEVATION", "MERIDIANS",
            "GREENWICH", "OBSERVATORY", "CHRONOMETER", "HOURGLASS",
            "CLOCKWORK", "MECHANISM", "REVELATION", "PERCEPTION",
            "DECEPTION", "ILLUSIONS", "REFLECTION", "TRANSPARENT",
            "TRANSLUCENT", "OBSCURITY", "KNOWLEDGE", "INFORMATION",
            "COMMUNICATION", "CONFIDENTIAL", "CLASSIFIED", "TOPSECRET",
            # Berlin / German (9..14)
            "WELTZEITUHR", "ALEXANDERPLATZ", "BRANDENBURG", "FERNSEHTURM",
            "CHARLOTTENBURG", "POTSDAMER", "FRIEDRICH", "UNTERDENLINDEN",
            "REICHSTAG", "MAUERFALL", "OSTBERLIN", "WESTBERLIN",
            "DEUTSCHLAND", "GEHEIMNIS", "VERSCHLUESSEL", "SCHLUESSEL",
            "NACHRICHT", "MAGNETFELD", "KOMPASSNADEL", "SONNENUHR",
            "ZEITMESSUNG", "SCHATTENWURF", "VERBORGEN", "UNSICHTBAR",
            "GEDAECHTNIS", "CHECKPOINT", "BERLINWALL", "IRONCURTAIN",
            "BUNDESREPUBLIK", "HAUPTSTADT", "ZENTRALUHR", "UHRZEIGER",
            # Egyptian / Archaeology (9..14)
            "TUTANKHAMUN", "CHAMPOLLION", "HIEROGLYPH", "HIEROGLYPHS",
            "ARCHAEOLOGY", "EXCAVATION", "ALEXANDRIA", "CLEOPATRA",
            "NEFERTITI", "AKHENATEN", "HATSHEPSUT", "SARCOPHAGUS",
            "CARTOUCHE", "NECROPOLIS", "ANTECHAMBER", "UNDERWORLD",
            "IMMORTALITY", "INSCRIPTION", "PAPYRUSROLL", "PYRAMIDION",
            "BENBENSTONE", "DISCOVERY", "WONDERFUL", "CANDLELIGHT",
            "CONCEALED", "LABYRINTH", "CATACOMBS", "MONOLITHIC",
            "CHRONOLOGY", "ANTIQUITY", "PHARAONIC", "EGYPTOLOGY",
            # Cryptology / Intelligence / Cold War (9..14)
            "CIPHERTEXT", "PLAINTEXT", "TRANSPOSITION", "SUBSTITUTION",
            "CRYPTOGRAPHY", "CRYPTANALYSIS", "ENCIPHERMENT", "DECIPHERMENT",
            "KRYPTOGRAPHIE", "KRYPTOLOGY", "CRYPTOLOGY", "NICODEMUS",
            "WASHINGTON", "GEORGEBUSH", "ESPIONAGE", "CLANDESTINE",
            "COVERTACTION", "COLDWARERA", "SURVEILLANCE", "RECONNAISSANCE",
            "SATELLITE", "TELEGRAPH", "TRANSMISSION", "FREQUENCY",
            "PENTAGONAL", "INTERCEPT", "DECRYPTION", "ENCRYPTION",
            "ALGORITHMS", "POLYBIUSQ", "STEGANOGRAPHY", "CODEBREAKER",
        ]
        if 9 <= len(kw) <= 14 and kw.isalpha()
    }
)

DOUBLE_COL_KEYWORDS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "BERLIN", "CLOCK",
    "BERLINCLOCK", "EASTNORTHEAST", "SANBORN", "SCHEIDT", "LANGLEY",
    "CARTER", "EGYPT", "NORTHEAST", "WELTZEITUHR", "MAGNETIC",
    "COMPASS", "LODESTONE", "UNDERGROUND", "ILLUSION", "INVISIBLE",
    "VIRTUALLY", "DESPARATLY", "ANTIPODES", "SCULPTURE", "CHECKPOINT",
    "BERLINWALL", "ENIGMA", "NICODEMUS", "WEBSTER",
]


# =============================================================================
# Self-Test (Round-Trip Verification of Nicodemus & Columnar)
# =============================================================================

def verify_implementations() -> None:
    """Verify Nicodemus and Columnar encryption/decryption round-trip on 97 chars."""
    test_pt = (
        "THISISATESTPLAINTEXTEASTNORTHEASTWITHKNOWNCRIBS"
        "FORKRYPTOSKFOURABERLINCLOCKVERIFICATIONTESTINGXYZABCD"
    )[:N]
    assert len(test_pt) == N
    kw = "KRYPTOS"
    w = len(kw)
    col_order = keyword_to_col_order(kw, STD_ALPHABET)
    for bs in (3, 5, 7, 14):
        m = vigenere_encrypt(test_pt, kw, alphabet=STD_ALPHABET)
        pi = nicodemus_pi(w, col_order, bs, length=N)
        assert len(pi) == N and sorted(pi) == list(range(N))
        ct = "".join(m[j] for j in pi)
        sigma = invert_perm(pi)
        m_rec = "".join(ct[sigma[i]] for i in range(N))
        pt_rec = vigenere_decrypt(m_rec, kw, alphabet=STD_ALPHABET)
        assert pt_rec == test_pt, f"Nicodemus round-trip failed for bs={bs}"

    # Verify columnar pad_start=False and pad_start=True
    for w_col in (9, 11, 14):
        perm = tuple(reversed(range(w_col)))
        for ps in (False, True):
            pi = columnar_pi(w_col, perm, length=N, pad_start=ps)
            assert len(pi) == N and sorted(pi) == list(range(N))
            sigma = invert_perm(pi)
            assert [pi[sigma[i]] for i in range(N)] == list(range(N))


# =============================================================================
# Part A1: ACA Nicodemus (Keywords, exact + analytical)
# =============================================================================

def run_nicodemus_keywords(tracker: Tracker) -> tuple[int, Hit | None]:
    """Test ACA Nicodemus on 75+ Kryptos/historical keywords (widths 4..16)."""
    block_sizes = (3, 4, 5, 6, 7, 8, 10, 14)
    best_exact: Hit | None = None
    exact_tested = 0

    # Group analytical transpositions by width w so we evaluate at period p = w
    by_width: dict[int, tuple[list[str], list[list[int]]]] = {}
    seen_sigmas: set[tuple[int, tuple[int, ...]]] = set()

    for kw in NICODEMUS_KEYWORDS:
        w = len(kw)
        if not (4 <= w <= 16):
            continue
        for ord_name, ord_alpha in ALPHABETS.items():
            col_order = keyword_to_col_order(kw, ord_alpha)
            for bs in block_sizes:
                pi = nicodemus_pi(w, col_order, bs)
                sigma = invert_perm(pi)

                # 1. Exact keyword decryption (Sub->Trans, true Nicodemus)
                m_text = "".join(K4_CIPHERTEXT[sigma[i]] for i in range(N))
                for alpha_name, alpha in ALPHABETS.items():
                    for mode_name, dec_fn in (
                        ("vigenere", vigenere_decrypt),
                        ("beaufort", beaufort_decrypt),
                        ("variant", variant_beaufort_decrypt),
                    ):
                        pt = dec_fn(m_text, kw, alphabet=alpha)
                        m_cnt, _ = check_cribs(pt)
                        exact_tested += 1
                        if best_exact is None or m_cnt > best_exact.matches:
                            best_exact = Hit(
                                family="Nicodemus_ExactKW",
                                desc=f"nico_kw={kw}_ord{ord_name}_bs{bs}",
                                order="Sub->Trans",
                                alphabet=alpha_name,
                                mode=mode_name,
                                period=w,
                                matches=m_cnt,
                                occupied_residues=w,
                                excess=m_cnt - w,
                                sigma=sigma,
                                fixed_key=kw,
                            )
                        if m_cnt == NUM_CRIBS:
                            tracker.update(
                                Hit(
                                    family="Nicodemus_ExactKW",
                                    desc=f"nico_kw={kw}_ord{ord_name}_bs{bs}",
                                    order="Sub->Trans",
                                    alphabet=alpha_name,
                                    mode=mode_name,
                                    period=w,
                                    matches=m_cnt,
                                    occupied_residues=w,
                                    excess=m_cnt - w,
                                    sigma=sigma,
                                    fixed_key=kw,
                                )
                            )

                # 2. Queue for analytical period=w evaluation (fwd & inv)
                for tag, sig in (("fwd", sigma), ("inv", pi)):
                    key = (w, tuple(sig))
                    if key not in seen_sigmas:
                        seen_sigmas.add(key)
                        descs_w, sigs_w = by_width.setdefault(w, ([], []))
                        descs_w.append(f"nico_kw={kw}_ord{ord_name}_bs{bs}_{tag}")
                        sigs_w.append(sig)

    tracker.total_configs_tested += exact_tested
    for w, (descs_w, sigs_w) in sorted(by_width.items()):
        evaluate_batch(
            "Nicodemus_KW_Analytical",
            descs_w,
            sigs_w,
            periods=(w,),
            tracker=tracker,
            test_trans_then_sub=True,
        )
    return exact_tested, best_exact


# =============================================================================
# Part A2: ACA Nicodemus Exhaustive w=3..7
# =============================================================================

def run_nicodemus_exhaustive(tracker: Tracker) -> dict[str, int]:
    """Exhaustive ALL w! permutations for w=3..7 with block_size in (3,4,5,6,7)."""
    block_sizes = (3, 4, 5, 6, 7)
    counts: dict[str, int] = {}
    BATCH_SIZE = 4096

    for w in range(3, 8):
        descs: list[str] = []
        sigmas: list[list[int]] = []
        w_count = 0

        def flush() -> None:
            if sigmas:
                evaluate_batch(
                    "Nicodemus_Exhaustive",
                    descs,
                    sigmas,
                    periods=(w,),
                    tracker=tracker,
                    test_trans_then_sub=True,
                )
                descs.clear()
                sigmas.clear()

        for perm in permutations(range(w)):
            for bs in block_sizes:
                pi = nicodemus_pi(w, perm, bs)
                sigma = invert_perm(pi)
                descs.append(f"nico_w{w}_bs{bs}_fwd_{perm}")
                sigmas.append(sigma)
                descs.append(f"nico_w{w}_bs{bs}_inv_{perm}")
                sigmas.append(pi)
                w_count += 2
                if len(sigmas) >= BATCH_SIZE:
                    flush()
        flush()
        counts[f"w={w}"] = w_count
    return counts


# =============================================================================
# Part B1: Wide Columnar (w = 9..14) with 120+ Keywords
# =============================================================================

def run_wide_columnar_keywords(tracker: Tracker) -> int:
    """Test 120+ Kryptos/historical/English/German/Egyptian keywords (len 9..14)."""
    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()

    for kw in WIDE_KEYWORDS_9_14:
        w = len(kw)
        for ord_name, ord_alpha in ALPHABETS.items():
            col_order = keyword_to_col_order(kw, ord_alpha)
            for pad_start in (False, True):
                pi = columnar_pi(w, col_order, pad_start=pad_start)
                sigma = invert_perm(pi)
                ps_tag = "padS" if pad_start else "padE"
                for tag, sig in (("fwd", sigma), ("inv", pi)):
                    t = tuple(sig)
                    if t not in seen:
                        seen.add(t)
                        descs.append(f"wcol_kw={kw}_w{w}_{ord_name}_{ps_tag}_{tag}")
                        sigmas.append(sig)

    evaluate_batch(
        "WideCol_Keywords",
        descs,
        sigmas,
        periods=WIDE_PERIODS,
        tracker=tracker,
        test_trans_then_sub=True,
    )
    return len(sigmas)


# =============================================================================
# Part B2: Wide Columnar (w = 9..14) - 10,000 Structured + Random Permutations
# =============================================================================

def generate_structured_perms(w: int) -> list[tuple[str, tuple[int, ...]]]:
    """Generate structured column permutations for width w."""
    out: list[tuple[str, tuple[int, ...]]] = []
    seen: set[tuple[int, ...]] = set()

    def add(label: str, p: tuple[int, ...]) -> None:
        if p not in seen:
            seen.add(p)
            out.append((label, p))

    base = tuple(range(w))
    add("id", base)
    add("rev", tuple(reversed(base)))

    # Cyclic shifts & reversed cyclic shifts
    for s in range(1, w):
        add(f"rot{s}", tuple((i + s) % w for i in range(w)))
        add(f"revrot{s}", tuple((w - 1 - i + s) % w for i in range(w)))

    # Coprime stride (affine) permutations: (a*i + b) mod w
    for a in range(2, w):
        if math.gcd(a, w) == 1:
            for b in range(w):
                add(f"aff_{a}_{b}", tuple((a * i + b) % w for i in range(w)))

    # Evens-then-odds, odds-then-evens, alternating outside-in / inside-out
    add("evens_odds", tuple(range(0, w, 2)) + tuple(range(1, w, 2)))
    add("odds_evens", tuple(range(1, w, 2)) + tuple(range(0, w, 2)))
    out_in: list[int] = []
    lo, hi = 0, w - 1
    while lo <= hi:
        out_in.append(lo)
        if lo != hi:
            out_in.append(hi)
        lo += 1
        hi -= 1
    add("outside_in", tuple(out_in))
    add("inside_out", tuple(reversed(out_in)))

    # Half-swap and pairwise swaps
    mid = w // 2
    add("half_swap", base[mid:] + base[:mid])
    pw = list(base)
    for i in range(0, w - 1, 2):
        pw[i], pw[i + 1] = pw[i + 1], pw[i]
    add("pair_swap", tuple(pw))

    return out


def run_wide_columnar_sampled(tracker: Tracker, total_target: int = 10_000) -> dict[str, int]:
    """Test 10,000 structured + random column permutations across w=9..14 (p=1..15)."""
    rng = random.Random(20260409)
    widths = list(range(9, 15))
    per_w_base = total_target // len(widths)
    remainder = total_target % len(widths)
    counts: dict[str, int] = {}
    BATCH_SIZE = 1024

    descs: list[str] = []
    sigmas: list[list[int]] = []

    def flush() -> None:
        if sigmas:
            evaluate_batch(
                "WideCol_Sampled",
                descs,
                sigmas,
                periods=WIDE_PERIODS,
                tracker=tracker,
                test_trans_then_sub=True,
            )
            descs.clear()
            sigmas.clear()

    for idx_w, w in enumerate(widths):
        target_w = per_w_base + (1 if idx_w < remainder else 0)
        struct = generate_structured_perms(w)
        used: set[tuple[int, ...]] = set()
        items: list[tuple[str, tuple[int, ...]]] = []

        for label, perm in struct:
            if len(items) >= target_w:
                break
            used.add(perm)
            items.append((label, perm))

        rand_idx = 0
        while len(items) < target_w:
            arr = list(range(w))
            rng.shuffle(arr)
            perm = tuple(arr)
            if perm not in used:
                used.add(perm)
                items.append((f"rnd{rand_idx}", perm))
                rand_idx += 1

        for label, perm in items:
            pi = columnar_pi(w, perm, pad_start=False)
            sigma = invert_perm(pi)
            descs.append(f"wcol_w{w}_{label}_fwd")
            sigmas.append(sigma)
            if len(sigmas) >= BATCH_SIZE:
                flush()

        counts[f"w={w}"] = len(items)
    flush()
    return counts


# =============================================================================
# Part C: Double Columnar with Non-Standard / Kryptos Keywords
# =============================================================================

def run_double_columnar(tracker: Tracker) -> int:
    """Test 30x30=900 ordered Kryptos keyword pairs (fwd & inv) + periodic Sub p=1..15."""
    single_pis: list[tuple[str, list[int]]] = []
    for kw in DOUBLE_COL_KEYWORDS:
        col_order = keyword_to_col_order(kw, STD_ALPHABET)
        single_pis.append((kw, columnar_pi(len(kw), col_order, pad_start=False)))

    descs: list[str] = []
    sigmas: list[list[int]] = []
    seen: set[tuple[int, ...]] = set()
    BATCH_SIZE = 1024
    total_unique = 0

    def flush() -> None:
        if sigmas:
            evaluate_batch(
                "DoubleCol_KW",
                descs,
                sigmas,
                periods=WIDE_PERIODS,
                tracker=tracker,
                test_trans_then_sub=True,
            )
            descs.clear()
            sigmas.clear()

    for kw1, pi1 in single_pis:
        for kw2, pi2 in single_pis:
            comp = compose_pi(pi2, pi1)
            sigma = invert_perm(comp)
            for tag, sig in (("fwd", sigma), ("inv", comp)):
                t = tuple(sig)
                if t not in seen:
                    seen.add(t)
                    descs.append(f"dcol_{kw1}_then_{kw2}_{tag}")
                    sigmas.append(sig)
                    total_unique += 1
                    if len(sigmas) >= BATCH_SIZE:
                        flush()
    flush()
    return total_unique


def format_hit(hit: Hit) -> str:
    key, pt, _ = decrypt_candidate(
        hit.sigma, hit.order, hit.alphabet, hit.mode, hit.period, fixed_key=hit.fixed_key
    )
    m_check, tot = check_cribs(pt)
    ioc = index_of_coincidence(pt)
    chi2 = chi_squared_english(pt)
    ll = monogram_log_likelihood(pt)
    return (
        f"[{hit.family}] {hit.desc} | {hit.order} | {hit.alphabet} {hit.mode} | "
        f"p={hit.period} | cribs={hit.matches}/{tot} (verify={m_check}/{tot}, "
        f"occ={hit.occupied_residues}, excess=+{hit.excess}) | "
        f"IoC={ioc:.4f} chi2={chi2:.1f} ll={ll:.3f} | key={key} | "
        f"PT={pt[:45]}..."
    )


def main() -> None:
    t0 = time.perf_counter()
    verify_implementations()
    tracker = Tracker()

    print("=== Experiment H09: Nicodemus Cipher & Wide/Double Columnar for K4 ===")
    print(
        f"Keyword corpora: Nicodemus={len(NICODEMUS_KEYWORDS)} (w=4..16), "
        f"WideCol={len(WIDE_KEYWORDS_9_14)} (w=9..14), "
        f"DoubleCol={len(DOUBLE_COL_KEYWORDS)}x{len(DOUBLE_COL_KEYWORDS)}"
    )

    t1 = time.perf_counter()
    exact_tested, best_exact = run_nicodemus_keywords(tracker)
    t2 = time.perf_counter()
    print(f"[A1] Nicodemus Keywords done in {t2 - t1:.2f}s (exact decryptions={exact_tested:,})")
    if best_exact:
        print("     Best exact-keyword Nicodemus:", format_hit(best_exact))

    nico_counts = run_nicodemus_exhaustive(tracker)
    t3 = time.perf_counter()
    print(f"[A2] Nicodemus Exhaustive w=3..7 done in {t3 - t2:.2f}s: {nico_counts}")

    wcol_kw_count = run_wide_columnar_keywords(tracker)
    t4 = time.perf_counter()
    print(f"[B1] Wide Columnar Keywords (w=9..14) done in {t4 - t3:.2f}s: {wcol_kw_count:,} unique transpositions")

    wcol_samp_counts = run_wide_columnar_sampled(tracker, total_target=10_000)
    t5 = time.perf_counter()
    print(f"[B2] Wide Columnar Sampled (10,000 perms, w=9..14) done in {t5 - t4:.2f}s: {wcol_samp_counts}")

    dcol_count = run_double_columnar(tracker)
    t6 = time.perf_counter()
    print(f"[C ] Double Columnar Keywords (30x30) done in {t6 - t5:.2f}s: {dcol_count:,} unique transpositions")

    print("\n--- Summary ---")
    print(f"Total transpositions tested : {tracker.total_transpositions_tested:,}")
    print(f"Total cipher configs tested : {tracker.total_configs_tested:,}")
    print(f"Total elapsed time          : {t6 - t0:.2f}s")

    print("\n--- Best Hits by Family (all periods) ---")
    for fam, h in tracker.family_best.items():
        print(" ", format_hit(h))

    print("\n--- Best Hits by Family (well-constrained p<=12) ---")
    for fam, h in tracker.family_best_p12.items():
        print(" ", format_hit(h))

    print("\n--- Overall Best ---")
    if tracker.best_overall:
        print("  Overall best        :", format_hit(tracker.best_overall))
    if tracker.best_p12:
        print("  Best p<=12          :", format_hit(tracker.best_p12))
    if tracker.best_excess:
        print("  Best excess         :", format_hit(tracker.best_excess))

    print(f"\n--- Perfect 24/24 Hits: {len(tracker.perfect_hits)} ---")
    for h in tracker.perfect_hits[:10]:
        print(" ", format_hit(h))


if __name__ == "__main__":
    main()
