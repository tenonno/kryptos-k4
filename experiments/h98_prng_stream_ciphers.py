"""Experiment H98: Hand-Computable Pseudorandom Stream Ciphers for Kryptos K4.

Models CIA / hand-computable stream ciphers with flat Index of Coincidence and
zero short-period autocorrelation:

  Part A: RC4-26 (26-Element State Stream Cipher)
    - Classic RC4 KSA + PRGA on a 26-element array S (STD and KRYPTOS initial states).
    - Seeded with ~155 Kryptos/Berlin/CIA keywords (STD & KRYPTOS key encodings)
      plus all 1-char & 2-char keys (26 + 676 = 702 keys).
    - Drop-N in 0..26, applied via Vig/Beau/Var x (STD & KRYPTOS).

  Part B: Solitaire / Pontifex Cipher (28-Card & 54-Card Decks)
    - Bruce Schneier's exact Solitaire (Pontifex) algorithm on both:
        * 28-card deck (A..Z + Joker A=27, Joker B=28)
        * 54-card standard deck (1..52 + Joker A=53, Joker B=54, mod 26)
    - Keyed by ~155 Kryptos/Berlin/CIA keywords, plus unkeyed STD/KRYPTOS
      initial decks (and reversed decks), drop-N in 0..20.
    - Applied via Vig/Beau/Var x (STD & KRYPTOS) under both canonical 1-based
      (A=1..Z=26 -> shift k % 26) and 0-based ((k - 1) % 26) output conventions.

  Part C: Exhaustive LCG & Mod-Prime Stream Generators
    - x_{n+1} = (a * x_n + b) mod M, keystream k_n = x_n mod 26.
    - Exhaustive (a, b, x_0) for M in {26, 27, 29, 31}.
    - Full-period / structured (a, b, x_0) for M in {37, 53, 97, 101}
      (a = 1 with b != 0, and all primitive roots a mod M with all b, x_0).
    - Applied via Vig/Beau/Var x (STD & KRYPTOS).

  Part D: 2-Tap Additive / Lagged-Fibonacci PRNG
    - D1: Exhaustive (x_0, x_1) in 0..25^2 (676 seeds) x c in 0..25 for a=1, b=2
          (x_{n-1} + x_{n-2} + c, x_{n-1} - x_{n-2} + c, x_{n-2} - x_{n-1} + c) mod 26.
    - D2: Exhaustive general 2-tap linear recurrence
          x_n = (m1 * x_{n-1} + m2 * x_{n-2}) mod 26 for m1, m2 in 1..25, all 676 seeds.
    - D3: Kryptos keyword-seeded Lagged-Fibonacci x_n = (x_{n-a} +/- x_{n-b} + c) mod 26
          for all 1 <= a < b <= 12, c in 0..25, start offsets 0 and b.

Pure cryptanalysis only.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import gcd
from pathlib import Path
import sys
import time
import numpy as np

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
)

N = len(K4_CIPHERTEXT)
assert N == 97

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_POS_LIST = [int(i) for i in CRIB_POS]
assert len(CRIB_POS) == 24

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

KRYPTOS_INIT_STATE = [STD_IDX[ch] for ch in KRYPTOS_ALPHABET]
STD_INIT_STATE = list(range(26))

MODE_NAMES = (
    "STD-Vig",
    "STD-Beau",
    "STD-Var",
    "KRY-Vig",
    "KRY-Beau",
    "KRY-Var",
)

# ~160 Kryptos / K1-K3 / Berlin / CIA / Cold War / Crypto keywords (pure cryptanalysis)
RAW_KEYWORDS = [
    # Core Kryptos / K1-K3
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "FORCES", "LUCID", "MEMORY",
    "ILLUSION", "IQLUSION", "NUANCE", "ABSENCE", "LIGHT", "INVISIBLE", "VIRTUALLY",
    "UNDERGRUUND", "UNDERGROUND", "TOTALLY", "MAGNETIC", "FIELD", "INFORMATION",
    "GATHERED", "TRANSMITTED", "LOCATION", "UNKNOWN", "LANGLEY", "DESPARATLY",
    "DESPERATELY", "SLOWLY", "REMAINS", "PASSAGE", "DEBRIS", "ENCUMBERED", "LOWER",
    "DOORWAY", "TREMBLING", "HANDS", "BREACH", "CANDLE", "FLAME", "FLICKER",
    "CHAMBER", "MIST", "DETAILS", "EMERGED", "WONDERFUL", "THINGS", "TUTANKHAMUN",
    "CARTER", "HOWARDCARTER", "EGYPT", "VALLEY", "KINGS", "TOMB", "ARCHAEOLOGY",
    "DIGETAL", "INTERPRETATIU", "LAYER", "LAYERTWO", "IDBYROWS", "SOS", "RQ",
    "YAR", "DYAHR", "ENDYAHR", "OBKR", "KCAR",
    # Official cribs & Berlin / Compass / Clock themes
    "BERLIN", "CLOCK", "BERLINCLOCK", "MENGENLEHREUHR", "WELTZEITUHR",
    "ALEXANDERPLATZ", "EAST", "NORTH", "NORTHEAST", "EASTNORTHEAST", "COMPASS",
    "LODESTONE", "WALL", "BERLINWALL", "CHECKPOINT", "CHARLIE", "BRANDENBURG",
    "POTSDAM", "SPREE", "TIERGARTEN", "ZEIT", "UHR", "STUNDE", "MINUTE", "SECOND",
    "TIME", "ZONE", "MERIDIAN", "AZIMUTH", "BEARING", "MAGNETICNORTH", "TRUENORTH",
    "COORDINATES", "LATITUDE", "LONGITUDE", "NORTHWEST", "SOUTHEAST", "SOUTHWEST",
    "WEST", "SOUTH", "POINT", "NEEDLE", "DECLINATION",
    # People / CIA / Sculpture / Cold War
    "SANBORN", "JIMSANBORN", "SCHEIDT", "EDSCHEIDT", "WEBSTER", "WILLIAMWEBSTER",
    "CIA", "CENTRAL", "INTELLIGENCE", "AGENCY", "HEADQUARTERS", "VIRGINIA",
    "MCLEAN", "WASHINGTON", "COLDWAR", "ESPIONAGE", "SECRET", "CIPHER", "CODE",
    "ENIGMA", "MATRIX", "TABLEAU", "VIGENERE", "BEAUFORT", "VERNAM", "ONETIME",
    "STREAM", "SOLITAIRE", "PONTIFEX", "SCHNEIER", "CRYPTONOMICON", "RCFOUR",
    "RIVEST", "FIBONACCI", "LUCAS", "MORSE", "WHIRLPOOL", "COPPER", "GRANITE",
    "PETRIFIED", "WOOD", "WATER", "POOL", "FOUNTAIN", "COURTYARD", "ANTIPODES",
    "CYRILLIC", "PROJECTOR", "MEDUSA", "SCULPTURE", "MYSTERY", "RIDDLE", "PUZZLE",
    "HIDDEN", "BURIED", "TREASURE", "KEY", "KEYSTONE", "PHOENIX", "SPHINX",
    "OBELISK", "PYRAMID", "LABYRINTH", "ORACLE", "CHRONOS", "KRONOS", "HOROLOGY",
    "PENDULUM", "SUNDIAL", "SOLSTICE", "EQUINOX", "ECLIPSE", "POLARIS", "ORION",
    "ZODIAC", "ALPHABET", "QUAGMIRE", "PERMUTATION", "RANDOM", "PSEUDORANDOM",
]

# Deduplicate preserving order
_seen_kw: set[str] = set()
KEYWORDS: list[str] = []
for _kw in RAW_KEYWORDS:
    _clean = "".join(c for c in _kw.upper() if c in STD_IDX)
    if _clean and _clean not in _seen_kw:
        _seen_kw.add(_clean)
        KEYWORDS.append(_clean)


def build_targets(ciphertext: str, crib_chars: dict[int, str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (6, 24) target keystream values at crib positions and CT arrays for STD/KRYPTOS."""
    ct_std = np.array([STD_IDX[c] for c in ciphertext], dtype=np.int32)
    ct_kry = np.array([KRY_IDX[c] for c in ciphertext], dtype=np.int32)

    positions = sorted(crib_chars.keys())
    targets = np.zeros((6, len(positions)), dtype=np.uint8)
    for idx_pos, pos in enumerate(positions):
        ch_p = crib_chars[pos]
        c_s, p_s = int(ct_std[pos]), STD_IDX[ch_p]
        c_k, p_k = int(ct_kry[pos]), KRY_IDX[ch_p]
        targets[0, idx_pos] = (c_s - p_s) % 26  # STD-Vig:  P = (C - K) mod 26
        targets[1, idx_pos] = (c_s + p_s) % 26  # STD-Beau: P = (K - C) mod 26
        targets[2, idx_pos] = (p_s - c_s) % 26  # STD-Var:  P = (C + K) mod 26
        targets[3, idx_pos] = (c_k - p_k) % 26  # KRY-Vig
        targets[4, idx_pos] = (c_k + p_k) % 26  # KRY-Beau
        targets[5, idx_pos] = (p_k - c_k) % 26  # KRY-Var
    return targets, ct_std, ct_kry


K4_TARGETS, K4_CT_STD, K4_CT_KRY = build_targets(K4_CIPHERTEXT, CRIB_CHARS)


def decrypt_from_ks(ks97: np.ndarray, mode_idx: int, ct_std: np.ndarray = K4_CT_STD, ct_kry: np.ndarray = K4_CT_KRY) -> str:
    """Decrypt 97-char ciphertext with 97-element uint8/int32 keystream ks97 in mode_idx (0..5)."""
    k = ks97.astype(np.int32)
    if mode_idx == 0:
        p = (ct_std - k) % 26
        alph = STD_ALPHABET
    elif mode_idx == 1:
        p = (k - ct_std) % 26
        alph = STD_ALPHABET
    elif mode_idx == 2:
        p = (ct_std + k) % 26
        alph = STD_ALPHABET
    elif mode_idx == 3:
        p = (ct_kry - k) % 26
        alph = KRYPTOS_ALPHABET
    elif mode_idx == 4:
        p = (k - ct_kry) % 26
        alph = KRYPTOS_ALPHABET
    elif mode_idx == 5:
        p = (ct_kry + k) % 26
        alph = KRYPTOS_ALPHABET
    else:
        raise ValueError(f"Invalid mode_idx: {mode_idx}")
    return "".join(alph[int(v)] for v in p)


def encrypt_from_ks(plaintext: str, ks97: np.ndarray, mode_idx: int) -> str:
    """Encrypt 97-char plaintext with 97-element keystream ks97 in mode_idx (0..5)."""
    alph = STD_ALPHABET if mode_idx < 3 else KRYPTOS_ALPHABET
    idx = STD_IDX if mode_idx < 3 else KRY_IDX
    p = np.array([idx[c] for c in plaintext], dtype=np.int32)
    k = ks97.astype(np.int32)
    sub = mode_idx % 3
    if sub == 0:    # Vig:  C = (P + K) mod 26
        c = (p + k) % 26
    elif sub == 1:  # Beau: C = (K - P) mod 26
        c = (k - p) % 26
    else:           # Var:  C = (P - K) mod 26
        c = (p - k) % 26
    return "".join(alph[int(v)] for v in c)


@dataclass
class PartStats:
    name: str
    tested: int = 0
    crib_best: int = 0
    crib_best_desc: str = ""
    crib_best_pt: str = ""
    crib_best_ioc: float = 0.0
    best_ioc: float = 0.0
    best_ioc_desc: str = ""
    best_ioc_crib: int = 0
    best_ioc_pt: str = ""
    elapsed: float = 0.0

    def consider(self, crib: int, desc: str, pt: str) -> None:
        ioc = index_of_coincidence(pt)
        if crib > self.crib_best or (crib == self.crib_best and ioc > self.crib_best_ioc):
            self.crib_best = crib
            self.crib_best_desc = desc
            self.crib_best_pt = pt
            self.crib_best_ioc = ioc
        if ioc > self.best_ioc or (ioc == self.best_ioc and crib > self.best_ioc_crib):
            self.best_ioc = ioc
            self.best_ioc_desc = desc
            self.best_ioc_crib = crib
            self.best_ioc_pt = pt


# ---------------------------------------------------------------------------
# Part A: RC4-26 (26-Element State Stream Cipher)
# ---------------------------------------------------------------------------

def rc4_26_keystream(key_vals: list[int], length: int, init_state: list[int]) -> list[int]:
    """Classic RC4 KSA + PRGA over a 26-element state array."""
    S = init_state.copy()
    klen = len(key_vals)
    j = 0
    for i in range(26):
        j = (j + S[i] + key_vals[i % klen]) % 26
        S[i], S[j] = S[j], S[i]

    out = [0] * length
    i = 0
    j = 0
    for t in range(length):
        i = (i + 1) % 26
        j = (j + S[i]) % 26
        S[i], S[j] = S[j], S[i]
        out[t] = S[(S[i] + S[j]) % 26]
    return out


def run_part_a(targets: np.ndarray = K4_TARGETS, ct_std: np.ndarray = K4_CT_STD, ct_kry: np.ndarray = K4_CT_KRY) -> PartStats:
    t0 = time.perf_counter()
    stats = PartStats(name="Part A: RC4-26")
    max_drop = 26
    stream_len = N + max_drop

    # Build key list: (label, key_vals, init_state)
    jobs: list[tuple[str, list[int], list[int]]] = []
    for kw in KEYWORDS:
        kv_std = [STD_IDX[c] for c in kw]
        kv_kry = [KRY_IDX[c] for c in kw]
        jobs.append((f"init=STD,kenc=STD,key={kw}", kv_std, STD_INIT_STATE))
        jobs.append((f"init=KRY,kenc=STD,key={kw}", kv_std, KRYPTOS_INIT_STATE))
        jobs.append((f"init=STD,kenc=KRY,key={kw}", kv_kry, STD_INIT_STATE))

    # All 1-char (26) and 2-char (676) keys = 702 keys
    for a in range(26):
        ch1 = STD_ALPHABET[a]
        jobs.append((f"init=STD,key={ch1}", [a], STD_INIT_STATE))
        jobs.append((f"init=KRY,key={ch1}", [a], KRYPTOS_INIT_STATE))
    for a in range(26):
        ca = STD_ALPHABET[a]
        for b in range(26):
            cb = STD_ALPHABET[b]
            jobs.append((f"init=STD,key={ca}{cb}", [a, b], STD_INIT_STATE))
            jobs.append((f"init=KRY,key={ca}{cb}", [a, b], KRYPTOS_INIT_STATE))

    # Generate all keystreams
    B = len(jobs)
    ks_mat = np.empty((B, stream_len), dtype=np.uint8)
    for idx, (_, kv, init_s) in enumerate(jobs):
        ks_mat[idx] = rc4_26_keystream(kv, stream_len, init_s)

    # Vectorized crib evaluation across all drops 0..26 and 6 cipher modes
    for drop in range(max_drop + 1):
        ks_crib = ks_mat[:, CRIB_POS + drop]  # (B, 24)
        matches = (ks_crib[:, None, :] == targets[None, :, :]).sum(axis=2)  # (B, 6)
        stats.tested += B * 6

        # Evaluate IoC on all hits >= 5 (and also always track the batch maximum)
        max_m = int(matches.max())
        thresh = min(max_m, 5)
        hit_rows, hit_modes = np.where(matches >= thresh)
        for r, m in zip(hit_rows.tolist(), hit_modes.tolist()):
            crib_val = int(matches[r, m])
            pt = decrypt_from_ks(ks_mat[r, drop : drop + N], m, ct_std, ct_kry)
            desc = f"RC4-26({jobs[r][0]},drop={drop},{MODE_NAMES[m]})"
            stats.consider(crib_val, desc, pt)

    stats.elapsed = time.perf_counter() - t0
    return stats


# ---------------------------------------------------------------------------
# Part B: Solitaire / Pontifex Cipher (28-Card & 54-Card Decks)
# ---------------------------------------------------------------------------

def _solitaire_step(deck: list[int], ja: int, jb: int) -> None:
    """In-place Steps 1-4 of Bruce Schneier's Solitaire (Pontifex) algorithm."""
    d_len = len(deck)
    # Step 1: Move Joker A down 1 card (circular, below top if at bottom)
    ia = deck.index(ja)
    if ia == d_len - 1:
        deck.pop(ia)
        deck.insert(1, ja)
    else:
        deck[ia], deck[ia + 1] = deck[ia + 1], deck[ia]

    # Step 2: Move Joker B down 2 cards
    ib = deck.index(jb)
    if ib == d_len - 1:
        deck.pop(ib)
        deck.insert(2, jb)
    elif ib == d_len - 2:
        deck.pop(ib)
        deck.insert(1, jb)
    else:
        deck.pop(ib)
        deck.insert(ib + 2, jb)

    # Step 3: Triple cut around the two jokers
    ia = deck.index(ja)
    ib = deck.index(jb)
    lo, hi = (ia, ib) if ia < ib else (ib, ia)
    deck[:] = deck[hi + 1 :] + deck[lo : hi + 1] + deck[:lo]

    # Step 4: Count cut using bottom card
    bottom = deck[-1]
    cut = ja if bottom >= ja else bottom
    if cut < d_len - 1:
        deck[:] = deck[cut : d_len - 1] + deck[:cut] + [bottom]


def solitaire_keystream(init_deck: list[int], keyword: str, length: int) -> list[int]:
    """Generate `length` raw card outputs (1..26 or 1..52) using Schneier's Solitaire."""
    deck = init_deck.copy()
    d_len = len(deck)
    ja = d_len - 1  # 27 for 28-card, 53 for 54-card
    jb = d_len      # 28 for 28-card, 54 for 54-card

    # Keying phase
    for ch in keyword:
        _solitaire_step(deck, ja, jb)
        val = STD_IDX[ch] + 1  # A=1..Z=26
        bottom = deck[-1]
        deck[:] = deck[val : d_len - 1] + deck[:val] + [bottom]

    # Output generation phase
    out: list[int] = []
    while len(out) < length:
        _solitaire_step(deck, ja, jb)
        top = deck[0]
        cnt = ja if top >= ja else top
        card = deck[cnt]
        if card < ja:
            out.append(card)
    return out


def run_part_b(targets: np.ndarray = K4_TARGETS, ct_std: np.ndarray = K4_CT_STD, ct_kry: np.ndarray = K4_CT_KRY) -> PartStats:
    t0 = time.perf_counter()
    stats = PartStats(name="Part B: Solitaire/Pontifex")
    max_drop = 20
    stream_len = N + max_drop

    # Initial decks
    deck28_std = list(range(1, 29))
    deck28_kry = [STD_IDX[c] + 1 for c in KRYPTOS_ALPHABET] + [27, 28]
    deck28_std_rev = list(range(26, 0, -1)) + [27, 28]
    deck28_kry_rev = list(reversed([STD_IDX[c] + 1 for c in KRYPTOS_ALPHABET])) + [27, 28]

    deck54_std = list(range(1, 55))
    k_vals = [STD_IDX[c] + 1 for c in KRYPTOS_ALPHABET]
    deck54_kry = k_vals + [v + 26 for v in k_vals] + [53, 54]
    deck54_std_rev = list(range(52, 0, -1)) + [53, 54]

    jobs: list[tuple[str, list[int], str]] = []
    # Unkeyed decks (STD, KRYPTOS, reversed)
    jobs.append(("28-STD,unkeyed", deck28_std, ""))
    jobs.append(("28-KRY,unkeyed", deck28_kry, ""))
    jobs.append(("28-STD-REV,unkeyed", deck28_std_rev, ""))
    jobs.append(("28-KRY-REV,unkeyed", deck28_kry_rev, ""))
    jobs.append(("54-STD,unkeyed", deck54_std, ""))
    jobs.append(("54-KRY,unkeyed", deck54_kry, ""))
    jobs.append(("54-STD-REV,unkeyed", deck54_std_rev, ""))

    # Keyed decks for all ~160 keywords
    for kw in KEYWORDS:
        jobs.append((f"28-STD,key={kw}", deck28_std, kw))
        jobs.append((f"28-KRY,key={kw}", deck28_kry, kw))
        jobs.append((f"54-STD,key={kw}", deck54_std, kw))
        jobs.append((f"54-KRY,key={kw}", deck54_kry, kw))

    B = len(jobs)
    # Store both canonical 1-based (card % 26) and 0-based ((card - 1) % 26)
    ks_1based = np.empty((B, stream_len), dtype=np.uint8)
    ks_0based = np.empty((B, stream_len), dtype=np.uint8)
    for idx, (_, init_deck, kw) in enumerate(jobs):
        raw = np.array(solitaire_keystream(init_deck, kw, stream_len), dtype=np.int32)
        ks_1based[idx] = (raw % 26).astype(np.uint8)
        ks_0based[idx] = ((raw - 1) % 26).astype(np.uint8)

    for conv_name, ks_mat in (("1base", ks_1based), ("0base", ks_0based)):
        for drop in range(max_drop + 1):
            ks_crib = ks_mat[:, CRIB_POS + drop]
            matches = (ks_crib[:, None, :] == targets[None, :, :]).sum(axis=2)
            stats.tested += B * 6

            max_m = int(matches.max())
            thresh = min(max_m, 5)
            hit_rows, hit_modes = np.where(matches >= thresh)
            for r, m in zip(hit_rows.tolist(), hit_modes.tolist()):
                crib_val = int(matches[r, m])
                pt = decrypt_from_ks(ks_mat[r, drop : drop + N], m, ct_std, ct_kry)
                desc = f"Solitaire({jobs[r][0]},{conv_name},drop={drop},{MODE_NAMES[m]})"
                stats.consider(crib_val, desc, pt)

    stats.elapsed = time.perf_counter() - t0
    return stats


# ---------------------------------------------------------------------------
# Part C: Exhaustive LCG & Mod-Prime Stream Generators
# ---------------------------------------------------------------------------

def primitive_roots(p: int) -> list[int]:
    """Return all primitive roots modulo prime p."""
    phi = p - 1
    factors: list[int] = []
    n = phi
    d = 2
    while d * d <= n:
        if n % d == 0:
            factors.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        factors.append(n)
    roots: list[int] = []
    for g in range(2, p):
        if all(pow(g, phi // f, p) != 1 for f in factors):
            roots.append(g)
    return roots


def lcg_keystream(a: int, b: int, x0: int, M: int, length: int = N) -> np.ndarray:
    """Generate single LCG keystream x_{n+1} = (a * x_n + b) mod M, k_n = x_n mod 26."""
    out = np.empty(length, dtype=np.uint8)
    x = x0 % M
    for t in range(length):
        out[t] = x % 26
        x = (a * x + b) % M
    return out


def _eval_lcg_modulus(
    M: int,
    a_values: list[int],
    targets: np.ndarray,
    ct_std: np.ndarray,
    ct_kry: np.ndarray,
    stats: PartStats,
    chunk_a: int = 8,
) -> None:
    """Vectorized evaluation of all (a in a_values, b in 0..M-1, x0 in 0..M-1) for modulus M."""
    b_grid = np.repeat(np.arange(M, dtype=np.int32), M)
    x0_grid = np.tile(np.arange(M, dtype=np.int32), M)
    per_a = M * M

    for start in range(0, len(a_values), chunk_a):
        a_slice = a_values[start : start + chunk_a]
        na = len(a_slice)
        a_vec = np.repeat(np.array(a_slice, dtype=np.int32), per_a)
        b_vec = np.tile(b_grid, na)
        x = np.tile(x0_grid, na)
        B = len(x)

        matches = np.zeros((B, 6), dtype=np.uint8)
        crib_idx = 0
        for t in range(N):
            if crib_idx < 24 and t == CRIB_POS_LIST[crib_idx]:
                k = (x % 26).astype(np.uint8)
                for m in range(6):
                    matches[:, m] += (k == targets[m, crib_idx])
                crib_idx += 1
            x = (a_vec * x + b_vec) % M

        stats.tested += B * 6
        max_m = int(matches.max())
        # Evaluate full plaintext & IoC for notable crib hits (>= 7, or batch max if >= 6)
        thresh = max(7, max_m) if max_m >= 6 else max_m
        if max_m >= 6:
            hit_rows, hit_modes = np.where(matches >= 7)
            if len(hit_rows) == 0:
                hit_rows, hit_modes = np.where(matches == max_m)
            # Limit per-chunk IoC evaluations if thresh hits too many (keep top 64)
            if len(hit_rows) > 64:
                hit_rows = hit_rows[:64]
                hit_modes = hit_modes[:64]
            for r, m in zip(hit_rows.tolist(), hit_modes.tolist()):
                a_val = int(a_vec[r])
                b_val = int(b_vec[r])
                x0_val = int(x0_grid[r % per_a])
                ks = lcg_keystream(a_val, b_val, x0_val, M, N)
                pt = decrypt_from_ks(ks, m, ct_std, ct_kry)
                desc = f"LCG(M={M},a={a_val},b={b_val},x0={x0_val},{MODE_NAMES[m]})"
                stats.consider(int(matches[r, m]), desc, pt)


def run_part_c(targets: np.ndarray = K4_TARGETS, ct_std: np.ndarray = K4_CT_STD, ct_kry: np.ndarray = K4_CT_KRY) -> PartStats:
    t0 = time.perf_counter()
    stats = PartStats(name="Part C: LCG & Mod-Prime")

    # Exhaustive for M in {26, 27, 29, 31}
    for M in (26, 27, 29, 31):
        _eval_lcg_modulus(M, list(range(1, M)), targets, ct_std, ct_kry, stats, chunk_a=31)

    # Structured / full-period for M in {37, 53, 97, 101}:
    # a = 1 (period M for b != 0) + all primitive roots mod M (full period M - 1)
    for M in (37, 53, 97, 101):
        a_vals = [1] + primitive_roots(M)
        chunk_sz = 12 if M <= 53 else 6
        _eval_lcg_modulus(M, a_vals, targets, ct_std, ct_kry, stats, chunk_a=chunk_sz)

    stats.elapsed = time.perf_counter() - t0
    return stats


# ---------------------------------------------------------------------------
# Part D: 2-Tap Additive / Lagged-Fibonacci PRNG
# ---------------------------------------------------------------------------

def _fib2_keystream(x0: int, x1: int, m1: int, m2: int, c: int, length: int = N) -> np.ndarray:
    out = np.empty(length, dtype=np.uint8)
    out[0] = x0 % 26
    out[1] = x1 % 26
    p2, p1 = x0 % 26, x1 % 26
    for t in range(2, length):
        nxt = (m1 * p1 + m2 * p2 + c) % 26
        out[t] = nxt
        p2, p1 = p1, nxt
    return out


def _lagged_fib_keystream(seed: list[int], a: int, b: int, sign_a: int, sign_b: int, c: int, total_len: int) -> np.ndarray:
    out = np.empty(total_len, dtype=np.uint8)
    for i in range(b):
        out[i] = seed[i % len(seed)]
    for t in range(b, total_len):
        out[t] = (sign_a * int(out[t - a]) + sign_b * int(out[t - b]) + c) % 26
    return out


def run_part_d(targets: np.ndarray = K4_TARGETS, ct_std: np.ndarray = K4_CT_STD, ct_kry: np.ndarray = K4_CT_KRY) -> PartStats:
    t0 = time.perf_counter()
    stats = PartStats(name="Part D: Lagged-Fibonacci")

    # D1: Exhaustive (x0, x1) in 0..25^2 x c in 0..25 for a=1, b=2, signs (+,+), (+,-), (-,+)
    x0_base = np.repeat(np.arange(26, dtype=np.int32), 26)
    x1_base = np.tile(np.arange(26, dtype=np.int32), 26)
    x0_d1 = np.tile(x0_base, 26)
    x1_d1 = np.tile(x1_base, 26)
    c_d1 = np.repeat(np.arange(26, dtype=np.int32), 676)
    B1 = len(x0_d1)  # 17,576

    for op_name, m1, m2 in (("x1+x2", 1, 1), ("x1-x2", 1, 25), ("x2-x1", 25, 1)):
        p2 = x0_d1.copy()
        p1 = x1_d1.copy()
        matches = np.zeros((B1, 6), dtype=np.uint8)
        crib_idx = 0
        for t in range(N):
            cur = p2 if t == 0 else (p1 if t == 1 else (m1 * p1 + m2 * p2 + c_d1) % 26)
            if t >= 2:
                p2 = p1
                p1 = cur
            if crib_idx < 24 and t == CRIB_POS_LIST[crib_idx]:
                k = cur.astype(np.uint8)
                for m in range(6):
                    matches[:, m] += (k == targets[m, crib_idx])
                crib_idx += 1
        stats.tested += B1 * 6
        max_m = int(matches.max())
        if max_m >= 6:
            hit_rows, hit_modes = np.where(matches >= max(6, max_m - 1))
            for r, m in zip(hit_rows[:64].tolist(), hit_modes[:64].tolist()):
                ks = _fib2_keystream(int(x0_d1[r]), int(x1_d1[r]), m1, m2, int(c_d1[r]), N)
                pt = decrypt_from_ks(ks, m, ct_std, ct_kry)
                desc = f"Fib2({op_name},c={int(c_d1[r])},seed=({int(x0_d1[r])},{int(x1_d1[r])}),{MODE_NAMES[m]})"
                stats.consider(int(matches[r, m]), desc, pt)

    # D2: Exhaustive general 2-tap linear recurrence x_n = (m1*x_{n-1} + m2*x_{n-2}) mod 26
    # m1 in 1..25, m2 in 1..25 (625 pairs) x 676 seeds = 422,500 sequences
    m2_all = np.repeat(np.arange(1, 26, dtype=np.int32), 676)
    x0_d2 = np.tile(x0_base, 25)
    x1_d2 = np.tile(x1_base, 25)
    B2 = len(x0_d2)  # 16,900 per m1

    for m1 in range(1, 26):
        p2 = x0_d2.copy()
        p1 = x1_d2.copy()
        matches = np.zeros((B2, 6), dtype=np.uint8)
        crib_idx = 0
        for t in range(N):
            cur = p2 if t == 0 else (p1 if t == 1 else (m1 * p1 + m2_all * p2) % 26)
            if t >= 2:
                p2 = p1
                p1 = cur
            if crib_idx < 24 and t == CRIB_POS_LIST[crib_idx]:
                k = cur.astype(np.uint8)
                for m in range(6):
                    matches[:, m] += (k == targets[m, crib_idx])
                crib_idx += 1
        stats.tested += B2 * 6
        max_m = int(matches.max())
        if max_m >= 7:
            hit_rows, hit_modes = np.where(matches >= 7)
            for r, m in zip(hit_rows[:32].tolist(), hit_modes[:32].tolist()):
                m2_v = int(m2_all[r])
                ks = _fib2_keystream(int(x0_d2[r]), int(x1_d2[r]), m1, m2_v, 0, N)
                pt = decrypt_from_ks(ks, m, ct_std, ct_kry)
                desc = f"LinRec2(m1={m1},m2={m2_v},seed=({int(x0_d2[r])},{int(x1_d2[r])}),{MODE_NAMES[m]})"
                stats.consider(int(matches[r, m]), desc, pt)

    # D3: Keyword-seeded Lagged-Fibonacci for all 1 <= a < b <= 12, c in 0..25
    # Encode all keywords in both STD and KRYPTOS
    kw_seeds: list[tuple[str, list[int]]] = []
    for kw in KEYWORDS:
        kw_seeds.append((f"STD:{kw}", [STD_IDX[c] for c in kw]))
        kw_seeds.append((f"KRY:{kw}", [KRY_IDX[c] for c in kw]))
    n_kw = len(kw_seeds)  # ~320

    c_vec = np.repeat(np.arange(26, dtype=np.int32), n_kw)
    B3 = n_kw * 26  # ~8,320 per (a, b, op)

    for b in range(2, 13):
        # Build initial state matrix of shape (n_kw, b) tiled across c=0..25
        init_kw = np.empty((n_kw, b), dtype=np.int32)
        for idx, (_, sv) in enumerate(kw_seeds):
            sl = len(sv)
            for j in range(b):
                init_kw[idx, j] = sv[j % sl]
        init_all = np.tile(init_kw, (26, 1))  # (B3, b)
        total_len = N + b

        for a in range(1, b):
            for op_name, sa, sb in (("a+b", 1, 1), ("a-b", 1, 25), ("b-a", 25, 1)):
                buf = np.empty((B3, total_len), dtype=np.int32)
                buf[:, :b] = init_all
                for t in range(b, total_len):
                    buf[:, t] = (sa * buf[:, t - a] + sb * buf[:, t - b] + c_vec) % 26

                # Evaluate both start=0 (include seed) and start=b (drop seed)
                for drop in (0, b):
                    ks_crib = buf[:, CRIB_POS + drop].astype(np.uint8)
                    matches = (ks_crib[:, None, :] == targets[None, :, :]).sum(axis=2)
                    stats.tested += B3 * 6
                    max_m = int(matches.max())
                    if max_m >= 7:
                        hit_rows, hit_modes = np.where(matches >= 7)
                        for r, m in zip(hit_rows[:16].tolist(), hit_modes[:16].tolist()):
                            kw_name = kw_seeds[r % n_kw][0]
                            c_val = int(c_vec[r])
                            pt = decrypt_from_ks(buf[r, drop : drop + N], m, ct_std, ct_kry)
                            desc = f"LagFib({kw_name},a={a},b={b},{op_name},c={c_val},drop={drop},{MODE_NAMES[m]})"
                            stats.consider(int(matches[r, m]), desc, pt)

    stats.elapsed = time.perf_counter() - t0
    return stats


# ---------------------------------------------------------------------------
# Synthetic Self-Test (24/24 Verification)
# ---------------------------------------------------------------------------

def run_synthetic_selftest() -> None:
    """Verify exact 24/24 recovery for RC4-26, Solitaire, and LCG mod 29."""
    # Build a 97-char synthetic plaintext with official K4 cribs embedded
    filler = (
        "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGANDTHEWORLDCLOCKINBERLIN"
        "KEEPSTIMEFORTHEEASTERNHEMISPHEREALWAYS"
    )[:N]
    pt_list = list(filler)
    for pos, ch in CRIB_CHARS.items():
        pt_list[pos] = ch
    synth_pt = "".join(pt_list)
    assert check_cribs(synth_pt) == (24, 24)

    # 1) RC4-26 ("KRYPTOS", init=STD, drop=5, STD-Vig)
    ks_rc4 = np.array(
        rc4_26_keystream([STD_IDX[c] for c in "KRYPTOS"], N + 5, STD_INIT_STATE)[5:],
        dtype=np.uint8,
    )
    ct_rc4 = encrypt_from_ks(synth_pt, ks_rc4, 0)  # STD-Vig
    t_rc4, ct_s, ct_k = build_targets(ct_rc4, CRIB_CHARS)
    # Verify direct recovery via run_part_a
    res_rc4 = run_part_a(t_rc4, ct_s, ct_k)
    assert res_rc4.crib_best == 24 and res_rc4.crib_best_pt == synth_pt, (
        f"RC4-26 self-test failed: {res_rc4.crib_best}/24 ({res_rc4.crib_best_desc})"
    )

    # 2) Solitaire ("PALIMPSEST", 28-card STD deck, 1-based, drop=3, KRY-Beau)
    raw_sol = np.array(
        solitaire_keystream(list(range(1, 29)), "PALIMPSEST", N + 3)[3:],
        dtype=np.int32,
    )
    ks_sol = (raw_sol % 26).astype(np.uint8)
    ct_sol = encrypt_from_ks(synth_pt, ks_sol, 4)  # KRY-Beau
    t_sol, ct_s, ct_k = build_targets(ct_sol, CRIB_CHARS)
    res_sol = run_part_b(t_sol, ct_s, ct_k)
    assert res_sol.crib_best == 24 and res_sol.crib_best_pt == synth_pt, (
        f"Solitaire self-test failed: {res_sol.crib_best}/24 ({res_sol.crib_best_desc})"
    )

    # 3) LCG mod 29 (a=5, b=7, x0=11, STD-Var)
    ks_lcg = lcg_keystream(5, 7, 11, 29, N)
    ct_lcg = encrypt_from_ks(synth_pt, ks_lcg, 2)  # STD-Var
    t_lcg, ct_s, ct_k = build_targets(ct_lcg, CRIB_CHARS)
    st_lcg = PartStats(name="SelfTest-LCG29")
    _eval_lcg_modulus(29, list(range(1, 29)), t_lcg, ct_s, ct_k, st_lcg, chunk_a=29)
    assert st_lcg.crib_best == 24 and st_lcg.crib_best_pt == synth_pt, (
        f"LCG-29 self-test failed: {st_lcg.crib_best}/24 ({st_lcg.crib_best_desc})"
    )

    print("[SELF-TEST PASS]")
    print(f"  1) RC4-26 (KRYPTOS):       {res_rc4.crib_best}/24 | {res_rc4.crib_best_desc}")
    print(f"  2) Solitaire (PALIMPSEST): {res_sol.crib_best}/24 | {res_sol.crib_best_desc}")
    print(f"  3) LCG mod 29 (5,7,11):    {st_lcg.crib_best}/24 | {st_lcg.crib_best_desc}")


def main() -> None:
    t_start = time.perf_counter()
    print(f"=== Experiment H98: Hand-Computable PRNG Stream Ciphers (keywords={len(KEYWORDS)}) ===")

    run_synthetic_selftest()
    print()

    parts = [
        run_part_a(),
        run_part_b(),
        run_part_c(),
        run_part_d(),
    ]

    total_tested = sum(p.tested for p in parts)
    overall_crib = max(parts, key=lambda p: (p.crib_best, p.crib_best_ioc))
    overall_ioc = max(parts, key=lambda p: (p.best_ioc, p.best_ioc_crib))
    total_time = time.perf_counter() - t_start

    for p in parts:
        print(f"[{p.name}] tested={p.tested:,} | time={p.elapsed:.2f}s")
        print(f"  crib_best: {p.crib_best}/24 (IoC={p.crib_best_ioc:.4f}) | {p.crib_best_desc}")
        if p.crib_best_pt:
            print(f"    PT: {p.crib_best_pt}")
        print(f"  best_ioc:  {p.best_ioc:.4f} (crib={p.best_ioc_crib}/24) | {p.best_ioc_desc}")

    print("\n=== SUMMARY ===")
    print(f"Total tested:  {total_tested:,}")
    print(f"Overall crib:  {overall_crib.crib_best}/24 (IoC={overall_crib.crib_best_ioc:.4f}) | {overall_crib.crib_best_desc}")
    print(f"Overall IoC:   {overall_ioc.best_ioc:.4f} (crib={overall_ioc.best_ioc_crib}/24) | {overall_ioc.best_ioc_desc}")
    print(f"Total runtime: {total_time:.2f}s")
    status = "promising" if overall_crib.crib_best >= 12 else "ruled_out"
    print(f"Recommended status: {status}")


if __name__ == "__main__":
    main()
