"""Experiment H13: Chaocipher & Dynamic Self-Updating Alphabet Ciphers for K4.

Implements and evaluates two families of dynamic, state-updating substitution
ciphers against Kryptos K4:

Part A — True Byrne Chaocipher (1918, Moshe Rubin 2010 specification):
  - Exact 26-letter Left (CT) and Right (PT) wheel extraction/shift rules
    (verified against the canonical Byrne/Rubin test vector).
  - A1: Pairwise initial wheel sweep across STD, KRYPTOS, reversed alphabets,
        and 28 Kryptos-related keywords (both STD-based and KRYPTOS-based).
  - A2: Full 26x26 initial rotation sweep on core & promising wheel pairs.
  - A3: Simulated annealing / hill-climbing over arbitrary initial wheel
        permutations (both independent Left/Right wheels and shared wheel)
        optimizing crib matches (0..24) + English monogram log-likelihood.

Part B — Simple Dynamic Alphabet Rotation & Move-To-Front/Back Substitution:
  - Constant per-step rotation (k = 1..25) over STD/KRYPTOS/keyword wheels.
  - State-dependent rotation by wheel position idx, idx(PT), or idx(CT)
    (both directions, +0 and +1 offsets, all 26 initial shifts).
  - Move-To-Front (MTF), Move-To-Back (MTB), MTF-C + MTB-P, MTF-C + rot-P,
    Swap-Front, Swap-Back, and Swap-Adjacent self-updating alphabets.
"""

from __future__ import annotations

import math
from pathlib import Path
import random
import sys
import time

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    ENGLISH_FREQ,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

N_LEN = len(K4_CIPHERTEXT)
A_ORD = ord("A")
CT_BYTES = [ord(ch) - A_ORD for ch in K4_CIPHERTEXT]
CRIB_ITEMS = sorted((pos, ord(ch) - A_ORD) for pos, ch in CRIB_CHARS.items())
TOTAL_CRIBS = len(CRIB_ITEMS)
LOG_PROBS = [math.log(ENGLISH_FREQ[ch] / 100.0) for ch in STD_ALPHABET]

KEYWORDS = [
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "SHADOW",
    "LIGHT",
    "MENGENLEHREUHR",
    "IQLUSION",
    "LAYERTWO",
    "KRYPTOS",
    "BYRNE",
    "CHAOCIPHER",
    "CLOCK",
    "BERLIN",
    "COMPASS",
    "LODESTONE",
    "ENIGMA",
    "DESPARATLY",
    "UNDERGRUUND",
    "VIRTUALLY",
    "INVISIBLE",
    "NORTHEAST",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "CIA",
]


def alpha_to_ids(alpha: str) -> list[int]:
    return [ord(ch) - A_ORD for ch in alpha.upper()]


def ids_to_str(ids: list[int]) -> str:
    return "".join(chr(x + A_ORD) for x in ids)


def count_cribs_ids(pt_ids: list[int]) -> int:
    m = 0
    for pos, expected in CRIB_ITEMS:
        if pt_ids[pos] == expected:
            m += 1
    return m


def mono_ll_ids(pt_ids: list[int]) -> float:
    total = 0.0
    lp = LOG_PROBS
    for x in pt_ids:
        total += lp[x]
    return total / len(pt_ids)


def ioc_ids(pt_ids: list[int]) -> float:
    counts = [0] * 26
    for x in pt_ids:
        counts[x] += 1
    n = len(pt_ids)
    num = 0
    for c in counts:
        num += c * (c - 1)
    return num / (n * (n - 1))


# ---------------------------------------------------------------------------
# Part A: True Byrne Chaocipher (1918)
# ---------------------------------------------------------------------------

def chaocipher_encrypt(plaintext: str, left_alpha: str, right_alpha: str) -> str:
    """Encrypt plaintext with Byrne's Chaocipher (left=CT wheel, right=PT wheel)."""
    left = list(left_alpha.upper())
    right = list(right_alpha.upper())
    out: list[str] = []
    for p in plaintext.upper():
        idx = right.index(p)
        out.append(left[idx])
        # Permute left (CT) wheel: bring idx to zenith (0), move pos 1 -> nadir (13)
        if idx:
            left = left[idx:] + left[:idx]
        x = left.pop(1)
        left.insert(13, x)
        # Permute right (PT) wheel: bring idx to zenith (0), shift 1 more left, move pos 2 -> nadir (13)
        s = (idx + 1) % 26
        if s:
            right = right[s:] + right[:s]
        y = right.pop(2)
        right.insert(13, y)
    return "".join(out)


def chaocipher_decrypt(ciphertext: str, left_alpha: str, right_alpha: str) -> str:
    """Decrypt ciphertext with Byrne's Chaocipher (left=CT wheel, right=PT wheel)."""
    left = list(left_alpha.upper())
    right = list(right_alpha.upper())
    out: list[str] = []
    for c in ciphertext.upper():
        idx = left.index(c)
        out.append(right[idx])
        if idx:
            left = left[idx:] + left[:idx]
        x = left.pop(1)
        left.insert(13, x)
        s = (idx + 1) % 26
        if s:
            right = right[s:] + right[:s]
        y = right.pop(2)
        right.insert(13, y)
    return "".join(out)


def chaocipher_decrypt_ids(
    ct_ids: list[int], left_init: list[int], right_init: list[int]
) -> list[int]:
    """Fast integer-list Chaocipher decryption."""
    left = left_init.copy()
    right = right_init.copy()
    out = [0] * len(ct_ids)
    for i, c in enumerate(ct_ids):
        idx = left.index(c)
        out[i] = right[idx]
        if idx:
            left = left[idx:] + left[:idx]
        x = left[1]
        left[1:13] = left[2:14]
        left[13] = x
        s = idx + 1
        if s == 26:
            s = 0
        if s:
            right = right[s:] + right[:s]
        y = right[2]
        right[2:13] = right[3:14]
        right[13] = y
    return out


def chaocipher_right_origins(ct_ids: list[int], left_init: list[int]) -> list[int]:
    """Return initial right-wheel slot index read at each ciphertext position.

    Because Chaocipher's wheel permutations depend solely on `idx = left.index(c)`,
    the mapping from position `i` to the initial right-wheel slot `origin[i]` is
    completely independent of `right_init`.
    """
    left = left_init.copy()
    right_slots = list(range(26))
    origins = [0] * len(ct_ids)
    for i, c in enumerate(ct_ids):
        idx = left.index(c)
        origins[i] = right_slots[idx]
        if idx:
            left = left[idx:] + left[:idx]
        x = left[1]
        left[1:13] = left[2:14]
        left[13] = x
        s = idx + 1
        if s == 26:
            s = 0
        if s:
            right_slots = right_slots[s:] + right_slots[:s]
        y = right_slots[2]
        right_slots[2:13] = right_slots[3:14]
        right_slots[13] = y
    return origins


def max_bijective_cribs_for_left(origins: list[int]) -> tuple[int, int]:
    """Given right-wheel origin slots, compute (max_assignable_cribs, bijection_conflicts).

    A left wheel admits a 24/24 solution over all 26! right wheels iff every
    origin slot maps to at most one crib letter AND every crib letter maps to
    at most one origin slot (i.e., 0 conflicts, 24/24 assignable).
    """
    slot_to_letters: dict[int, dict[int, int]] = {}
    letter_to_slots: dict[int, set[int]] = {}
    for pos, ch_id in CRIB_ITEMS:
        sl = origins[pos]
        d = slot_to_letters.setdefault(sl, {})
        d[ch_id] = d.get(ch_id, 0) + 1
        letter_to_slots.setdefault(ch_id, set()).add(sl)

    # Count conflicts: slots with >1 distinct letter + letters with >1 distinct slot
    slot_conflicts = sum(1 for d in slot_to_letters.values() if len(d) > 1)
    letter_conflicts = sum(1 for s in letter_to_slots.values() if len(s) > 1)
    total_conflicts = slot_conflicts + letter_conflicts

    # Greedy max-weight bipartite matching (upper bound / tight estimate on crib matches)
    edges = sorted(
        ((cnt, sl, ch_id) for sl, d in slot_to_letters.items() for ch_id, cnt in d.items()),
        reverse=True,
    )
    used_slots: set[int] = set()
    used_letters: set[int] = set()
    matched = 0
    for cnt, sl, ch_id in edges:
        if sl not in used_slots and ch_id not in used_letters:
            used_slots.add(sl)
            used_letters.add(ch_id)
            matched += cnt
    return matched, total_conflicts


def verify_chaocipher() -> None:
    """Verify Chaocipher against Moshe Rubin's 2010 canonical test vector."""
    left = "HXUCZVAMDSLKPEFJRIGTWOBNYQ"
    right = "PTLNBQDEOYSFAVZKGJRIHWXUMC"
    pt = "WELLDONEISBETTERTHANWELLSAID"
    expected_ct = "OAHQHCNYNXTSZJRRHJBYHQKSOUJY"
    ct = chaocipher_encrypt(pt, left, right)
    assert ct == expected_ct, f"Chaocipher encrypt mismatch: {ct} != {expected_ct}"
    dec = chaocipher_decrypt(ct, left, right)
    assert dec == pt, f"Chaocipher decrypt mismatch: {dec} != {pt}"
    dec_ids = chaocipher_decrypt_ids(alpha_to_ids(ct), alpha_to_ids(left), alpha_to_ids(right))
    assert ids_to_str(dec_ids) == pt, "Fast Chaocipher decrypt_ids mismatch"


# ---------------------------------------------------------------------------
# Part B: Simple Dynamic Self-Updating Alphabet Ciphers
# ---------------------------------------------------------------------------

def dynamic_encrypt(
    plaintext: str,
    p_alpha: str,
    c_alpha: str,
    rule: str,
    param: int = 1,
    direction: int = 1,
    offset: int = 0,
    val_base: str = STD_ALPHABET,
) -> str:
    """Reference encryption for simple dynamic self-updating alphabet ciphers."""
    p_list = list(p_alpha.upper())
    c_list = list(c_alpha.upper())
    base_idx = {ch: i for i, ch in enumerate(val_base)}
    out: list[str] = []
    for p in plaintext.upper():
        idx = p_list.index(p)
        c = c_list[idx]
        out.append(c)
        _apply_dynamic_update(p_list, c_list, idx, p, c, rule, param, direction, offset, base_idx)
    return "".join(out)


def dynamic_decrypt(
    ciphertext: str,
    p_alpha: str,
    c_alpha: str,
    rule: str,
    param: int = 1,
    direction: int = 1,
    offset: int = 0,
    val_base: str = STD_ALPHABET,
) -> str:
    """Reference decryption for simple dynamic self-updating alphabet ciphers."""
    p_list = list(p_alpha.upper())
    c_list = list(c_alpha.upper())
    base_idx = {ch: i for i, ch in enumerate(val_base)}
    out: list[str] = []
    for c in ciphertext.upper():
        idx = c_list.index(c)
        p = p_list[idx]
        out.append(p)
        _apply_dynamic_update(p_list, c_list, idx, p, c, rule, param, direction, offset, base_idx)
    return "".join(out)


def _apply_dynamic_update(
    p_list: list[str],
    c_list: list[str],
    idx: int,
    p: str,
    c: str,
    rule: str,
    param: int,
    direction: int,
    offset: int,
    base_idx: dict[str, int],
) -> None:
    if rule == "rot_const":
        s = (direction * param) % 26
        if s:
            c_list[:] = c_list[s:] + c_list[:s]
    elif rule == "rot_pos":
        s = (direction * (idx + offset)) % 26
        if s:
            c_list[:] = c_list[s:] + c_list[:s]
    elif rule == "rot_pt":
        s = (direction * (base_idx[p] + offset)) % 26
        if s:
            c_list[:] = c_list[s:] + c_list[:s]
    elif rule == "rot_ct":
        s = (direction * (base_idx[c] + offset)) % 26
        if s:
            c_list[:] = c_list[s:] + c_list[:s]
    elif rule == "mtf_c":
        if idx:
            val = c_list.pop(idx)
            c_list.insert(0, val)
    elif rule == "mtb_c":
        if idx != 25:
            val = c_list.pop(idx)
            c_list.append(val)
    elif rule == "mtf_p":
        if idx:
            val = p_list.pop(idx)
            p_list.insert(0, val)
    elif rule == "mtb_p":
        if idx != 25:
            val = p_list.pop(idx)
            p_list.append(val)
    elif rule == "mtf_c_mtb_p":
        if idx:
            val = c_list.pop(idx)
            c_list.insert(0, val)
        if idx != 25:
            val = p_list.pop(idx)
            p_list.append(val)
    elif rule == "mtf_c_rot1_p":
        if idx:
            val = c_list.pop(idx)
            c_list.insert(0, val)
        p_list[:] = p_list[1:] + p_list[:1]
    elif rule == "swap_front_c":
        c_list[0], c_list[idx] = c_list[idx], c_list[0]
    elif rule == "swap_back_c":
        c_list[25], c_list[idx] = c_list[idx], c_list[25]
    elif rule == "swap_adj_c":
        nxt = (idx + 1) % 26
        c_list[idx], c_list[nxt] = c_list[nxt], c_list[idx]
    elif rule == "swap_adj_p":
        nxt = (idx + 1) % 26
        p_list[idx], p_list[nxt] = p_list[nxt], p_list[idx]
    else:
        raise ValueError(f"Unknown dynamic rule: {rule}")


def dynamic_decrypt_ids(
    ct_ids: list[int],
    p_init: list[int],
    c_init: list[int],
    rule: str,
    param: int = 1,
    direction: int = 1,
    offset: int = 0,
    val_map: list[int] | None = None,
) -> list[int]:
    """Fast integer-list decryption for dynamic self-updating alphabet ciphers."""
    p_list = p_init.copy()
    c_list = c_init.copy()
    out = [0] * len(ct_ids)

    if rule == "rot_const":
        # Pure rotational shift on c_list: c_list at step i is rotated by (i * step) mod 26
        step = (direction * param) % 26
        c_pos = [0] * 26
        for idx, ch in enumerate(c_list):
            c_pos[ch] = idx
        shift = 0
        for i, c in enumerate(ct_ids):
            idx = (c_pos[c] - shift) % 26
            out[i] = p_list[idx]
            shift = (shift + step) % 26
        return out

    if rule in ("rot_pos", "rot_pt", "rot_ct"):
        c_pos = [0] * 26
        for idx, ch in enumerate(c_list):
            c_pos[ch] = idx
        shift = 0
        for i, c in enumerate(ct_ids):
            idx = (c_pos[c] - shift) % 26
            p = p_list[idx]
            out[i] = p
            if rule == "rot_pos":
                delta = idx + offset
            elif rule == "rot_pt":
                delta = (val_map[p] if val_map is not None else p) + offset
            else:
                delta = (val_map[c] if val_map is not None else c) + offset
            shift = (shift + direction * delta) % 26
        return out

    # Non-rotational permutation updates (MTF / MTB / Swap)
    for i, c in enumerate(ct_ids):
        idx = c_list.index(c)
        p = p_list[idx]
        out[i] = p
        if rule == "mtf_c":
            if idx:
                c_list[1 : idx + 1] = c_list[0:idx]
                c_list[0] = c
        elif rule == "mtb_c":
            if idx != 25:
                c_list[idx:25] = c_list[idx + 1 : 26]
                c_list[25] = c
        elif rule == "mtf_p":
            if idx:
                p_list[1 : idx + 1] = p_list[0:idx]
                p_list[0] = p
        elif rule == "mtb_p":
            if idx != 25:
                p_list[idx:25] = p_list[idx + 1 : 26]
                p_list[25] = p
        elif rule == "mtf_c_mtb_p":
            if idx:
                c_list[1 : idx + 1] = c_list[0:idx]
                c_list[0] = c
            if idx != 25:
                p_list[idx:25] = p_list[idx + 1 : 26]
                p_list[25] = p
        elif rule == "mtf_c_rot1_p":
            if idx:
                c_list[1 : idx + 1] = c_list[0:idx]
                c_list[0] = c
            p_list = p_list[1:] + p_list[:1]
        elif rule == "swap_front_c":
            c_list[0], c_list[idx] = c_list[idx], c_list[0]
        elif rule == "swap_back_c":
            c_list[25], c_list[idx] = c_list[idx], c_list[25]
        elif rule == "swap_adj_c":
            nxt = idx + 1 if idx < 25 else 0
            c_list[idx], c_list[nxt] = c_list[nxt], c_list[idx]
        elif rule == "swap_adj_p":
            nxt = idx + 1 if idx < 25 else 0
            p_list[idx], p_list[nxt] = p_list[nxt], p_list[idx]
        else:
            raise ValueError(f"Unknown dynamic rule: {rule}")
    return out


def verify_dynamic_rules() -> None:
    """Verify encrypt/decrypt round-trip and fast_ids equivalence for all Part B rules."""
    sample = "EASTNORTHEASTBERLINCLOCKKRYPTOS"
    p_alpha = KRYPTOS_ALPHABET
    c_alpha = make_keyed_alphabet("PALIMPSEST", STD_ALPHABET)
    p_ids = alpha_to_ids(p_alpha)
    c_ids = alpha_to_ids(c_alpha)
    k_val_map = [0] * 26
    for i, ch in enumerate(KRYPTOS_ALPHABET):
        k_val_map[ord(ch) - A_ORD] = i

    all_rules = [
        ("rot_const", 3, 1, 0, STD_ALPHABET, None),
        ("rot_const", 7, -1, 0, STD_ALPHABET, None),
        ("rot_pos", 1, 1, 0, STD_ALPHABET, None),
        ("rot_pos", 1, -1, 1, STD_ALPHABET, None),
        ("rot_pt", 1, 1, 1, STD_ALPHABET, None),
        ("rot_pt", 1, -1, 0, KRYPTOS_ALPHABET, k_val_map),
        ("rot_ct", 1, 1, 0, STD_ALPHABET, None),
        ("rot_ct", 1, -1, 1, KRYPTOS_ALPHABET, k_val_map),
        ("mtf_c", 1, 1, 0, STD_ALPHABET, None),
        ("mtb_c", 1, 1, 0, STD_ALPHABET, None),
        ("mtf_p", 1, 1, 0, STD_ALPHABET, None),
        ("mtb_p", 1, 1, 0, STD_ALPHABET, None),
        ("mtf_c_mtb_p", 1, 1, 0, STD_ALPHABET, None),
        ("mtf_c_rot1_p", 1, 1, 0, STD_ALPHABET, None),
        ("swap_front_c", 1, 1, 0, STD_ALPHABET, None),
        ("swap_back_c", 1, 1, 0, STD_ALPHABET, None),
        ("swap_adj_c", 1, 1, 0, STD_ALPHABET, None),
        ("swap_adj_p", 1, 1, 0, STD_ALPHABET, None),
    ]
    for rule, param, direction, offset, vbase, vmap in all_rules:
        ct = dynamic_encrypt(sample, p_alpha, c_alpha, rule, param, direction, offset, vbase)
        dec = dynamic_decrypt(ct, p_alpha, c_alpha, rule, param, direction, offset, vbase)
        assert dec == sample, f"Round-trip failed for {rule}: {dec} != {sample}"
        dec_fast = ids_to_str(
            dynamic_decrypt_ids(alpha_to_ids(ct), p_ids, c_ids, rule, param, direction, offset, vmap)
        )
        assert dec_fast == sample, f"Fast decrypt mismatch for {rule}: {dec_fast} != {sample}"


# ---------------------------------------------------------------------------
# Candidate tracking
# ---------------------------------------------------------------------------

class TopTracker:
    def __init__(self, limit: int = 10) -> None:
        self.limit = limit
        self.items: list[tuple[int, float, float, str, str]] = []
        self.tested = 0
        self.best_crib = -1
        self.best_ioc = 0.0

    def record(self, pt_ids: list[int], label: str) -> tuple[int, float]:
        self.tested += 1
        cribs = count_cribs_ids(pt_ids)
        ll = mono_ll_ids(pt_ids)
        if cribs > self.best_crib:
            self.best_crib = cribs
        # Only compute IoC & string if candidate can enter top list or has high cribs
        if len(self.items) < self.limit or (cribs, ll) > (self.items[-1][0], self.items[-1][1]):
            ioc = ioc_ids(pt_ids)
            if ioc > self.best_ioc:
                self.best_ioc = ioc
            pt_str = ids_to_str(pt_ids)
            self.items.append((cribs, ll, ioc, label, pt_str))
            self.items.sort(key=lambda x: (x[0], x[1]), reverse=True)
            if len(self.items) > self.limit:
                self.items.pop()
            return cribs, ioc
        return cribs, 0.0


# ---------------------------------------------------------------------------
# Build Alphabet Pool
# ---------------------------------------------------------------------------

def build_alphabet_pool() -> list[tuple[str, str, list[int]]]:
    """Return deduplicated list of (name, alpha_str, alpha_ids)."""
    pool: list[tuple[str, str, list[int]]] = []
    seen: set[str] = set()

    def add(name: str, alpha: str) -> None:
        if alpha not in seen:
            seen.add(alpha)
            pool.append((name, alpha, alpha_to_ids(alpha)))

    add("STD", STD_ALPHABET)
    add("KRYPTOS", KRYPTOS_ALPHABET)
    add("STD_REV", STD_ALPHABET[::-1])
    add("KRYPTOS_REV", KRYPTOS_ALPHABET[::-1])

    for kw in KEYWORDS:
        add(f"{kw}_STD", make_keyed_alphabet(kw, STD_ALPHABET))
        add(f"{kw}_KRY", make_keyed_alphabet(kw, KRYPTOS_ALPHABET))

    return pool


# ---------------------------------------------------------------------------
# Part A Runner
# ---------------------------------------------------------------------------

def run_part_a(pool: list[tuple[str, str, list[int]]]) -> tuple[TopTracker, dict[str, object]]:
    tracker = TopTracker(limit=10)
    t0 = time.perf_counter()

    # A1: Pairwise 0-rotation sweep across all constructed alphabets
    a1_pairs_scored: list[tuple[int, float, int, int]] = []
    a1_best_crib = -1
    for i, (lname, _, lids) in enumerate(pool):
        for j, (rname, _, rids) in enumerate(pool):
            pt_ids = chaocipher_decrypt_ids(CT_BYTES, lids, rids)
            cribs, _ = tracker.record(pt_ids, f"A1:Chao(L={lname},R={rname})")
            if cribs > a1_best_crib:
                a1_best_crib = cribs
            if cribs >= 3:
                a1_pairs_scored.append((cribs, mono_ll_ids(pt_ids), i, j))

    a1_tested = tracker.tested
    a1_time = time.perf_counter() - t0

    # A2: Full 26x26 initial rotation sweep on core + promising pairs
    t1 = time.perf_counter()
    a2_best_crib = -1
    name_to_idx = {name: i for i, (name, _, _) in enumerate(pool)}
    promising_pair_indices: list[tuple[int, int]] = []
    seen_pairs: set[tuple[int, int]] = set()

    def add_pair(i: int, j: int) -> None:
        if (i, j) not in seen_pairs:
            seen_pairs.add((i, j))
            promising_pair_indices.append((i, j))

    # All 16 combinations of base alphabets
    base_names = ["STD", "KRYPTOS", "STD_REV", "KRYPTOS_REV"]
    for bn1 in base_names:
        for bn2 in base_names:
            add_pair(name_to_idx[bn1], name_to_idx[bn2])

    # Key thematic Kryptos pairs
    thematic = [
        ("PALIMPSEST_STD", "ABSCISSA_STD"),
        ("ABSCISSA_STD", "PALIMPSEST_STD"),
        ("PALIMPSEST_KRY", "ABSCISSA_KRY"),
        ("ABSCISSA_KRY", "PALIMPSEST_KRY"),
        ("KRYPTOS", "PALIMPSEST_STD"),
        ("KRYPTOS", "ABSCISSA_STD"),
        ("KRYPTOS", "BERLINCLOCK_STD"),
        ("KRYPTOS", "EASTNORTHEAST_STD"),
        ("KRYPTOS", "MENGENLEHREUHR_STD"),
        ("BERLINCLOCK_STD", "EASTNORTHEAST_STD"),
        ("EASTNORTHEAST_STD", "BERLINCLOCK_STD"),
        ("SANBORN_STD", "SCHEIDT_STD"),
        ("SCHEIDT_STD", "SANBORN_STD"),
        ("SHADOW_STD", "LIGHT_STD"),
        ("LIGHT_STD", "SHADOW_STD"),
        ("STD", "PALIMPSEST_STD"),
        ("STD", "ABSCISSA_STD"),
        ("STD", "BERLINCLOCK_STD"),
        ("STD", "EASTNORTHEAST_STD"),
        ("BYRNE_STD", "CHAOCIPHER_STD"),
    ]
    for n1, n2 in thematic:
        if n1 in name_to_idx and n2 in name_to_idx:
            add_pair(name_to_idx[n1], name_to_idx[n2])

    # Also include top 8 pairs discovered in A1
    a1_pairs_scored.sort(reverse=True)
    for _, _, i, j in a1_pairs_scored[:8]:
        add_pair(i, j)

    for i, j in promising_pair_indices:
        lname, _, lids = pool[i]
        rname, _, rids = pool[j]
        l_rots = [lids[r:] + lids[:r] for r in range(26)]
        r_rots = [rids[r:] + rids[:r] for r in range(26)]
        for rl in range(26):
            l_cur = l_rots[rl]
            for rr in range(26):
                if rl == 0 and rr == 0:
                    continue  # already tested in A1
                pt_ids = chaocipher_decrypt_ids(CT_BYTES, l_cur, r_rots[rr])
                cribs, _ = tracker.record(pt_ids, f"A2:Chao(L={lname}+{rl},R={rname}+{rr})")
                if cribs > a2_best_crib:
                    a2_best_crib = cribs

    a2_tested = tracker.tested - a1_tested
    a2_time = time.perf_counter() - t1

    # A4: Exact Left-Wheel Bijection Test across ALL 26! Right Wheels
    # For every left wheel in pool x 26 rotations (58*26 = 1,508 left wheels),
    # check if ANY right wheel out of 26! can satisfy all 24 cribs simultaneously.
    t_a4 = time.perf_counter()
    a4_tested = 0
    a4_zero_conflict = 0
    a4_best_upper = -1
    a4_min_conflicts = 999
    a4_best_label = ""
    for lname, _, lids in pool:
        for rl in range(26):
            l_cur = lids[rl:] + lids[:rl]
            origins = chaocipher_right_origins(CT_BYTES, l_cur)
            upper_cribs, conflicts = max_bijective_cribs_for_left(origins)
            a4_tested += 1
            if conflicts == 0:
                a4_zero_conflict += 1
            if conflicts < a4_min_conflicts or (
                conflicts == a4_min_conflicts and upper_cribs > a4_best_upper
            ):
                a4_min_conflicts = conflicts
                a4_best_upper = upper_cribs
                a4_best_label = f"L={lname}+{rl}"
    a4_time = time.perf_counter() - t_a4

    # A3: Simulated Annealing / Hill-Climbing over arbitrary initial wheel permutations
    t2 = time.perf_counter()
    rng = random.Random(20260413)
    sa_restarts = 16
    sa_steps = 2500
    sa_best_crib = -1

    for restart in range(sa_restarts):
        shared_wheel = restart >= 12  # 12 independent-wheel restarts, 4 shared-wheel restarts
        if restart == 0:
            left = alpha_to_ids(KRYPTOS_ALPHABET)
            right = alpha_to_ids(STD_ALPHABET)
        elif restart == 1:
            left = alpha_to_ids(STD_ALPHABET)
            right = alpha_to_ids(KRYPTOS_ALPHABET)
        elif restart == 2:
            left = alpha_to_ids(make_keyed_alphabet("PALIMPSEST", KRYPTOS_ALPHABET))
            right = alpha_to_ids(make_keyed_alphabet("ABSCISSA", KRYPTOS_ALPHABET))
        else:
            left = list(range(26))
            rng.shuffle(left)
            if shared_wheel:
                right = left.copy()
            else:
                right = list(range(26))
                rng.shuffle(right)

        pt_ids = chaocipher_decrypt_ids(CT_BYTES, left, right)
        cur_cribs = count_cribs_ids(pt_ids)
        cur_ll = mono_ll_ids(pt_ids)
        cur_score = cur_cribs * 3.0 + cur_ll
        tracker.record(pt_ids, f"A3:SA_init(r={restart})")

        best_l = left.copy()
        best_r = right.copy()
        best_c = cur_cribs
        best_pt = pt_ids

        t_start = 2.5
        t_end = 0.08
        for step in range(sa_steps):
            cand_l = left.copy()
            cand_r = right.copy()
            move_type = rng.random()
            if shared_wheel:
                if move_type < 0.85:
                    a, b = rng.sample(range(26), 2)
                    cand_l[a], cand_l[b] = cand_l[b], cand_l[a]
                    cand_r = cand_l.copy()
                else:
                    sh = rng.randrange(1, 26)
                    cand_l = cand_l[sh:] + cand_l[:sh]
                    cand_r = cand_l.copy()
            else:
                if move_type < 0.45:
                    a, b = rng.sample(range(26), 2)
                    cand_l[a], cand_l[b] = cand_l[b], cand_l[a]
                elif move_type < 0.90:
                    a, b = rng.sample(range(26), 2)
                    cand_r[a], cand_r[b] = cand_r[b], cand_r[a]
                elif move_type < 0.95:
                    sh = rng.randrange(1, 26)
                    cand_l = cand_l[sh:] + cand_l[:sh]
                else:
                    sh = rng.randrange(1, 26)
                    cand_r = cand_r[sh:] + cand_r[:sh]

            cand_pt = chaocipher_decrypt_ids(CT_BYTES, cand_l, cand_r)
            cand_cribs = count_cribs_ids(cand_pt)
            cand_ll = mono_ll_ids(cand_pt)
            cand_score = cand_cribs * 3.0 + cand_ll
            tracker.tested += 1

            delta = cand_score - cur_score
            temp = t_start * ((t_end / t_start) ** (step / sa_steps))
            if delta >= 0 or rng.random() < math.exp(delta / temp):
                left = cand_l
                right = cand_r
                cur_cribs = cand_cribs
                cur_ll = cand_ll
                cur_score = cand_score
                if cand_cribs > best_c or (cand_cribs == best_c and cand_ll > mono_ll_ids(best_pt)):
                    best_c = cand_cribs
                    best_l = cand_l.copy()
                    best_r = cand_r.copy()
                    best_pt = cand_pt

        if best_c > sa_best_crib:
            sa_best_crib = best_c
        # Record best from this restart (decrement tested by 1 since already counted)
        tracker.tested -= 1
        mode_tag = "shared" if shared_wheel else "indep"
        tracker.record(
            best_pt,
            f"A3:SA_{mode_tag}(r={restart},L={ids_to_str(best_l)[:8]}..,R={ids_to_str(best_r)[:8]}..)",
        )

    a3_tested = tracker.tested - a1_tested - a2_tested
    a3_time = time.perf_counter() - t2

    # Null-Control SA on random 97-char ciphertext (to calibrate right-wheel overfitting)
    t_null = time.perf_counter()
    null_rng = random.Random(99999)
    null_ct = [null_rng.randrange(26) for _ in range(N_LEN)]
    null_best_crib = -1
    for _ in range(8):
        left = list(range(26))
        right = list(range(26))
        null_rng.shuffle(left)
        null_rng.shuffle(right)
        pt_ids = chaocipher_decrypt_ids(null_ct, left, right)
        cur_score = count_cribs_ids(pt_ids) * 3.0 + mono_ll_ids(pt_ids)
        for step in range(sa_steps):
            cand_l = left.copy()
            cand_r = right.copy()
            if null_rng.random() < 0.5:
                a, b = null_rng.sample(range(26), 2)
                cand_l[a], cand_l[b] = cand_l[b], cand_l[a]
            else:
                a, b = null_rng.sample(range(26), 2)
                cand_r[a], cand_r[b] = cand_r[b], cand_r[a]
            cand_pt = chaocipher_decrypt_ids(null_ct, cand_l, cand_r)
            cc = count_cribs_ids(cand_pt)
            cand_score = cc * 3.0 + mono_ll_ids(cand_pt)
            if cc > null_best_crib:
                null_best_crib = cc
            delta = cand_score - cur_score
            temp = 2.5 * ((0.08 / 2.5) ** (step / sa_steps))
            if delta >= 0 or null_rng.random() < math.exp(delta / temp):
                left, right, cur_score = cand_l, cand_r, cand_score
    null_time = time.perf_counter() - t_null

    summary = {
        "a1_tested": a1_tested,
        "a1_best_crib": a1_best_crib,
        "a1_time": a1_time,
        "a2_pairs": len(promising_pair_indices),
        "a2_tested": a2_tested,
        "a2_best_crib": a2_best_crib,
        "a2_time": a2_time,
        "a4_tested": a4_tested,
        "a4_zero_conflict": a4_zero_conflict,
        "a4_min_conflicts": a4_min_conflicts,
        "a4_best_upper": a4_best_upper,
        "a4_best_label": a4_best_label,
        "a4_time": a4_time,
        "a3_restarts": sa_restarts,
        "a3_steps": sa_steps,
        "a3_tested": a3_tested,
        "a3_best_crib": sa_best_crib,
        "a3_time": a3_time,
        "null_best_crib": null_best_crib,
        "null_time": null_time,
        "total_tested": tracker.tested + a4_tested,
        "best_crib": tracker.best_crib,
        "structured_best_crib": max(a1_best_crib, a2_best_crib),
    }
    return tracker, summary


# ---------------------------------------------------------------------------
# Part B Runner
# ---------------------------------------------------------------------------

def run_part_b(pool: list[tuple[str, str, list[int]]]) -> tuple[TopTracker, dict[str, object]]:
    tracker = TopTracker(limit=10)
    t0 = time.perf_counter()

    # Select core alphabets + key Kryptos alphabets for Part B
    name_to_entry = {name: (name, alpha, ids) for name, alpha, ids in pool}
    b_names = [
        "STD",
        "KRYPTOS",
        "STD_REV",
        "KRYPTOS_REV",
        "PALIMPSEST_STD",
        "ABSCISSA_STD",
        "BERLINCLOCK_STD",
        "EASTNORTHEAST_STD",
        "SANBORN_STD",
        "SCHEIDT_STD",
        "MENGENLEHREUHR_STD",
        "IQLUSION_STD",
        "LAYERTWO_STD",
        "SHADOW_STD",
        "LIGHT_STD",
    ]
    b_alphas = [name_to_entry[n] for n in b_names if n in name_to_entry]
    core_alphas = [name_to_entry[n] for n in ["STD", "KRYPTOS", "STD_REV", "KRYPTOS_REV"]]

    k_val_map = [0] * 26
    for i, ch in enumerate(KRYPTOS_ALPHABET):
        k_val_map[ord(ch) - A_ORD] = i

    # B1: Constant per-step rotation (k = 1..25, all 26 initial shifts)
    # Test all (P, C) pairs among core_alphas, plus (STD/KRYPTOS, kw) and (kw, kw)
    b1_pairs: list[tuple[tuple[str, str, list[int]], tuple[str, str, list[int]]]] = []
    seen_b1: set[tuple[str, str]] = set()
    for p_ent in core_alphas:
        for c_ent in b_alphas:
            key = (p_ent[0], c_ent[0])
            if key not in seen_b1:
                seen_b1.add(key)
                b1_pairs.append((p_ent, c_ent))
    for ent in b_alphas:
        key = (ent[0], ent[0])
        if key not in seen_b1:
            seen_b1.add(key)
            b1_pairs.append((ent, ent))

    for (pname, _, pids), (cname, _, cids) in b1_pairs:
        c_rots = [cids[r:] + cids[:r] for r in range(26)]
        for r0 in range(26):
            c_cur = c_rots[r0]
            for k in range(1, 26):
                pt_ids = dynamic_decrypt_ids(CT_BYTES, pids, c_cur, "rot_const", param=k, direction=1)
                tracker.record(pt_ids, f"B1:rot_const(P={pname},C={cname}+{r0},k={k})")

    b1_tested = tracker.tested
    b1_time = time.perf_counter() - t0

    # B2: State-dependent rotation (rot_pos, rot_pt, rot_ct)
    t1 = time.perf_counter()
    for (pname, _, pids), (cname, _, cids) in b1_pairs:
        c_rots = [cids[r:] + cids[:r] for r in range(26)]
        for r0 in range(26):
            c_cur = c_rots[r0]
            for direction in (1, -1):
                d_str = "+" if direction == 1 else "-"
                for offset in (0, 1):
                    # rot_pos
                    pt_ids = dynamic_decrypt_ids(CT_BYTES, pids, c_cur, "rot_pos", direction=direction, offset=offset)
                    tracker.record(pt_ids, f"B2:rot_pos(P={pname},C={cname}+{r0},d={d_str},off={offset})")
                    # rot_pt & rot_ct with STD and KRYPTOS value mappings
                    for vname, vmap in (("STD", None), ("KRY", k_val_map)):
                        pt_ids = dynamic_decrypt_ids(
                            CT_BYTES, pids, c_cur, "rot_pt", direction=direction, offset=offset, val_map=vmap
                        )
                        tracker.record(pt_ids, f"B2:rot_pt(P={pname},C={cname}+{r0},d={d_str},off={offset},v={vname})")
                        pt_ids = dynamic_decrypt_ids(
                            CT_BYTES, pids, c_cur, "rot_ct", direction=direction, offset=offset, val_map=vmap
                        )
                        tracker.record(pt_ids, f"B2:rot_ct(P={pname},C={cname}+{r0},d={d_str},off={offset},v={vname})")

    b2_tested = tracker.tested - b1_tested
    b2_time = time.perf_counter() - t1

    # B3: Move-To-Front / Move-To-Back / Swap dynamic substitution
    t2 = time.perf_counter()
    mtf_rules = [
        "mtf_c",
        "mtb_c",
        "mtf_p",
        "mtb_p",
        "mtf_c_mtb_p",
        "mtf_c_rot1_p",
        "swap_front_c",
        "swap_back_c",
        "swap_adj_c",
        "swap_adj_p",
    ]
    for (pname, _, pids), (cname, _, cids) in b1_pairs:
        c_rots = [cids[r:] + cids[:r] for r in range(26)]
        for r0 in range(26):
            c_cur = c_rots[r0]
            for rule in mtf_rules:
                pt_ids = dynamic_decrypt_ids(CT_BYTES, pids, c_cur, rule)
                tracker.record(pt_ids, f"B3:{rule}(P={pname},C={cname}+{r0})")

    b3_tested = tracker.tested - b1_tested - b2_tested
    b3_time = time.perf_counter() - t2

    summary = {
        "b1_tested": b1_tested,
        "b1_time": b1_time,
        "b2_tested": b2_tested,
        "b2_time": b2_time,
        "b3_tested": b3_tested,
        "b3_time": b3_time,
        "total_tested": tracker.tested,
        "best_crib": tracker.best_crib,
    }
    return tracker, summary


def main() -> None:
    t_all = time.perf_counter()
    print("=== Experiment H13: Chaocipher & Dynamic Self-Updating Alphabet Ciphers ===")
    verify_chaocipher()
    verify_dynamic_rules()
    print("[OK] Verified Byrne Chaocipher (Rubin 2010 test vector) and all Part B dynamic rules.\n")

    pool = build_alphabet_pool()
    print(f"Alphabet pool size: {len(pool)} unique 26-letter alphabets ({len(KEYWORDS)} keywords + 4 base).")

    tracker_a, sum_a = run_part_a(pool)
    print("\n--- Part A: True Byrne Chaocipher (1918) ---")
    print(
        f"  A1 Pairwise 0-rot sweep : {sum_a['a1_tested']:,} tested | best={sum_a['a1_best_crib']}/{TOTAL_CRIBS} ({sum_a['a1_time']:.2f}s)\n"
        f"  A2 26x26 rotation sweep : {sum_a['a2_tested']:,} tested across {sum_a['a2_pairs']} pairs | best={sum_a['a2_best_crib']}/{TOTAL_CRIBS} ({sum_a['a2_time']:.2f}s)\n"
        f"  A4 Exact Left-Wheel Test: {sum_a['a4_tested']:,} left wheels x all 26! right wheels | 0-conflict={sum_a['a4_zero_conflict']} | min_conflicts={sum_a['a4_min_conflicts']} (best upper={sum_a['a4_best_upper']}/24, {sum_a['a4_best_label']}, {sum_a['a4_time']:.2f}s)\n"
        f"  A3 Simulated Annealing  : {sum_a['a3_tested']:,} tested ({sum_a['a3_restarts']} restarts x {sum_a['a3_steps']} steps, best={sum_a['a3_best_crib']}/{TOTAL_CRIBS}, {sum_a['a3_time']:.2f}s)\n"
        f"     Null-Control SA (rnd): best={sum_a['null_best_crib']}/{TOTAL_CRIBS} on random 97-char CT ({sum_a['null_time']:.2f}s) -> calibrates right-wheel overfitting\n"
        f"  Part A Total            : {sum_a['total_tested']:,} tested | structured best={sum_a['structured_best_crib']}/{TOTAL_CRIBS} | SA best={sum_a['best_crib']}/{TOTAL_CRIBS}"
    )
    print("  Top 5 Part A candidates:")
    for cribs, ll, ioc, label, pt in tracker_a.items[:5]:
        print(f"    crib={cribs:2d}/24  IoC={ioc:.4f}  LL={ll:.3f}  {label}")
        print(f"      PT: {pt}")

    tracker_b, sum_b = run_part_b(pool)
    print("\n--- Part B: Simple Dynamic Alphabet Rotation & MTF/MTB Substitution ---")
    print(
        f"  B1 Constant rotation (k=1..25) : {sum_b['b1_tested']:,} tested ({sum_b['b1_time']:.2f}s)\n"
        f"  B2 State-dependent rotation    : {sum_b['b2_tested']:,} tested ({sum_b['b2_time']:.2f}s)\n"
        f"  B3 MTF / MTB / Swap dynamic    : {sum_b['b3_tested']:,} tested ({sum_b['b3_time']:.2f}s)\n"
        f"  Part B Total                   : {sum_b['total_tested']:,} tested | best crib = {sum_b['best_crib']}/{TOTAL_CRIBS}"
    )
    print("  Top 5 Part B candidates:")
    for cribs, ll, ioc, label, pt in tracker_b.items[:5]:
        print(f"    crib={cribs:2d}/24  IoC={ioc:.4f}  LL={ll:.3f}  {label}")
        print(f"      PT: {pt}")

    # Overall summary
    all_top = sorted(tracker_a.items + tracker_b.items, key=lambda x: (x[0], x[1]), reverse=True)
    overall_best = all_top[0]
    total_tested = sum_a["total_tested"] + tracker_b.tested
    elapsed = time.perf_counter() - t_all

    # Double-check best candidate with k4 library functions
    chk_matches, chk_total = check_cribs(overall_best[4])
    chk_ioc = index_of_coincidence(overall_best[4])
    chk_ll = monogram_log_likelihood(overall_best[4])

    structured_best = max(int(sum_a["structured_best_crib"]), int(sum_b["best_crib"]))
    sa_overfits = int(sum_a["a3_best_crib"]) <= int(sum_a["null_best_crib"]) + 2 and chk_ioc < 0.055
    is_promising = (
        structured_best >= 12
        or int(sum_a["a4_zero_conflict"]) > 0
        or (not sa_overfits and chk_matches >= 16 and chk_ioc >= 0.055)
    )
    status = "promising" if is_promising else "ruled_out"

    print("\n=== H13 Overall Summary ===")
    print(f"  Total configurations tested : {total_tested:,}")
    print(f"  Structured sweep best crib  : {structured_best}/{chk_total} (A1/A2={sum_a['structured_best_crib']}/24, B={sum_b['best_crib']}/24)")
    print(f"  SA free-wheel best crib     : {chk_matches}/{chk_total} vs Null-Control {sum_a['null_best_crib']}/{chk_total} ({overall_best[3]})")
    print(f"  Exact A4 0-conflict wheels  : {sum_a['a4_zero_conflict']}/{sum_a['a4_tested']} (min conflicts = {sum_a['a4_min_conflicts']})")
    print(f"  Best candidate IoC          : {chk_ioc:.4f} (K4 raw IoC = {index_of_coincidence(K4_CIPHERTEXT):.4f})")
    print(f"  Best candidate Monogram LL  : {chk_ll:.3f}")
    print(f"  Best candidate PT           : {overall_best[4]}")
    print(f"  Total elapsed time          : {elapsed:.2f}s")
    print(f"  Recommended status          : {status}")


if __name__ == "__main__":
    main()
