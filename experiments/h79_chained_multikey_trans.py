"""Experiment H79: Non-Periodic Multi-Keyword Chained 97-Char Keystreams x Transposition.

Builds structured non-periodic 97+ character keystreams by chaining distinct
thematic keywords (K0-K3 progression, Berlin/Weltzeituhr/Alexanderplatz,
Carter/Tutankhamen, CIA/Langley/Magnetic, spelled-out K2 coordinates & dates,
and Weltzeituhr 24-city chains), then tests:
  1. Standalone across all 6 substitution modes (STD/KRYPTOS x Vig/Beau/Var)
     and all offsets 0..len-97.
  2. Combined with Columnar Transpositions (w = 2..6, all 872 permutations)
     plus K3-style 98/99/100 grid rotations, in both Sub->Trans and Trans->Sub
     orders, using exact one-hot BLAS SGEMM vectorization in NumPy.
"""

from __future__ import annotations

import itertools
import random
import sys
import time
from pathlib import Path

import numpy as np

# Ensure workspace root is importable when run as a script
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
    index_of_coincidence,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LETTERS = [CRIB_CHARS[int(p)] for p in CRIB_POS]
NUM_CRIBS = len(CRIB_POS)  # 24

MODES = [
    ("STD", STD_ALPHABET, "vigenere"),
    ("STD", STD_ALPHABET, "beaufort"),
    ("STD", STD_ALPHABET, "variant"),
    ("KRYPTOS", KRYPTOS_ALPHABET, "vigenere"),
    ("KRYPTOS", KRYPTOS_ALPHABET, "beaufort"),
    ("KRYPTOS", KRYPTOS_ALPHABET, "variant"),
]


def _clean(text: str) -> str:
    return "".join(ch for ch in text.upper() if "A" <= ch <= "Z")


def _chain_no_repeat(words: list[str], min_len: int = N) -> str:
    """Concatenate distinct words until reaching at least min_len characters."""
    out: list[str] = []
    seen: set[str] = set()
    total = 0
    for w in words:
        cw = _clean(w)
        if not cw or cw in seen:
            continue
        seen.add(cw)
        out.append(cw)
        total += len(cw)
        if total >= min_len:
            break
    return "".join(out)


def build_thematic_chains() -> list[tuple[str, str]]:
    """Build 5,000+ structured non-periodic thematic chains (each length >= 97)."""
    chains: list[tuple[str, str]] = []
    seen_full: set[str] = set()

    def add(label: str, text: str) -> None:
        s = _clean(text)
        if len(s) >= N and s not in seen_full:
            seen_full.add(s)
            chains.append((label, s))

    # --- Core Thematic Word Pools ---
    core_prompt_words = [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "IQLUSION", "UNDERGRUUND",
        "LAYERTWO", "DESPARATLY", "SLOWLY", "YAR", "HILL",
        "SHADOWFORCES", "VIRTUALLYINVISIBLE", "LUCIDMEMORY", "TISYOURPOSITION",
        "BERLINCLOCK", "EASTNORTHEAST", "WELTZEITUHR", "ALEXANDERPLATZ",
        "ERICHJOHN", "MENGENLEHREUHR", "BRANDENBURG", "SANBORN", "SCHEIDT",
        "WEBSTER", "LANGLEY", "CARTER", "TUTANKHAMEN", "MAGNETIC",
        "COMPASS", "LODESTONE",
    ]

    k0_k3_progression = [
        "VIRTUALLYINVISIBLE", "SHADOWFORCES", "LUCIDMEMORY", "TISYOURPOSITION",
        "DIGETALINTERPRETATU", "KRYPTOS", "PALIMPSEST", "IQLUSION",
        "BETWEEN", "SUBTLE", "SHADING", "ABSENCE", "LIGHT", "NUANCE",
        "ABSCISSA", "TOTALLY", "INVISIBLE", "EARTHS", "MAGNETIC", "FIELD",
        "UNDERGRUUND", "LAYERTWO", "IDBYROWS", "DESPARATLY", "SLOWLY",
        "PASSAGE", "DEBRIS", "DOORWAY", "CHAMBER", "CANDLE", "FLAME",
        "WONDERFUL", "THINGS", "YAR", "HILL", "DYAHR",
    ]

    berlin_clock_pool = [
        "BERLINCLOCK", "EASTNORTHEAST", "WELTZEITUHR", "ALEXANDERPLATZ",
        "ERICHJOHN", "MENGENLEHREUHR", "BRANDENBURG", "BERLIN", "WALL",
        "WORLDCLOCK", "KURFURSTENDAMM", "EUROPA", "CENTER", "CHECKPOINTCHARLIE",
        "EASTBERLIN", "WESTBERLIN", "POTSDAMERPLATZ", "FERNSEHTURM",
        "NOVEMBERNINENINETEENEIGHTYNINE", "OCTOBERSECONDNINETEENSIXTYNINE",
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SANBORN", "SCHEIDT",
    ]

    carter_egypt_pool = [
        "CARTER", "TUTANKHAMEN", "HOWARDCARTER", "LORDCARNARVON",
        "SLOWLY", "DESPARATLY", "PASSAGE", "DEBRIS", "DOORWAY", "CHAMBER",
        "CANDLE", "FLAME", "WONDERFUL", "THINGS", "VALLEYOFTHEKINGS",
        "LUXOR", "CAIRO", "THEBES", "PHARAOH", "TOMB", "TREASURE",
        "NOVEMBERTWENTYSIXNINETEENTWENTYTWO", "KRYPTOS", "PALIMPSEST", "ABSCISSA",
    ]

    cia_magnetic_pool = [
        "SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "WILLIAMWEBSTER",
        "JIMSANBORN", "EDSCHEIDT", "CENTRALINTELLIGENCEAGENCY",
        "MAGNETIC", "COMPASS", "LODESTONE", "NORTH", "EAST", "NORTHEAST",
        "UNDERGRUUND", "LAYERTWO", "IQLUSION", "KRYPTOS", "PALIMPSEST",
        "ABSCISSA", "SHADOWFORCES", "VIRTUALLYINVISIBLE", "LUCIDMEMORY",
        "TISYOURPOSITION", "ANTIPODES", "CYRILLIC", "PROJECTOR", "YAR", "HILL",
    ]

    # --- 1. Canonical K0-K3 / Thematic Progression Chains & Rotations/Reversals ---
    canonical_lists = [
        ("k0k3_prog", k0_k3_progression),
        ("core_prompt", core_prompt_words),
        ("berlin_clock", berlin_clock_pool),
        ("carter_egypt", carter_egypt_pool),
        ("cia_magnetic", cia_magnetic_pool),
    ]
    for name, wlist in canonical_lists:
        full = "".join(_clean(w) for w in wlist)
        add(f"{name}_fwd", full)
        add(f"{name}_rev_chars", full[::-1])
        rev_words = "".join(_clean(w) for w in reversed(wlist))
        add(f"{name}_rev_words", rev_words)
        add(f"{name}_rev_words_chars", rev_words[::-1])
        # Word-level cyclic rotations
        for r in range(1, len(wlist)):
            rot = "".join(_clean(w) for w in (wlist[r:] + wlist[:r]))
            add(f"{name}_wrot{r}", rot)
            add(f"{name}_wrot{r}_rev", rot[::-1])

    # --- 2. Spelled-Out K2 Coordinates & Historical Dates ---
    k2_coord_variants = [
        "THIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTHSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWEST",
        "THIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXANDAHALFSECONDSNORTHSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWEST",
        "THIRTYEIGHTFIFTYSEVENSIXPOINTFIVENORTHSEVENTYSEVENEIGHTFORTYFOURWESTKRYPTOSPALIMPSESTABSCISSALAYERTWO",
        "THIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTHSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWESTIDBYROWS",
        "THIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTHSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWESTLAYERTWO",
        "THREEIGHTFIVESEVENSIXFIVENORTHSEVENSEVENEIGHTFOURFOURWESTKRYPTOSPALIMPSESTABSCISSABERLINCLOCKEASTNORTHEAST",
        "NORTH38DEGREES57MINUTES6POINT5SECONDSWEST77DEGREES8MINUTES44SECONDS",  # cleaned below
        "NORTHTHIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSWESTSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDS",
        "SEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWESTTHIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTH",
        "FIFTYTWODEGREESNORTHNORTHTHIRTEENDEGREESEASTBERLINALEXANDERPLATZWELTZEITUHRKRYPTOSPALIMPSESTABSCISSALAYERTWO",
        "FIFTYTWODEGREESTHIRTYONEFORTYMINUTESNORTH THIRTEENDEGREESFOURTEENMINUTESFORTYEIGHTSECONDSEASTBERLINCLOCKWELTZEITUHR",
    ]
    date_strings = [
        "NOVEMBERNINENINETEENEIGHTYNINE",
        "NOVEMBERNINTHNINETEENEIGHTYNINE",
        "NINTHOFNOVEMBERNINETEENEIGHTYNINE",
        "NOVEMBERTWENTYSIXNINETEENTWENTYTWO",
        "NOVEMBERTWENTYSIXTHNINETEENTWENTYTWO",
        "TWENTYSIXTHOFNOVEMBERNINETEENTWENTYTWO",
        "NOVEMBERTHREENINETEENNINETY",
        "NOVEMBERTHIRDNINETEENNINETY",
        "THIRDOFNOVEMBERNINETEENNINETY",
        "OCTOBERSECONDNINETEENSIXTYNINE",
        "OCTOBERTWONINETEENSIXTYNINE",
        "NINETEENEIGHTYNINENINETEENNINETY",
        "NINETEENTWENTYTWONINETEENEIGHTYNINENINETEENNINETY",
    ]
    coord_prefixes = [
        "", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "LAYERTWO", "IDBYROWS",
        "BERLINCLOCK", "EASTNORTHEAST", "WELTZEITUHR", "ALEXANDERPLATZ",
        "SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "UNDERGRUUND", "IQLUSION",
        "SHADOWFORCES", "VIRTUALLYINVISIBLE", "CARTER", "TUTANKHAMEN",
    ]
    for i, cv in enumerate(k2_coord_variants):
        ccv = _clean(cv)
        if len(ccv) >= N:
            add(f"k2coord_{i}", ccv)
            add(f"k2coord_{i}_rev", ccv[::-1])
            for rot in range(1, min(len(ccv), 40)):
                add(f"k2coord_{i}_rot{rot}", ccv[rot:] + ccv[:rot])
        for pfx in coord_prefixes:
            if pfx:
                add(f"k2coord_{i}_pfx_{pfx}", pfx + ccv)
                add(f"k2coord_{i}_sfx_{pfx}", ccv + pfx)

    # Multi-date + coordinate + keyword chains
    for d1, d2 in itertools.permutations(date_strings[:8], 2):
        for tail in [
            "BERLINCLOCKEASTNORTHEASTKRYPTOSPALIMPSESTABSCISSA",
            "WELTZEITUHRALEXANDERPLATZBRANDENBURGSANBORNSCHEIDT",
            "CARTERTUTANKHAMENSLOWLYDESPARATLYUNDERGRUUNDLAYERTWO",
            "THIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTHSEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWEST",
        ]:
            s = d1 + d2 + tail
            add(f"datechain_{d1[:10]}_{d2[:10]}_{tail[:8]}", s)
            add(f"datechain_rev_{d1[:10]}_{d2[:10]}_{tail[:8]}", s[::-1])

    for d1, d2, d3 in itertools.permutations(date_strings[:6], 3):
        s = d1 + d2 + d3 + "KRYPTOSBERLINCLOCK"
        add(f"date3_{d1[:8]}_{d2[:8]}_{d3[:8]}", s)

    # --- 3. Weltzeituhr 24-City Chains ---
    # Authentic 24 time-zone facets of the Alexanderplatz Weltzeituhr (German & English)
    welt_24_de = [
        "LONDON", "BERLIN", "KAIRO", "MOSKAU", "BAKU", "TASCHKENT",
        "ALMAATA", "NOWOSIBIRSK", "PEKING", "TOKIO", "SYDNEY", "MAGADAN",
        "WELLINGTON", "SAMOA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO",
        "DENVER", "MEXIKO", "NEWYORK", "CARACAS", "RIODEJANEIRO",
        "FERNANDODENORONHA", "AZOREN",
    ]
    welt_24_en = [
        "LONDON", "BERLIN", "CAIRO", "MOSCOW", "BAKU", "TASHKENT",
        "ALMAATA", "NOVOSIBIRSK", "BEIJING", "TOKYO", "SYDNEY", "MAGADAN",
        "WELLINGTON", "SAMOA", "HONOLULU", "ANCHORAGE", "SANFRANCISCO",
        "DENVER", "MEXICOCITY", "NEWYORK", "CARACAS", "RIODEJANEIRO",
        "FERNANDODENORONHA", "AZORES",
    ]
    welt_24_alt = [
        "GREENWICH", "BERLIN", "ATHEN", "LENINGRAD", "TEHERAN", "KARATSCHI",
        "DAKKA", "BANGKOK", "SHANGHAI", "PJONGJANG", "MELBOURNE", "WLADIWOSTOK",
        "AUCKLAND", "APIA", "HONOLULU", "NOME", "LOSANGELES", "DENVER",
        "CHICAGO", "WASHINGTON", "HAVANNA", "BUENOSAIRES", "KAPVERDEN", "REYKJAVIK",
    ]
    welt_24_short = [
        "LONDON", "BERLIN", "CAIRO", "MOSCOW", "BAKU", "OMSK",
        "DELHI", "BANGKOK", "PEKING", "TOKYO", "SYDNEY", "NOUMEA",
        "AUCKLAND", "SAMOA", "HONOLULU", "JUNEAU", "LOSANGELES", "DENVER",
        "CHICAGO", "NEWYORK", "CARACAS", "RIO", "RECIFE", "AZORES",
    ]
    welt_prefixes = [
        "", "WELTZEITUHR", "ALEXANDERPLATZ", "BERLINCLOCK", "ERICHJOHN",
        "EASTNORTHEAST", "KRYPTOS", "BERLINCLOCKEASTNORTHEAST",
        "WELTZEITUHRALEXANDERPLATZ", "KRYPTOSPALIMPSESTABSCISSA",
    ]
    for wname, cities in [
        ("welt_de", welt_24_de),
        ("welt_en", welt_24_en),
        ("welt_alt", welt_24_alt),
        ("welt_short", welt_24_short),
    ]:
        for start in range(len(cities)):
            cw = cities[start:] + cities[:start]
            ccw = list(reversed(cw))
            s_cw = "".join(cw)
            s_ccw = "".join(ccw)
            add(f"{wname}_cw_{start}", s_cw)
            add(f"{wname}_ccw_{start}", s_ccw)
            add(f"{wname}_cw_{start}_rev", s_cw[::-1])
            add(f"{wname}_ccw_{start}_rev", s_ccw[::-1])
            for pfx in welt_prefixes[1:]:
                add(f"{wname}_cw_{start}_{pfx[:8]}", pfx + s_cw)
                add(f"{wname}_ccw_{start}_{pfx[:8]}", pfx + s_ccw)

    # --- 4. Systematic Permutations of Core Keyword Sets ---
    # All 120 permutations of 5 primary Kryptos/K4 keywords, extended with remaining distinct words
    primary5 = ["KRYPTOS", "PALIMPSEST", "ABSCISSA", "LAYERTWO", "BERLINCLOCK"]
    rest_core = [w for w in core_prompt_words if w not in primary5]
    for idx, perm in enumerate(itertools.permutations(primary5)):
        s = _chain_no_repeat(list(perm) + rest_core, min_len=120)
        add(f"perm5_k4_{idx}", s)
        add(f"perm5_k4_{idx}_rev", s[::-1])

    # All 120 permutations of 5 Berlin/Clock/Compass keywords
    berlin5 = ["BERLINCLOCK", "EASTNORTHEAST", "WELTZEITUHR", "ALEXANDERPLATZ", "BRANDENBURG"]
    rest_berlin = [w for w in core_prompt_words if w not in berlin5]
    for idx, perm in enumerate(itertools.permutations(berlin5)):
        s = _chain_no_repeat(list(perm) + rest_berlin, min_len=120)
        add(f"perm5_berlin_{idx}", s)

    # All 120 permutations of 5 K0/Anomaly keywords
    k0_5 = ["SHADOWFORCES", "VIRTUALLYINVISIBLE", "LUCIDMEMORY", "TISYOURPOSITION", "IQLUSION"]
    rest_k0 = [w for w in core_prompt_words if w not in k0_5]
    for idx, perm in enumerate(itertools.permutations(k0_5)):
        s = _chain_no_repeat(list(perm) + rest_k0, min_len=120)
        add(f"perm5_k0_{idx}", s)

    # All 120 permutations of 5 People/Places/Magnetic keywords
    cia5 = ["SANBORN", "SCHEIDT", "WEBSTER", "LANGLEY", "MAGNETIC"]
    rest_cia = [w for w in core_prompt_words if w not in cia5]
    for idx, perm in enumerate(itertools.permutations(cia5)):
        s = _chain_no_repeat(list(perm) + rest_cia, min_len=120)
        add(f"perm5_cia_{idx}", s)

    # --- 5. Deterministic Random Thematic Permutations (No Word Repetition!) ---
    rng = random.Random(79)
    themed_pools = [
        ("rnd_core", core_prompt_words, 1600),
        ("rnd_k0k3", k0_k3_progression, 900),
        ("rnd_berlin", berlin_clock_pool, 700),
        ("rnd_carter", carter_egypt_pool, 600),
        ("rnd_cia", cia_magnetic_pool, 700),
        ("rnd_all", list(dict.fromkeys(
            core_prompt_words + k0_k3_progression + berlin_clock_pool
            + carter_egypt_pool + cia_magnetic_pool + welt_24_de[:12]
        )), 1500),
    ]
    for pname, pool, count in themed_pools:
        pool_copy = list(pool)
        for i in range(count):
            rng.shuffle(pool_copy)
            s = _chain_no_repeat(pool_copy, min_len=115)
            add(f"{pname}_{i}", s)
            if i % 4 == 0:
                add(f"{pname}_{i}_rev", s[::-1])

    return chains


def build_transpositions() -> list[tuple[str, np.ndarray]]:
    """Build inv_perm arrays (len 97) for w=2..6 columnar + K3 98/99/100 rotations.

    Convention:
      enc[i] = source index read into output position i  (Y[i] = X[enc[i]])
      inv[j] = position in Y where X[j] lands            (X[j] = Y[inv[j]])
    So untransposing C to M is M[j] = C[inv[j]].
    """
    trans: list[tuple[str, np.ndarray]] = []
    seen: set[bytes] = set()

    def add_perm(name: str, enc: list[int]) -> None:
        arr = np.array(enc, dtype=np.int32)
        if len(arr) != N:
            return
        inv = np.empty(N, dtype=np.int32)
        inv[arr] = np.arange(N, dtype=np.int32)
        key = inv.tobytes()
        if key not in seen:
            seen.add(key)
            trans.append((name, inv))

    # 1. All 872 Columnar Transpositions for w = 2..6 (2!+3!+4!+5!+6! = 872)
    for w in range(2, 7):
        for col_order in itertools.permutations(range(w)):
            enc: list[int] = []
            for c in col_order:
                enc.extend(range(c, N, w))
            name = f"col_w{w}_{''.join(map(str, col_order))}"
            add_perm(name, enc)

    # 2. K3-style 98/99/100 Grid Rotations (single & double 90 CW / CCW / 180)
    def grid_rot_perm(rows: int, cols: int, mode: str, pad_front: bool = False) -> list[int]:
        L = rows * cols
        if pad_front:
            pad = L - N
            grid = np.arange(L, dtype=np.int32).reshape(rows, cols) - pad
            # negative entries are dummy
            grid = np.where(grid < 0, L, grid)
        else:
            grid = np.arange(L, dtype=np.int32).reshape(rows, cols)
        if mode == "cw90":
            rot = np.rot90(grid, k=-1)
        elif mode == "ccw90":
            rot = np.rot90(grid, k=1)
        elif mode == "rot180":
            rot = np.rot90(grid, k=2)
        elif mode == "transpose":
            rot = grid.T
        else:
            raise ValueError(mode)
        flat = rot.reshape(-1)
        return [int(x) for x in flat if 0 <= x < N]

    def grid_double_rot_perm(
        r1: int, c1: int, r2: int, c2: int, k1: int, k2: int, pad_front: bool = False
    ) -> list[int]:
        L = r1 * c1
        if pad_front:
            pad = L - N
            g = np.arange(L, dtype=np.int32) - pad
            g = np.where(g < 0, L, g)
        else:
            g = np.arange(L, dtype=np.int32)
        g1 = np.rot90(g.reshape(r1, c1), k=k1).reshape(-1)
        g2 = np.rot90(g1.reshape(r2, c2), k=k2).reshape(-1)
        return [int(x) for x in g2 if 0 <= x < N]

    factorizations = {
        98: [(2, 49), (49, 2), (7, 14), (14, 7)],
        99: [(3, 33), (33, 3), (9, 11), (11, 9)],
        100: [(2, 50), (50, 2), (4, 25), (25, 4), (5, 20), (20, 5), (10, 10)],
    }

    for L, dims in factorizations.items():
        for r, c in dims:
            for pad_front in (False, True):
                pf = "pf" if pad_front else "pb"
                for m in ("cw90", "ccw90", "rot180", "transpose"):
                    p = grid_rot_perm(r, c, m, pad_front=pad_front)
                    add_perm(f"k3_{L}_{r}x{c}_{m}_{pf}", p)
        # Double rotations across factor pairs (like K3's 24x14 -> 8x42)
        for (r1, c1) in dims:
            for (r2, c2) in dims:
                if (r1, c1) == (r2, c2):
                    continue
                for k1, k2, tag in [(-1, -1, "cw_cw"), (1, 1, "ccw_ccw"), (-1, 1, "cw_ccw"), (1, -1, "ccw_cw")]:
                    p = grid_double_rot_perm(r1, c1, r2, c2, k1, k2, pad_front=False)
                    add_perm(f"k3d_{L}_{r1}x{c1}_{r2}x{c2}_{tag}", p)

    return trans


def decrypt_full(
    key_97: str,
    inv_perm: np.ndarray | None,
    order: str,
    alph: str,
    cipher_mode: str,
) -> str:
    """Exact reference decryption using k4 primitives for verification & reporting."""
    dec_fn = {
        "vigenere": vigenere_decrypt,
        "beaufort": beaufort_decrypt,
        "variant": variant_beaufort_decrypt,
    }[cipher_mode]

    if inv_perm is None or order == "standalone":
        return dec_fn(K4_CIPHERTEXT, key_97, alphabet=alph)

    if order == "Sub->Trans":
        # Encryption: Sub then Trans -> Decryption: InvTrans then InvSub
        untrans = "".join(K4_CIPHERTEXT[int(i)] for i in inv_perm)
        return dec_fn(untrans, key_97, alphabet=alph)
    elif order == "Trans->Sub":
        # Encryption: Trans then Sub -> Decryption: InvSub then InvTrans
        unsub = dec_fn(K4_CIPHERTEXT, key_97, alphabet=alph)
        return "".join(unsub[int(i)] for i in inv_perm)
    else:
        raise ValueError(order)


def build_req_key_std(ct_chars: list[str]) -> np.ndarray:
    """Return (6, 24) uint8 array of required key letter STD indices (0..25)."""
    req = np.empty((6, NUM_CRIBS), dtype=np.uint8)
    for m_idx, (_aname, alph, cmode) in enumerate(MODES):
        a_idx = {ch: i for i, ch in enumerate(alph)}
        for c_i in range(NUM_CRIBS):
            cv = a_idx[ct_chars[c_i]]
            pv = a_idx[CRIB_LETTERS[c_i]]
            if cmode == "vigenere":
                kv = (cv - pv) % 26
            elif cmode == "beaufort":
                kv = (cv + pv) % 26
            elif cmode == "variant":
                kv = (pv - cv) % 26
            else:
                raise ValueError(cmode)
            req[m_idx, c_i] = ord(alph[kv]) - 65
    return req


def run_experiment() -> None:
    t0 = time.perf_counter()

    # Step 1: Build structured non-periodic thematic chains
    chains = build_thematic_chains()
    t_chains = time.perf_counter()

    # =========================================================================
    # PART A: Standalone test across ALL 6 modes and ALL offsets 0..len-97
    # =========================================================================
    # Deduplicate all 97-char windows across all chains
    win_to_meta: dict[str, tuple[str, int]] = {}
    for label, s in chains:
        max_off = len(s) - N
        for off in range(max_off + 1):
            w = s[off : off + N]
            if w not in win_to_meta:
                win_to_meta[w] = (label, off)

    all_windows = list(win_to_meta.keys())
    num_windows = len(all_windows)

    # Convert windows at CRIB_POS into uint8 array (num_windows, 24)
    # Fast ASCII conversion via bytes join
    win_bytes = np.frombuffer("".join(all_windows).encode("ascii"), dtype=np.uint8).reshape(num_windows, N) - 65
    win_crib = win_bytes[:, CRIB_POS]  # (num_windows, 24)

    ct_crib_chars = [K4_CIPHERTEXT[int(p)] for p in CRIB_POS]
    req_standalone = build_req_key_std(ct_crib_chars)  # (6, 24)

    best_standalone = (0, "", "", 0, "", 0.0, "")  # (score, label, mode_str, offset, key, ioc, pt)
    standalone_tested = num_windows * 6

    for m_idx, (aname, alph, cmode) in enumerate(MODES):
        matches = np.sum(win_crib == req_standalone[m_idx], axis=1)
        top_i = int(np.argmax(matches))
        top_score = int(matches[top_i])
        if top_score > best_standalone[0]:
            w_key = all_windows[top_i]
            lbl, off = win_to_meta[w_key]
            pt = decrypt_full(w_key, None, "standalone", alph, cmode)
            chk, _ = check_cribs(pt)
            assert chk == top_score, f"Mismatch: {chk} vs {top_score}"
            ioc = index_of_coincidence(pt)
            best_standalone = (top_score, lbl, f"{aname}/{cmode}", off, w_key, ioc, pt)

    t_standalone = time.perf_counter()

    # =========================================================================
    # PART B: Chained Keystreams x Transpositions (Columnar w=2..6 + K3 98/99/100)
    #         Both Sub->Trans and Trans->Sub, all 6 modes
    # =========================================================================
    # Use offset-0 97-char slice of every unique thematic chain (deduplicated)
    primary_keys: list[str] = []
    primary_labels: list[str] = []
    seen_p97: set[str] = set()
    for label, s in chains:
        k97 = s[:N]
        if k97 not in seen_p97:
            seen_p97.add(k97)
            primary_keys.append(k97)
            primary_labels.append(label)

    num_pkeys = len(primary_keys)
    pkey_arr = np.frombuffer("".join(primary_keys).encode("ascii"), dtype=np.uint8).reshape(num_pkeys, N) - 65

    trans_list = build_transpositions()
    num_trans = len(trans_list)
    num_cols = num_trans * 6

    # Build Req_st (24*26, T*6) for Sub->Trans and Req_ts (97*26, T*6) for Trans->Sub
    req_st_mat = np.zeros((NUM_CRIBS * 26, num_cols), dtype=np.float32)
    req_ts_mat = np.zeros((N * 26, num_cols), dtype=np.float32)

    crib_offsets_24 = np.arange(NUM_CRIBS, dtype=np.int32) * 26

    for t_idx, (_tname, inv_perm) in enumerate(trans_list):
        trans_crib_pos = inv_perm[CRIB_POS]  # shape (24,)
        ct_chars_t = [K4_CIPHERTEXT[int(p)] for p in trans_crib_pos]
        req_t = build_req_key_std(ct_chars_t)  # (6, 24)
        base_col = t_idx * 6
        ts_offsets = trans_crib_pos * 26
        for m_idx in range(6):
            col = base_col + m_idx
            vals = req_t[m_idx].astype(np.int32)
            req_st_mat[crib_offsets_24 + vals, col] = 1.0
            req_ts_mat[ts_offsets + vals, col] = 1.0

    # Batch SGEMM over primary_keys
    batch_size = 2000
    best_trans = (0, "", "", "", "", "", 0.0, "")  # (score, order, tname, mode_str, label, key, ioc, pt)
    top_hits: list[tuple[int, str, str, str, str, float, str]] = []

    pos_offsets_97 = np.arange(N, dtype=np.int32) * 26

    for start in range(0, num_pkeys, batch_size):
        end = min(start + batch_size, num_pkeys)
        b_len = end - start
        chunk = pkey_arr[start:end]  # (b_len, 97)
        row_idx = np.arange(b_len, dtype=np.int32)[:, None]

        # 1. Sub->Trans: one-hot on CRIB_POS (b_len, 624)
        k_st = np.zeros((b_len, NUM_CRIBS * 26), dtype=np.float32)
        k_st[row_idx, crib_offsets_24[None, :] + chunk[:, CRIB_POS]] = 1.0
        scores_st = k_st @ req_st_mat  # (b_len, T*6)

        max_st = int(np.rint(scores_st.max()))
        if max_st >= best_trans[0]:
            flat_idx = int(np.argmax(scores_st))
            bi, col = divmod(flat_idx, num_cols)
            t_idx, m_idx = divmod(col, 6)
            tname, inv_perm = trans_list[t_idx]
            aname, alph, cmode = MODES[m_idx]
            k_str = primary_keys[start + bi]
            lbl = primary_labels[start + bi]
            pt = decrypt_full(k_str, inv_perm, "Sub->Trans", alph, cmode)
            chk, _ = check_cribs(pt)
            assert chk == max_st, f"Sub->Trans mismatch: {chk} vs {max_st}"
            ioc = index_of_coincidence(pt)
            cand = (max_st, "Sub->Trans", tname, f"{aname}/{cmode}", lbl, k_str, ioc, pt)
            top_hits.append((max_st, "Sub->Trans", tname, f"{aname}/{cmode}", lbl, ioc, pt))
            if max_st > best_trans[0] or (max_st == best_trans[0] and ioc > best_trans[6]):
                best_trans = cand

        # 2. Trans->Sub: one-hot on all 97 positions (b_len, 2522)
        k_ts = np.zeros((b_len, N * 26), dtype=np.float32)
        k_ts[row_idx, pos_offsets_97[None, :] + chunk] = 1.0
        scores_ts = k_ts @ req_ts_mat  # (b_len, T*6)

        max_ts = int(np.rint(scores_ts.max()))
        if max_ts >= best_trans[0]:
            flat_idx = int(np.argmax(scores_ts))
            bi, col = divmod(flat_idx, num_cols)
            t_idx, m_idx = divmod(col, 6)
            tname, inv_perm = trans_list[t_idx]
            aname, alph, cmode = MODES[m_idx]
            k_str = primary_keys[start + bi]
            lbl = primary_labels[start + bi]
            pt = decrypt_full(k_str, inv_perm, "Trans->Sub", alph, cmode)
            chk, _ = check_cribs(pt)
            assert chk == max_ts, f"Trans->Sub mismatch: {chk} vs {max_ts}"
            ioc = index_of_coincidence(pt)
            cand = (max_ts, "Trans->Sub", tname, f"{aname}/{cmode}", lbl, k_str, ioc, pt)
            top_hits.append((max_ts, "Trans->Sub", tname, f"{aname}/{cmode}", lbl, ioc, pt))
            if max_ts > best_trans[0] or (max_ts == best_trans[0] and ioc > best_trans[6]):
                best_trans = cand

    trans_tested = num_pkeys * num_trans * 6 * 2
    total_tested = standalone_tested + trans_tested
    t_end = time.perf_counter()

    # Determine overall best
    if best_standalone[0] >= best_trans[0]:
        overall_best_crib = best_standalone[0]
        overall_best_ioc = best_standalone[5]
        overall_best_pt = best_standalone[6]
        overall_best_desc = f"standalone | {best_standalone[2]} | {best_standalone[1]} (off={best_standalone[3]})"
    else:
        overall_best_crib = best_trans[0]
        overall_best_ioc = best_trans[6]
        overall_best_pt = best_trans[7]
        overall_best_desc = f"{best_trans[1]} | {best_trans[2]} | {best_trans[3]} | {best_trans[4]}"

    status = "promising" if overall_best_crib >= 14 else "ruled_out"

    print("=== Experiment H79: Non-Periodic Chained Multi-Keyword Keystreams x Transposition ===")
    print(f"Thematic chains generated : {len(chains):,}")
    print(f"Unique 97-char windows    : {num_windows:,} (all offsets 0..len-97)")
    print(f"Unique 97-char primary    : {num_pkeys:,} (used with transpositions)")
    print(f"Transpositions tested     : {num_trans:,} (872 columnar w=2..6 + {num_trans - 872} K3 98/99/100 rotations)")
    print(f"Standalone evaluations    : {standalone_tested:,}")
    print(f"Transposition evaluations : {trans_tested:,} (Sub->Trans & Trans->Sub x 6 modes)")
    print(f"TOTAL evaluations (tested): {total_tested:,}")
    print(f"Timing                    : chains={t_chains - t0:.2f}s, standalone={t_standalone - t_chains:.2f}s, trans={t_end - t_standalone:.2f}s, total={t_end - t0:.2f}s")
    print()
    print(f"Best Standalone : {best_standalone[0]}/24 | IoC={best_standalone[5]:.4f} | {best_standalone[2]} | {best_standalone[1]} (off={best_standalone[3]})")
    print(f"  PT: {best_standalone[6]}")
    print(f"Best Transposed : {best_trans[0]}/24 | IoC={best_trans[6]:.4f} | {best_trans[1]} | {best_trans[2]} | {best_trans[3]} | {best_trans[4]}")
    print(f"  PT: {best_trans[7]}")
    print()
    print(f"OVERALL BEST    : crib_best={overall_best_crib}/24 | ioc={overall_best_ioc:.4f} | status={status}")
    print(f"  Desc: {overall_best_desc}")
    print(f"  PT  : {overall_best_pt}")


if __name__ == "__main__":
    run_experiment()
