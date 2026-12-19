"""Experiment H63: Alexanderplatz Weltzeituhr Exact 1969/1990 Engraved 24-Facet
City List & UTC Time-Zone Offset Models x Transposition / Quagmire III.

Pure cryptanalysis of Kryptos K4 using historical data from the Urania-Weltzeituhr
(Alexanderplatz, East Berlin, erected Sept 30, 1969, designed by Erich John):

Models tested:
  A. Concatenated 24-Facet City Running Key (CW & CCW, German 1969/1990 & English,
     all starting offsets) x 6 modes (STD/KRYPTOS x Vig/Beau/Var)
     AND x Columnar Transpositions (w = 2..6, all 872 permutations) + K3 rotations.
  B. UTC Time-Zone Offset Sequences (0..23, -12..+11, 1..24, Berlin-centered UTC+1,
     Langley-centered UTC-5) used as:
     - Direct cyclic shifts & stretched shifts
     - Progressive shifts
     - Gromark lagged-Fibonacci seeds (base 10 & base 26)
     - 24-column & 12-column transposition keys combined with KRYPTOS Quagmire III
       (PALIMPSEST, ABSCISSA, BERLIN, CLOCK, WELTZEITUHR, URANIA, ALEXANDERPLATZ,
       ERICHJOHN, etc.) PLUS exact analytical p = 1..12 periodic check.
  C. Individual City-Name Keywords (80+ Weltzeituhr engraved cities, German & English)
     tested as single-layer (Vig/Beau/Var/Q3/Autokey/Columnar) AND 2-stage
     (Columnar(city1) + Quagmire3(city2) & reverse) for major Cold-War city pairs,
     plus analytical p = 1..10 check on all city columnar transpositions.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is importable when run directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    autokey_vigenere_decrypt,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)
from k4.stats import ENGLISH_FREQ

# ---------------------------------------------------------------------------
# Core constants & vectorized helpers
# ---------------------------------------------------------------------------

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # shape (24,)
CRIB_CHARS_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]

ALPHABETS = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
CT_ARR = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
    for name in ALPHABETS
}
CRIB_PT_ARR = {
    name: np.array([ALPHA_IDX[name][ch] for ch in CRIB_CHARS_LIST], dtype=np.int16)
    for name in ALPHABETS
}
MODES = ("vig", "beau", "var")


def _clean(s: str) -> str:
    return "".join(ch for ch in s.upper() if "A" <= ch <= "Z")


def _encode(s: str, alpha_name: str) -> np.ndarray:
    idx = ALPHA_IDX[alpha_name]
    return np.array([idx[ch] for ch in s], dtype=np.int16)


def _req_key(c_vals: np.ndarray, p_vals: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vig":
        return (c_vals - p_vals) % 26
    if mode == "beau":
        return (c_vals + p_vals) % 26
    if mode == "var":
        return (p_vals - c_vals) % 26
    raise ValueError(mode)


def _decrypt_arr(
    c_vals: np.ndarray, k_vals: np.ndarray, alpha_name: str, mode: str
) -> str:
    if mode == "vig":
        p_vals = (c_vals - k_vals) % 26
    elif mode == "beau":
        p_vals = (k_vals - c_vals) % 26
    elif mode == "var":
        p_vals = (c_vals + k_vals) % 26
    else:
        raise ValueError(mode)
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] for v in p_vals)


def _columnar_perm(order: list[int] | tuple[int, ...], length: int = N) -> np.ndarray:
    """Return gather permutation `perm` such that out[i] = inp[perm[i]] for columnar encryption.

    Write plaintext row-by-row into width W, read columns in rank order `order`
    (where order[r] is the column index read at step r).
    """
    w = len(order)
    perm = []
    for col in order:
        for pos in range(col, length, w):
            perm.append(pos)
    return np.array(perm, dtype=np.int32)


def _keyword_to_col_order(keyword: str) -> list[int]:
    """Convert keyword into column read order (stable alphabetical rank)."""
    indexed = sorted(enumerate(keyword), key=lambda x: (x[1], x[0]))
    return [col_idx for col_idx, _ in indexed]


def _invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def _k3_rotation_perms(length: int = N) -> list[tuple[str, np.ndarray]]:
    """Generate K3-style 90/180/270 degree matrix rotation permutations for K4 (97 chars)."""
    perms: list[tuple[str, np.ndarray]] = []
    # Simple reverse
    perms.append(("rev97", np.arange(length - 1, -1, -1, dtype=np.int32)))

    # Rectangular grids covering 97 chars (skipping padding cells > 96)
    dims = [(7, 14), (14, 7), (8, 13), (13, 8), (10, 10), (4, 25), (25, 4), (4, 24), (24, 4)]
    for rows, cols in dims:
        grid = np.full((rows, cols), -1, dtype=np.int32)
        cap = min(rows * cols, length)
        for idx in range(cap):
            grid[idx // cols, idx % cols] = idx
        extra = list(range(cap, length))
        for k_rot, deg in ((1, 90), (2, 180), (3, 270)):
            rot = np.rot90(grid, k=-k_rot)  # clockwise
            flat = [int(v) for v in rot.ravel() if v >= 0] + extra
            perms.append((f"rot{deg}_{rows}x{cols}_cw", np.array(flat, dtype=np.int32)))
            if extra:
                flat2 = extra + [int(v) for v in rot.ravel() if v >= 0]
                perms.append((f"rot{deg}_{rows}x{cols}_cw_pre", np.array(flat2, dtype=np.int32)))
    return perms


def _best_periodic_crib_scores_batch(
    k_req: np.ndarray, residues: np.ndarray, period: int
) -> np.ndarray:
    """Exact max crib score over all 26^period keys for a batch of M items."""
    m = k_req.shape[0]
    scores = np.zeros(m, dtype=np.int16)
    if residues.ndim == 1:
        for r in range(period):
            mask = residues == r
            cnt = int(mask.sum())
            if cnt == 0:
                continue
            if cnt == 1:
                scores += 1
                continue
            sub = k_req[:, mask]
            counts = np.zeros((m, 26), dtype=np.int16)
            for j in range(cnt):
                counts[np.arange(m), sub[:, j]] += 1
            scores += counts.max(axis=1)
    else:
        row_idx = np.arange(m)[:, None]
        for r in range(period):
            mask = residues == r  # (M, 24)
            counts = np.zeros((m, 26), dtype=np.int16)
            for j in range(24):
                active = mask[:, j]
                if np.any(active):
                    counts[active, k_req[active, j]] += 1
            scores += counts.max(axis=1)
    return scores


def _reconstruct_best_periodic_pt(
    c_perm: np.ndarray,
    k_req_1d: np.ndarray,
    residues_1d: np.ndarray,
    period: int,
    alpha_name: str,
    mode: str,
    trans_after_sub: bool,
    inv_perm: np.ndarray,
) -> str:
    """Reconstruct best plaintext for a periodic key given required key values."""
    key = np.zeros(period, dtype=np.int16)
    for r in range(period):
        mask = residues_1d == r
        if np.any(mask):
            vals = k_req_1d[mask]
            bc = np.bincount(vals, minlength=26)
            key[r] = int(np.argmax(bc))
    if trans_after_sub:
        # Sub -> Trans: c_perm[p] = Sub(P[p], K[p % period])
        k_full = key[np.arange(N) % period]
        return _decrypt_arr(c_perm, k_full, alpha_name, mode)
    else:
        # Trans -> Sub: C[j] = Sub(P[perm[j]], K[j % period])
        k_full = key[np.arange(N) % period]
        # decrypt C with k_full -> P_trans, then invert perm
        if mode == "vig":
            p_trans = (c_perm - k_full) % 26
        elif mode == "beau":
            p_trans = (k_full - c_perm) % 26
        else:
            p_trans = (c_perm + k_full) % 26
        p_vals = p_trans[inv_perm]
        alpha = ALPHABETS[alpha_name]
        return "".join(alpha[int(v)] for v in p_vals)


# ---------------------------------------------------------------------------
# Historical 1969/1990 Urania-Weltzeituhr 24-Facet City Data
# ---------------------------------------------------------------------------

# True 24-timezone order around the Alexanderplatz Weltzeituhr cylinder (UTC+0 .. UTC+11, UTC-12 .. UTC-1)
FACETS_1969_DE: list[list[str]] = [
    ["LONDON", "LISSABON", "CASABLANCA", "ACCRA", "DAKAR", "REYKJAVIK", "DUBLIN"],          # UTC+0
    ["BERLIN", "PARIS", "PRAG", "WARSCHAU", "ROM", "MADRID", "WIEN", "BUDAPEST",
     "STOCKHOLM", "OSLO", "AMSTERDAM", "BRUESSEL", "BELGRAD", "ALGIER", "TUNIS", "LAGOS"],  # UTC+1
    ["KAIRO", "ATHEN", "BUKAREST", "SOFIA", "HELSINKI", "ISTANBUL", "KIEW", "DAMASKUS",
     "BEIRUT", "TRIPOLIS", "KAPSTADT"],                                                      # UTC+2
    ["MOSKAU", "LENINGRAD", "BAGDAD", "ADDISABEBA", "NAIROBI", "RIAD", "ADEN",
     "MOGADISCHU", "MURMANSK", "WOLGOGRAD"],                                                 # UTC+3
    ["BAKU", "TBILISSI", "JEREWAN", "KUIBYSCHEW", "TEHERAN", "PORTLOUIS"],                   # UTC+4
    ["KARATSCHI", "TASCHKENT", "SWERDLOWSK", "KABUL", "DUSCHANBE"],                          # UTC+5
    ["KALKUTTA", "DELHI", "BOMBAY", "COLOMBO", "ALMAATA", "NOWOSIBIRSK", "OMSK", "DACCA"],   # UTC+6
    ["BANGKOK", "HANOI", "JAKARTA", "PHNOMPENH", "RANGUN", "KRASNOJARSK"],                   # UTC+7
    ["PEKING", "SCHANGHAI", "HONGKONG", "MANILA", "SINGAPUR", "ULANBATOR", "IRKUTSK", "PERTH"],  # UTC+8
    ["TOKIO", "PJOENGJANG", "SEOUL", "JAKUTSK", "OSAKA"],                                    # UTC+9
    ["SYDNEY", "MELBOURNE", "WLADIWOSTOK", "CHABAROWSK", "CANBERRA", "PORTMORESBY"],         # UTC+10
    ["MAGADAN", "NOUMEA", "HONIARA", "SACHALIN"],                                            # UTC+11
    ["WELLINGTON", "AUCKLAND", "SUWA", "ANADYR", "PETROPAWLOWSK"],                           # UTC+12/-12
    ["APIA", "SAMOA", "MIDWAY", "PAGOPAGO"],                                                 # UTC-11
    ["HONOLULU", "PAPEETE", "TAHITI"],                                                       # UTC-10
    ["ANCHORAGE", "FAIRBANKS", "JUNEAU", "DAWSON"],                                          # UTC-9
    ["SANFRANCISCO", "LOSANGELES", "VANCOUVER", "SEATTLE"],                                  # UTC-8
    ["DENVER", "EDMONTON", "PHOENIX", "SALTLAKECITY"],                                       # UTC-7
    ["MEXIKO", "CHICAGO", "NEWORLEANS", "GUATEMALA", "MANAGUA", "WINNIPEG"],                 # UTC-6
    ["NEWYORK", "WASHINGTON", "HAVANNA", "LIMA", "BOGOTA", "QUITO", "PANAMA", "OTTAWA", "MONTREAL"],  # UTC-5
    ["SANTIAGO", "CARACAS", "LAPAZ", "ASUNCION", "HALIFAX"],                                 # UTC-4
    ["RIO", "BUENOSAIRES", "MONTEVIDEO", "BRASILIA", "SAOPAULO", "RIODEJANEIRO"],            # UTC-3
    ["FERNANDODENORONHA", "SUEDGEORGIEN", "ATLANTIK"],                                       # UTC-2
    ["KAPVERDEN", "AZOREN", "PRAIA", "PONTADELGADA"],                                        # UTC-1
]

FACETS_1969_EN: list[list[str]] = [
    ["LONDON", "LISBON", "CASABLANCA", "ACCRA", "DAKAR", "REYKJAVIK", "DUBLIN"],             # UTC+0
    ["BERLIN", "PARIS", "PRAGUE", "WARSAW", "ROME", "MADRID", "VIENNA", "BUDAPEST",
     "STOCKHOLM", "OSLO", "AMSTERDAM", "BRUSSELS", "BELGRADE", "ALGIERS", "TUNIS", "LAGOS"], # UTC+1
    ["CAIRO", "ATHENS", "BUCHAREST", "SOFIA", "HELSINKI", "ISTANBUL", "KIEV", "DAMASCUS",
     "BEIRUT", "TRIPOLI", "CAPETOWN"],                                                       # UTC+2
    ["MOSCOW", "LENINGRAD", "BAGHDAD", "ADDISABABA", "NAIROBI", "RIYADH", "ADEN",
     "MOGADISHU", "MURMANSK", "VOLGOGRAD"],                                                  # UTC+3
    ["BAKU", "TBILISI", "YEREVAN", "KUYBYSHEV", "TEHRAN", "PORTLOUIS"],                      # UTC+4
    ["KARACHI", "TASHKENT", "SVERDLOVSK", "KABUL", "DUSHANBE"],                              # UTC+5
    ["CALCUTTA", "DELHI", "BOMBAY", "COLOMBO", "ALMAATA", "NOVOSIBIRSK", "OMSK", "DACCA"],   # UTC+6
    ["BANGKOK", "HANOI", "JAKARTA", "PHNOMPENH", "RANGOON", "KRASNOYARSK"],                  # UTC+7
    ["PEKING", "SHANGHAI", "HONGKONG", "MANILA", "SINGAPORE", "ULAANBAATAR", "IRKUTSK", "PERTH"],  # UTC+8
    ["TOKYO", "PYONGYANG", "SEOUL", "YAKUTSK", "OSAKA"],                                     # UTC+9
    ["SYDNEY", "MELBOURNE", "VLADIVOSTOK", "KHABAROVSK", "CANBERRA", "PORTMORESBY"],         # UTC+10
    ["MAGADAN", "NOUMEA", "HONIARA", "SAKHALIN"],                                            # UTC+11
    ["WELLINGTON", "AUCKLAND", "SUVA", "ANADYR", "PETROPAVLOVSK"],                           # UTC+12/-12
    ["APIA", "SAMOA", "MIDWAY", "PAGOPAGO"],                                                 # UTC-11
    ["HONOLULU", "PAPEETE", "TAHITI"],                                                       # UTC-10
    ["ANCHORAGE", "FAIRBANKS", "JUNEAU", "DAWSON"],                                          # UTC-9
    ["SANFRANCISCO", "LOSANGELES", "VANCOUVER", "SEATTLE"],                                  # UTC-8
    ["DENVER", "EDMONTON", "PHOENIX", "SALTLAKECITY"],                                       # UTC-7
    ["MEXICO", "CHICAGO", "NEWORLEANS", "GUATEMALA", "MANAGUA", "WINNIPEG"],                 # UTC-6
    ["NEWYORK", "WASHINGTON", "HAVANA", "LIMA", "BOGOTA", "QUITO", "PANAMA", "OTTAWA", "MONTREAL"],  # UTC-5
    ["SANTIAGO", "CARACAS", "LAPAZ", "ASUNCION", "HALIFAX"],                                 # UTC-4
    ["RIO", "BUENOSAIRES", "MONTEVIDEO", "BRASILIA", "SAOPAULO", "RIODEJANEIRO"],            # UTC-3
    ["FERNANDODENORONHA", "SOUTHGEORGIA", "ATLANTIC"],                                       # UTC-2
    ["CAPEVERDE", "AZORES", "PRAIA", "PONTADELGADA"],                                        # UTC-1
]

# Build 24-facet single-city primary & alternate rings (German & English)
RING_PRIMARY_DE = [f[0] for f in FACETS_1969_DE]
RING_PRIMARY_EN = [f[0] for f in FACETS_1969_EN]
RING_ALT_DE = [f[1] if len(f) > 1 else f[0] for f in FACETS_1969_DE]
RING_ALT_EN = [f[1] if len(f) > 1 else f[0] for f in FACETS_1969_EN]
# Cold-war prominent variant (BERLIN, LENINGRAD, HAVANNA, PARIS/LONDON, etc.)
RING_COLDWAR_DE = [
    "LONDON", "BERLIN", "KAIRO", "LENINGRAD", "BAKU", "KARATSCHI", "KALKUTTA", "BANGKOK",
    "PEKING", "TOKIO", "SYDNEY", "MAGADAN", "WELLINGTON", "APIA", "HONOLULU", "ANCHORAGE",
    "SANFRANCISCO", "DENVER", "MEXIKO", "WASHINGTON", "SANTIAGO", "RIO", "ATLANTIK", "KAPVERDEN",
]
RING_COLDWAR_EN = [
    "LONDON", "BERLIN", "CAIRO", "LENINGRAD", "BAKU", "KARACHI", "CALCUTTA", "BANGKOK",
    "PEKING", "TOKYO", "SYDNEY", "MAGADAN", "WELLINGTON", "APIA", "HONOLULU", "ANCHORAGE",
    "SANFRANCISCO", "DENVER", "MEXICO", "WASHINGTON", "SANTIAGO", "RIO", "ATLANTIC", "CAPEVERDE",
]
RING_HAVANA_DE = [
    "LONDON", "PARIS", "KAIRO", "MOSKAU", "BAKU", "KARATSCHI", "KALKUTTA", "BANGKOK",
    "PEKING", "TOKIO", "SYDNEY", "MAGADAN", "WELLINGTON", "SAMOA", "HONOLULU", "ANCHORAGE",
    "SANFRANCISCO", "DENVER", "MEXIKO", "HAVANNA", "LIMA", "RIO", "ATLANTIK", "KAPVERDEN",
]
RING_HAVANA_EN = [
    "LONDON", "PARIS", "CAIRO", "MOSCOW", "BAKU", "KARACHI", "CALCUTTA", "BANGKOK",
    "PEKING", "TOKYO", "SYDNEY", "MAGADAN", "WELLINGTON", "SAMOA", "HONOLULU", "ANCHORAGE",
    "SANFRANCISCO", "DENVER", "MEXICO", "HAVANA", "LIMA", "RIO", "ATLANTIC", "CAPEVERDE",
]


class ResultTracker:
    def __init__(self) -> None:
        self.tested = 0
        self.best_crib = 0
        self.best_ioc = 0.0
        self.best_ll = -1e9
        self.best_desc = ""
        self.best_pt = ""
        self.top_hits: list[tuple[int, float, float, str, str]] = []
        # Separate tracker for unconstrained analytical periodic bounds (p=1..12)
        self.analytic_best_crib = 0
        self.analytic_best_ioc = 0.0
        self.analytic_best_desc = ""
        self.analytic_best_pt = ""

    def record(self, crib: int, pt: str, desc: str, count: int = 1, analytic: bool = False) -> None:
        self.tested += count
        ioc = index_of_coincidence(pt)
        ll = monogram_log_likelihood(pt)
        if analytic:
            if (crib > self.analytic_best_crib) or (
                crib == self.analytic_best_crib and ioc > self.analytic_best_ioc
            ):
                self.analytic_best_crib = crib
                self.analytic_best_ioc = ioc
                self.analytic_best_desc = desc
                self.analytic_best_pt = pt
            return
        if (crib > self.best_crib) or (
            crib == self.best_crib and (ioc > self.best_ioc or ll > self.best_ll)
        ):
            self.best_crib = crib
            self.best_ioc = ioc
            self.best_ll = ll
            self.best_desc = desc
            self.best_pt = pt
        if crib >= 6:
            self.top_hits.append((crib, ioc, ll, desc, pt))
            self.top_hits.sort(key=lambda x: (-x[0], -x[1], -x[2]))
            if len(self.top_hits) > 15:
                self.top_hits = self.top_hits[:15]

    def add_tested(self, n: int) -> None:
        self.tested += n


# ---------------------------------------------------------------------------
# Part A: Concatenated 24-Facet City Running Key x 6 modes x Transpositions
# ---------------------------------------------------------------------------

def run_part_a(tracker: ResultTracker) -> dict:
    t0 = time.perf_counter()
    part_tested_start = tracker.tested
    part_best = 0

    # Build running key streams
    ring_defs = [
        ("primary_DE", RING_PRIMARY_DE),
        ("primary_EN", RING_PRIMARY_EN),
        ("alt_DE", RING_ALT_DE),
        ("alt_EN", RING_ALT_EN),
        ("coldwar_DE", RING_COLDWAR_DE),
        ("coldwar_EN", RING_COLDWAR_EN),
        ("havana_DE", RING_HAVANA_DE),
        ("havana_EN", RING_HAVANA_EN),
    ]

    # Full multi-city streams (all engraved cities concatenated in facet order)
    full_de = "".join("".join(f) for f in FACETS_1969_DE)
    full_en = "".join("".join(f) for f in FACETS_1969_EN)
    full_de_ccw = "".join("".join(f) for f in reversed(FACETS_1969_DE))
    full_en_ccw = "".join("".join(f) for f in reversed(FACETS_1969_EN))

    streams_direct: list[tuple[str, str]] = [
        ("full_DE_CW", full_de),
        ("full_EN_CW", full_en),
        ("full_DE_CCW", full_de_ccw),
        ("full_EN_CCW", full_en_ccw),
        ("full_DE_REV", full_de[::-1]),
        ("full_EN_REV", full_en[::-1]),
    ]
    streams_trans: list[tuple[str, str]] = []

    for rname, cities in ring_defs:
        cw = "".join(cities)
        ccw = "".join(reversed(cities))
        rev = cw[::-1]
        streams_direct.append((f"{rname}_CW", cw))
        streams_direct.append((f"{rname}_CCW", ccw))
        streams_direct.append((f"{rname}_REV", rev))
        streams_trans.append((f"{rname}_CW", cw))
        streams_trans.append((f"{rname}_CCW", ccw))

    # A1: Direct running key (no transposition), all starting offsets x 6 modes
    for sname, sstr in streams_direct:
        L = len(sstr)
        offsets = np.arange(L, dtype=np.int32)
        idx_mat = (offsets[:, None] + CRIB_POS[None, :]) % L  # (L, 24)
        for alpha_name in ALPHABETS:
            s_arr = _encode(sstr, alpha_name)
            k_crib = s_arr[idx_mat]  # (L, 24)
            c_crib = CT_ARR[alpha_name][CRIB_POS]
            p_crib = CRIB_PT_ARR[alpha_name]
            for mode in MODES:
                req = _req_key(c_crib, p_crib, mode)  # (24,)
                scores = (k_crib == req[None, :]).sum(axis=1)
                mx = int(scores.max())
                tracker.add_tested(L)
                if mx > part_best:
                    part_best = mx
                if mx >= max(6, tracker.best_crib):
                    best_off = int(np.argmax(scores))
                    k_full = s_arr[(best_off + np.arange(N)) % L]
                    pt = _decrypt_arr(CT_ARR[alpha_name], k_full, alpha_name, mode)
                    tracker.record(
                        mx, pt, f"A1:{sname}[off={best_off}]/{alpha_name}/{mode}", count=0
                    )

    # A2: Build all columnar permutations w = 2..6 (872) + K3 rotations
    perms_list: list[tuple[str, np.ndarray]] = []
    for w in range(2, 7):
        for order in itertools.permutations(range(w)):
            perms_list.append((f"col{w}_{''.join(map(str, order))}", _columnar_perm(order)))
    perms_list.extend(_k3_rotation_perms())

    M = len(perms_list)
    perm_names = [p[0] for p in perms_list]
    perms_arr = np.stack([p[1] for p in perms_list], axis=0)  # (M, 97)
    inv_perms_arr = np.empty_like(perms_arr)
    for idx_p in range(M):
        inv_perms_arr[idx_p, perms_arr[idx_p]] = np.arange(N, dtype=np.int32)

    # Precompute crib-position indices for Sub->Trans and Trans->Sub
    # Sub->Trans: C[perm[p]] = Sub(P[p], K[p])  => c_at_p = CT[perm[p]], key_pos = p (CRIB_POS)
    # Trans->Sub: C[j] = Sub(P[perm[j]], K[j])  => j = inv_perm[p], c_at_j = CT[j], key_pos = j
    perm_crib_c_idx = perms_arr[:, CRIB_POS]      # (M, 24)
    inv_crib_j_idx = inv_perms_arr[:, CRIB_POS]   # (M, 24)

    for sname, sstr in streams_trans:
        L = len(sstr)
        offsets = np.arange(L, dtype=np.int32)
        k_crib_idx_st = (offsets[:, None] + CRIB_POS[None, :]) % L  # (L, 24)

        for alpha_name in ALPHABETS:
            s_arr = _encode(sstr, alpha_name)
            ct_a = CT_ARR[alpha_name]
            p_crib = CRIB_PT_ARR[alpha_name]
            k_crib_st = s_arr[k_crib_idx_st]  # (L, 24)

            c_st = ct_a[perm_crib_c_idx]  # (M, 24)
            c_ts = ct_a[inv_crib_j_idx]   # (M, 24)

            for mode in MODES:
                # 1) Sub -> Trans
                req_st = _req_key(c_st, p_crib[None, :], mode)  # (M, 24)
                # Compare in chunks of 128 permutations to keep memory small
                best_st = 0
                best_st_m = 0
                best_st_o = 0
                for start in range(0, M, 128):
                    end = min(start + 128, M)
                    # (chunk, 1, 24) == (1, L, 24) -> sum over axis=2 -> (chunk, L)
                    sc = (req_st[start:end, None, :] == k_crib_st[None, :, :]).sum(axis=2)
                    loc_max = int(sc.max())
                    if loc_max > best_st:
                        best_st = loc_max
                        flat_i = int(np.argmax(sc))
                        best_st_m = start + flat_i // L
                        best_st_o = flat_i % L
                tracker.add_tested(M * L)
                if best_st > part_best:
                    part_best = best_st
                if best_st >= max(8, tracker.best_crib):
                    k_full = s_arr[(best_st_o + np.arange(N)) % L]
                    c_untrans = ct_a[perms_arr[best_st_m]]
                    pt = _decrypt_arr(c_untrans, k_full, alpha_name, mode)
                    tracker.record(
                        best_st,
                        pt,
                        f"A2_ST:{sname}[off={best_st_o}]+{perm_names[best_st_m]}/{alpha_name}/{mode}",
                        count=0,
                    )

                # 2) Trans -> Sub
                req_ts = _req_key(c_ts, p_crib[None, :], mode)  # (M, 24)
                best_ts = 0
                best_ts_m = 0
                best_ts_o = 0
                for start in range(0, M, 64):
                    end = min(start + 64, M)
                    # j_chunk: (chunk, 24) -> (chunk, L, 24)
                    j_chunk = inv_crib_j_idx[start:end]  # (chunk, 24)
                    k_ts = s_arr[(j_chunk[:, None, :] + offsets[None, :, None]) % L]
                    sc = (req_ts[start:end, None, :] == k_ts).sum(axis=2)
                    loc_max = int(sc.max())
                    if loc_max > best_ts:
                        best_ts = loc_max
                        flat_i = int(np.argmax(sc))
                        best_ts_m = start + flat_i // L
                        best_ts_o = flat_i % L
                tracker.add_tested(M * L)
                if best_ts > part_best:
                    part_best = best_ts
                if best_ts >= max(8, tracker.best_crib):
                    k_full = s_arr[(best_ts_o + np.arange(N)) % L]
                    # Decrypt CT with k_full, then invert transposition
                    if mode == "vig":
                        p_tr = (ct_a - k_full) % 26
                    elif mode == "beau":
                        p_tr = (k_full - ct_a) % 26
                    else:
                        p_tr = (ct_a + k_full) % 26
                    p_vals = p_tr[inv_perms_arr[best_ts_m]]
                    pt = "".join(ALPHABETS[alpha_name][int(v)] for v in p_vals)
                    tracker.record(
                        best_ts,
                        pt,
                        f"A2_TS:{perm_names[best_ts_m]}+{sname}[off={best_ts_o}]/{alpha_name}/{mode}",
                        count=0,
                    )

    return {
        "name": "Part A (24-Facet City Running Keys x Transpositions)",
        "tested": tracker.tested - part_tested_start,
        "best_crib": part_best,
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Part B: UTC Time-Zone Offset Sequences (Direct/Progressive/Gromark/24&12-Col)
# ---------------------------------------------------------------------------

def run_part_b(tracker: ResultTracker) -> dict:
    t0 = time.perf_counter()
    part_tested_start = tracker.tested
    part_best = 0

    # Base 24-element UTC offset sequences
    raw_seqs: dict[str, list[int]] = {
        "utc_0_23": list(range(24)),
        "utc_1_24": list(range(1, 25)),
        "utc_m12_p11": [((i - 12) % 26) for i in range(24)],
        "berlin_rel_pos": [(i - 1) % 24 for i in range(24)],
        "berlin_rel_signed": [(((i - 1 + 12) % 24) - 12) % 26 for i in range(24)],
        "berlin_abs_dist": [min((i - 1) % 24, (1 - i) % 24) for i in range(24)],
        "langley_rel_pos": [(i + 5) % 24 for i in range(24)],
        "langley_rel_signed": [(((i + 5 + 12) % 24) - 12) % 26 for i in range(24)],
        "langley_abs_dist": [min((i + 5) % 24, (-5 - i) % 24) for i in range(24)],
    }
    # Add CCW (reversed) versions
    seqs: dict[str, np.ndarray] = {}
    for k, v in raw_seqs.items():
        seqs[f"{k}_CW"] = np.array(v, dtype=np.int16) % 26
        seqs[f"{k}_CCW"] = np.array(v[::-1], dtype=np.int16) % 26

    # B1: Direct cyclic shifts & stretched shifts + Progressive shifts
    idx_97 = np.arange(N, dtype=np.int32)
    for sname, seq in seqs.items():
        # Build all keystreams for this sequence:
        # 1) Direct & stretched: step in 1..6, phase in 0..23
        # 2) Progressive per-24-cycle: prog in 1..25, phase in 0..23
        # 3) Progressive per-char: prog in 1..25, phase in 0..23
        ks_list = []
        ks_meta = []
        for step in range(1, 7):
            for phase in range(24):
                ks_list.append(seq[(idx_97 // step + phase) % 24])
                ks_meta.append(f"cyc_s{step}_p{phase}")
        for prog in range(1, 26):
            for phase in range(24):
                ks_list.append((seq[(idx_97 + phase) % 24] + prog * (idx_97 // 24)) % 26)
                ks_meta.append(f"prog24_d{prog}_p{phase}")
                ks_list.append((seq[(idx_97 + phase) % 24] + prog * idx_97) % 26)
                ks_meta.append(f"progi_d{prog}_p{phase}")

        ks_mat = np.stack(ks_list, axis=0)  # (K, 97)
        k_crib = ks_mat[:, CRIB_POS]        # (K, 24)
        n_k = ks_mat.shape[0]

        for alpha_name in ALPHABETS:
            ct_a = CT_ARR[alpha_name]
            p_crib = CRIB_PT_ARR[alpha_name]
            c_crib = ct_a[CRIB_POS]
            for mode in MODES:
                req = _req_key(c_crib, p_crib, mode)
                scores = (k_crib == req[None, :]).sum(axis=1)
                mx = int(scores.max())
                tracker.add_tested(n_k)
                if mx > part_best:
                    part_best = mx
                if mx >= max(7, tracker.best_crib):
                    bi = int(np.argmax(scores))
                    pt = _decrypt_arr(ct_a, ks_mat[bi], alpha_name, mode)
                    tracker.record(
                        mx, pt, f"B1:{sname}/{ks_meta[bi]}/{alpha_name}/{mode}", count=0
                    )

    # B2: Gromark lagged-Fibonacci keystreams seeded by UTC offsets & historical dates
    gromark_seeds: list[tuple[str, list[int]]] = [
        ("utc0_4", [0, 1, 2, 3, 4]),
        ("utc1_5", [1, 2, 3, 4, 5]),
        ("utc1_6", [1, 2, 3, 4, 5, 6]),
        ("berlin_5", [1, 2, 3, 4, 5]),
        ("langley_5", [5, 4, 3, 2, 1]),
        ("utc_19690", [1, 9, 6, 9, 0]),
        ("utc_19901", [1, 9, 9, 0, 1]),
        ("utc_30969", [3, 0, 9, 6, 9]),
        ("utc_24h", [2, 4, 1, 9, 6, 9]),
        ("berlin_langley_diff", [1, 5, 6, 1, 9, 9, 0]),
        ("utc_0_11", list(range(12))),
        ("utc_1_12", list(range(1, 13))),
        ("utc_0_23", list(range(24))),
        ("utc_1_24", list(range(1, 25))),
        ("utc_23_0", list(range(23, -1, -1))),
        ("berlin_24", [(i - 1) % 24 for i in range(24)]),
        ("langley_24", [(i + 5) % 24 for i in range(24)]),
    ]
    # Also test all 24 starting 5-element slices of 0..23 and 1..24
    for ph in range(24):
        gromark_seeds.append((f"utc0_23_p{ph}", [(ph + j) % 24 for j in range(5)]))
        gromark_seeds.append((f"utc1_24_p{ph}", [((ph + j) % 24) + 1 for j in range(5)]))

    gromark_ks = []
    gromark_meta = []
    for gname, seed in gromark_seeds:
        p_len = len(seed)
        for mod_val in (10, 24, 26):
            for tap2 in (1, p_len - 1):
                if tap2 >= p_len:
                    continue
                ks = [x % mod_val for x in seed]
                while len(ks) < N:
                    ks.append((ks[-p_len] + ks[-p_len + tap2]) % mod_val)
                arr = np.array(ks[:N], dtype=np.int16) % 26
                gromark_ks.append(arr)
                gromark_meta.append(f"{gname}_m{mod_val}_t{tap2}")

    g_mat = np.stack(gromark_ks, axis=0)
    g_crib = g_mat[:, CRIB_POS]
    n_g = g_mat.shape[0]
    for alpha_name in ALPHABETS:
        ct_a = CT_ARR[alpha_name]
        p_crib = CRIB_PT_ARR[alpha_name]
        c_crib = ct_a[CRIB_POS]
        for mode in MODES:
            req = _req_key(c_crib, p_crib, mode)
            scores = (g_crib == req[None, :]).sum(axis=1)
            mx = int(scores.max())
            tracker.add_tested(n_g)
            if mx > part_best:
                part_best = mx
            if mx >= max(7, tracker.best_crib):
                bi = int(np.argmax(scores))
                pt = _decrypt_arr(ct_a, g_mat[bi], alpha_name, mode)
                tracker.record(
                    mx, pt, f"B2_Gromark:{gromark_meta[bi]}/{alpha_name}/{mode}", count=0
                )

    # B3: 24-column & 12-column transposition keys from UTC offset orders
    # Combined with KRYPTOS Quagmire III keywords AND exact analytical p = 1..12 check!
    col_perms: list[tuple[str, np.ndarray]] = []
    # 24-column cyclic rotations (CW, CCW, Berlin-centered, Langley-centered, interleaved, mirrored)
    base24 = list(range(24))
    for rot in range(24):
        cw_ord = [(i + rot) % 24 for i in base24]
        ccw_ord = [(rot - i) % 24 for i in base24]
        col_perms.append((f"col24_cw_r{rot}", _columnar_perm(cw_ord)))
        col_perms.append((f"col24_ccw_r{rot}", _columnar_perm(ccw_ord)))
    # Interleaved & mirrored 24-column orders (e.g., evens/odds, +/- UTC distance from Berlin/Langley)
    for label, center in (("utc0", 0), ("berlin_p1", 1), ("langley_m5", 19)):
        dist_ord = sorted(range(24), key=lambda x: (min((x - center) % 24, (center - x) % 24), x))
        col_perms.append((f"col24_dist_{label}", _columnar_perm(dist_ord)))
        col_perms.append((f"col24_dist_{label}_rev", _columnar_perm(dist_ord[::-1])))
    col_perms.append(("col24_evenodd", _columnar_perm(list(range(0, 24, 2)) + list(range(1, 24, 2)))))
    col_perms.append(("col24_oddeven", _columnar_perm(list(range(1, 24, 2)) + list(range(0, 24, 2)))))
    col_perms.append(("col24_halfswap", _columnar_perm(list(range(12, 24)) + list(range(0, 12)))))

    # 12-column cyclic rotations (CW, CCW, evens/odds, Berlin/Langley centered)
    base12 = list(range(12))
    for rot in range(12):
        cw12 = [(i + rot) % 12 for i in base12]
        ccw12 = [(rot - i) % 12 for i in base12]
        col_perms.append((f"col12_cw_r{rot}", _columnar_perm(cw12)))
        col_perms.append((f"col12_ccw_r{rot}", _columnar_perm(ccw12)))
    col_perms.append(("col12_evenodd", _columnar_perm(list(range(0, 12, 2)) + list(range(1, 12, 2)))))
    col_perms.append(("col12_oddeven", _columnar_perm(list(range(1, 12, 2)) + list(range(0, 12, 2)))))

    # Also 24-col & 12-col with 1-char header/footer offset (since 97 = 4*24 + 1 = 8*12 + 1)
    for pname, perm in list(col_perms[:26]):
        # skip first char, transpose last 96
        p_tail = np.concatenate([[0], _columnar_perm(list(range(24)), 96) + 1])
        if pname == "col24_cw_r0":
            for rot in range(24):
                cw_ord = [(i + rot) % 24 for i in base24]
                col_perms.append(
                    (f"col24_skip1_r{rot}", np.concatenate([[0], _columnar_perm(cw_ord, 96) + 1]))
                )
            break

    M_b = len(col_perms)
    b_names = [x[0] for x in col_perms]
    b_perms = np.stack([x[1] for x in col_perms], axis=0)  # (M_b, 97)
    b_inv = np.empty_like(b_perms)
    for i in range(M_b):
        b_inv[i, b_perms[i]] = np.arange(N, dtype=np.int32)

    q3_keywords = [
        "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "WELTZEITUHR",
        "URANIA", "ALEXANDERPLATZ", "ERICHJOHN", "KRYPTOS", "BERLINCLOCK",
        "EASTNORTHEAST", "SHADOW", "ZEIT", "UHR", "WELTZEIT", "LANGLEY",
    ]
    # Explicit KRYPTOS Quagmire III (all 26 indicator shifts) x 24-col & 12-col
    k_ct = CT_ARR["KRYPTOS"]
    k_pt_crib = CRIB_PT_ARR["KRYPTOS"]
    c_st_b = k_ct[b_perms[:, CRIB_POS]]  # (M_b, 24)
    c_ts_b = k_ct[b_inv[:, CRIB_POS]]    # (M_b, 24)
    j_ts_b = b_inv[:, CRIB_POS]          # (M_b, 24)

    for kw in q3_keywords:
        kw_arr = _encode(kw, "KRYPTOS")
        plen = len(kw_arr)
        # All 26 indicator shifts
        ind_shifts = np.arange(26, dtype=np.int16)
        k_st = (kw_arr[CRIB_POS % plen][None, :] - ind_shifts[:, None]) % 26  # (26, 24)

        for mode in MODES:
            # Sub -> Trans
            req_st = _req_key(c_st_b, k_pt_crib[None, :], mode)  # (M_b, 24)
            sc_st = (req_st[:, None, :] == k_st[None, :, :]).sum(axis=2)  # (M_b, 26)
            mx = int(sc_st.max())
            tracker.add_tested(M_b * 26)
            if mx > part_best:
                part_best = mx
            if mx >= max(7, tracker.best_crib):
                fi = int(np.argmax(sc_st))
                bm, bi = fi // 26, fi % 26
                k_full = (kw_arr[np.arange(N) % plen] - bi) % 26
                pt = _decrypt_arr(k_ct[b_perms[bm]], k_full, "KRYPTOS", mode)
                tracker.record(
                    mx, pt, f"B3_Q3_ST:{b_names[bm]}+{kw}[ind={bi}]/{mode}", count=0
                )

            # Trans -> Sub
            req_ts = _req_key(c_ts_b, k_pt_crib[None, :], mode)  # (M_b, 24)
            k_ts_base = kw_arr[j_ts_b % plen]  # (M_b, 24)
            sc_ts = (
                req_ts[:, None, :] == (k_ts_base[:, None, :] - ind_shifts[None, :, None]) % 26
            ).sum(axis=2)
            mx = int(sc_ts.max())
            tracker.add_tested(M_b * 26)
            if mx > part_best:
                part_best = mx
            if mx >= max(7, tracker.best_crib):
                fi = int(np.argmax(sc_ts))
                bm, bi = fi // 26, fi % 26
                k_full = (kw_arr[np.arange(N) % plen] - bi) % 26
                if mode == "vig":
                    p_tr = (k_ct - k_full) % 26
                elif mode == "beau":
                    p_tr = (k_full - k_ct) % 26
                else:
                    p_tr = (k_ct + k_full) % 26
                pt = "".join(KRYPTOS_ALPHABET[int(v)] for v in p_tr[b_inv[bm]])
                tracker.record(
                    mx, pt, f"B3_Q3_TS:{b_names[bm]}+{kw}[ind={bi}]/{mode}", count=0
                )

    # Analytical p = 1..12 periodic check on ALL 24-col & 12-col transpositions
    # (Sub->Trans & Trans->Sub, STD & KRYPTOS, Vig/Beau/Var)
    for alpha_name in ALPHABETS:
        ct_a = CT_ARR[alpha_name]
        p_crib = CRIB_PT_ARR[alpha_name]
        c_st_a = ct_a[b_perms[:, CRIB_POS]]
        c_ts_a = ct_a[b_inv[:, CRIB_POS]]
        for mode in MODES:
            req_st = _req_key(c_st_a, p_crib[None, :], mode)
            req_ts = _req_key(c_ts_a, p_crib[None, :], mode)
            for period in range(1, 13):
                res_st = CRIB_POS % period
                sc_st = _best_periodic_crib_scores_batch(req_st, res_st, period)
                mx = int(sc_st.max())
                tracker.add_tested(M_b)
                if mx > part_best:
                    part_best = mx
                # Only record if genuinely strong relative to period degrees of freedom
                thresh = max(14, period + 6) if period <= 8 else max(18, period + 6)
                if mx >= thresh or mx > tracker.analytic_best_crib:
                    bm = int(np.argmax(sc_st))
                    pt = _reconstruct_best_periodic_pt(
                        ct_a[b_perms[bm]], req_st[bm], res_st, period,
                        alpha_name, mode, True, b_inv[bm],
                    )
                    tracker.record(
                        mx, pt, f"B3_Analytic_ST:{b_names[bm]}/p={period}/{alpha_name}/{mode}",
                        count=0, analytic=True,
                    )

                res_ts = j_ts_b % period
                sc_ts = _best_periodic_crib_scores_batch(req_ts, res_ts, period)
                mx = int(sc_ts.max())
                tracker.add_tested(M_b)
                if mx >= thresh or mx > tracker.analytic_best_crib:
                    bm = int(np.argmax(sc_ts))
                    pt = _reconstruct_best_periodic_pt(
                        ct_a, req_ts[bm], res_ts[bm], period,
                        alpha_name, mode, False, b_inv[bm],
                    )
                    tracker.record(
                        mx, pt, f"B3_Analytic_TS:{b_names[bm]}/p={period}/{alpha_name}/{mode}",
                        count=0, analytic=True,
                    )

    return {
        "name": "Part B (UTC Offset Shifts, Gromark, 24/12-Col x Q3 + p=1..12)",
        "tested": tracker.tested - part_tested_start,
        "best_crib": part_best,
        "elapsed": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Part C: Individual City-Name Keywords (80+ Engraved Cities) & 2-Stage Pairs
# ---------------------------------------------------------------------------

def run_part_c(tracker: ResultTracker) -> dict:
    t0 = time.perf_counter()
    part_tested_start = tracker.tested
    part_best = 0

    # Collect all unique engraved cities (German 1969/1990 & English)
    city_set: set[str] = set()
    for f in FACETS_1969_DE + FACETS_1969_EN:
        for c in f:
            city_set.add(_clean(c))
    # Add extra historical East/West Berlin & Weltzeituhr cities
    extra_cities = [
        "BONN", "GENF", "GENEVA", "ZURICH", "ZUERICH", "MUENCHEN", "MUNICH",
        "HAMBURG", "DRESDEN", "LEIPZIG", "POTSDAM", "ROSTOCK", "KARLMARXSTADT",
        "STALINGRAD", "SAIGON", "PEIPING", "BEIJING", "MUMBAI", "KOLKATA",
        "ALEXANDERPLATZ", "WELTZEITUHR", "URANIA", "ERICHJOHN",
    ]
    for c in extra_cities:
        city_set.add(_clean(c))
    all_cities = sorted(city_set)

    # C1: Single-layer tests on all 120+ cities
    for city in all_cities:
        plen = len(city)
        # 1) STD & KRYPTOS x Vig/Beau/Var
        for alpha_name in ALPHABETS:
            kw_arr = _encode(city, alpha_name)
            k_full = kw_arr[np.arange(N) % plen]
            ct_a = CT_ARR[alpha_name]
            c_crib = ct_a[CRIB_POS]
            p_crib = CRIB_PT_ARR[alpha_name]
            k_crib = k_full[CRIB_POS]
            for mode in MODES:
                req = _req_key(c_crib, p_crib, mode)
                sc = int((k_crib == req).sum())
                tracker.add_tested(1)
                if sc > part_best:
                    part_best = sc
                if sc >= max(6, tracker.best_crib):
                    pt = _decrypt_arr(ct_a, k_full, alpha_name, mode)
                    tracker.record(sc, pt, f"C1_Sub:{city}/{alpha_name}/{mode}", count=0)

            # 2) Autokey (PT & CT)
            for ct_auto in (False, True):
                pt = autokey_vigenere_decrypt(
                    K4_CIPHERTEXT, city, alphabet=ALPHABETS[alpha_name], ciphertext_autokey=ct_auto
                )
                sc = check_cribs(pt)[0]
                tracker.add_tested(1)
                if sc > part_best:
                    part_best = sc
                if sc >= max(6, tracker.best_crib):
                    kind = "CTauto" if ct_auto else "PTauto"
                    tracker.record(sc, pt, f"C1_{kind}:{city}/{alpha_name}", count=0)

            # 2b) Quagmire III on KRYPTOS / STD with all 26 indicators
            ind_shifts = np.arange(26, dtype=np.int16)
            k_mat = (kw_arr[CRIB_POS % plen][None, :] - ind_shifts[:, None]) % 26
            for mode in MODES:
                req = _req_key(c_crib, p_crib, mode)
                sc_arr = (k_mat == req[None, :]).sum(axis=1)
                mx = int(sc_arr.max())
                tracker.add_tested(26)
                if mx > part_best:
                    part_best = mx
                if mx >= max(6, tracker.best_crib):
                    bi = int(np.argmax(sc_arr))
                    k_full_i = (kw_arr[np.arange(N) % plen] - bi) % 26
                    pt = _decrypt_arr(ct_a, k_full_i, alpha_name, mode)
                    tracker.record(mx, pt, f"C1_Q3:{city}[ind={bi}]/{alpha_name}/{mode}", count=0)

        # 3) Quagmire III with city-keyed alphabet & KRYPTOS alphabet (all 26 indicators)
        city_alpha = make_keyed_alphabet(city)
        c_idx = {ch: i for i, ch in enumerate(city_alpha)}
        ct_c = np.array([c_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
        p_c = np.array([c_idx[ch] for ch in CRIB_CHARS_LIST], dtype=np.int16)
        kw_c = np.array([c_idx[ch] for ch in city], dtype=np.int16)
        ind_shifts = np.arange(26, dtype=np.int16)
        for mode in MODES:
            req = _req_key(ct_c[CRIB_POS], p_c, mode)
            k_mat = (kw_c[CRIB_POS % plen][None, :] - ind_shifts[:, None]) % 26
            sc_arr = (k_mat == req[None, :]).sum(axis=1)
            mx = int(sc_arr.max())
            tracker.add_tested(26)
            if mx > part_best:
                part_best = mx
            if mx >= max(6, tracker.best_crib):
                bi = int(np.argmax(sc_arr))
                k_full = (kw_c[np.arange(N) % plen] - bi) % 26
                if mode == "vig":
                    pv = (ct_c - k_full) % 26
                elif mode == "beau":
                    pv = (k_full - ct_c) % 26
                else:
                    pv = (ct_c + k_full) % 26
                pt = "".join(city_alpha[int(v)] for v in pv)
                tracker.record(mx, pt, f"C1_Q3Self:{city}[ind={bi}]/{mode}", count=0)

    # C2: Analytical p = 1..10 check on Columnar(city) for ALL 120+ cities
    city_perms = np.stack(
        [_columnar_perm(_keyword_to_col_order(c)) for c in all_cities], axis=0
    )  # (C, 97)
    city_inv = np.empty_like(city_perms)
    for i in range(len(all_cities)):
        city_inv[i, city_perms[i]] = np.arange(N, dtype=np.int32)
    j_ts_c = city_inv[:, CRIB_POS]

    for alpha_name in ALPHABETS:
        ct_a = CT_ARR[alpha_name]
        p_crib = CRIB_PT_ARR[alpha_name]
        c_st = ct_a[city_perms[:, CRIB_POS]]
        c_ts = ct_a[j_ts_c]
        for mode in MODES:
            req_st = _req_key(c_st, p_crib[None, :], mode)
            req_ts = _req_key(c_ts, p_crib[None, :], mode)
            for period in range(1, 11):
                res_st = CRIB_POS % period
                sc_st = _best_periodic_crib_scores_batch(req_st, res_st, period)
                mx = int(sc_st.max())
                tracker.add_tested(len(all_cities))
                if mx > part_best:
                    part_best = mx
                thresh = max(14, period + 6) if period <= 8 else max(18, period + 6)
                if mx >= thresh or mx > tracker.analytic_best_crib:
                    bm = int(np.argmax(sc_st))
                    pt = _reconstruct_best_periodic_pt(
                        ct_a[city_perms[bm]], req_st[bm], res_st, period,
                        alpha_name, mode, True, city_inv[bm],
                    )
                    tracker.record(
                        mx, pt, f"C2_ColAnalytic_ST:{all_cities[bm]}/p={period}/{alpha_name}/{mode}",
                        count=0, analytic=True,
                    )

                res_ts = j_ts_c % period
                sc_ts = _best_periodic_crib_scores_batch(req_ts, res_ts, period)
                mx = int(sc_ts.max())
                tracker.add_tested(len(all_cities))
                if mx >= thresh or mx > tracker.analytic_best_crib:
                    bm = int(np.argmax(sc_ts))
                    pt = _reconstruct_best_periodic_pt(
                        ct_a, req_ts[bm], res_ts[bm], period,
                        alpha_name, mode, False, city_inv[bm],
                    )
                    tracker.record(
                        mx, pt, f"C2_ColAnalytic_TS:{all_cities[bm]}/p={period}/{alpha_name}/{mode}",
                        count=0, analytic=True,
                    )

    # C3: 2-Stage Columnar(city1) + Quagmire3(city2) (both orders) for Major Cold-War City Pairs
    coldwar_cities = [
        "BERLIN", "WASHINGTON", "MOSKAU", "MOSCOW", "KAIRO", "CAIRO",
        "LENINGRAD", "LONDON", "PARIS", "NEWYORK", "TOKIO", "TOKYO",
        "HAVANNA", "HAVANA", "PRAG", "PRAGUE", "WARSCHAU", "WARSAW",
        "PEKING", "WIEN", "VIENNA", "BONN", "GENF", "GENEVA",
        "ROM", "ROME", "SYDNEY", "WELLINGTON", "HONOLULU", "KALKUTTA",
        "BANGKOK", "SANTIAGO", "MEXIKO", "RIO", "WELTZEITUHR", "URANIA",
    ]
    cw_perms = np.stack(
        [_columnar_perm(_keyword_to_col_order(c)) for c in coldwar_cities], axis=0
    )
    cw_inv = np.empty_like(cw_perms)
    for i in range(len(coldwar_cities)):
        cw_inv[i, cw_perms[i]] = np.arange(N, dtype=np.int32)
    M_cw = len(coldwar_cities)
    j_ts_cw = cw_inv[:, CRIB_POS]
    ind_shifts = np.arange(26, dtype=np.int16)

    for alpha_name in ALPHABETS:
        ct_a = CT_ARR[alpha_name]
        p_crib = CRIB_PT_ARR[alpha_name]
        c_st = ct_a[cw_perms[:, CRIB_POS]]  # (M_cw, 24)
        c_ts = ct_a[j_ts_cw]                # (M_cw, 24)

        for mode in MODES:
            req_st = _req_key(c_st, p_crib[None, :], mode)  # (M_cw, 24)
            req_ts = _req_key(c_ts, p_crib[None, :], mode)  # (M_cw, 24)

            for city2 in coldwar_cities:
                kw_arr = _encode(city2, alpha_name)
                plen = len(kw_arr)
                # Sub -> Trans (Q3(city2) with all 26 indicators -> Columnar(city1))
                k_st = (kw_arr[CRIB_POS % plen][None, :] - ind_shifts[:, None]) % 26
                sc_st = (req_st[:, None, :] == k_st[None, :, :]).sum(axis=2)  # (M_cw, 26)
                mx = int(sc_st.max())
                tracker.add_tested(M_cw * 26)
                if mx > part_best:
                    part_best = mx
                if mx >= max(8, tracker.best_crib):
                    fi = int(np.argmax(sc_st))
                    bm, bi = fi // 26, fi % 26
                    k_full = (kw_arr[np.arange(N) % plen] - bi) % 26
                    pt = _decrypt_arr(ct_a[cw_perms[bm]], k_full, alpha_name, mode)
                    tracker.record(
                        mx, pt,
                        f"C3_ST:Col({coldwar_cities[bm]})+Q3({city2},ind={bi})/{alpha_name}/{mode}",
                        count=0,
                    )

                # Trans -> Sub (Columnar(city1) -> Q3(city2) with all 26 indicators)
                k_ts_base = kw_arr[j_ts_cw % plen]  # (M_cw, 24)
                sc_ts = (
                    req_ts[:, None, :] == (k_ts_base[:, None, :] - ind_shifts[None, :, None]) % 26
                ).sum(axis=2)
                mx = int(sc_ts.max())
                tracker.add_tested(M_cw * 26)
                if mx > part_best:
                    part_best = mx
                if mx >= max(8, tracker.best_crib):
                    fi = int(np.argmax(sc_ts))
                    bm, bi = fi // 26, fi % 26
                    k_full = (kw_arr[np.arange(N) % plen] - bi) % 26
                    if mode == "vig":
                        p_tr = (ct_a - k_full) % 26
                    elif mode == "beau":
                        p_tr = (k_full - ct_a) % 26
                    else:
                        p_tr = (ct_a + k_full) % 26
                    pt = "".join(ALPHABETS[alpha_name][int(v)] for v in p_tr[cw_inv[bm]])
                    tracker.record(
                        mx, pt,
                        f"C3_TS:Col({coldwar_cities[bm]})+Q3({city2},ind={bi})/{alpha_name}/{mode}",
                        count=0,
                    )

    return {
        "name": f"Part C ({len(all_cities)} Engraved Cities + Cold-War 2-Stage Pairs)",
        "tested": tracker.tested - part_tested_start,
        "best_crib": part_best,
        "elapsed": time.perf_counter() - t0,
    }


def main() -> None:
    t_total = time.perf_counter()
    tracker = ResultTracker()

    print("=" * 78)
    print("Experiment H63: Alexanderplatz Weltzeituhr 1969/1990 24-Facet Cities & UTC Models")
    print("=" * 78)

    res_a = run_part_a(tracker)
    print(
        f"[{res_a['name']}]\n"
        f"  tested={res_a['tested']:,} | best_crib={res_a['best_crib']}/24 | time={res_a['elapsed']:.2f}s"
    )

    res_b = run_part_b(tracker)
    print(
        f"[{res_b['name']}]\n"
        f"  tested={res_b['tested']:,} | best_crib={res_b['best_crib']}/24 | time={res_b['elapsed']:.2f}s"
    )

    res_c = run_part_c(tracker)
    print(
        f"[{res_c['name']}]\n"
        f"  tested={res_c['tested']:,} | best_crib={res_c['best_crib']}/24 | time={res_c['elapsed']:.2f}s"
    )

    total_time = time.perf_counter() - t_total
    print("-" * 78)
    print(f"TOTAL tested: {tracker.tested:,} | elapsed: {total_time:.2f}s")
    print(
        f"CONCRETE BEST: crib={tracker.best_crib}/24 | IoC={tracker.best_ioc:.4f} | LL={tracker.best_ll:.1f}"
    )
    print(f"  desc: {tracker.best_desc}")
    print(f"  pt  : {tracker.best_pt}")
    print(
        f"ANALYTIC PERIODIC BEST (p=1..12 unconstrained): crib={tracker.analytic_best_crib}/24 | "
        f"IoC={tracker.analytic_best_ioc:.4f}"
    )
    print(f"  desc: {tracker.analytic_best_desc}")
    print(f"  pt  : {tracker.analytic_best_pt}")
    print("\nTop Concrete Hits:")
    for crib, ioc, ll, desc, pt in tracker.top_hits[:10]:
        print(f"  crib={crib:2d}/24 | IoC={ioc:.4f} | LL={ll:6.1f} | {desc}")
        print(f"    {pt}")


if __name__ == "__main__":
    main()
