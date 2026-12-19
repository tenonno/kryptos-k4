"""Experiment H90: Physical 28-Row Sculpture Right-Side Tableau & "Extra L" Shift
Direct 2D Coordinate Cipher for Kryptos K4.

Tests three physical sculpture-grounded mechanisms using the exact 28-row
left-side ciphertext layout (rows 25..28 for K4) and the exact 28-row
right-side Vigenere tableau (including the famous physical "Extra L" on Row 14
'N', making that row 32 chars wide):

  Part A: Physical Extra-L Tableau Polyalphabetic
          - Kryptos keywords (~80), arbitrary periodic keys p=1..12 (exact
            crib-optimal solver), and columnar transpositions w=2..6.
  Part B: Direct Physical 2D Coordinate Mapping (r_K4, c_K4) <-> Tableau(r, c)
          - Same-row, mirrored-row, row/col offsets, diagonal slides,
            transposed coords, K4-char-indexed row/col lookups, with Vig/Beau/Var
            (STD & KRYPTOS) and optional extra periodic shift p=1..10.
  Part C: Vernier / Sliding Copper-Sheet Overlay
          - Exhaustive 2D offsets (dr in 0..27, dc in 0..30) x 4 orientations
            (normal, H-flip, V-flip, 180-deg rot) x Vig/Beau/Var (STD & KRYPTOS)
            with direct (p=0) and optional secondary periodic shift p=1..7.

Includes synthetic self-tests verifying 24/24 recovery on both (1) Extra-L
physical tableau Vigenere and (2) 2D Sliding Copper-Sheet Overlay.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path
REPO_ROOT = Path(__file__).resolve().parents[1]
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
from k4.sculpture_layout import CIPHER_PANEL_ROWS

# ---------------------------------------------------------------------------
# 1. Exact Physical K4 Coordinates (0-indexed: r in 24..27, c in 0..30)
# ---------------------------------------------------------------------------
K4_COORDS: list[tuple[int, int]] = []
for _c in range(27, 31):
    K4_COORDS.append((24, _c))
for _r in range(25, 28):
    for _c in range(31):
        K4_COORDS.append((_r, _c))

assert len(K4_COORDS) == 97
assert "".join(CIPHER_PANEL_ROWS[r][c] for r, c in K4_COORDS) == K4_CIPHERTEXT

K4_ROWS = np.array([r for r, _ in K4_COORDS], dtype=np.int32)
K4_COLS = np.array([c for _, c in K4_COORDS], dtype=np.int32)

CRIB_IDX = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_STD = np.array([STD_ALPHABET.index(CRIB_CHARS[i]) for i in CRIB_IDX], dtype=np.int32)
CRIB_KA = np.array([KRYPTOS_ALPHABET.index(CRIB_CHARS[i]) for i in CRIB_IDX], dtype=np.int32)

K4_STD = np.array([STD_ALPHABET.index(ch) for ch in K4_CIPHERTEXT], dtype=np.int32)
K4_KA = np.array([KRYPTOS_ALPHABET.index(ch) for ch in K4_CIPHERTEXT], dtype=np.int32)

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KA_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

# ---------------------------------------------------------------------------
# 2. Exact Physical 28-Row Kryptos Right-Side Vigenere Tableau
# ---------------------------------------------------------------------------
HEADER_ROW = " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD"  # 31 chars (leading space + 30)


def build_physical_tableaux() -> dict[str, list[str]]:
    """Build exact physical 28-row Kryptos right-side tableau and Extra-L variants."""
    # Exact physical sculpture tableau:
    # Row 0:  " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD" (31 chars)
    # Row 1..26: key_letter (A..Z) + KRYPTOS_ALPHABET rotated by (r-1), 30 body chars
    # Row 14 ('N', shift=13): has the famous physical Extra 'L' at col 31 -> 32 chars
    #   "NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL"
    # Row 27: " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD" (31 chars)
    exact_rows: list[str] = [HEADER_ROW]
    for r in range(1, 27):
        key_ch = STD_ALPHABET[r - 1]
        s = r - 1
        rot = KRYPTOS_ALPHABET[s:] + KRYPTOS_ALPHABET[:s]
        body = rot + rot[:4]  # 30 chars
        row_str = key_ch + body  # 31 chars
        if r == 14:  # 'N' row -> physical extra 'L' at col 31 (32 chars total)
            row_str += "L"
        exact_rows.append(row_str)
    exact_rows.append(HEADER_ROW)

    assert len(exact_rows) == 28
    assert len(exact_rows[0]) == 31 and len(exact_rows[27]) == 31
    assert len(exact_rows[14]) == 32 and exact_rows[14] == "NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL"
    assert all(len(exact_rows[r]) == 31 for r in range(1, 27) if r != 14)

    # Variant 2: Extra 'L' on N-row shifts N-row body by +1 (starts at H, ends with LL)
    n_shifted_rows: list[str] = [HEADER_ROW]
    for r in range(1, 27):
        key_ch = STD_ALPHABET[r - 1]
        s = r if r == 14 else (r - 1)
        rot = KRYPTOS_ALPHABET[s:] + KRYPTOS_ALPHABET[:s]
        body = rot + rot[:4]
        row_str = key_ch + body
        if r == 14:
            row_str += "L"  # N + HIJLMNQUVWXZKRYPTOSABCDEFG + HIJL + L
        n_shifted_rows.append(row_str)
    n_shifted_rows.append(HEADER_ROW)

    # Variant 3: Extra 'L' shifts rows >= N (rows 14..26) by +1 in KRYPTOS_ALPHABET
    ge_n_shifted_rows: list[str] = [HEADER_ROW]
    for r in range(1, 27):
        key_ch = STD_ALPHABET[r - 1]
        s = (r if r >= 14 else r - 1) % 26
        rot = KRYPTOS_ALPHABET[s:] + KRYPTOS_ALPHABET[:s]
        body = rot + rot[:4]
        ge_n_shifted_rows.append(key_ch + body)
    ge_n_shifted_rows.append(HEADER_ROW)

    # Variant 4: 1D stream shift (flatten exact 28-row tableau with 32-char N-row,
    # then re-wrap to 31 chars/row so rows 15..27 shift right by 1 column)
    flat = "".join(exact_rows)
    stream_rows = [flat[i : i + 31] for i in range(0, 28 * 31, 31)]

    return {
        "exact_32n": exact_rows,
        "n_shift_32n": n_shifted_rows,
        "ge_n_shift": ge_n_shifted_rows,
        "stream_shift": stream_rows,
    }


TABLEAUX = build_physical_tableaux()


def tableau_to_int_rows(rows: list[str], alphabet: str) -> list[np.ndarray]:
    """Convert tableau rows to integer arrays (leading space -> 0)."""
    amap = {ch: i for i, ch in enumerate(alphabet)}
    out: list[np.ndarray] = []
    for row in rows:
        out.append(np.array([amap.get(ch, 0) for ch in row], dtype=np.int32))
    return out


def lookup_tableau_vec(
    int_rows: list[np.ndarray],
    r_idx: np.ndarray,
    c_idx: np.ndarray,
    use_row_len: bool = True,
) -> np.ndarray:
    """Vectorized lookup of (r_idx, c_idx) into a possibly ragged 28-row tableau."""
    res = np.empty(len(r_idx), dtype=np.int32)
    for i in range(len(r_idx)):
        row = int_rows[int(r_idx[i]) % 28]
        w = len(row) if use_row_len else 31
        res[i] = row[int(c_idx[i]) % w]
    return res


def tableau_to_31_grid(rows: list[str], alphabet: str) -> np.ndarray:
    """Convert 28-row tableau to (28, 31) int32 grid (row 14 col 0..30)."""
    amap = {ch: i for i, ch in enumerate(alphabet)}
    grid = np.zeros((28, 31), dtype=np.int32)
    for r, row in enumerate(rows):
        for c in range(31):
            grid[r, c] = amap.get(row[c], 0)
    return grid


# ---------------------------------------------------------------------------
# 3. Extra-L Polyalphabetic Lookup Tables (Part A)
# ---------------------------------------------------------------------------
# Build 26x26 decryption tables DEC[c, k] -> p for each (variant, mode, alphabet)
EXTRA_L_VARIANTS = [
    "std_no_extra_l",     # baseline (no extra L)
    "n_row_plus1",        # key == 'N' shifts by +1
    "n_row_minus1",       # key == 'N' shifts by -1
    "ge_n_plus1",         # key in N..Z (STD idx >= 13) shifts by +1
    "ge_n_minus1",        # key in N..Z (STD idx >= 13) shifts by -1
    "ka_ge_n_plus1",      # key in KA idx >= KA.index('N') shifts by +1
    "n_row_dup_l_27",     # on 'N' row, 27-char alphabet with extra 'L' shifts letters after L
]

MODES = ("vig", "beau", "varbeau")
ALPHABETS = ("STD", "KA")


def _extra_l_shift(variant: str, k: int, alphabet: str) -> int:
    """Return extra shift applied to key index k under the given extra-L variant."""
    ch = alphabet[k]
    std_k = STD_MAP[ch]
    ka_k = KA_MAP[ch]
    if variant == "std_no_extra_l":
        return 0
    if variant == "n_row_plus1":
        return 1 if ch == "N" else 0
    if variant == "n_row_minus1":
        return -1 if ch == "N" else 0
    if variant == "ge_n_plus1":
        return 1 if std_k >= 13 else 0
    if variant == "ge_n_minus1":
        return -1 if std_k >= 13 else 0
    if variant == "ka_ge_n_plus1":
        return 1 if ka_k >= KA_MAP["N"] else 0
    return 0


def build_dec_table(variant: str, mode: str, alpha_name: str) -> np.ndarray:
    """Return (26, 26) int32 table DEC[c, k] -> p."""
    alphabet = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
    dec = np.zeros((26, 26), dtype=np.int32)
    l_idx = alphabet.index("L")
    n_idx = alphabet.index("N")

    for k in range(26):
        extra = _extra_l_shift(variant, k, alphabet)
        eff_k = (k + extra) % 26
        for c in range(26):
            if variant == "n_row_dup_l_27" and k == n_idx:
                # Duplicate 'L' on N-row shifts positions after 'L' by 1
                c_adj = (c - 1) % 26 if c > l_idx else c
                if mode == "vig":
                    p = (c_adj - k) % 26
                elif mode == "beau":
                    p = (k - c_adj) % 26
                else:
                    p = (c_adj + k) % 26
            else:
                if mode == "vig":
                    p = (c - eff_k) % 26
                elif mode == "beau":
                    p = (eff_k - c) % 26
                else:
                    p = (c + eff_k) % 26
            dec[c, k] = p
    return dec


DEC_TABLES: dict[tuple[str, str, str], np.ndarray] = {
    (v, m, a): build_dec_table(v, m, a)
    for v in EXTRA_L_VARIANTS
    for m in MODES
    for a in ALPHABETS
}


def decrypt_with_table(ct_arr: np.ndarray, key_arr: np.ndarray, dec_tbl: np.ndarray) -> np.ndarray:
    """Decrypt ct_arr with repeating key_arr using 26x26 dec_tbl."""
    p = len(key_arr)
    ks = key_arr[np.arange(len(ct_arr)) % p]
    return dec_tbl[ct_arr, ks]


def optimal_periodic_crib_score(
    ct_crib: np.ndarray,
    pt_crib: np.ndarray,
    key_pos_crib: np.ndarray,
    period: int,
    dec_tbl: np.ndarray,
) -> tuple[int, np.ndarray]:
    """Exact max crib score over all 26^period keys for a given 26x26 dec_tbl."""
    # dec_tbl[ct_crib, :] has shape (24, 26)
    matches = dec_tbl[ct_crib, :] == pt_crib[:, None]  # (24, 26) bool
    res = key_pos_crib % period
    best_key = np.zeros(period, dtype=np.int32)
    total = 0
    for r in range(period):
        mask = res == r
        if np.any(mask):
            counts = matches[mask].sum(axis=0)
            k_best = int(np.argmax(counts))
            best_key[r] = k_best
            total += int(counts[k_best])
    return total, best_key


def ioc_int(arr: np.ndarray) -> float:
    """Fast Index of Coincidence for integer array in 0..25."""
    n = len(arr)
    if n < 2:
        return 0.0
    counts = np.bincount(arr, minlength=26)
    return float(np.sum(counts * (counts - 1)) / (n * (n - 1)))


def ints_to_str(arr: np.ndarray, alpha_name: str) -> str:
    alphabet = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
    return "".join(alphabet[int(x)] for x in arr)


# ---------------------------------------------------------------------------
# 4. Kryptos Keyword List (~80 thematic keywords)
# ---------------------------------------------------------------------------
KRYPTOS_KEYWORDS: list[str] = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "SANBORN", "SCHEIDT", "LANGLEY", "CIA", "SHADOW",
    "LUCID", "MEMORY", "ILLUSION", "IQLUSION", "UNDERGRUUND",
    "DESPARATLY", "VIRTUALLY", "INVISIBLE", "DIGETAL", "INTERPRETATU",
    "LAYER", "LAYERTWO", "IDBYROWS", "ENDYAHR", "YAR",
    "EXTRAL", "TABLEAU", "COPPER", "SCULPTURE", "WELTZEITUHR",
    "ALEXANDERPLATZ", "BERLIN", "CLOCK", "COMPASS", "LODESTONE",
    "MAGNETIC", "NORTHEAST", "SOUTHEAST", "NORTHWEST", "SOUTHWEST",
    "CARTER", "TUTANKHAMUN", "PHARAOH", "TOMB", "EGYPT",
    "CAIRO", "HOWARD", "CARNARVON", "WONDERFUL", "THINGS",
    "CANDLE", "FLAME", "CHAMBER", "PASSAGE", "DOORWAY",
    "MIST", "SLOWLY", "TREMBLING", "HANDS", "BREACH",
    "DARKNESS", "ENIGMA", "VIGENERE", "QUAGMIRE", "BEAUFORT",
    "CIPHER", "SECRET", "CODE", "MATRIX", "COORDINATES",
    "LATITUDE", "LONGITUDE", "POTOMAC", "VIRGINIA", "WEBSTER",
    "MORSE", "LUCIDMEMORY", "SHADOWFORCES", "TISYOURPOSITION", "BURIED",
    "NORTH", "EAST", "SOUTH", "WEST", "VERNIER",
]


# ---------------------------------------------------------------------------
# 5. Columnar Transposition Helper (w = 2..6)
# ---------------------------------------------------------------------------
def columnar_perm(n: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Return index mapping `perm` such that `out = inp[perm]` reads columns in `col_order`."""
    w = len(col_order)
    perm: list[int] = []
    for c in col_order:
        perm.extend(range(c, n, w))
    return np.array(perm, dtype=np.int32)


# ---------------------------------------------------------------------------
# 6. Part A: Physical Extra-L Tableau Polyalphabetic
# ---------------------------------------------------------------------------
def run_part_a(
    ct_std: np.ndarray,
    ct_ka: np.ndarray,
    pt_crib_std: np.ndarray,
    pt_crib_ka: np.ndarray,
    verbose: bool = True,
) -> dict:
    tested = 0
    best_kw = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_per = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_per_low = {"crib": 0, "ioc": 0.0, "desc": ""}  # p <= 7
    best_col = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_ioc_overall = {"ioc": 0.0, "crib": 0, "desc": ""}

    # --- A1: Kryptos Keywords (~85) x 7 Extra-L variants x 3 modes x 2 alphabets ---
    for alpha_name in ALPHABETS:
        amap = STD_MAP if alpha_name == "STD" else KA_MAP
        ct_arr = ct_std if alpha_name == "STD" else ct_ka
        pt_crib = pt_crib_std if alpha_name == "STD" else pt_crib_ka
        for variant in EXTRA_L_VARIANTS:
            for mode in MODES:
                dec_tbl = DEC_TABLES[(variant, mode, alpha_name)]
                for kw in KRYPTOS_KEYWORDS:
                    key_arr = np.array([amap[ch] for ch in kw], dtype=np.int32)
                    pt_arr = decrypt_with_table(ct_arr, key_arr, dec_tbl)
                    score = int(np.sum(pt_arr[CRIB_IDX] == pt_crib))
                    ioc = ioc_int(pt_arr)
                    tested += 1
                    if score > best_kw["crib"] or (score == best_kw["crib"] and ioc > best_kw["ioc"]):
                        best_kw = {
                            "crib": score,
                            "ioc": ioc,
                            "desc": f"A1 kw={kw} var={variant} mode={mode} alpha={alpha_name}",
                            "pt": ints_to_str(pt_arr, alpha_name),
                        }
                    if ioc > best_ioc_overall["ioc"]:
                        best_ioc_overall = {
                            "ioc": ioc,
                            "crib": score,
                            "desc": f"A1 kw={kw} var={variant} mode={mode} alpha={alpha_name}",
                        }

    # --- A2: Arbitrary Periodic Keys p = 1..12 (exact crib-optimal solver) ---
    for alpha_name in ALPHABETS:
        ct_arr = ct_std if alpha_name == "STD" else ct_ka
        pt_crib = pt_crib_std if alpha_name == "STD" else pt_crib_ka
        ct_crib = ct_arr[CRIB_IDX]
        for variant in EXTRA_L_VARIANTS:
            for mode in MODES:
                dec_tbl = DEC_TABLES[(variant, mode, alpha_name)]
                for p in range(1, 13):
                    score, best_key = optimal_periodic_crib_score(
                        ct_crib, pt_crib, CRIB_IDX, p, dec_tbl
                    )
                    pt_arr = decrypt_with_table(ct_arr, best_key, dec_tbl)
                    ioc = ioc_int(pt_arr)
                    tested += 1
                    desc = f"A2 p={p} key={ints_to_str(best_key, alpha_name)} var={variant} mode={mode} alpha={alpha_name}"
                    if score > best_per["crib"] or (score == best_per["crib"] and ioc > best_per["ioc"]):
                        best_per = {"crib": score, "ioc": ioc, "desc": desc}
                    if p <= 7 and (
                        score > best_per_low["crib"]
                        or (score == best_per_low["crib"] and ioc > best_per_low["ioc"])
                    ):
                        best_per_low = {"crib": score, "ioc": ioc, "desc": desc}
                    if ioc > best_ioc_overall["ioc"]:
                        best_ioc_overall = {"ioc": ioc, "crib": score, "desc": desc}

    # --- A3: Columnar Transposition w = 2..6 + Extra-L Periodic Keys p = 1..8 ---
    # Test key extra-L variants: n_row_plus1, ge_n_plus1, n_row_dup_l_27
    col_variants = ["n_row_plus1", "ge_n_plus1", "n_row_dup_l_27"]
    n = len(ct_std)
    # Precompute all columnar permutations for w = 2..6 (872 perms)
    all_perms: list[tuple[int, tuple[int, ...], np.ndarray, np.ndarray]] = []
    for w in range(2, 7):
        for order in itertools.permutations(range(w)):
            perm = columnar_perm(n, order)
            inv_perm = np.argsort(perm).astype(np.int32)
            all_perms.append((w, order, perm, inv_perm))

    # Vectorize over all 872 perms for each (variant, mode, alpha, direction, p)
    perm_mat = np.array([p for _, _, p, _ in all_perms], dtype=np.int32)       # (872, 97)
    inv_perm_mat = np.array([ip for _, _, _, ip in all_perms], dtype=np.int32) # (872, 97)

    # Direction 1 (outer transposition): C = Trans(Sub(P)) => UnTrans(C)[i] = Sub(P)[i]
    # UnTrans(C)[CRIB_IDX] = C[inv_perm[CRIB_IDX]] (wait: if C = X[perm], then X = C[inv_perm])
    crib_inv_idx = inv_perm_mat[:, CRIB_IDX]  # (872, 24)
    # Direction 2 (inner transposition): C = Sub(Trans(P)) => Sub^-1(C)[i] = P[perm[i]]
    # So P[j] sits at position inv_perm[j] in C, with key position inv_perm[j] % p!
    # Wait: if Y = P[perm], then Y[k] = P[perm[k]], so P[j] = Y[inv_perm[j]].
    # Thus C[inv_perm[j]] decrypts to P[j] using key at position inv_perm[j] % p!
    # And for Direction 1: C = Y[perm] => Y[j] = C[inv_perm[j]], decrypts to P[j] with key at j % p!

    for alpha_name in ALPHABETS:
        ct_arr = ct_std if alpha_name == "STD" else ct_ka
        pt_crib = pt_crib_std if alpha_name == "STD" else pt_crib_ka
        # ct_at_crib[m, j] = ct_arr[inv_perm_mat[m, CRIB_IDX[j]]] -> shape (872, 24)
        ct_at_crib = ct_arr[crib_inv_idx]  # (872, 24)
        for variant in col_variants:
            for mode in MODES:
                dec_tbl = DEC_TABLES[(variant, mode, alpha_name)]
                # matches[m, j, k] = (dec_tbl[ct_at_crib[m, j], k] == pt_crib[j])
                # Shape: (872, 24, 26)
                matches = dec_tbl[ct_at_crib, :] == pt_crib[None, :, None]

                for p in range(1, 9):
                    # Direction 1: key pos is CRIB_IDX % p (same for all 872 perms!)
                    res1 = CRIB_IDX % p
                    scores1 = np.zeros(len(all_perms), dtype=np.int32)
                    for r in range(p):
                        mask = res1 == r
                        if np.any(mask):
                            scores1 += matches[:, mask, :].sum(axis=1).max(axis=1)
                    tested += len(all_perms)
                    m1 = int(np.argmax(scores1))
                    s1 = int(scores1[m1])
                    if s1 > best_col["crib"] and p <= 7:
                        w, order, _, inv_p = all_perms[m1]
                        untrans_ct = ct_arr[inv_p]
                        _, bkey = optimal_periodic_crib_score(
                            untrans_ct[CRIB_IDX], pt_crib, CRIB_IDX, p, dec_tbl
                        )
                        pt_arr = decrypt_with_table(untrans_ct, bkey, dec_tbl)
                        ioc = ioc_int(pt_arr)
                        best_col = {
                            "crib": s1,
                            "ioc": ioc,
                            "desc": f"A3-outer w={w} ord={order} p={p} var={variant} mode={mode} alpha={alpha_name}",
                        }

                    # Direction 2: key pos is crib_inv_idx % p (varies per perm)
                    res2 = crib_inv_idx % p  # (872, 24)
                    scores2 = np.zeros(len(all_perms), dtype=np.int32)
                    for r in range(p):
                        mask = (res2 == r)[:, :, None]  # (872, 24, 1)
                        scores2 += (matches & mask).sum(axis=1).max(axis=1)
                    tested += len(all_perms)
                    m2 = int(np.argmax(scores2))
                    s2 = int(scores2[m2])
                    if s2 > best_col["crib"] and p <= 7:
                        w, order, perm_p, inv_p = all_perms[m2]
                        _, bkey = optimal_periodic_crib_score(
                            ct_arr[inv_p[CRIB_IDX]], pt_crib, inv_p[CRIB_IDX], p, dec_tbl
                        )
                        pt_arr = decrypt_with_table(ct_arr, bkey, dec_tbl)[inv_p]
                        ioc = ioc_int(pt_arr)
                        best_col = {
                            "crib": s2,
                            "ioc": ioc,
                            "desc": f"A3-inner w={w} ord={order} p={p} var={variant} mode={mode} alpha={alpha_name}",
                        }

    if verbose:
        print(f"[Part A] tested={tested:,}")
        print(f"  A1 keywords best:     crib={best_kw['crib']}/24 ioc={best_kw['ioc']:.4f} | {best_kw['desc']}")
        print(f"  A2 periodic p<=7:     crib={best_per_low['crib']}/24 ioc={best_per_low['ioc']:.4f} | {best_per_low['desc']}")
        print(f"  A2 periodic p<=12:    crib={best_per['crib']}/24 ioc={best_per['ioc']:.4f} | {best_per['desc']}")
        print(f"  A3 columnar+per p<=7: crib={best_col['crib']}/24 ioc={best_col['ioc']:.4f} | {best_col['desc']}")
    return {
        "tested": tested,
        "best_kw": best_kw,
        "best_per": best_per,
        "best_per_low": best_per_low,
        "best_col": best_col,
        "best_ioc": best_ioc_overall,
    }


# ---------------------------------------------------------------------------
# 7. Fast Running-Key Evaluator (Shared by Part B and Part C)
# ---------------------------------------------------------------------------
def eval_running_keys_batch(
    keys_batch: np.ndarray,   # shape (B, 97) in 0..25
    ct_arr: np.ndarray,       # shape (97,) in 0..25
    pt_crib: np.ndarray,      # shape (24,) in 0..25
    max_p: int = 7,
) -> tuple[dict, dict, dict, int]:
    """Evaluate a batch of B running keys under Vig/Beau/Var.

    Returns (best_direct, best_caesar, best_periodic, tested_count).
    """
    B = keys_batch.shape[0]
    best_direct = {"crib": 0, "ioc": 0.0, "idx": -1, "mode": ""}
    best_caesar = {"crib": 0, "ioc": 0.0, "idx": -1, "mode": "", "shift": 0}
    best_periodic = {"crib": 0, "ioc": 0.0, "idx": -1, "mode": "", "p": 0}
    tested = 0

    ct_c = ct_arr[CRIB_IDX]  # (24,)
    k_c = keys_batch[:, CRIB_IDX]  # (B, 24)

    for mode in MODES:
        if mode == "vig":
            pt_c = (ct_c[None, :] - k_c) % 26
        elif mode == "beau":
            pt_c = (k_c - ct_c[None, :]) % 26
        else:
            pt_c = (ct_c[None, :] + k_c) % 26

        # Residual diff = (pt_c - pt_crib) % 26: direct match is diff == 0
        diff = (pt_c - pt_crib[None, :]) % 26  # (B, 24)

        # Direct (p=0, no extra shift)
        direct_scores = np.sum(diff == 0, axis=1)
        tested += B
        bi = int(np.argmax(direct_scores))
        bs = int(direct_scores[bi])
        if bs >= best_direct["crib"]:
            if mode == "vig":
                full_pt = (ct_arr - keys_batch[bi]) % 26
            elif mode == "beau":
                full_pt = (keys_batch[bi] - ct_arr) % 26
            else:
                full_pt = (ct_arr + keys_batch[bi]) % 26
            ioc = ioc_int(full_pt)
            if bs > best_direct["crib"] or ioc > best_direct["ioc"]:
                best_direct = {"crib": bs, "ioc": ioc, "idx": bi, "mode": mode}

        # Extra periodic shift p = 1..max_p
        # One-hot equality check: eq[b, j, s] = (diff[b, j] == s)
        # For p=1 (Caesar), max count over s in 0..25
        # Compute counts over 0..25 via broadcasting on (B, 24, 26)
        # Process in chunks to keep memory tiny
        chunk = 1024
        for p in range(1, max_p + 1):
            res = CRIB_IDX % p
            p_best_s = -1
            p_best_i = -1
            for start in range(0, B, chunk):
                end = min(start + chunk, B)
                d_sub = diff[start:end]  # (C, 24)
                eq = d_sub[:, :, None] == np.arange(26, dtype=np.int32)[None, None, :]  # (C, 24, 26)
                tot = np.zeros(end - start, dtype=np.int32)
                for r in range(p):
                    mask = res == r
                    if np.any(mask):
                        tot += eq[:, mask, :].sum(axis=1).max(axis=1)
                ci = int(np.argmax(tot))
                cs = int(tot[ci])
                if cs > p_best_s:
                    p_best_s = cs
                    p_best_i = start + ci
            tested += B
            if p == 1:
                if p_best_s > best_caesar["crib"]:
                    if mode == "vig":
                        full_pt = (ct_arr - keys_batch[p_best_i]) % 26
                    elif mode == "beau":
                        full_pt = (keys_batch[p_best_i] - ct_arr) % 26
                    else:
                        full_pt = (ct_arr + keys_batch[p_best_i]) % 26
                    # Find best Caesar shift
                    d0 = diff[p_best_i]
                    sh = int(np.argmax(np.bincount(d0, minlength=26)))
                    full_pt = (full_pt - sh) % 26
                    best_caesar = {
                        "crib": p_best_s,
                        "ioc": ioc_int(full_pt),
                        "idx": p_best_i,
                        "mode": mode,
                        "shift": sh,
                    }
            else:
                if p_best_s > best_periodic["crib"]:
                    if mode == "vig":
                        full_pt = (ct_arr - keys_batch[p_best_i]) % 26
                    elif mode == "beau":
                        full_pt = (keys_batch[p_best_i] - ct_arr) % 26
                    else:
                        full_pt = (ct_arr + keys_batch[p_best_i]) % 26
                    d0 = diff[p_best_i]
                    shifts = np.zeros(p, dtype=np.int32)
                    for r in range(p):
                        mask = res == r
                        if np.any(mask):
                            shifts[r] = int(np.argmax(np.bincount(d0[mask], minlength=26)))
                    full_pt = (full_pt - shifts[np.arange(len(ct_arr)) % p]) % 26
                    best_periodic = {
                        "crib": p_best_s,
                        "ioc": ioc_int(full_pt),
                        "idx": p_best_i,
                        "mode": mode,
                        "p": p,
                    }

    return best_direct, best_caesar, best_periodic, tested


# ---------------------------------------------------------------------------
# 8. Part B: Direct Physical 2D Coordinate Mapping
# ---------------------------------------------------------------------------
def run_part_b(
    ct_std: np.ndarray,
    ct_ka: np.ndarray,
    pt_crib_std: np.ndarray,
    pt_crib_ka: np.ndarray,
    verbose: bool = True,
) -> dict:
    tested = 0
    best_direct = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_caesar = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_per = {"crib": 0, "ioc": 0.0, "desc": ""}
    idx97 = np.arange(97, dtype=np.int32)

    # Pre-generate coordinate pairs (r_arr, c_arr, label)
    coord_maps: list[tuple[np.ndarray, np.ndarray, str]] = []

    # 1. Diagonal slides: (r + dr*i, c + dc*i) and starting from K4 start (24,27) or (14,0) or (0,0)
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            if dr == 0 and dc == 0:
                continue
            coord_maps.append(((K4_ROWS + dr * idx97) % 28, (K4_COLS + dc * idx97) % 31, f"diag_k4({dr},{dc})"))
            coord_maps.append(((24 + dr * idx97) % 28, (27 + dc * idx97) % 31, f"diag_24_27({dr},{dc})"))
            coord_maps.append(((14 + dr * idx97) % 28, (0 + dc * idx97) % 31, f"diag_14_0({dr},{dc})"))

    # 2. Transposed coordinates: (c + dr, r + dc) and flipped transposed
    for dr in range(28):
        for dc in (0, 1, 7, 13, 14, 24, 27):
            coord_maps.append(((K4_COLS + dr) % 28, (K4_ROWS + dc) % 31, f"trans({dr},{dc})"))
            coord_maps.append((((30 - K4_COLS) + dr) % 28, ((27 - K4_ROWS) + dc) % 31, f"trans_flip({dr},{dc})"))

    # 3. K4-char-indexed row or col lookup (using STD and KA values of K4)
    for k4_src_name, k4_vals in (("std", ct_std), ("ka", ct_ka)):
        for off in (0, 1):  # +1 skips row 0 header
            for dc in range(31):
                coord_maps.append(((k4_vals + off) % 28, (K4_COLS + dc) % 31, f"ch_row_{k4_src_name}+{off}_dc{dc}"))
            for dr in range(28):
                coord_maps.append(((K4_ROWS + dr) % 28, (k4_vals + off) % 31, f"ch_col_{k4_src_name}+{off}_dr{dr}"))
        # Linear physical index (r*31 + c)
        lin = K4_ROWS * 31 + K4_COLS
        coord_maps.append(((k4_vals + 1) % 28, lin % 31, f"ch_row_{k4_src_name}_lincol"))
        coord_maps.append(((lin // 31) % 28, (k4_vals + 1) % 31, f"linrow_ch_col_{k4_src_name}"))

    r_mat = np.array([r for r, _, _ in coord_maps], dtype=np.int32)  # (M, 97)
    c_mat = np.array([c for _, c, _ in coord_maps], dtype=np.int32)  # (M, 97)
    labels = [lbl for _, _, lbl in coord_maps]

    for tab_name, tab_rows in TABLEAUX.items():
        for alpha_name in ALPHABETS:
            alphabet = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
            ct_arr = ct_std if alpha_name == "STD" else ct_ka
            pt_crib = pt_crib_std if alpha_name == "STD" else pt_crib_ka

            # Fast 31-col grid lookup
            grid31 = tableau_to_31_grid(tab_rows, alphabet)
            keys_batch = grid31[r_mat % 28, c_mat % 31]  # (M, 97)

            bd, bc, bp, t = eval_running_keys_batch(keys_batch, ct_arr, pt_crib, max_p=10)
            tested += t

            if bd["crib"] > best_direct["crib"] or (
                bd["crib"] == best_direct["crib"] and bd["ioc"] > best_direct["ioc"]
            ):
                best_direct = {
                    "crib": bd["crib"],
                    "ioc": bd["ioc"],
                    "desc": f"B tab={tab_name} map={labels[bd['idx']]} mode={bd['mode']} alpha={alpha_name}",
                }
            if bc["crib"] > best_caesar["crib"] or (
                bc["crib"] == best_caesar["crib"] and bc["ioc"] > best_caesar["ioc"]
            ):
                best_caesar = {
                    "crib": bc["crib"],
                    "ioc": bc["ioc"],
                    "desc": f"B+C1 tab={tab_name} map={labels[bc['idx']]} mode={bc['mode']} sh={bc['shift']} alpha={alpha_name}",
                }
            if bp["crib"] > best_per["crib"]:
                best_per = {
                    "crib": bp["crib"],
                    "ioc": bp["ioc"],
                    "desc": f"B+p{bp['p']} tab={tab_name} map={labels[bp['idx']]} mode={bp['mode']} alpha={alpha_name}",
                }

    if verbose:
        print(f"[Part B] tested={tested:,} ({len(coord_maps)} 2D coord maps x 4 tableaux x 2 alphas)")
        print(f"  B direct best:  crib={best_direct['crib']}/24 ioc={best_direct['ioc']:.4f} | {best_direct['desc']}")
        print(f"  B+Caesar best:  crib={best_caesar['crib']}/24 ioc={best_caesar['ioc']:.4f} | {best_caesar['desc']}")
        print(f"  B+p<=10 best:   crib={best_per['crib']}/24 ioc={best_per['ioc']:.4f} | {best_per['desc']}")
    return {
        "tested": tested,
        "best_direct": best_direct,
        "best_caesar": best_caesar,
        "best_per": best_per,
    }


# ---------------------------------------------------------------------------
# 9. Part C: Vernier / Sliding Copper-Sheet Overlay
# ---------------------------------------------------------------------------
ORIENTATIONS = ("normal", "h_flip", "v_flip", "rot_180")


def oriented_k4_coords(orient: str) -> tuple[np.ndarray, np.ndarray]:
    if orient == "normal":
        return K4_ROWS, K4_COLS
    if orient == "h_flip":
        return K4_ROWS, 30 - K4_COLS
    if orient == "v_flip":
        return 27 - K4_ROWS, K4_COLS
    if orient == "rot_180":
        return 27 - K4_ROWS, 30 - K4_COLS
    raise ValueError(orient)


def build_overlay_keys(
    tab_rows: list[str],
    alphabet: str,
    use_ragged_32n: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Build all 28 x 31 x 4 = 3,472 sliding copper-sheet overlay running keys."""
    int_rows = tableau_to_int_rows(tab_rows, alphabet)
    # Build padded (28, 32) array and row-length array (28,) for fast vectorized mod lookup
    pad = np.zeros((28, 32), dtype=np.int32)
    rlens = np.zeros(28, dtype=np.int32)
    for r, row in enumerate(int_rows):
        w = len(row) if use_ragged_32n else 31
        pad[r, :w] = row[:w]
        rlens[r] = w

    keys = np.empty((28 * 31 * 4, 97), dtype=np.int32)
    labels: list[str] = []
    idx = 0
    for orient in ORIENTATIONS:
        base_r, base_c = oriented_k4_coords(orient)
        for dr in range(28):
            rr = (base_r + dr) % 28
            rw = rlens[rr]  # (97,)
            for dc in range(31):
                cc = (base_c + dc) % rw
                keys[idx] = pad[rr, cc]
                labels.append(f"orient={orient} dr={dr} dc={dc}")
                idx += 1
    return keys, labels


def run_part_c(
    ct_std: np.ndarray,
    ct_ka: np.ndarray,
    pt_crib_std: np.ndarray,
    pt_crib_ka: np.ndarray,
    verbose: bool = True,
) -> dict:
    tested = 0
    best_direct = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_caesar = {"crib": 0, "ioc": 0.0, "desc": ""}
    best_per = {"crib": 0, "ioc": 0.0, "desc": ""}

    # Test exact 32-char N-row (ragged mod), n_shift_32n, ge_n_shift, and stream_shift
    tab_configs = [
        ("exact_32n_ragged", TABLEAUX["exact_32n"], True),
        ("exact_31trim", TABLEAUX["exact_32n"], False),
        ("n_shift_32n", TABLEAUX["n_shift_32n"], True),
        ("ge_n_shift", TABLEAUX["ge_n_shift"], False),
        ("stream_shift", TABLEAUX["stream_shift"], False),
    ]

    for tab_name, tab_rows, ragged in tab_configs:
        for alpha_name in ALPHABETS:
            alphabet = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
            ct_arr = ct_std if alpha_name == "STD" else ct_ka
            pt_crib = pt_crib_std if alpha_name == "STD" else pt_crib_ka

            keys_batch, labels = build_overlay_keys(tab_rows, alphabet, use_ragged_32n=ragged)
            bd, bc, bp, t = eval_running_keys_batch(keys_batch, ct_arr, pt_crib, max_p=7)
            tested += t

            if bd["crib"] > best_direct["crib"] or (
                bd["crib"] == best_direct["crib"] and bd["ioc"] > best_direct["ioc"]
            ):
                best_direct = {
                    "crib": bd["crib"],
                    "ioc": bd["ioc"],
                    "desc": f"C tab={tab_name} {labels[bd['idx']]} mode={bd['mode']} alpha={alpha_name}",
                }
            if bc["crib"] > best_caesar["crib"] or (
                bc["crib"] == best_caesar["crib"] and bc["ioc"] > best_caesar["ioc"]
            ):
                best_caesar = {
                    "crib": bc["crib"],
                    "ioc": bc["ioc"],
                    "desc": f"C+C1 tab={tab_name} {labels[bc['idx']]} mode={bc['mode']} sh={bc['shift']} alpha={alpha_name}",
                }
            if bp["crib"] > best_per["crib"]:
                best_per = {
                    "crib": bp["crib"],
                    "ioc": bp["ioc"],
                    "desc": f"C+p{bp['p']} tab={tab_name} {labels[bp['idx']]} mode={bp['mode']} alpha={alpha_name}",
                }

    if verbose:
        print(f"[Part C] tested={tested:,} (3,472 overlays x 5 tableaux x 2 alphas x 3 modes x p=0..7)")
        print(f"  C direct best:  crib={best_direct['crib']}/24 ioc={best_direct['ioc']:.4f} | {best_direct['desc']}")
        print(f"  C+Caesar best:  crib={best_caesar['crib']}/24 ioc={best_caesar['ioc']:.4f} | {best_caesar['desc']}")
        print(f"  C+p<=7 best:    crib={best_per['crib']}/24 ioc={best_per['ioc']:.4f} | {best_per['desc']}")
    return {
        "tested": tested,
        "best_direct": best_direct,
        "best_caesar": best_caesar,
        "best_per": best_per,
    }


# ---------------------------------------------------------------------------
# 10. Synthetic Self-Tests (Must recover 24/24 on both mechanisms)
# ---------------------------------------------------------------------------
def run_self_tests() -> bool:
    print("=== Synthetic Self-Tests ===")
    # Construct a 97-char synthetic English-like plaintext containing the exact cribs
    base = list("THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGINBERLINATMIDNIGHTWITHCOMPASSANDMAPINTHECOPPERSCULPTUREKRYPTOS")
    assert len(base) == 97
    for idx, ch in CRIB_CHARS.items():
        base[idx] = ch
    synth_pt = "".join(base)
    assert check_cribs(synth_pt) == (24, 24)

    # --- Self-Test 1: Extra-L Physical Tableau Vigenere (key="SANBORN", ge_n_plus1, KA) ---
    key_str = "SANBORN"
    pt_ka = np.array([KA_MAP[ch] for ch in synth_pt], dtype=np.int32)
    key_ka = np.array([KA_MAP[ch] for ch in key_str], dtype=np.int32)
    # Encrypt using ge_n_plus1 Vigenere over KA: c = (p + k + extra) % 26
    ct1_ka = np.empty(97, dtype=np.int32)
    for i in range(97):
        k = int(key_ka[i % len(key_ka)])
        extra = _extra_l_shift("ge_n_plus1", k, KRYPTOS_ALPHABET)
        ct1_ka[i] = (int(pt_ka[i]) + k + extra) % 26
    ct1_str = ints_to_str(ct1_ka, "KA")
    ct1_std = np.array([STD_MAP[ch] for ch in ct1_str], dtype=np.int32)

    dec_tbl = DEC_TABLES[("ge_n_plus1", "vig", "KA")]
    score1, rec_key1 = optimal_periodic_crib_score(
        ct1_ka[CRIB_IDX], CRIB_KA, CRIB_IDX, len(key_str), dec_tbl
    )
    rec_pt1 = ints_to_str(decrypt_with_table(ct1_ka, rec_key1, dec_tbl), "KA")
    ok1 = (score1 == 24) and (rec_pt1 == synth_pt)
    print(f"  [Self-Test 1] Extra-L Tableau Vig (key={key_str}, ge_n_plus1, KA): "
          f"crib={score1}/24 exact_97={rec_pt1 == synth_pt} -> {'PASS' if ok1 else 'FAIL'}")

    # --- Self-Test 2: 2D Sliding Copper-Sheet Overlay (exact_32n, rot_180, dr=11, dc=19, beau, KA) ---
    keys_all, labels_all = build_overlay_keys(TABLEAUX["exact_32n"], KRYPTOS_ALPHABET, use_ragged_32n=True)
    target_label = "orient=rot_180 dr=11 dc=19"
    target_idx = labels_all.index(target_label)
    overlay_key = keys_all[target_idx]
    # Beaufort encrypt: c = (k - p) % 26
    ct2_ka = (overlay_key - pt_ka) % 26
    bd2, _, _, _ = eval_running_keys_batch(keys_all, ct2_ka, CRIB_KA, max_p=1)
    rec_pt2 = ints_to_str((keys_all[bd2["idx"]] - ct2_ka) % 26, "KA")
    ok2 = (bd2["crib"] == 24) and (labels_all[bd2["idx"]] == target_label) and (rec_pt2 == synth_pt)
    print(f"  [Self-Test 2] 2D Sliding Copper Overlay ({target_label}, exact_32n, beau, KA): "
          f"crib={bd2['crib']}/24 exact_97={rec_pt2 == synth_pt} -> {'PASS' if ok2 else 'FAIL'}")

    assert ok1 and ok2, "Synthetic self-test failed!"
    return True


def main() -> None:
    t0 = time.perf_counter()
    run_self_tests()

    print("\n=== Experiment H90: Physical 28-Row Tableau & Extra-L 2D Coordinate Cipher ===")
    res_a = run_part_a(K4_STD, K4_KA, CRIB_STD, CRIB_KA)
    res_b = run_part_b(K4_STD, K4_KA, CRIB_STD, CRIB_KA)
    res_c = run_part_c(K4_STD, K4_KA, CRIB_STD, CRIB_KA)

    elapsed = time.perf_counter() - t0
    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]

    # Track direct (no free periodic overfitting) best vs overall best
    direct_best = max(
        [
            res_a["best_kw"]["crib"],
            res_b["best_direct"]["crib"],
            res_c["best_direct"]["crib"],
        ]
    )
    overall_best = max(
        [
            direct_best,
            res_a["best_per_low"]["crib"],
            res_a["best_per"]["crib"],
            res_a["best_col"]["crib"],
            res_b["best_caesar"]["crib"],
            res_b["best_per"]["crib"],
            res_c["best_caesar"]["crib"],
            res_c["best_per"]["crib"],
        ]
    )
    best_ioc = max(
        [
            res_a["best_ioc"]["ioc"],
            res_a["best_kw"]["ioc"],
            res_a["best_col"]["ioc"],
            res_b["best_direct"]["ioc"],
            res_b["best_caesar"]["ioc"],
            res_b["best_per"]["ioc"],
            res_c["best_direct"]["ioc"],
            res_c["best_caesar"]["ioc"],
            res_c["best_per"]["ioc"],
        ]
    )

    print("\n=== H90 Summary ===")
    print(f"Total tested:        {total_tested:,}")
    print(f"Direct crib best:    {direct_best}/24")
    print(f"Overall crib best:   {overall_best}/24 (incl. periodic degrees of freedom)")
    print(f"Best IoC:            {best_ioc:.4f}")
    print(f"Elapsed:             {elapsed:.2f}s")


if __name__ == "__main__":
    main()
