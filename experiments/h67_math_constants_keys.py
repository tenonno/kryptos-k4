"""Experiment H67: Mathematical & Physical Constant Keystreams
(Pi, e, Phi, Sqrt(2), Sqrt(3), Sqrt(5), ln(2), Gamma, c, G, h, Earth R,
Langley / Weltzeituhr / Kurfuerstendamm Coordinates, Primes, Prime Gaps,
Fibonacci, Lucas, Catalan, Collatz, Champernowne)
x Substitution (STD / KRYPTOS x Vig / Beau / Var)
x Standalone AND Columnar Transpositions (w = 2..6, 872 perms) + K3 Rotations.

Pure cryptanalysis of Kryptos K4.
"""

from __future__ import annotations

import itertools
import math
import sys
import time
from decimal import Decimal, getcontext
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
    check_cribs,
    index_of_coincidence,
    monogram_log_likelihood,
)

# ---------------------------------------------------------------------------
# Core K4 constants & vectorized lookup tables
# ---------------------------------------------------------------------------

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)  # (24,)
CRIB_CHARS_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
OFFSETS = np.arange(51, dtype=np.int32)  # 0..50 inclusive

ALPHABETS = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
ALPHA_IDX = {
    name: {ch: i for i, ch in enumerate(alpha)}
    for name, alpha in ALPHABETS.items()
}
CT_ARR = {
    name: np.array([ALPHA_IDX[name][ch] for ch in K4_CIPHERTEXT], dtype=np.uint8)
    for name in ALPHABETS
}
CRIB_PT_ARR = {
    name: np.array([ALPHA_IDX[name][ch] for ch in CRIB_CHARS_LIST], dtype=np.uint8)
    for name in ALPHABETS
}
# Map standard letter index (0..25 = A..Z) to KRYPTOS alphabet index
STD_TO_KRYPTOS = np.array(
    [ALPHA_IDX["KRYPTOS"][ch] for ch in STD_ALPHABET], dtype=np.uint8
)
MODES = ("vig", "beau", "var")


def _req_key_u8(c_vals: np.ndarray, p_vals: np.ndarray, mode: str) -> np.ndarray:
    c = c_vals.astype(np.int16)
    p = p_vals.astype(np.int16)
    if mode == "vig":
        return ((c - p) % 26).astype(np.uint8)
    if mode == "beau":
        return ((c + p) % 26).astype(np.uint8)
    if mode == "var":
        return ((p - c) % 26).astype(np.uint8)
    raise ValueError(mode)


def _decrypt_u8(
    c_vals: np.ndarray, k_vals: np.ndarray, alpha_name: str, mode: str
) -> str:
    c = c_vals.astype(np.int16)
    k = k_vals.astype(np.int16)
    if mode == "vig":
        p = (c - k) % 26
    elif mode == "beau":
        p = (k - c) % 26
    elif mode == "var":
        p = (c + k) % 26
    else:
        raise ValueError(mode)
    alpha = ALPHABETS[alpha_name]
    return "".join(alpha[int(v)] for v in p)


# ---------------------------------------------------------------------------
# High-precision mathematical constant & base-26 generators
# ---------------------------------------------------------------------------

PREC_DEC = 430
SCALE = 10**PREC_DEC


def _atan_inv_int(inv_x: int, scale: int) -> int:
    """Compute arctan(1/inv_x) * scale using integer Taylor series."""
    inv_x2 = inv_x * inv_x
    term = scale // inv_x
    total = term
    k = 1
    while term:
        term //= inv_x2
        if term == 0:
            break
        contrib = term // (2 * k + 1)
        if k & 1:
            total -= contrib
        else:
            total += contrib
        k += 1
    return total


def _compute_pi_scaled() -> int:
    # Machin's formula: pi = 16*atan(1/5) - 4*atan(1/239)
    return 16 * _atan_inv_int(5, SCALE) - 4 * _atan_inv_int(239, SCALE)


def _compute_e_scaled() -> int:
    total = SCALE
    term = SCALE
    k = 1
    while term:
        term //= k
        if term == 0:
            break
        total += term
        k += 1
    return total


def _compute_ln2_scaled() -> int:
    # ln(2) = 2 * atanh(1/3) = 2 * sum_{k>=0} 1 / ((2k+1) * 3^(2k+1))
    term = SCALE // 3
    total = term
    k = 1
    while term:
        term //= 9
        if term == 0:
            break
        total += term // (2 * k + 1)
        k += 1
    return 2 * total


def _compute_gamma_scaled() -> int:
    """Compute Euler-Mascheroni constant gamma * SCALE via Brent-McMillan."""
    getcontext().prec = PREC_DEC + 40
    n = 265  # Error ~ exp(-4*265) ~ 10^-460
    d_n = Decimal(n)
    d_n2 = d_n * d_n
    d_ak = Decimal(1)
    d_hk = Decimal(0)
    d_i0 = Decimal(1)
    d_s0 = Decimal(0)
    eps = Decimal(10) ** (-(PREC_DEC + 25))
    k = 1
    while True:
        d_ak = d_ak * d_n2 / Decimal(k * k)
        d_hk += Decimal(1) / Decimal(k)
        d_i0 += d_ak
        d_s0 += d_ak * d_hk
        if d_ak < eps:
            break
        k += 1
    gamma_dec = d_s0 / d_i0 - d_n.ln()
    return int(gamma_dec * Decimal(SCALE))


def _scaled_to_decimal_digits(val: int, count: int = 460) -> list[int]:
    """Extract `count` decimal digits from scaled integer `val = x * SCALE`."""
    int_part = val // SCALE
    frac_part = val % SCALE
    frac_str = f"{frac_part:0{PREC_DEC}d}"
    s = f"{int_part}{frac_str}"
    return [ord(ch) - 48 for ch in s[:count]]


def _scaled_to_base26_digits(val: int, count: int = 260) -> list[int]:
    """Extract `count` base-26 digits (integer part + fractional expansion)."""
    int_part = val // SCALE
    frac = val % SCALE
    if int_part == 0:
        int_digits = [0]
    else:
        int_digits = []
        tmp = int_part
        while tmp > 0:
            int_digits.append(tmp % 26)
            tmp //= 26
        int_digits.reverse()
    out = list(int_digits)
    while len(out) < count:
        frac *= 26
        d = frac // SCALE
        frac %= SCALE
        out.append(int(d))
    return out[:count]


def _decimal_str_to_scaled(s: str) -> int:
    """Convert a decimal string like '38.9517' to scaled integer `x * SCALE`."""
    if "." in s:
        ip, fp = s.split(".", 1)
    else:
        ip, fp = s, ""
    fp_padded = (fp + "0" * PREC_DEC)[:PREC_DEC]
    return int(ip) * SCALE + int(fp_padded)


def _repeat_digits(digits: list[int], length: int = 460) -> list[int]:
    reps = (length + len(digits) - 1) // len(digits)
    return (digits * reps)[:length]


def _int_to_base26(n: int) -> list[int]:
    if n == 0:
        return [0]
    out = []
    while n > 0:
        out.append(n % 26)
        n //= 26
    out.reverse()
    return out


def _generate_primes(count: int) -> list[int]:
    primes: list[int] = []
    cand = 2
    while len(primes) < count:
        is_p = True
        lim = math.isqrt(cand)
        for p in primes:
            if p > lim:
                break
            if cand % p == 0:
                is_p = False
                break
        if is_p:
            primes.append(cand)
        cand += 1 if cand == 2 else 2
    return primes


def _collatz_steps(n: int) -> int:
    steps = 0
    while n != 1:
        if n & 1:
            n = 3 * n + 1
        else:
            n >>= 1
        steps += 1
    return steps


def _add_decimal_variants(
    streams: list[tuple[str, np.ndarray]],
    name: str,
    dec_digits: list[int],
    stream_len: int = 200,
) -> None:
    """Add single-digit, 2-digit non-overlapping (even & odd), and 2-digit sliding streams."""
    d = np.array(dec_digits, dtype=np.int16)
    # 1. Single digit (0..9)
    streams.append((f"{name}_dec1", d[:stream_len].astype(np.uint8)))
    # 2. 2-digit non-overlapping (even alignment) mod 26
    d2_even = (10 * d[0 : 2 * stream_len : 2] + d[1 : 2 * stream_len : 2]) % 26
    streams.append((f"{name}_dec2e", d2_even.astype(np.uint8)))
    # 3. 2-digit non-overlapping (odd alignment) mod 26
    d2_odd = (10 * d[1 : 2 * stream_len + 1 : 2] + d[2 : 2 * stream_len + 2 : 2]) % 26
    streams.append((f"{name}_dec2o", d2_odd.astype(np.uint8)))
    # 4. 2-digit sliding mod 26
    d2_slide = (10 * d[:stream_len] + d[1 : stream_len + 1]) % 26
    streams.append((f"{name}_dec2s", d2_slide.astype(np.uint8)))


def build_all_keystreams() -> list[tuple[str, np.ndarray]]:
    """Build all mathematical, physical, coordinate, and sequence keystreams (len >= 200)."""
    streams: list[tuple[str, np.ndarray]] = []
    SLEN = 200  # Sufficient for N=97 + max offset 50 = 147

    # --- 1. Irrational mathematical constants (200-digit decimal & base-26) ---
    pi_s = _compute_pi_scaled()
    e_s = _compute_e_scaled()
    sqrt2_s = math.isqrt(2 * SCALE * SCALE)
    sqrt3_s = math.isqrt(3 * SCALE * SCALE)
    sqrt5_s = math.isqrt(5 * SCALE * SCALE)
    phi_s = (SCALE + sqrt5_s) // 2
    ln2_s = _compute_ln2_scaled()
    gamma_s = _compute_gamma_scaled()

    # Sanity assertions against known leading digits
    assert "".join(map(str, _scaled_to_decimal_digits(pi_s, 15))) == "314159265358979"
    assert "".join(map(str, _scaled_to_decimal_digits(e_s, 15))) == "271828182845904"
    assert "".join(map(str, _scaled_to_decimal_digits(phi_s, 15))) == "161803398874989"
    assert "".join(map(str, _scaled_to_decimal_digits(sqrt2_s, 15))) == "141421356237309"
    assert "".join(map(str, _scaled_to_decimal_digits(sqrt3_s, 15))) == "173205080756887"
    assert "".join(map(str, _scaled_to_decimal_digits(sqrt5_s, 15))) == "223606797749978"
    assert "".join(map(str, _scaled_to_decimal_digits(ln2_s, 15))) == "069314718055994"
    assert "".join(map(str, _scaled_to_decimal_digits(gamma_s, 15))) == "057721566490153"

    irrationals = [
        ("pi", pi_s),
        ("e", e_s),
        ("phi", phi_s),
        ("sqrt2", sqrt2_s),
        ("sqrt3", sqrt3_s),
        ("sqrt5", sqrt5_s),
        ("ln2", ln2_s),
        ("gamma", gamma_s),
    ]
    for name, val_s in irrationals:
        dec = _scaled_to_decimal_digits(val_s, 460)
        _add_decimal_variants(streams, name, dec, SLEN)
        b26 = _scaled_to_base26_digits(val_s, SLEN)
        streams.append((f"{name}_b26", np.array(b26, dtype=np.uint8)))

    # --- 2. Physical constants & Geographic coordinates ---
    # For finite-precision constants/coords:
    # - Decimal expansion: repeated significant digits (1-digit, 2-digit non-overlap, 2-digit sliding)
    # - Base-26 expansion: exact base-26 fractional expansion (non-terminating!) + integer base-26
    phys_coords: list[tuple[str, str, str]] = [
        # (name, digit_string_for_dec, decimal_value_for_b26)
        ("c_light", "299792458", "0.299792458"),
        ("G_2018", "667430", "6.67430"),
        ("G_1990", "667259", "6.67259"),
        ("h_2019", "662607015", "6.62607015"),
        ("h_1990", "66260755", "6.6260755"),
        ("earth_R_km", "6371", "0.6371"),
        ("earth_R_m", "6378137", "0.6378137"),
        ("langley_lat", "389517", "38.9517"),
        ("langley_lon", "771467", "77.1467"),
        ("langley_pair", "389517771467", "38.9517771467"),
        ("k2_coords", "385765770844", "38.5765770844"),
        ("welt_lat", "525211", "52.5211"),
        ("welt_lon", "134133", "13.4133"),
        ("welt_pair", "525211134133", "52.5211134133"),
        ("kudamm_lat", "525025", "52.5025"),
        ("kudamm_lon", "133256", "13.3256"),
        ("kudamm_pair", "525025133256", "52.5025133256"),
    ]
    for name, dstr, val_str in phys_coords:
        raw_d = [ord(ch) - 48 for ch in dstr]
        rep_d = _repeat_digits(raw_d, 460)
        _add_decimal_variants(streams, name, rep_d, SLEN)
        val_s = _decimal_str_to_scaled(val_str)
        b26 = _scaled_to_base26_digits(val_s, SLEN)
        streams.append((f"{name}_b26", np.array(b26, dtype=np.uint8)))

    # Also integer base-26 repeated for c and Earth radius
    for name, ival in [("c_int_b26", 299792458), ("earth_R_int_b26", 6371)]:
        b26_int = _repeat_digits(_int_to_base26(ival), SLEN)
        streams.append((name, np.array(b26_int, dtype=np.uint8)))

    # --- 3. Mathematical sequences (mod 26) ---
    primes = _generate_primes(SLEN + 2)
    streams.append(("primes_mod26", np.array([p % 26 for p in primes[:SLEN]], dtype=np.uint8)))
    gaps = [(primes[i + 1] - primes[i]) % 26 for i in range(SLEN)]
    streams.append(("prime_gaps_mod26", np.array(gaps, dtype=np.uint8)))

    # Fibonacci mod 26 (0, 1, 1, 2, 3, 5, ...)
    fib = [0, 1]
    while len(fib) < SLEN:
        fib.append((fib[-1] + fib[-2]) % 26)
    streams.append(("fibonacci_mod26", np.array(fib[:SLEN], dtype=np.uint8)))

    # Lucas mod 26 (2, 1, 3, 4, 7, 11, ...)
    luc = [2, 1]
    while len(luc) < SLEN:
        luc.append((luc[-1] + luc[-2]) % 26)
    streams.append(("lucas_mod26", np.array(luc[:SLEN], dtype=np.uint8)))

    # Catalan mod 26: C_n = C(2n, n) / (n+1)
    cat = [math.comb(2 * n, n) // (n + 1) % 26 for n in range(SLEN)]
    streams.append(("catalan_mod26", np.array(cat, dtype=np.uint8)))

    # Collatz stopping times mod 26 (for n = 1..SLEN)
    collatz = [_collatz_steps(n) % 26 for n in range(1, SLEN + 1)]
    streams.append(("collatz_mod26", np.array(collatz, dtype=np.uint8)))

    # Champernowne constant (123456789101112...)
    champ_str = []
    n_c = 1
    while sum(len(x) for x in champ_str) < 460:
        champ_str.append(str(n_c))
        n_c += 1
    champ_digits = [ord(ch) - 48 for ch in "".join(champ_str)[:460]]
    _add_decimal_variants(streams, "champernowne", champ_digits, SLEN)

    # Base-26 Champernowne (1, 2, ..., 25, 1, 0, 1, 1, ...)
    champ_b26: list[int] = []
    n_c = 1
    while len(champ_b26) < SLEN:
        champ_b26.extend(_int_to_base26(n_c))
        n_c += 1
    streams.append(("champernowne_b26", np.array(champ_b26[:SLEN], dtype=np.uint8)))

    return streams


# ---------------------------------------------------------------------------
# Transposition generators (Columnar w = 2..6 + K3 rotations)
# ---------------------------------------------------------------------------

def _columnar_perm(order: tuple[int, ...], length: int = N) -> np.ndarray:
    w = len(order)
    perm = []
    for col in order:
        for pos in range(col, length, w):
            perm.append(pos)
    return np.array(perm, dtype=np.int32)


def _k3_rotation_perms(length: int = N) -> list[tuple[str, np.ndarray]]:
    perms: list[tuple[str, np.ndarray]] = []
    perms.append(("rev97", np.arange(length - 1, -1, -1, dtype=np.int32)))
    dims = [(7, 14), (14, 7), (8, 13), (13, 8), (10, 10), (4, 25), (25, 4), (4, 24), (24, 4)]
    for rows, cols in dims:
        grid = np.full((rows, cols), -1, dtype=np.int32)
        cap = min(rows * cols, length)
        for idx in range(cap):
            grid[idx // cols, idx % cols] = idx
        extra = list(range(cap, length))
        for k_rot, deg in ((1, 90), (2, 180), (3, 270)):
            rot = np.rot90(grid, k=-k_rot)
            flat = [int(v) for v in rot.ravel() if v >= 0] + extra
            perms.append((f"rot{deg}_{rows}x{cols}_cw", np.array(flat, dtype=np.int32)))
            if extra:
                flat2 = extra + [int(v) for v in rot.ravel() if v >= 0]
                perms.append((f"rot{deg}_{rows}x{cols}_cw_pre", np.array(flat2, dtype=np.int32)))
    return perms


def build_transpositions() -> tuple[list[str], np.ndarray, np.ndarray]:
    perms_list: list[tuple[str, np.ndarray]] = []
    for w in range(2, 7):
        for order in itertools.permutations(range(w)):
            perms_list.append((f"col{w}_{''.join(map(str, order))}", _columnar_perm(order)))
    perms_list.extend(_k3_rotation_perms())
    names = [p[0] for p in perms_list]
    perms_arr = np.stack([p[1] for p in perms_list], axis=0)  # (M, 97)
    inv_perms_arr = np.empty_like(perms_arr)
    for idx_p in range(len(perms_list)):
        inv_perms_arr[idx_p, perms_arr[idx_p]] = np.arange(N, dtype=np.int32)
    return names, perms_arr, inv_perms_arr


# ---------------------------------------------------------------------------
# Result tracker
# ---------------------------------------------------------------------------

class ResultTracker:
    def __init__(self) -> None:
        self.tested = 0
        self.best_crib = 0
        self.best_ioc = 0.0
        self.best_record: dict | None = None
        self.top_records: list[dict] = []

    def add_tested(self, n: int) -> None:
        self.tested += n

    def record(self, crib: int, pt: str, label: str) -> None:
        ioc = index_of_coincidence(pt)
        ll = monogram_log_likelihood(pt)
        ver, _ = check_cribs(pt)
        assert ver == crib, f"Crib mismatch for {label}: {ver} != {crib}"
        rec = {
            "crib": crib,
            "ioc": ioc,
            "ll": ll,
            "label": label,
            "pt": pt,
        }
        if (
            self.best_record is None
            or crib > self.best_crib
            or (crib == self.best_crib and ioc > self.best_ioc)
        ):
            self.best_crib = crib
            self.best_ioc = ioc
            self.best_record = rec
        self.top_records.append(rec)
        if len(self.top_records) > 60:
            self.top_records.sort(key=lambda r: (r["crib"], r["ioc"]), reverse=True)
            self.top_records = self.top_records[:30]


# ---------------------------------------------------------------------------
# Main Experiment Runner
# ---------------------------------------------------------------------------

def run_experiment() -> dict:
    t0 = time.perf_counter()
    tracker = ResultTracker()

    streams = build_all_keystreams()
    S = len(streams)
    stream_names = [s[0] for s in streams]
    stream_mat = np.stack([s[1] for s in streams], axis=0)  # (S, 200) uint8

    # Also prepare KRYPTOS letter-mapped version of streams (treating 0..25 as A..Z)
    stream_mat_kmap = STD_TO_KRYPTOS[stream_mat]  # (S, 200) uint8

    t_gen = time.perf_counter() - t0
    print(f"[H67] Generated {S} keystreams (len={stream_mat.shape[1]}) in {t_gen:.2f}s")

    # Mode specifications: (label, alpha_name, mode, use_kmap)
    mode_specs = [
        ("STD/vig", "STD", "vig", False),
        ("STD/beau", "STD", "beau", False),
        ("STD/var", "STD", "var", False),
        ("KRYPTOS/vig", "KRYPTOS", "vig", False),
        ("KRYPTOS/beau", "KRYPTOS", "beau", False),
        ("KRYPTOS/var", "KRYPTOS", "var", False),
        ("KRYPTOS_L/vig", "KRYPTOS", "vig", True),
        ("KRYPTOS_L/beau", "KRYPTOS", "beau", True),
        ("KRYPTOS_L/var", "KRYPTOS", "var", True),
    ]
    O = len(OFFSETS)  # 51
    crib_idx_st = OFFSETS[:, None] + CRIB_POS[None, :]  # (51, 24)

    # -----------------------------------------------------------------------
    # Part A: Standalone (No Transposition)
    # -----------------------------------------------------------------------
    t_a0 = time.perf_counter()
    part_a_best = 0
    k_st_raw = stream_mat[:, crib_idx_st]       # (S, 51, 24)
    k_st_kmap = stream_mat_kmap[:, crib_idx_st]  # (S, 51, 24)

    for mlabel, alpha_name, mode, use_kmap in mode_specs:
        c_crib = CT_ARR[alpha_name][CRIB_POS]
        p_crib = CRIB_PT_ARR[alpha_name]
        req = _req_key_u8(c_crib, p_crib, mode)  # (24,)
        k_sub = k_st_kmap if use_kmap else k_st_raw
        scores = (k_sub == req[None, None, :]).sum(axis=2)  # (S, 51)
        mx = int(scores.max())
        tracker.add_tested(S * O)
        if mx > part_a_best:
            part_a_best = mx
        if mx >= max(5, tracker.best_crib):
            flat_idx = int(np.argmax(scores))
            s_i, o_i = divmod(flat_idx, O)
            src = stream_mat_kmap[s_i] if use_kmap else stream_mat[s_i]
            k_full = src[o_i : o_i + N]
            pt = _decrypt_u8(CT_ARR[alpha_name], k_full, alpha_name, mode)
            tracker.record(mx, pt, f"Standalone:{stream_names[s_i]}[off={o_i}]/{mlabel}")

    t_a = time.perf_counter() - t_a0
    print(
        f"[H67] Part A (Standalone): tested={S * O * len(mode_specs):,}, "
        f"best_crib={part_a_best}/24 ({t_a:.2f}s)"
    )

    # -----------------------------------------------------------------------
    # Part B: Combined with Columnar Transpositions (w=2..6, 872 perms) + K3 rotations
    # -----------------------------------------------------------------------
    t_b0 = time.perf_counter()
    perm_names, perms_arr, inv_perms_arr = build_transpositions()
    M = len(perm_names)
    print(f"[H67] Part B: {M} transpositions (872 columnar w=2..6 + {M - 872} K3 rotations)")

    # For each transposition, test BOTH:
    #   1) Sub -> Trans (encrypt: C[inv_perm[p]] = Sub(P[p], K[p])  AND  inverse-dir C[perm[p]] = Sub(P[p], K[p]))
    #   2) Trans -> Sub (encrypt: C[j] = Sub(P[perm[j]], K[j]), j=inv_perm[p]  AND  inverse-dir j=perm[p])
    # Core 9 modes (STD, KRYPTOS numeric shift, KRYPTOS letter-mapped x Vig/Beau/Var)
    core_modes = mode_specs

    # Flatten (S, 51, 24) -> (S*51, 24) for fast Sub->Trans comparison
    K_flat_raw = k_st_raw.reshape(S * O, 24)    # (S*51, 24)
    K_flat_kmap = k_st_kmap.reshape(S * O, 24)  # (S*51, 24)

    part_b_st_best = 0
    part_b_ts_best = 0

    # B1: Sub -> Trans (both perm and inv_perm directions)
    for dir_name, p_arr in (("ST_enc", inv_perms_arr), ("ST_dec", perms_arr)):
        c_idx = p_arr[:, CRIB_POS]  # (M, 24)
        for mlabel, alpha_name, mode, use_kmap in core_modes:
            ct_a = CT_ARR[alpha_name]
            p_crib = CRIB_PT_ARR[alpha_name]
            c_mat = ct_a[c_idx]  # (M, 24)
            req = _req_key_u8(c_mat, p_crib[None, :], mode)  # (M, 24)
            K_flat = K_flat_kmap if use_kmap else K_flat_raw

            best_sc = 0
            best_m = 0
            best_k = 0
            # Chunk over M to keep memory small (~10 MB per chunk)
            chunk_sz = 64
            for start in range(0, M, chunk_sz):
                end = min(start + chunk_sz, M)
                # (chunk, 1, 24) == (1, S*51, 24) -> (chunk, S*51)
                sc = (req[start:end, None, :] == K_flat[None, :, :]).sum(axis=2, dtype=np.uint8)
                loc_max = int(sc.max())
                if loc_max > best_sc:
                    best_sc = loc_max
                    flat_i = int(np.argmax(sc))
                    best_m = start + flat_i // (S * O)
                    best_k = flat_i % (S * O)
            tracker.add_tested(M * S * O)
            if best_sc > part_b_st_best:
                part_b_st_best = best_sc
            if best_sc >= max(8, tracker.best_crib):
                s_i, o_i = divmod(best_k, O)
                src = stream_mat_kmap[s_i] if use_kmap else stream_mat[s_i]
                k_full = src[o_i : o_i + N]
                c_untrans = ct_a[p_arr[best_m]]
                pt = _decrypt_u8(c_untrans, k_full, alpha_name, mode)
                tracker.record(
                    best_sc,
                    pt,
                    f"{dir_name}:{stream_names[s_i]}[off={o_i}]+{perm_names[best_m]}/{mlabel}",
                )

    t_b1 = time.perf_counter() - t_b0
    print(f"[H67] Part B1 (Sub->Trans, 2 dirs x 9 modes): best_crib={part_b_st_best}/24 ({t_b1:.2f}s)")

    # B2: Trans -> Sub (both inv_perm and perm directions)
    # Group by raw vs kmap so k_ts is computed once per stream and reused across modes.
    t_b2_0 = time.perf_counter()
    for dir_name, j_arr in (("TS_enc", inv_perms_arr), ("TS_dec", perms_arr)):
        j_crib = j_arr[:, CRIB_POS]  # (M, 24)
        for use_kmap_grp, s_mat_grp in ((False, stream_mat), (True, stream_mat_kmap)):
            grp_modes = [m for m in core_modes if m[3] == use_kmap_grp]
            req_list = []
            for mlabel, alpha_name, mode, _ in grp_modes:
                ct_a = CT_ARR[alpha_name]
                p_crib = CRIB_PT_ARR[alpha_name]
                c_mat = ct_a[j_crib]  # (M, 24)
                req_list.append((mlabel, alpha_name, mode, _req_key_u8(c_mat, p_crib[None, :], mode)))

            mode_best = [[0, 0, 0, 0] for _ in range(len(req_list))]

            chunk_sz = 128
            for start in range(0, M, chunk_sz):
                end = min(start + chunk_sz, M)
                j_chunk = j_crib[start:end]  # (chunk, 24)
                idx_chunk = j_chunk[:, None, :] + OFFSETS[None, :, None]
                req_chunks = [r[3][start:end, None, :] for r in req_list]

                for s_i in range(S):
                    k_ts = s_mat_grp[s_i][idx_chunk]  # (chunk, 51, 24) uint8
                    for m_idx, r_chunk in enumerate(req_chunks):
                        sc = (r_chunk == k_ts).sum(axis=2, dtype=np.uint8)
                        loc_max = int(sc.max())
                        if loc_max > mode_best[m_idx][0]:
                            flat_i = int(np.argmax(sc))
                            m_rel, o_i = divmod(flat_i, O)
                            mode_best[m_idx] = [loc_max, s_i, start + m_rel, o_i]

            tracker.add_tested(M * S * O * len(req_list))
            for m_idx, (mlabel, alpha_name, mode, _) in enumerate(req_list):
                b_sc, s_i, m_i, o_i = mode_best[m_idx]
                if b_sc > part_b_ts_best:
                    part_b_ts_best = b_sc
                if b_sc >= max(8, tracker.best_crib):
                    k_full = s_mat_grp[s_i, o_i : o_i + N]
                    p_trans_str = _decrypt_u8(CT_ARR[alpha_name], k_full, alpha_name, mode)
                    pt = "".join(p_trans_str[int(j)] for j in j_arr[m_i])
                    tracker.record(
                        b_sc,
                        pt,
                        f"{dir_name}:{stream_names[s_i]}[off={o_i}]+{perm_names[m_i]}/{mlabel}",
                    )

    t_b2 = time.perf_counter() - t_b2_0
    total_time = time.perf_counter() - t0
    print(f"[H67] Part B2 (Trans->Sub, 2 dirs x 9 modes): best_crib={part_b_ts_best}/24 ({t_b2:.2f}s)")
    print(f"[H67] Total tested: {tracker.tested:,} | Elapsed: {total_time:.2f}s")
    print(f"[H67] Overall best crib: {tracker.best_crib}/24 | IoC: {tracker.best_ioc:.4f}")

    tracker.top_records.sort(key=lambda r: (r["crib"], r["ioc"]), reverse=True)
    print("\nTop 10 candidates:")
    for i, rec in enumerate(tracker.top_records[:10], 1):
        print(
            f"  {i:2d}. crib={rec['crib']:2d}/24  IoC={rec['ioc']:.4f}  "
            f"LL={rec['ll']:.1f}  {rec['label']}"
        )
        print(f"      PT: {rec['pt']}")

    status = "promising" if tracker.best_crib >= 14 else "ruled_out"
    print(f"\n[H67] Recommended status: {status}")
    return {
        "tested": tracker.tested,
        "crib_best": tracker.best_crib,
        "ioc": tracker.best_ioc,
        "status": status,
        "elapsed": total_time,
        "best_record": tracker.best_record,
    }


if __name__ == "__main__":
    run_experiment()
