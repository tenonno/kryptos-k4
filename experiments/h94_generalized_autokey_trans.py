"""Experiment H94: Generalized Autokey (Reverse Autokey, 2-Tap Fibonacci-Lag Autokey
& Cross-Alphabet Autokey x Transposition) for Kryptos K4.

Models non-standard Autokey variants that defeat standard forward Autokey tests:
  - Part A (Reverse Autokey — Right-to-Left Encryption 96 -> 0):
      * Reverse Ciphertext-Autokey (L = 1..30, shifts s = 0..25, plus ~115 Kryptos primers
        both forward & reversed) across STD/STD, KRY/KRY, and Cross-Alphabet (STD/KRY, KRY/STD),
        Vigenere / Beaufort / Variant Beaufort.
        Note: for L <= 23, all 24 crib positions have i + L <= 96 (0 unknown primer chars).
      * Reverse Plaintext-Autokey across all 4 alphabet pairs x 3 modes:
        (1) ~115 Kryptos primer keywords (forward & reversed) for exact keyword length and
            for all lags L = 1..30 (keyword repeated/truncated to L).
        (2) Exact primer-independent arbitrary-primer optimization over ALL 26^L primers
            for L = 1..15 (exploiting exact independence of residue classes mod L).
  - Part B (2-Tap Fibonacci-Lag Autokey: K[i] = (c1*X[i±a] + c2*X[i±b] + s) mod 26):
      * Both Forward (i-a, i-b) and Reverse (i+a, i+b), across all 1 <= a < b <= 20 (190 pairs),
        signs (+,+), (+,-), (-,+), 4 alphabet pairs (STD/STD, KRY/KRY, STD/KRY, KRY/STD),
        3 modes (Vig/Beau/Var):
        (1) Ciphertext-feedback (X = C): exact shift s = 0..25 (p = 1) AND periodic key p = 2..7
            over all 24 crib positions (0 unknown primer chars since 20 < 21 and 73 + 20 < 97).
        (2) Plaintext-feedback (X = P):
            - Exact primer-independent crib-triple consistency for 1 <= a < b <= 12 (all shifts s=0..25).
            - Vectorized full 97-char decryption with top 30 Kryptos primer keywords for all
              1 <= a < b <= 20 (both directions, 3 signs, 4 alphabet pairs, 3 modes).
  - Part C (Transposition x Generalized Autokey):
      * ~1,780 deduplicated permutations: w = 2..6 columnar transpositions (872) + inverses
        + K3-style grid rotations (and inverses) + reverse + identity.
      * Combined in BOTH orders (CT = A(T(PT)) and CT = T(A(PT))) with:
        (1) Forward & Reverse Ciphertext-Autokey (L = 1..20, 4 alphabet pairs, 3 modes).
        (2) Forward & Reverse Plaintext-Autokey with top 30 Kryptos primer keywords
            (all 4 alphabet pairs, 3 modes).

Pure cryptanalysis only.
"""

from __future__ import annotations

import itertools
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
assert len(CRIB_POS) == 24
CRIB_PT_CHARS = [CRIB_CHARS[int(i)] for i in CRIB_POS]
CRIB_MASK_BOOL = np.zeros(N, dtype=bool)
CRIB_MASK_BOOL[CRIB_POS] = True

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

# Mapping tables between text alphabet and feedback alphabet
MAP_STD_TO_STD = np.arange(26, dtype=np.int32)
MAP_KRY_TO_KRY = np.arange(26, dtype=np.int32)
MAP_STD_TO_KRY = np.array([KRY_IDX[ch] for ch in STD_ALPHABET], dtype=np.int32)
MAP_KRY_TO_STD = np.array([STD_IDX[ch] for ch in KRYPTOS_ALPHABET], dtype=np.int32)

# Alphabet pair configs: (name, text_alpha, text_idx, fb_alpha, fb_idx, text_to_fb_map)
ALPHA_PAIRS = [
    ("STD/STD", STD_ALPHABET, STD_IDX, STD_ALPHABET, STD_IDX, MAP_STD_TO_STD),
    ("KRY/KRY", KRYPTOS_ALPHABET, KRY_IDX, KRYPTOS_ALPHABET, KRY_IDX, MAP_KRY_TO_KRY),
    ("STD/KRY", STD_ALPHABET, STD_IDX, KRYPTOS_ALPHABET, KRY_IDX, MAP_STD_TO_KRY),
    ("KRY/STD", KRYPTOS_ALPHABET, KRY_IDX, STD_ALPHABET, STD_IDX, MAP_KRY_TO_STD),
]

MODES = ("vig", "beau", "var")

TOP30_KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "SHADOW", "BERLIN",
    "CLOCK", "BERLINCLOCK", "EASTNORTHEAST", "NORTHEAST", "EAST",
    "NORTH", "SANBORN", "SCHEIDT", "LANGLEY", "CIA",
    "SECRET", "ENIGMA", "CIPHER", "LAYER", "LAYERTWO",
    "UNDERGROUND", "INVISIBLE", "VIRTUALLY", "LUCID", "MEMORY",
    "TREMBLING", "SLOWLY", "DESPERATELY", "WONDERFUL", "THINGS",
]

EXTRA_KEYWORDS = [
    "ILLUSION", "IQLUSION", "SUBTLE", "SHADING", "ABSENCE",
    "LIGHT", "NUANCE", "TOTALLY", "FORCES", "MAGNETIC",
    "FIELD", "INFORMATION", "GATHERED", "TRANSMITTED", "UNKNOWN",
    "LOCATION", "COORDINATES", "NORTHWEST", "SOUTHEAST", "SOUTHWEST",
    "WEST", "SOUTH", "COMPASS", "NEEDLE", "LODESTONE",
    "COPPER", "GRANITE", "QUARTZ", "PETRIFIED", "WOOD",
    "WATER", "POOL", "WHIRLPOOL", "MORSE", "CODE",
    "SOS", "DIGETAL", "INTERPRETATU", "SHADOWFORCES", "VIRTUALLYINVISIBLE",
    "WELTZEITUHR", "ALEXANDERPLATZ", "MENGENLEHREUHR", "CARTER", "TUTANKHAMUN",
    "PHARAOH", "TOMB", "EGYPT", "CANDLE", "FLAME",
    "CHAMBER", "PASSAGE", "DEBRIS", "DOORWAY", "BREACH",
    "WIDENING", "GOLD", "TREASURE", "DEAD", "DROP",
    "AGENCY", "INTELLIGENCE", "CENTRAL", "HEADQUARTERS", "SCULPTURE",
    "TABLEAU", "VIGENERE", "AUTOKEY", "OBKR", "YAR",
    "DYAHR", "ENDYAHR", "IDBYROWS", "KRYPTOSK", "A",
    "B", "C", "D", "E", "K",
    "L", "M", "N", "O", "P",
    "Q", "R", "S", "T", "W",
    "X", "Z",
]

ALL_KEYWORDS: list[str] = list(dict.fromkeys(TOP30_KEYWORDS + EXTRA_KEYWORDS))


# =============================================================================
# Core Cipher Helpers
# =============================================================================

def encode_text(text: str, idx_map: dict[str, int]) -> np.ndarray:
    return np.array([idx_map[ch] for ch in text], dtype=np.int32)


def decode_text(arr: np.ndarray, alphabet: str) -> str:
    return "".join(alphabet[int(v)] for v in arr)


def enc_op(p: np.ndarray | int, k: np.ndarray | int, mode: str):
    if mode == "vig":
        return (p + k) % 26
    if mode == "beau":
        return (k - p) % 26
    if mode == "var":
        return (p - k) % 26
    raise ValueError(mode)


def dec_op(c: np.ndarray | int, k: np.ndarray | int, mode: str):
    if mode == "vig":
        return (c - k) % 26
    if mode == "beau":
        return (k - c) % 26
    if mode == "var":
        return (c + k) % 26
    raise ValueError(mode)


def key_req_op(c: np.ndarray | int, p: np.ndarray | int, mode: str):
    if mode == "vig":
        return (c - p) % 26
    if mode == "beau":
        return (c + p) % 26
    if mode == "var":
        return (p - c) % 26
    raise ValueError(mode)


def ioc_from_arr(arr: np.ndarray) -> float:
    counts = np.bincount(arr, minlength=26)
    n = len(arr)
    if n < 2:
        return 0.0
    return float(np.sum(counts * (counts - 1))) / (n * (n - 1))


def primer_to_len(kw: str, L: int, fb_idx: dict[str, int]) -> np.ndarray:
    vals = [fb_idx[ch] for ch in kw]
    m = len(vals)
    return np.array([vals[j % m] for j in range(L)], dtype=np.int32)


# =============================================================================
# Transposition Bank (Part C)
# =============================================================================

def columnar_decrypt_perm(n: int, width: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Pull permutation `p` such that `plain[i] = cipher[p[i]]` for standard columnar
    transposition (written row-by-row into `width` columns, read column-by-column in `col_order`).
    """
    full_rows, rem = divmod(n, width)
    col_lens = [full_rows + (1 if c < rem else 0) for c in range(width)]
    offsets = {}
    pos = 0
    for c in col_order:
        offsets[c] = pos
        pos += col_lens[c]
    perm = np.empty(n, dtype=np.int32)
    for i in range(n):
        r, c = divmod(i, width)
        perm[i] = offsets[c] + r
    return perm


def invert_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=np.int32)
    return inv


def grid_rotation_perm(n: int, rows: int, cols: int, rot_k: int) -> np.ndarray:
    grid = np.full((rows, cols), -1, dtype=np.int32)
    grid.ravel()[:n] = np.arange(n, dtype=np.int32)
    out = np.rot90(grid, k=rot_k).ravel()
    return out[out >= 0]


def build_transposition_bank(n: int = N) -> tuple[list[str], np.ndarray]:
    """Build ~1,780 deduplicated permutations:
    identity, reverse, columnar w=2..6 (872) + inverses, K3 grid rotations + inverses.
    Returns (names, perms_array of shape (P, n)).
    """
    names: list[str] = []
    perms: list[np.ndarray] = []
    seen: set[bytes] = set()

    def add(name: str, p: np.ndarray) -> None:
        b = p.tobytes()
        if b not in seen:
            seen.add(b)
            names.append(name)
            perms.append(p)

    add("identity", np.arange(n, dtype=np.int32))
    add("reverse", np.arange(n - 1, -1, -1, dtype=np.int32))

    # Columnar w = 2..6 + inverses
    for w in (2, 3, 4, 5, 6):
        for order in itertools.permutations(range(w)):
            p = columnar_decrypt_perm(n, w, order)
            lbl = f"col_w{w}_{''.join(map(str, order))}"
            add(lbl, p)
            add(lbl + "_inv", invert_perm(p))

    # K3-style grid rotations + inverses
    dims = [
        (7, 14), (14, 7), (8, 13), (13, 8), (9, 11), (11, 9),
        (10, 10), (6, 17), (17, 6), (5, 20), (20, 5), (4, 25), (25, 4),
    ]
    for r, c in dims:
        if r * c < n:
            continue
        for k in (1, 2, 3):
            p = grid_rotation_perm(n, r, c, k)
            lbl = f"rot_{r}x{c}_k{k}"
            add(lbl, p)
            add(lbl + "_inv", invert_perm(p))

    return names, np.stack(perms, axis=0)


# =============================================================================
# Part A: Reverse Autokey (Right-to-Left Encryption 96 -> 0)
# =============================================================================

def run_part_a(ct_str: str, verbose: bool = True) -> dict:
    """Run Part A: Reverse Ciphertext-Autokey and Reverse Plaintext-Autokey."""
    tested = 0
    best_crib = 0
    best_crib_info = ""
    best_ioc = 0.0
    best_ioc_info = ""

    # Precompute keyword list with forward & reversed variants (deduplicated)
    kw_variants: list[tuple[str, str]] = []
    seen_kw: set[str] = set()
    for kw in ALL_KEYWORDS:
        if kw not in seen_kw:
            seen_kw.add(kw)
            kw_variants.append((kw, kw))
        rkw = kw[::-1]
        if rkw not in seen_kw:
            seen_kw.add(rkw)
            kw_variants.append((kw + "_rev", rkw))

    # -------------------------------------------------------------------------
    # A1. Reverse Ciphertext-Autokey: K[i] = (C_fb[i + L] + s) % 26 for i < N - L
    # -------------------------------------------------------------------------
    a1_best = 0
    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        c_f = encode_text(ct_str, f_idx)
        p_crib = np.array([t_idx[ch] for ch in CRIB_PT_CHARS], dtype=np.int32)

        for mode in MODES:
            k_req = key_req_op(c_t[CRIB_POS], p_crib, mode)  # (24,)

            for L in range(1, 31):
                valid = (CRIB_POS + L) < N  # True for all 24 when L <= 23
                valid_pos = CRIB_POS[valid]
                # Feedback key values at valid crib positions
                fb_vals = c_f[valid_pos + L]
                # Residual r = (k_req - fb_vals) % 26; shift s matches iff r == s
                resid = (k_req[valid] - fb_vals) % 26
                counts = np.bincount(resid, minlength=26)
                tested += 26  # 26 shifts s = 0..25

                # Unshifted (s = 0) and best shift
                best_s = int(np.argmax(counts))
                m_valid = int(counts[best_s])

                # Full 97-char decryption for best_s (and s=0) with zero primer to measure IoC
                for s_try in ({0, best_s}):
                    pt = np.empty(N, dtype=np.int32)
                    k_full = np.zeros(N, dtype=np.int32)
                    k_full[: N - L] = (c_f[L:] + s_try) % 26
                    pt[:] = dec_op(c_t, k_full, mode)
                    m_full = int(np.sum(pt[CRIB_POS] == p_crib))
                    ioc = ioc_from_arr(pt)
                    if m_full > a1_best:
                        a1_best = m_full
                    if m_full > best_crib:
                        best_crib = m_full
                        best_crib_info = (
                            f"A1_RevCT({ap_name},{mode},L={L},s={s_try},"
                            f"valid={int(counts[s_try])}/{int(np.sum(valid))})"
                        )
                    if ioc > best_ioc:
                        best_ioc = ioc
                        best_ioc_info = f"A1_RevCT({ap_name},{mode},L={L},s={s_try},crib={m_full})"

                # For L = 24..30 (or all L = 1..30), test all Kryptos primers explicitly (s = 0)
                # Vectorized across all kw_variants for the primer tail [N-L : N]
                pt_body = dec_op(c_t[: N - L], c_f[L:], mode)
                body_matches = int(np.sum(pt_body[CRIB_POS[valid]] == p_crib[valid]))
                tail_mask = ~valid
                tail_pos = CRIB_POS[tail_mask]
                tail_p = p_crib[tail_mask]
                n_kw = len(kw_variants)
                tested += n_kw

                # Build primer matrix (n_kw, L) where primer[0] encrypts position N-1
                primers = np.empty((n_kw, L), dtype=np.int32)
                for idx_k, (_, kw_s) in enumerate(kw_variants):
                    primers[idx_k] = primer_to_len(kw_s, L, f_idx)
                # K[N - 1 - j] = primer[j] => K[N - L : N] = primer[::-1]
                k_tail = primers[:, ::-1]  # (n_kw, L)
                pt_tail = dec_op(c_t[N - L :][None, :], k_tail, mode)  # (n_kw, L)

                if len(tail_pos) > 0:
                    tail_idx_local = tail_pos - (N - L)
                    tail_matches = np.sum(pt_tail[:, tail_idx_local] == tail_p[None, :], axis=1)
                    tot_matches = body_matches + tail_matches
                else:
                    tot_matches = np.full(n_kw, body_matches, dtype=np.int32)

                max_idx = int(np.argmax(tot_matches))
                max_m = int(tot_matches[max_idx])
                if max_m > a1_best:
                    a1_best = max_m
                if max_m > best_crib:
                    best_crib = max_m
                    best_crib_info = f"A1_RevCT_kw({ap_name},{mode},L={L},kw={kw_variants[max_idx][0]})"

                # Check IoC for top match or any high crib hit
                if max_m >= 6 or L <= 10:
                    pt_full = np.concatenate([pt_body, pt_tail[max_idx]])
                    ioc = ioc_from_arr(pt_full)
                    if ioc > best_ioc:
                        best_ioc = ioc
                        best_ioc_info = (
                            f"A1_RevCT_kw({ap_name},{mode},L={L},kw={kw_variants[max_idx][0]},crib={max_m})"
                        )

    # -------------------------------------------------------------------------
    # A2. Reverse Plaintext-Autokey with Kryptos Primer Keywords (L = 1..30)
    # -------------------------------------------------------------------------
    a2_best = 0
    n_kw = len(kw_variants)
    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        p_crib = np.array([t_idx[ch] for ch in CRIB_PT_CHARS], dtype=np.int32)

        for L in range(1, 31):
            primers = np.empty((n_kw, L), dtype=np.int32)
            for idx_k, (_, kw_s) in enumerate(kw_variants):
                primers[idx_k] = primer_to_len(kw_s, L, f_idx)
            # K[N - L : N] = primers[:, ::-1] (primer[0] at N-1, primer[L-1] at N-L)
            k_tail = primers[:, ::-1]

            for mode in MODES:
                pt_batch = np.empty((n_kw, N), dtype=np.int32)
                # Decrypt tail [N-L : N]
                pt_batch[:, N - L :] = dec_op(c_t[N - L :][None, :], k_tail, mode)
                # Propagate right-to-left: i = N - L - 1 down to 0
                for i in range(N - L - 1, -1, -1):
                    k_i = t2f[pt_batch[:, i + L]]
                    pt_batch[:, i] = dec_op(c_t[i], k_i, mode)

                tested += n_kw
                matches = np.sum(pt_batch[:, CRIB_POS] == p_crib[None, :], axis=1)
                max_idx = int(np.argmax(matches))
                max_m = int(matches[max_idx])
                if max_m > a2_best:
                    a2_best = max_m
                if max_m > best_crib:
                    best_crib = max_m
                    best_crib_info = f"A2_RevPT_kw({ap_name},{mode},L={L},kw={kw_variants[max_idx][0]})"

                # Check IoC for best crib match and any hit >= 6
                check_indices = {max_idx}
                high_idx = np.where(matches >= 6)[0]
                for hi in high_idx[:10]:
                    check_indices.add(int(hi))
                for ci in check_indices:
                    ioc = ioc_from_arr(pt_batch[ci])
                    if ioc > best_ioc:
                        best_ioc = ioc
                        best_ioc_info = (
                            f"A2_RevPT_kw({ap_name},{mode},L={L},kw={kw_variants[ci][0]},crib={int(matches[ci])})"
                        )

    # -------------------------------------------------------------------------
    # A3. Exact Arbitrary-Primer Solver for Reverse Plaintext-Autokey (L = 1..15)
    #     Exploits exact independence of L residue classes mod L -> searches ALL 26^L primers!
    # -------------------------------------------------------------------------
    a3_exact_24 = []
    a3_best_excess = -1
    a3_best_excess_info = ""
    keys_26 = np.arange(26, dtype=np.int32)

    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        p_crib_map = {int(pos): t_idx[ch] for pos, ch in zip(CRIB_POS, CRIB_PT_CHARS)}

        for mode in MODES:
            for L in range(1, 16):
                total_matched = 0
                active_classes = 0
                best_primer = np.zeros(L, dtype=np.int32)
                pt_best = np.empty(N, dtype=np.int32)

                for r in range(L):
                    # Largest index < N with i % L == r
                    i0 = N - 1 - ((N - 1 - r) % L)
                    chain_pos = list(range(i0, -1, -L))
                    # Vectorize over all 26 initial primer values for position i0
                    chain_vals = np.empty((26, len(chain_pos)), dtype=np.int32)
                    p_cur = dec_op(c_t[i0], keys_26, mode)
                    chain_vals[:, 0] = p_cur
                    for step in range(1, len(chain_pos)):
                        pos = chain_pos[step]
                        k_cur = t2f[p_cur]
                        p_cur = dec_op(c_t[pos], k_cur, mode)
                        chain_vals[:, step] = p_cur

                    # Count crib matches in this residue class
                    crib_steps = [(step, p_crib_map[pos]) for step, pos in enumerate(chain_pos) if pos in p_crib_map]
                    if crib_steps:
                        active_classes += 1
                        cls_matches = np.zeros(26, dtype=np.int32)
                        for step, expected_p in crib_steps:
                            cls_matches += (chain_vals[:, step] == expected_p)
                        best_k = int(np.argmax(cls_matches))
                        total_matched += int(cls_matches[best_k])
                    else:
                        best_k = 0
                    best_primer[N - 1 - i0] = best_k
                    for step, pos in enumerate(chain_pos):
                        pt_best[pos] = chain_vals[best_k, step]

                tested += L * 26  # equivalent to 26^L arbitrary primers
                excess = total_matched - active_classes  # non-trivial constrained matches
                if excess > a3_best_excess:
                    a3_best_excess = excess
                    a3_best_excess_info = (
                        f"A3_RevPT_arb({ap_name},{mode},L={L},matched={total_matched}/24,"
                        f"free={active_classes},excess={excess}/{24 - active_classes})"
                    )
                if total_matched == 24:
                    ioc = ioc_from_arr(pt_best)
                    a3_exact_24.append((ap_name, mode, L, best_primer.tolist(), ioc))
                    if 24 > best_crib:
                        best_crib = 24
                        best_crib_info = f"A3_RevPT_arb({ap_name},{mode},L={L},24/24)"

    if verbose:
        print(f"[Part A] tested={tested:,} | A1_RevCT_best={a1_best}/24 | A2_RevPT_kw_best={a2_best}/24")
        print(f"         A3_RevPT_arb(L=1..15, all 26^L): exact_24={len(a3_exact_24)}, best_excess={a3_best_excess_info}")
        print(f"         best_crib={best_crib}/24 ({best_crib_info})")
        print(f"         best_ioc={best_ioc:.5f} ({best_ioc_info})")

    return {
        "tested": tested,
        "best_crib": best_crib,
        "best_crib_info": best_crib_info,
        "best_ioc": best_ioc,
        "best_ioc_info": best_ioc_info,
        "a3_exact_24": a3_exact_24,
        "a3_best_excess_info": a3_best_excess_info,
    }


# =============================================================================
# Part B: 2-Tap Fibonacci-Lag Autokey
# =============================================================================

def run_part_b(ct_str: str, verbose: bool = True) -> dict:
    """Run Part B: 2-Tap Fibonacci-Lag Autokey (Forward & Reverse, CT & PT feedback)."""
    tested = 0
    best_crib = 0
    best_crib_info = ""
    best_ioc = 0.0
    best_ioc_info = ""

    # All 190 pairs (a, b) with 1 <= a < b <= 20
    ab_pairs = [(a, b) for a in range(1, 20) for b in range(a + 1, 21)]
    a_arr = np.array([p[0] for p in ab_pairs], dtype=np.int32)
    b_arr = np.array([p[1] for p in ab_pairs], dtype=np.int32)
    n_pairs = len(ab_pairs)  # 190

    signs = [(1, 1, "+"), (1, -1, "-"), (-1, 1, "r-")]

    # Precompute residue groupings of CRIB_POS for periodic key p = 2..7
    period_groups: dict[int, list[np.ndarray]] = {}
    for p in range(2, 8):
        period_groups[p] = [np.where((CRIB_POS % p) == r)[0] for r in range(p)]

    # -------------------------------------------------------------------------
    # B1. 2-Tap Ciphertext-Feedback (X = C): Forward & Reverse, s=0..25 & p=2..7
    # -------------------------------------------------------------------------
    b1_p1_best = 0
    b1_per_24 = []
    b1_per_best_excess = -1
    b1_per_best_info = ""

    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        c_f = encode_text(ct_str, f_idx)
        p_crib = np.array([t_idx[ch] for ch in CRIB_PT_CHARS], dtype=np.int32)

        for direction in ("fwd", "rev"):
            sgn_dir = -1 if direction == "fwd" else 1
            # Build feedback taps at CRIB_POS for all 190 pairs: shape (190, 24)
            idx_a = CRIB_POS[None, :] + sgn_dir * a_arr[:, None]
            idx_b = CRIB_POS[None, :] + sgn_dir * b_arr[:, None]
            tap_a = c_f[idx_a]  # (190, 24)
            tap_b = c_f[idx_b]  # (190, 24)

            for c1, c2, s_lbl in signs:
                fb = (c1 * tap_a + c2 * tap_b) % 26  # (190, 24)

                for mode in MODES:
                    k_req = key_req_op(c_t[CRIB_POS], p_crib, mode)  # (24,)
                    resid = (k_req[None, :] - fb) % 26  # (190, 24)

                    # p = 1 (constant shift s = 0..25): 190 * 26 = 4,940 configs
                    tested += n_pairs * 26
                    # Count occurrences of each shift 0..25 per row
                    # Vectorized via one-hot comparison: (190, 24, 26) -> sum over axis 1
                    # Faster: compare to arange(26)
                    counts = np.sum(resid[:, :, None] == np.arange(26, dtype=np.int32)[None, None, :], axis=1)  # (190, 26)
                    best_s_per_pair = np.argmax(counts, axis=1)
                    max_c_per_pair = counts[np.arange(n_pairs), best_s_per_pair]

                    top_pair_idx = int(np.argmax(max_c_per_pair))
                    top_m = int(max_c_per_pair[top_pair_idx])
                    top_s = int(best_s_per_pair[top_pair_idx])

                    if top_m > b1_p1_best:
                        b1_p1_best = top_m
                    if top_m > best_crib:
                        a_v, b_v = ab_pairs[top_pair_idx]
                        best_crib = top_m
                        best_crib_info = (
                            f"B1_2TapCT({direction},{ap_name},{mode},a={a_v},b={b_v},"
                            f"sgn={s_lbl},s={top_s})"
                        )

                    # Decrypt full 97 chars for top pair to compute IoC
                    if top_m >= 6:
                        a_v, b_v = ab_pairs[top_pair_idx]
                        k_full = np.zeros(N, dtype=np.int32)
                        if direction == "fwd":
                            k_full[b_v:] = (c1 * c_f[b_v - a_v : N - a_v] + c2 * c_f[: N - b_v] + top_s) % 26
                        else:
                            k_full[: N - b_v] = (c1 * c_f[a_v : N - b_v + a_v] + c2 * c_f[b_v:] + top_s) % 26
                        pt_full = dec_op(c_t, k_full, mode)
                        ioc = ioc_from_arr(pt_full)
                        if ioc > best_ioc:
                            best_ioc = ioc
                            best_ioc_info = (
                                f"B1_2TapCT({direction},{ap_name},{mode},a={a_v},b={b_v},"
                                f"sgn={s_lbl},s={top_s},crib={top_m})"
                            )

                    # Optional periodic key p = 2..7
                    for p in range(2, 8):
                        tested += n_pairs  # exact optimal over 26^p keys per pair
                        tot_p = np.zeros(n_pairs, dtype=np.int32)
                        active_r = 0
                        for grp in period_groups[p]:
                            if len(grp) == 0:
                                continue
                            active_r += 1
                            sub = resid[:, grp]  # (190, len(grp))
                            c_sub = np.sum(sub[:, :, None] == np.arange(26, dtype=np.int32)[None, None, :], axis=1)
                            tot_p += np.max(c_sub, axis=1)
                        p_idx = int(np.argmax(tot_p))
                        p_max = int(tot_p[p_idx])
                        exc = p_max - active_r
                        if exc > b1_per_best_excess:
                            b1_per_best_excess = exc
                            a_v, b_v = ab_pairs[p_idx]
                            b1_per_best_info = (
                                f"B1_2TapCT_per({direction},{ap_name},{mode},a={a_v},b={b_v},"
                                f"sgn={s_lbl},p={p},matched={p_max}/24,excess={exc}/{24 - active_r})"
                            )
                        if p_max == 24:
                            a_v, b_v = ab_pairs[p_idx]
                            b1_per_24.append((direction, ap_name, mode, a_v, b_v, s_lbl, p))

    # -------------------------------------------------------------------------
    # B2. 2-Tap Plaintext-Feedback (X = P):
    #     (i) Primer-independent crib-triple consistency for 1 <= a < b <= 12 (all s=0..25)
    #     (ii) Vectorized full decryption with TOP30_KEYWORDS for all 1 <= a < b <= 20
    # -------------------------------------------------------------------------
    b2_triple_full = []
    b2_kw_best = 0
    crib_set = set(int(x) for x in CRIB_POS)

    # (i) Crib-triple consistency (1 <= a < b <= 12)
    ab_short = [(a, b) for a in range(1, 12) for b in range(a + 1, 13)]
    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        p_map_t = {int(pos): t_idx[ch] for pos, ch in zip(CRIB_POS, CRIB_PT_CHARS)}
        p_map_f = {int(pos): f_idx[ch] for pos, ch in zip(CRIB_POS, CRIB_PT_CHARS)}

        for direction in ("fwd", "rev"):
            sgn_dir = -1 if direction == "fwd" else 1
            for a_v, b_v in ab_short:
                triples = [
                    i for i in CRIB_POS
                    if (int(i) + sgn_dir * a_v) in crib_set and (int(i) + sgn_dir * b_v) in crib_set
                ]
                if len(triples) < 3:
                    continue
                t_arr = np.array(triples, dtype=np.int32)
                pa = np.array([p_map_f[int(i) + sgn_dir * a_v] for i in t_arr], dtype=np.int32)
                pb = np.array([p_map_f[int(i) + sgn_dir * b_v] for i in t_arr], dtype=np.int32)
                pi = np.array([p_map_t[int(i)] for i in t_arr], dtype=np.int32)
                ci = c_t[t_arr]

                for c1, c2, s_lbl in signs:
                    fb = (c1 * pa + c2 * pb) % 26
                    for mode in MODES:
                        kr = key_req_op(ci, pi, mode)
                        res = (kr - fb) % 26
                        tested += 26
                        cnt = np.bincount(res, minlength=26)
                        if int(np.max(cnt)) == len(triples):
                            b2_triple_full.append((direction, ap_name, mode, a_v, b_v, s_lbl, int(np.argmax(cnt)), len(triples)))

    # (ii) Vectorized full 97-char decryption with TOP30_KEYWORDS for all 1 <= a < b <= 20
    # Batch size = 190 pairs * 3 signs = 570 per (ap_name, direction, mode, kw)
    # Even better: stack all 30 keywords together! Batch = 30 * 190 = 5,700 per (ap, dir, sign, mode)
    n_kw30 = len(TOP30_KEYWORDS)
    # Precompute a_idx, b_idx tiled across keywords
    a_tile = np.tile(a_arr, n_kw30)  # (5700,)
    b_tile = np.tile(b_arr, n_kw30)  # (5700,)
    batch_n = n_kw30 * n_pairs
    row_idx = np.arange(batch_n, dtype=np.int32)

    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        p_crib = np.array([t_idx[ch] for ch in CRIB_PT_CHARS], dtype=np.int32)

        # Build primer table (n_kw30, 20)
        kw_mat = np.empty((n_kw30, 20), dtype=np.int32)
        for ki, kw in enumerate(TOP30_KEYWORDS):
            kw_mat[ki] = primer_to_len(kw, 20, f_idx)
        # Expand to (batch_n, 20)
        primer_batch = np.repeat(kw_mat, n_pairs, axis=0)

        for direction in ("fwd", "rev"):
            for c1, c2, s_lbl in signs:
                for mode in MODES:
                    pt = np.empty((batch_n, N), dtype=np.int32)
                    pt_fb = np.empty((batch_n, N), dtype=np.int32)

                    if direction == "fwd":
                        # Positions 0..19: use primer where i < b_tile, else 2-tap feedback
                        for i in range(20):
                            use_fb = i >= b_tile
                            k_i = primer_batch[:, i].copy()
                            if np.any(use_fb):
                                r_fb = row_idx[use_fb]
                                k_i[use_fb] = (
                                    c1 * pt_fb[r_fb, i - a_tile[use_fb]]
                                    + c2 * pt_fb[r_fb, i - b_tile[use_fb]]
                                ) % 26
                            p_i = dec_op(c_t[i], k_i, mode)
                            pt[:, i] = p_i
                            pt_fb[:, i] = t2f[p_i]
                        # Positions 20..96: all rows use 2-tap feedback
                        for i in range(20, N):
                            k_i = (
                                c1 * pt_fb[row_idx, i - a_tile]
                                + c2 * pt_fb[row_idx, i - b_tile]
                            ) % 26
                            p_i = dec_op(c_t[i], k_i, mode)
                            pt[:, i] = p_i
                            pt_fb[:, i] = t2f[p_i]
                    else:
                        # Reverse: i = 96 down to 0
                        for step in range(20):
                            i = N - 1 - step
                            use_fb = step >= b_tile
                            k_i = primer_batch[:, step].copy()
                            if np.any(use_fb):
                                r_fb = row_idx[use_fb]
                                k_i[use_fb] = (
                                    c1 * pt_fb[r_fb, i + a_tile[use_fb]]
                                    + c2 * pt_fb[r_fb, i + b_tile[use_fb]]
                                ) % 26
                            p_i = dec_op(c_t[i], k_i, mode)
                            pt[:, i] = p_i
                            pt_fb[:, i] = t2f[p_i]
                        for i in range(N - 21, -1, -1):
                            k_i = (
                                c1 * pt_fb[row_idx, i + a_tile]
                                + c2 * pt_fb[row_idx, i + b_tile]
                            ) % 26
                            p_i = dec_op(c_t[i], k_i, mode)
                            pt[:, i] = p_i
                            pt_fb[:, i] = t2f[p_i]

                    tested += batch_n
                    matches = np.sum(pt[:, CRIB_POS] == p_crib[None, :], axis=1)
                    max_idx = int(np.argmax(matches))
                    max_m = int(matches[max_idx])
                    if max_m > b2_kw_best:
                        b2_kw_best = max_m
                    if max_m > best_crib:
                        ki = max_idx // n_pairs
                        pi = max_idx % n_pairs
                        a_v, b_v = ab_pairs[pi]
                        best_crib = max_m
                        best_crib_info = (
                            f"B2_2TapPT({direction},{ap_name},{mode},a={a_v},b={b_v},"
                            f"sgn={s_lbl},kw={TOP30_KEYWORDS[ki]})"
                        )
                    if max_m >= 6:
                        ioc = ioc_from_arr(pt[max_idx])
                        if ioc > best_ioc:
                            ki = max_idx // n_pairs
                            pi = max_idx % n_pairs
                            a_v, b_v = ab_pairs[pi]
                            best_ioc = ioc
                            best_ioc_info = (
                                f"B2_2TapPT({direction},{ap_name},{mode},a={a_v},b={b_v},"
                                f"sgn={s_lbl},kw={TOP30_KEYWORDS[ki]},crib={max_m})"
                            )

    if verbose:
        print(f"[Part B] tested={tested:,} | B1_2TapCT(p=1)_best={b1_p1_best}/24 | B2_2TapPT_kw_best={b2_kw_best}/24")
        print(f"         B1_2TapCT(p=2..7): exact_24={len(b1_per_24)}, best_excess={b1_per_best_info}")
        print(f"         B2_2TapPT_triples(a<b<=12, 100% consistent): {len(b2_triple_full)}")
        print(f"         best_crib={best_crib}/24 ({best_crib_info})")
        print(f"         best_ioc={best_ioc:.5f} ({best_ioc_info})")

    return {
        "tested": tested,
        "best_crib": best_crib,
        "best_crib_info": best_crib_info,
        "best_ioc": best_ioc,
        "best_ioc_info": best_ioc_info,
        "b1_per_24": b1_per_24,
        "b2_triple_full": b2_triple_full,
    }


# =============================================================================
# Part C: Transposition x Generalized Autokey
# =============================================================================

def run_part_c(
    ct_str: str,
    perm_names: list[str],
    perms: np.ndarray,
    verbose: bool = True,
) -> dict:
    """Run Part C: ~1,780 Transpositions x Forward & Reverse CT/PT Autokey (both orders)."""
    n_perms = perms.shape[0]
    tested = 0
    best_crib = 0
    best_crib_info = ""
    best_ioc = 0.0
    best_ioc_info = ""

    # -------------------------------------------------------------------------
    # C1. Transposition x Forward & Reverse Ciphertext-Autokey (L = 1..20)
    #     All 4 alphabet pairs x 3 modes x 2 orders (A(T(PT)) and T(A(PT)))
    # -------------------------------------------------------------------------
    c1_best = 0
    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        c_f = encode_text(ct_str, f_idx)
        p_crib = np.array([t_idx[ch] for ch in CRIB_PT_CHARS], dtype=np.int32)

        # Precompute permuted CT arrays for Order 2: Y = CT[perm] shape (P, 97)
        y_t = c_t[perms]  # (P, 97)
        y_f = c_f[perms]  # (P, 97)
        y_t_crib = y_t[:, CRIB_POS]  # (P, 24)

        for direction in ("fwd", "rev"):
            for L in range(1, 21):
                if direction == "fwd":
                    k_o2 = y_f[:, CRIB_POS - L]  # (P, 24) — valid since min(CRIB_POS)=21 > 20
                else:
                    k_o2 = y_f[:, CRIB_POS + L]  # (P, 24) — valid since max(CRIB_POS)+20=93 < 97

                for mode in MODES:
                    # --- Order 2: CT = T(A(PT)) => PT = A^{-1}(T^{-1}(CT)) ---
                    pt_o2_crib = dec_op(y_t_crib, k_o2, mode)  # (P, 24)
                    m_o2 = np.sum(pt_o2_crib == p_crib[None, :], axis=1)
                    tested += n_perms
                    idx2 = int(np.argmax(m_o2))
                    val2 = int(m_o2[idx2])
                    if val2 > c1_best:
                        c1_best = val2
                    if val2 > best_crib:
                        best_crib = val2
                        best_crib_info = (
                            f"C1_CT_O2({direction},{ap_name},{mode},L={L},perm={perm_names[idx2]})"
                        )
                    if val2 >= 7:
                        # Compute full 97-char plaintext IoC
                        k_full = np.zeros(N, dtype=np.int32)
                        if direction == "fwd":
                            k_full[L:] = y_f[idx2, : N - L]
                        else:
                            k_full[: N - L] = y_f[idx2, L:]
                        pt_full = dec_op(y_t[idx2], k_full, mode)
                        ioc = ioc_from_arr(pt_full)
                        if ioc > best_ioc:
                            best_ioc = ioc
                            best_ioc_info = (
                                f"C1_CT_O2({direction},{ap_name},{mode},L={L},"
                                f"perm={perm_names[idx2]},crib={val2})"
                            )

                    # --- Order 1: CT = A(T(PT)) => PT = T^{-1}(A^{-1}(CT)) ---
                    # Decrypt K4 CT once (with 0 primer on the L edge positions)
                    k_o1 = np.zeros(N, dtype=np.int32)
                    if direction == "fwd":
                        k_o1[L:] = c_f[: N - L]
                    else:
                        k_o1[: N - L] = c_f[L:]
                    x_dec = dec_op(c_t, k_o1, mode)  # (97,)
                    # Apply all permutations at crib positions: x_dec[perms[:, CRIB_POS]]
                    pt_o1_crib = x_dec[perms[:, CRIB_POS]]  # (P, 24)
                    m_o1 = np.sum(pt_o1_crib == p_crib[None, :], axis=1)
                    tested += n_perms
                    idx1 = int(np.argmax(m_o1))
                    val1 = int(m_o1[idx1])
                    if val1 > c1_best:
                        c1_best = val1
                    if val1 > best_crib:
                        best_crib = val1
                        best_crib_info = (
                            f"C1_CT_O1({direction},{ap_name},{mode},L={L},perm={perm_names[idx1]})"
                        )
                    if val1 >= 7:
                        ioc = ioc_from_arr(x_dec)  # permutation preserves IoC
                        if ioc > best_ioc:
                            best_ioc = ioc
                            best_ioc_info = (
                                f"C1_CT_O1({direction},{ap_name},{mode},L={L},"
                                f"perm={perm_names[idx1]},crib={val1})"
                            )

    # -------------------------------------------------------------------------
    # C2. Transposition x Forward & Reverse Plaintext-Autokey (TOP30_KEYWORDS)
    #     All 4 alphabet pairs (STD/STD, KRY/KRY, STD/KRY, KRY/STD) x 3 modes x 2 orders
    # -------------------------------------------------------------------------
    c2_best = 0
    for ap_name, t_alpha, t_idx, f_alpha, f_idx, t2f in ALPHA_PAIRS:
        c_t = encode_text(ct_str, t_idx)
        p_crib = np.array([t_idx[ch] for ch in CRIB_PT_CHARS], dtype=np.int32)
        y_t = c_t[perms]  # (P, 97)

        for direction in ("fwd", "rev"):
            for kw in TOP30_KEYWORDS:
                L = len(kw)
                k_prim = np.array([f_idx[ch] for ch in kw], dtype=np.int32)

                for mode in MODES:
                    # --- Order 1: PT = T^{-1}(A^{-1}(CT)) ---
                    x_dec = np.empty(N, dtype=np.int32)
                    if direction == "fwd":
                        x_dec[:L] = dec_op(c_t[:L], k_prim, mode)
                        for i in range(L, N):
                            x_dec[i] = dec_op(c_t[i], t2f[x_dec[i - L]], mode)
                    else:
                        x_dec[N - L :] = dec_op(c_t[N - L :], k_prim[::-1], mode)
                        for i in range(N - L - 1, -1, -1):
                            x_dec[i] = dec_op(c_t[i], t2f[x_dec[i + L]], mode)
                    m_o1 = np.sum(x_dec[perms[:, CRIB_POS]] == p_crib[None, :], axis=1)
                    tested += n_perms
                    idx1 = int(np.argmax(m_o1))
                    val1 = int(m_o1[idx1])
                    if val1 > c2_best:
                        c2_best = val1
                    if val1 > best_crib:
                        best_crib = val1
                        best_crib_info = (
                            f"C2_PT_O1({direction},{ap_name},{mode},kw={kw},perm={perm_names[idx1]})"
                        )
                    if val1 >= 7:
                        ioc = ioc_from_arr(x_dec)
                        if ioc > best_ioc:
                            best_ioc = ioc
                            best_ioc_info = (
                                f"C2_PT_O1({direction},{ap_name},{mode},kw={kw},"
                                f"perm={perm_names[idx1]},crib={val1})"
                            )

                    # --- Order 2: PT = A^{-1}(T^{-1}(CT)) ---
                    # Vectorized across all n_perms simultaneously!
                    pt_o2 = np.empty((n_perms, N), dtype=np.int32)
                    if direction == "fwd":
                        pt_o2[:, :L] = dec_op(y_t[:, :L], k_prim[None, :], mode)
                        for i in range(L, N):
                            pt_o2[:, i] = dec_op(y_t[:, i], t2f[pt_o2[:, i - L]], mode)
                    else:
                        pt_o2[:, N - L :] = dec_op(y_t[:, N - L :], k_prim[::-1][None, :], mode)
                        for i in range(N - L - 1, -1, -1):
                            pt_o2[:, i] = dec_op(y_t[:, i], t2f[pt_o2[:, i + L]], mode)
                    m_o2 = np.sum(pt_o2[:, CRIB_POS] == p_crib[None, :], axis=1)
                    tested += n_perms
                    idx2 = int(np.argmax(m_o2))
                    val2 = int(m_o2[idx2])
                    if val2 > c2_best:
                        c2_best = val2
                    if val2 > best_crib:
                        best_crib = val2
                        best_crib_info = (
                            f"C2_PT_O2({direction},{ap_name},{mode},kw={kw},perm={perm_names[idx2]})"
                        )
                    if val2 >= 7:
                        ioc = ioc_from_arr(pt_o2[idx2])
                        if ioc > best_ioc:
                            best_ioc = ioc
                            best_ioc_info = (
                                f"C2_PT_O2({direction},{ap_name},{mode},kw={kw},"
                                f"perm={perm_names[idx2]},crib={val2})"
                            )

    if verbose:
        print(f"[Part C] perms={n_perms:,} | tested={tested:,} | C1_CT_best={c1_best}/24 | C2_PT_best={c2_best}/24")
        print(f"         best_crib={best_crib}/24 ({best_crib_info})")
        print(f"         best_ioc={best_ioc:.5f} ({best_ioc_info})")

    return {
        "tested": tested,
        "best_crib": best_crib,
        "best_crib_info": best_crib_info,
        "best_ioc": best_ioc,
        "best_ioc_info": best_ioc_info,
    }


# =============================================================================
# Synthetic Self-Tests (Must recover 24/24 on all 3!)
# =============================================================================

def make_synthetic_plaintext() -> str:
    base = (
        "ITWASTOTALLYINVISIBLE"
        "EASTNORTHEAST"
        "HOWSTHATPOSSIBLETHEYUSEDTHEEA"
        "BERLINCLOCK"
        "RTHSMAGNETICFIELDTHEINF"
    )
    assert len(base) == N
    m, tot = check_cribs(base)
    assert m == 24 and tot == 24
    return base


def encrypt_rev_pt_autokey(pt_str: str, primer: str, ap_idx: int = 0, mode: str = "vig") -> str:
    _, t_alpha, t_idx, _, f_idx, t2f = ALPHA_PAIRS[ap_idx]
    p_t = encode_text(pt_str, t_idx)
    p_f = t2f[p_t]
    L = len(primer)
    k_prim = np.array([f_idx[ch] for ch in primer], dtype=np.int32)
    c_t = np.empty(N, dtype=np.int32)
    for step in range(L):
        i = N - 1 - step
        c_t[i] = enc_op(p_t[i], k_prim[step], mode)
    for i in range(N - L - 1, -1, -1):
        c_t[i] = enc_op(p_t[i], p_f[i + L], mode)
    return decode_text(c_t, t_alpha)


def encrypt_2tap_ct_autokey(
    pt_str: str, a: int, b: int, s: int, ap_idx: int = 3, mode: str = "beau", direction: str = "fwd"
) -> str:
    _, t_alpha, t_idx, _, f_idx, t2f = ALPHA_PAIRS[ap_idx]
    p_t = encode_text(pt_str, t_idx)
    c_t = np.empty(N, dtype=np.int32)
    c_f = np.empty(N, dtype=np.int32)
    if direction == "fwd":
        for i in range(b):
            c_t[i] = enc_op(p_t[i], (3 * i + 7) % 26, mode)
            c_f[i] = t2f[c_t[i]]
        for i in range(b, N):
            k_i = (c_f[i - a] + c_f[i - b] + s) % 26
            c_t[i] = enc_op(p_t[i], k_i, mode)
            c_f[i] = t2f[c_t[i]]
    else:
        for step in range(b):
            i = N - 1 - step
            c_t[i] = enc_op(p_t[i], (3 * step + 7) % 26, mode)
            c_f[i] = t2f[c_t[i]]
        for i in range(N - b - 1, -1, -1):
            k_i = (c_f[i + a] + c_f[i + b] + s) % 26
            c_t[i] = enc_op(p_t[i], k_i, mode)
            c_f[i] = t2f[c_t[i]]
    return decode_text(c_t, t_alpha)


def encrypt_col_rev_ct_autokey(
    pt_str: str, col_order: tuple[int, ...], L: int, ap_idx: int = 1, mode: str = "var"
) -> str:
    """Encrypt with Reverse CT-Autokey (L, ap_idx, mode), then apply columnar transposition."""
    _, t_alpha, t_idx, _, f_idx, t2f = ALPHA_PAIRS[ap_idx]
    p_t = encode_text(pt_str, t_idx)
    c_t = np.empty(N, dtype=np.int32)
    c_f = np.empty(N, dtype=np.int32)
    for step in range(L):
        i = N - 1 - step
        c_t[i] = enc_op(p_t[i], (5 * step + 1) % 26, mode)
        c_f[i] = t2f[c_t[i]]
    for i in range(N - L - 1, -1, -1):
        c_t[i] = enc_op(p_t[i], c_f[i + L], mode)
        c_f[i] = t2f[c_t[i]]
    # Apply columnar encryption (inverse of columnar_decrypt_perm)
    dec_p = columnar_decrypt_perm(N, len(col_order), col_order)
    enc_p = invert_perm(dec_p)
    ct_trans = c_t[enc_p]
    return decode_text(ct_trans, t_alpha)


def run_self_tests(perm_names: list[str], perms: np.ndarray) -> None:
    print("=== Running Synthetic Self-Tests ===")
    pt = make_synthetic_plaintext()

    # Test 1: Reverse Plaintext-Autokey (L=7, KRYPTOS, Cross-Alphabet STD/KRY, Vig)
    ct1 = encrypt_rev_pt_autokey(pt, "KRYPTOS", ap_idx=2, mode="vig")
    res1 = run_part_a(ct1, verbose=False)
    assert res1["best_crib"] == 24, f"Self-test 1 failed: {res1}"
    assert len(res1["a3_exact_24"]) >= 1, f"Self-test 1 arbitrary solver failed: {res1}"
    print(f"  [PASS] Test 1 (Rev PT-Autokey L=7 KRYPTOS STD/KRY Vig): 24/24 ({res1['best_crib_info']})")

    # Test 2: 2-Tap Ciphertext-Autokey (a=2, b=5, s=13, Cross-Alphabet KRY/STD, Beau)
    ct2 = encrypt_2tap_ct_autokey(pt, a=2, b=5, s=13, ap_idx=3, mode="beau", direction="fwd")
    res2 = run_part_b(ct2, verbose=False)
    assert res2["best_crib"] == 24, f"Self-test 2 failed: {res2}"
    print(f"  [PASS] Test 2 (2-Tap CT-Autokey a=2,b=5,s=13 KRY/STD Beau): 24/24 ({res2['best_crib_info']})")

    # Test 3: Columnar w=5 + Reverse Ciphertext-Autokey (L=9, KRY/KRY, Var)
    ct3 = encrypt_col_rev_ct_autokey(pt, col_order=(2, 0, 4, 1, 3), L=9, ap_idx=1, mode="var")
    res3 = run_part_c(ct3, perm_names, perms, verbose=False)
    assert res3["best_crib"] == 24, f"Self-test 3 failed: {res3}"
    print(f"  [PASS] Test 3 (Col w=5 + Rev CT-Autokey L=9 KRY/KRY Var): 24/24 ({res3['best_crib_info']})")
    print("=== All 3 Synthetic Self-Tests PASSED (24/24) ===\n")


# =============================================================================
# Main
# =============================================================================

def main() -> None:
    t0 = time.perf_counter()
    perm_names, perms = build_transposition_bank(N)
    t_bank = time.perf_counter() - t0
    print(f"H94 Generalized Autokey x Transposition | Perm bank: {len(perm_names):,} perms ({t_bank:.2f}s)")

    run_self_tests(perm_names, perms)
    t_st = time.perf_counter() - t0
    print(f"Self-tests completed in {t_st:.2f}s\n")

    print("=== Running H94 on Kryptos K4 ===")
    ta = time.perf_counter()
    res_a = run_part_a(K4_CIPHERTEXT, verbose=True)
    print(f"  (Part A elapsed: {time.perf_counter() - ta:.2f}s)\n")

    tb = time.perf_counter()
    res_b = run_part_b(K4_CIPHERTEXT, verbose=True)
    print(f"  (Part B elapsed: {time.perf_counter() - tb:.2f}s)\n")

    tc = time.perf_counter()
    res_c = run_part_c(K4_CIPHERTEXT, perm_names, perms, verbose=True)
    print(f"  (Part C elapsed: {time.perf_counter() - tc:.2f}s)\n")

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    best_crib_all = max(
        (res_a["best_crib"], res_a["best_crib_info"]),
        (res_b["best_crib"], res_b["best_crib_info"]),
        (res_c["best_crib"], res_c["best_crib_info"]),
        key=lambda x: x[0],
    )
    best_ioc_all = max(
        (res_a["best_ioc"], res_a["best_ioc_info"]),
        (res_b["best_ioc"], res_b["best_ioc_info"]),
        (res_c["best_ioc"], res_c["best_ioc_info"]),
        key=lambda x: x[0],
    )
    elapsed = time.perf_counter() - t0
    status = "promising" if best_crib_all[0] >= 12 or len(res_a["a3_exact_24"]) > 0 or len(res_b["b1_per_24"]) > 0 else "ruled_out"

    print("=== H94 Summary ===")
    print(f"Total tested : {total_tested:,}")
    print(f"Best crib    : {best_crib_all[0]}/24 ({best_crib_all[1]})")
    print(f"Best IoC     : {best_ioc_all[0]:.5f} ({best_ioc_all[1]})")
    print(f"Elapsed      : {elapsed:.2f}s")
    print(f"Status       : {status}")


if __name__ == "__main__":
    main()
