"""Experiment H71: Non-Commutative Mixed-Alphabet Double Polyalphabetic Search.

Tests all 75 x 75 = 5,625 Kryptos/Berlin/Weltzeituhr/K0-K3/CIA/Carter keyword
pairs across three non-commutative two-layer polyalphabetic families:
  A. STD(K1) -> KRYPTOS(K2) and KRYPTOS(K1) -> STD(K2)
     x all 9 mode pairs (Vig/Beau/Var x Vig/Beau/Var)
     + all starting phase offsets (off1, off2) for top pairs and core pairs.
  B. Quagmire3(alpha1, K1) -> Quagmire3(alpha2, K2)
     over all distinct ordered pairs from 8 keyed alphabets:
     {STD, KRYPTOS, PALIMPSEST, ABSCISSA, BERLIN, CLOCK, WELTZEITUHR, HILL}
     (all 9 mode pairs with ind=alpha[0], plus classic Quagmire III ind='A').
  C. Non-Commutative Polyalphabetic + Autokey (both layer orders, both
     STD/KRYPTOS orders, all 6 autokey modes PT/CT x Vig/Beau/Var, all 3 poly modes).

Pure cryptanalysis only; vectorized with NumPy for < 25s runtime.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time
from pathlib import Path

import numpy as np

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4 import (  # noqa: E402
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    autokey_vigenere_decrypt,
    beaufort_decrypt,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
    quagmire3_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)

# ---------------------------------------------------------------------------
# 75 Kryptos / Berlin / Weltzeituhr / K0-K3 / CIA / Carter Keywords
# ---------------------------------------------------------------------------
KEYWORDS: list[str] = [
    # Core K1-K4 & sculpture
    "PALIMPSEST", "ABSCISSA", "KRYPTOS", "BERLIN", "CLOCK",
    "BERLINCLOCK", "EAST", "NORTHEAST", "EASTNORTHEAST", "WELTZEITUHR",
    "ALEXANDERPLATZ", "ERICHJOHN", "URANIA", "MENGENLEHREUHR", "SANBORN",
    "SCHEIDT", "LANGLEY", "HILL", "YAR", "LAYERTWO",
    # K1-K3 & Kryptos themes
    "SHADOW", "LIGHT", "INVISIBLE", "MAGNETIC", "IQLUSION",
    "DESPARATLY", "UNDERGROUND", "UNDERGRUUND", "CARTER", "TUTANKHAMEN",
    "WEBSTER", "COMPASS", "LODESTONE", "POINT", "SECRET",
    "POWER", "ENIGMA", "CIPHER", "MATRIX", "MASKING",
    "DISGUISE",
    # Extended K0-K3, Carter, Berlin, CIA vocabulary (34 more -> total 75)
    "SHADING", "NUANCE", "ILLUSION", "TOTALLY", "IDBYROWS",
    "TRANSMITTED", "SLOWLY", "DESPERATELY", "CHAMBER", "PASSAGE",
    "DEBRIS", "CANDLE", "FLAME", "TREASURE", "PYRAMID",
    "EGYPT", "PHARAOH", "LUCID", "MEMORY", "VIRTUALLY",
    "DIGETAL", "INTERPRETATU", "TISSUE", "POSITION", "SOS",
    "RQ", "CLOCKWORK", "ZEIT", "UHR", "WALL",
    "MAUER", "AGENCY", "COORDINATES", "NORTH",
]

assert len(KEYWORDS) == 75, f"Expected 75 keywords, got {len(KEYWORDS)}"
assert len(set(KEYWORDS)) == 75, "Duplicate keyword found"
assert all(k.isalpha() and k.isupper() for k in KEYWORDS)

CORE_PHASE_KEYWORDS: list[str] = [
    "PALIMPSEST", "ABSCISSA", "KRYPTOS", "BERLIN", "CLOCK", "BERLINCLOCK",
    "EAST", "NORTHEAST", "WELTZEITUHR", "SANBORN", "SCHEIDT", "LAYERTWO",
]

MODES = ("vig", "beau", "var")
AUTO_MODES = ("pt_vig", "pt_beau", "pt_var", "ct_vig", "ct_beau", "ct_var")

N_CT = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_STD_VALS = np.array(
    [ord(CRIB_CHARS[int(p)]) - 65 for p in CRIB_POS], dtype=np.uint8
)
CT_STD = np.array([ord(c) - 65 for c in K4_CIPHERTEXT], dtype=np.uint8)
N_CRIB = len(CRIB_POS)

ALPHABETS: dict[str, str] = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
    "PALIMPSEST": make_keyed_alphabet("PALIMPSEST"),
    "ABSCISSA": make_keyed_alphabet("ABSCISSA"),
    "BERLIN": make_keyed_alphabet("BERLIN"),
    "CLOCK": make_keyed_alphabet("CLOCK"),
    "WELTZEITUHR": make_keyed_alphabet("WELTZEITUHR"),
    "HILL": make_keyed_alphabet("HILL"),
}
ALPHABET_NAMES = list(ALPHABETS.keys())


@dataclass
class Candidate:
    score: int
    part: str
    desc: str
    plaintext: str
    ioc: float = 0.0
    chi2: float = 0.0
    ll: float = 0.0


# ---------------------------------------------------------------------------
# Lookup tables between alphabets (represented via STD 0..25 indices)
# ---------------------------------------------------------------------------
def build_alphabet_tables(alpha: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (std_to_alpha, alpha_to_std) uint8 LUTs of length 26."""
    alpha_to_std = np.array([ord(c) - 65 for c in alpha], dtype=np.uint8)
    std_to_alpha = np.empty(26, dtype=np.uint8)
    std_to_alpha[alpha_to_std] = np.arange(26, dtype=np.uint8)
    return std_to_alpha, alpha_to_std


ALPHA_S2A: dict[str, np.ndarray] = {}
ALPHA_A2S: dict[str, np.ndarray] = {}
for _name, _alpha in ALPHABETS.items():
    ALPHA_S2A[_name], ALPHA_A2S[_name] = build_alphabet_tables(_alpha)


def std_arr_to_str(arr: np.ndarray) -> str:
    return "".join(chr(int(x) + 65) for x in arr)


def poly_decrypt_vec(
    c_idx: np.ndarray, k_idx: np.ndarray, mode: str
) -> np.ndarray:
    """Apply Vig/Beau/Var decryption in alphabet index space (mod 26)."""
    if mode == "vig":
        return (c_idx.astype(np.int16) - k_idx.astype(np.int16)) % 26
    if mode == "beau":
        return (k_idx.astype(np.int16) - c_idx.astype(np.int16)) % 26
    if mode == "var":
        return (c_idx.astype(np.int16) + k_idx.astype(np.int16)) % 26
    raise ValueError(f"Unknown mode: {mode}")


def poly_encrypt_scalar(
    pt: str, key: str, alphabet: str, mode: str, offset: int = 0, ind: int = 0
) -> str:
    """Scalar reference encryption for synthetic roundtrip tests."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    k = [(idx[c] - ind) % 26 for c in key]
    L = len(k)
    out = []
    for i, ch in enumerate(pt):
        p = idx[ch]
        kv = k[(i + offset) % L]
        if mode == "vig":
            c = (p + kv) % 26
        elif mode == "beau":
            c = (kv - p) % 26
        elif mode == "var":
            c = (p - kv) % 26
        else:
            raise ValueError(mode)
        out.append(alphabet[c])
    return "".join(out)


def poly_decrypt_scalar(
    ct: str, key: str, alphabet: str, mode: str, offset: int = 0, ind: int = 0
) -> str:
    """Scalar reference decryption for verification and full-text reconstruction."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    k = [(idx[c] - ind) % 26 for c in key]
    L = len(k)
    out = []
    for i, ch in enumerate(ct):
        c = idx[ch]
        kv = k[(i + offset) % L]
        if mode == "vig":
            p = (c - kv) % 26
        elif mode == "beau":
            p = (kv - c) % 26
        elif mode == "var":
            p = (c + kv) % 26
        else:
            raise ValueError(mode)
        out.append(alphabet[p])
    return "".join(out)


def autokey_encrypt_scalar(
    pt: str, primer: str, alphabet: str, auto_mode: str
) -> str:
    """Scalar reference autokey encryption for synthetic roundtrip tests."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    is_ct = auto_mode.startswith("ct_")
    base_mode = auto_mode[3:]
    kstream = [idx[c] for c in primer]
    out = []
    for i, ch in enumerate(pt):
        p = idx[ch]
        kv = kstream[i]
        if base_mode == "vig":
            c = (p + kv) % 26
        elif base_mode == "beau":
            c = (kv - p) % 26
        elif base_mode == "var":
            c = (p - kv) % 26
        else:
            raise ValueError(auto_mode)
        out.append(alphabet[c])
        kstream.append(c if is_ct else p)
    return "".join(out)


def autokey_decrypt_scalar(
    ct: str, primer: str, alphabet: str, auto_mode: str
) -> str:
    """Scalar reference autokey decryption."""
    idx = {ch: i for i, ch in enumerate(alphabet)}
    is_ct = auto_mode.startswith("ct_")
    base_mode = auto_mode[3:]
    kstream = [idx[c] for c in primer]
    out = []
    for i, ch in enumerate(ct):
        c = idx[ch]
        kv = kstream[i]
        if base_mode == "vig":
            p = (c - kv) % 26
        elif base_mode == "beau":
            p = (kv - c) % 26
        elif base_mode == "var":
            p = (c + kv) % 26
        else:
            raise ValueError(auto_mode)
        out.append(alphabet[p])
        kstream.append(c if is_ct else p)
    return "".join(out)


def make_keystream_matrix(
    alpha_name: str,
    positions: np.ndarray,
    ind_char: str | None = None,
) -> np.ndarray:
    """Build (75, len(positions)) uint8 array of key values in alpha_name space."""
    s2a = ALPHA_S2A[alpha_name]
    ind = int(s2a[ord(ind_char) - 65]) if ind_char is not None else 0
    mat = np.empty((len(KEYWORDS), len(positions)), dtype=np.uint8)
    for ki, kw in enumerate(KEYWORDS):
        k_vals = (s2a[np.array([ord(c) - 65 for c in kw], dtype=np.uint8)].astype(np.int16) - ind) % 26
        mat[ki] = k_vals[positions % len(kw)].astype(np.uint8)
    return mat


def autokey_decrypt_batch(
    m_a: np.ndarray,
    primers_a: np.ndarray,
    auto_mode: str,
) -> np.ndarray:
    """Vectorized autokey decryption over batch of ciphertexts & equal-length primers.

    Args:
        m_a: shape (B_m, N) uint8 in alphabet index space.
        primers_a: shape (B_k, L) uint8 in alphabet index space.
        auto_mode: one of AUTO_MODES.

    Returns:
        p_a: shape (B_m, B_k, N) uint8 in alphabet index space.
    """
    bm, n = m_a.shape
    bk, L = primers_a.shape
    is_ct = auto_mode.startswith("ct_")
    base_mode = auto_mode[3:]

    m_i16 = m_a[:, None, :].astype(np.int16)  # (B_m, 1, N)
    p_out = np.empty((bm, bk, n), dtype=np.int16)

    if is_ct:
        # Non-sequential: key[0:L] = primer, key[L:N] = m[0:N-L]
        if base_mode == "vig":
            p_out[:, :, :L] = (m_i16[:, :, :L] - primers_a[None, :, :]) % 26
            p_out[:, :, L:] = (m_i16[:, :, L:] - m_i16[:, :, : n - L]) % 26
        elif base_mode == "beau":
            p_out[:, :, :L] = (primers_a[None, :, :] - m_i16[:, :, :L]) % 26
            p_out[:, :, L:] = (m_i16[:, :, : n - L] - m_i16[:, :, L:]) % 26
        elif base_mode == "var":
            p_out[:, :, :L] = (m_i16[:, :, :L] + primers_a[None, :, :]) % 26
            p_out[:, :, L:] = (m_i16[:, :, L:] + m_i16[:, :, : n - L]) % 26
        return p_out.astype(np.uint8)

    # Plaintext autokey: exact block recurrence in steps of L (ceil(N/L) steps)
    if base_mode == "vig":
        p_out[:, :, :L] = (m_i16[:, :, :L] - primers_a[None, :, :]) % 26
        for start in range(L, n, L):
            w = min(L, n - start)
            p_out[:, :, start : start + w] = (
                m_i16[:, :, start : start + w]
                - p_out[:, :, start - L : start - L + w]
            ) % 26
    elif base_mode == "beau":
        p_out[:, :, :L] = (primers_a[None, :, :] - m_i16[:, :, :L]) % 26
        for start in range(L, n, L):
            w = min(L, n - start)
            p_out[:, :, start : start + w] = (
                p_out[:, :, start - L : start - L + w]
                - m_i16[:, :, start : start + w]
            ) % 26
    elif base_mode == "var":
        p_out[:, :, :L] = (m_i16[:, :, :L] + primers_a[None, :, :]) % 26
        for start in range(L, n, L):
            w = min(L, n - start)
            p_out[:, :, start : start + w] = (
                m_i16[:, :, start : start + w]
                + p_out[:, :, start - L : start - L + w]
            ) % 26
    return p_out.astype(np.uint8)


# ---------------------------------------------------------------------------
# Synthetic Roundtrip Self-Tests
# ---------------------------------------------------------------------------
def run_self_tests() -> None:
    """Verify all vectorized decryption engines against scalar encryptors and k4.ciphers."""
    rng = np.random.default_rng(42)
    synth_chars = [chr(65 + int(x)) for x in rng.integers(0, 26, size=N_CT)]
    for pos, ch in CRIB_CHARS.items():
        synth_chars[pos] = ch
    synth_pt = "".join(synth_chars)
    assert check_cribs(synth_pt) == (24, 24)

    # 0. Sanity-check k4.ciphers agreement with our scalar helpers
    assert vigenere_decrypt(
        poly_encrypt_scalar(synth_pt, "PALIMPSEST", KRYPTOS_ALPHABET, "vig"),
        "PALIMPSEST",
        KRYPTOS_ALPHABET,
    ) == synth_pt
    assert beaufort_decrypt(
        poly_encrypt_scalar(synth_pt, "ABSCISSA", STD_ALPHABET, "beau"),
        "ABSCISSA",
        STD_ALPHABET,
    ) == synth_pt
    assert variant_beaufort_decrypt(
        poly_encrypt_scalar(synth_pt, "BERLIN", KRYPTOS_ALPHABET, "var"),
        "BERLIN",
        KRYPTOS_ALPHABET,
    ) == synth_pt
    assert quagmire3_decrypt(
        poly_encrypt_scalar(
            synth_pt, "CLOCK", ALPHABETS["WELTZEITUHR"], "vig",
            ind=ALPHABETS["WELTZEITUHR"].index("A"),
        ),
        "CLOCK",
        ALPHABETS["WELTZEITUHR"],
        indicator="A",
    ) == synth_pt
    assert autokey_vigenere_decrypt(
        autokey_encrypt_scalar(synth_pt, "KRYPTOS", KRYPTOS_ALPHABET, "pt_vig"),
        "KRYPTOS",
        KRYPTOS_ALPHABET,
        ciphertext_autokey=False,
    ) == synth_pt
    assert autokey_vigenere_decrypt(
        autokey_encrypt_scalar(synth_pt, "BERLIN", STD_ALPHABET, "ct_vig"),
        "BERLIN",
        STD_ALPHABET,
        ciphertext_autokey=True,
    ) == synth_pt

    # 1. Part A roundtrip: all 9 mode pairs + non-zero offsets
    for a1, a2 in (("STD", "KRYPTOS"), ("KRYPTOS", "STD")):
        for m1 in MODES:
            for m2 in MODES:
                k1, k2 = "PALIMPSEST", "WELTZEITUHR"
                off1, off2 = 3, 5
                # Encrypt inner (a2, m2, k2, off2), then outer (a1, m1, k1, off1)
                mid = poly_encrypt_scalar(synth_pt, k2, ALPHABETS[a2], m2, offset=off2)
                ct = poly_encrypt_scalar(mid, k1, ALPHABETS[a1], m1, offset=off1)
                # Decrypt outer then inner
                rec_mid = poly_decrypt_scalar(ct, k1, ALPHABETS[a1], m1, offset=off1)
                rec_pt = poly_decrypt_scalar(rec_mid, k2, ALPHABETS[a2], m2, offset=off2)
                assert rec_pt == synth_pt, f"Part A scalar failed: {a1}->{a2} {m1}/{m2}"

                # Vectorized crib check
                ct_std = np.array([ord(c) - 65 for c in ct], dtype=np.uint8)
                c1 = ALPHA_S2A[a1][ct_std[CRIB_POS]]
                k1_arr = ALPHA_S2A[a1][np.array([ord(c) - 65 for c in k1], dtype=np.uint8)]
                k2_arr = ALPHA_S2A[a2][np.array([ord(c) - 65 for c in k2], dtype=np.uint8)]
                m1_a1 = poly_decrypt_vec(c1, k1_arr[(CRIB_POS + off1) % len(k1)], m1).astype(np.uint8)
                m1_a2 = ALPHA_S2A[a2][ALPHA_A2S[a1][m1_a1]]
                p_a2 = poly_decrypt_vec(m1_a2, k2_arr[(CRIB_POS + off2) % len(k2)], m2).astype(np.uint8)
                target_a2 = ALPHA_S2A[a2][CRIB_STD_VALS]
                assert int(np.sum(p_a2 == target_a2)) == 24

    # 2. Part B roundtrip: Quagmire3 with ind=0 and ind='A'
    for ind_char in (None, "A"):
        a1, a2 = "BERLIN", "WELTZEITUHR"
        ind1 = ALPHABETS[a1].index(ind_char) if ind_char else 0
        ind2 = ALPHABETS[a2].index(ind_char) if ind_char else 0
        k1, k2 = "ABSCISSA", "SANBORN"
        mid = poly_encrypt_scalar(synth_pt, k2, ALPHABETS[a2], "vig", ind=ind2)
        ct = poly_encrypt_scalar(mid, k1, ALPHABETS[a1], "vig", ind=ind1)
        rec_mid = poly_decrypt_scalar(ct, k1, ALPHABETS[a1], "vig", ind=ind1)
        rec_pt = poly_decrypt_scalar(rec_mid, k2, ALPHABETS[a2], "vig", ind=ind2)
        assert rec_pt == synth_pt, f"Part B failed for ind={ind_char}"

    # 3. Part C1 & C2 roundtrip: all 6 autokey modes x 3 poly modes, vectorized batch check
    for auto_mode in AUTO_MODES:
        for poly_mode in MODES:
            # C2: Encrypt Inner=Autokey(KRYPTOS, "BERLIN"), Outer=Poly(STD, "CLOCK")
            mid = autokey_encrypt_scalar(synth_pt, "BERLIN", KRYPTOS_ALPHABET, auto_mode)
            ct = poly_encrypt_scalar(mid, "CLOCK", STD_ALPHABET, poly_mode)
            # Decrypt Outer=Poly(STD, "CLOCK"), Inner=Autokey(KRYPTOS, "BERLIN")
            m_str = poly_decrypt_scalar(ct, "CLOCK", STD_ALPHABET, poly_mode)
            m_std = np.array([ord(c) - 65 for c in m_str], dtype=np.uint8)
            m_k = ALPHA_S2A["KRYPTOS"][m_std][None, :]  # (1, 97)
            pr_k = ALPHA_S2A["KRYPTOS"][
                np.array([ord(c) - 65 for c in "BERLIN"], dtype=np.uint8)
            ][None, :]  # (1, 6)
            p_batch = autokey_decrypt_batch(m_k, pr_k, auto_mode)  # (1, 1, 97)
            p_std = ALPHA_A2S["KRYPTOS"][p_batch[0, 0]]
            assert std_arr_to_str(p_std) == synth_pt, (
                f"Part C2 batch failed: {poly_mode}/{auto_mode}"
            )

            # C1: Encrypt Inner=Poly(STD, "CLOCK"), Outer=Autokey(KRYPTOS, "BERLIN")
            mid2 = poly_encrypt_scalar(synth_pt, "CLOCK", STD_ALPHABET, poly_mode)
            ct2 = autokey_encrypt_scalar(mid2, "BERLIN", KRYPTOS_ALPHABET, auto_mode)
            rec_m2 = autokey_decrypt_scalar(ct2, "BERLIN", KRYPTOS_ALPHABET, auto_mode)
            rec_p2 = poly_decrypt_scalar(rec_m2, "CLOCK", STD_ALPHABET, poly_mode)
            assert rec_p2 == synth_pt, f"Part C1 scalar failed: {auto_mode}/{poly_mode}"

    print("[SELF-TEST] All synthetic roundtrip tests PASSED (24/24 exact recovery).")


# ---------------------------------------------------------------------------
# Part A: STD <-> KRYPTOS Double Polyalphabetic (ALL Phase Offsets Exhaustive)
# ---------------------------------------------------------------------------
def run_part_a() -> tuple[int, list[Candidate]]:
    """Run Part A: exhaustive all 75x75 pairs x 2 orders x 9 modes x ALL (off1, off2)."""
    tested = 0
    best_candidates: list[Candidate] = []

    # Expand all (keyword_idx, offset) streams: ~570 total streams
    stream_meta: list[tuple[int, int]] = []
    for ki, kw in enumerate(KEYWORDS):
        for off in range(len(kw)):
            stream_meta.append((ki, off))
    n_streams = len(stream_meta)

    ks_streams: dict[str, np.ndarray] = {}
    for aname in ("STD", "KRYPTOS"):
        s2a = ALPHA_S2A[aname]
        mat = np.empty((n_streams, N_CRIB), dtype=np.uint8)
        for si, (ki, off) in enumerate(stream_meta):
            kw = KEYWORDS[ki]
            k_vals = s2a[np.array([ord(c) - 65 for c in kw], dtype=np.uint8)]
            mat[si] = k_vals[(CRIB_POS + off) % len(kw)]
        ks_streams[aname] = mat

    for a1, a2 in (("STD", "KRYPTOS"), ("KRYPTOS", "STD")):
        c1_crib = ALPHA_S2A[a1][CT_STD[CRIB_POS]]  # (24,)
        k1_mat = ks_streams[a1]  # (S, 24)
        k2_mat = ks_streams[a2]  # (S, 24)
        target_a2 = ALPHA_S2A[a2][CRIB_STD_VALS]  # (24,)
        lut_a1_to_a2 = ALPHA_S2A[a2][ALPHA_A2S[a1]]  # (26,)

        for m1 in MODES:
            mid_a1 = poly_decrypt_vec(c1_crib[None, :], k1_mat, m1).astype(np.uint8)
            mid_a2 = lut_a1_to_a2[mid_a1]  # (S, 24)

            for m2 in MODES:
                # Chunk along axis 0 to keep peak memory small (~15 MB)
                chunk = 128
                for s0 in range(0, n_streams, chunk):
                    s1 = min(n_streams, s0 + chunk)
                    p_a2 = poly_decrypt_vec(
                        mid_a2[s0:s1, None, :], k2_mat[None, :, :], m2
                    )
                    scores = np.sum(p_a2 == target_a2[None, None, :], axis=2)
                    tested += scores.size

                    max_s = int(scores.max())
                    if max_s >= 8:
                        hits = np.argwhere(scores >= max(8, max_s))
                        for loc_r, j in hits:
                            sc = int(scores[loc_r, j])
                            i1, o1 = stream_meta[s0 + int(loc_r)]
                            i2, o2 = stream_meta[int(j)]
                            mid_str = poly_decrypt_scalar(
                                K4_CIPHERTEXT, KEYWORDS[i1], ALPHABETS[a1], m1, offset=o1
                            )
                            pt = poly_decrypt_scalar(
                                mid_str, KEYWORDS[i2], ALPHABETS[a2], m2, offset=o2
                            )
                            part_tag = "A0" if (o1 == 0 and o2 == 0) else "A_off"
                            best_candidates.append(
                                Candidate(
                                    score=sc,
                                    part=part_tag,
                                    desc=(
                                        f"{a1}({m1},{KEYWORDS[i1]}+{o1})"
                                        f"->{a2}({m2},{KEYWORDS[i2]}+{o2})"
                                    ),
                                    plaintext=pt,
                                )
                            )

    return tested, best_candidates


# ---------------------------------------------------------------------------
# Part B: Quagmire3(alpha1, K1) -> Quagmire3(alpha2, K2) over 8 Alphabets
# ---------------------------------------------------------------------------
def run_part_b() -> tuple[int, list[Candidate]]:
    """Run Part B over all distinct ordered pairs from the 8 keyed alphabets."""
    tested = 0
    best_candidates: list[Candidate] = []

    ks_ind0 = {
        aname: make_keystream_matrix(aname, CRIB_POS, ind_char=None)
        for aname in ALPHABET_NAMES
    }
    ks_indA = {
        aname: make_keystream_matrix(aname, CRIB_POS, ind_char="A")
        for aname in ALPHABET_NAMES
    }

    # Precompute Layer-1 intermediates for ind=0 (3 modes x 75 keys = 225 per alpha1)
    # stored in STD index space for fast remapping to any alpha2.
    mid_std_ind0: dict[str, np.ndarray] = {}
    for a1 in ALPHABET_NAMES:
        c1_crib = ALPHA_S2A[a1][CT_STD[CRIB_POS]]
        k1_mat = ks_ind0[a1]  # (75, 24)
        a2s = ALPHA_A2S[a1]
        blocks = []
        for m1 in MODES:
            m_a1 = poly_decrypt_vec(c1_crib[None, :], k1_mat, m1).astype(np.uint8)
            blocks.append(a2s[m_a1])
        mid_std_ind0[a1] = np.concatenate(blocks, axis=0)  # (225, 24)

    # Precompute Layer-1 intermediates for ind='A' (vig only, 75 per alpha1)
    mid_std_indA: dict[str, np.ndarray] = {}
    for a1 in ALPHABET_NAMES:
        c1_crib = ALPHA_S2A[a1][CT_STD[CRIB_POS]]
        m_a1 = poly_decrypt_vec(c1_crib[None, :], ks_indA[a1], "vig").astype(np.uint8)
        mid_std_indA[a1] = ALPHA_A2S[a1][m_a1]  # (75, 24)

    n_kw = len(KEYWORDS)

    # --- B1: ind=alpha[0], all 9 mode pairs, 54 distinct pairs (skip STD<->KRYPTOS in A1) ---
    for a1 in ALPHABET_NAMES:
        m1_std = mid_std_ind0[a1]  # (225, 24)
        for a2 in ALPHABET_NAMES:
            if a1 == a2:
                continue
            if (a1, a2) in (("STD", "KRYPTOS"), ("KRYPTOS", "STD")):
                continue  # Already covered in Part A1

            m1_a2 = ALPHA_S2A[a2][m1_std]  # (225, 24)
            k2_mat = ks_ind0[a2]  # (75, 24)
            target_a2 = ALPHA_S2A[a2][CRIB_STD_VALS]

            for m2 in MODES:
                p_a2 = poly_decrypt_vec(
                    m1_a2[:, None, :], k2_mat[None, :, :], m2
                )  # (225, 75, 24)
                scores = np.sum(p_a2 == target_a2[None, None, :], axis=2)  # (225, 75)
                tested += scores.size

                max_s = int(scores.max())
                if max_s >= 8:
                    hits = np.argwhere(scores >= max(8, max_s))
                    for row, i2 in hits:
                        m1_idx, i1 = divmod(int(row), n_kw)
                        m1 = MODES[m1_idx]
                        sc = int(scores[row, i2])
                        mid_str = poly_decrypt_scalar(
                            K4_CIPHERTEXT, KEYWORDS[i1], ALPHABETS[a1], m1
                        )
                        pt = poly_decrypt_scalar(
                            mid_str, KEYWORDS[i2], ALPHABETS[a2], m2
                        )
                        best_candidates.append(
                            Candidate(
                                score=sc,
                                part="B1",
                                desc=f"Q3[{a1}]({m1},{KEYWORDS[i1]})->Q3[{a2}]({m2},{KEYWORDS[i2]})",
                                plaintext=pt,
                            )
                        )

    # --- B2: Classic Quagmire III (ind='A', Vig x Vig) over all 56 distinct pairs ---
    for a1 in ALPHABET_NAMES:
        m1_std = mid_std_indA[a1]  # (75, 24)
        ind1 = ALPHABETS[a1].index("A")
        for a2 in ALPHABET_NAMES:
            if a1 == a2:
                continue
            ind2 = ALPHABETS[a2].index("A")
            m1_a2 = ALPHA_S2A[a2][m1_std]  # (75, 24)
            k2_mat = ks_indA[a2]  # (75, 24)
            target_a2 = ALPHA_S2A[a2][CRIB_STD_VALS]

            p_a2 = poly_decrypt_vec(m1_a2[:, None, :], k2_mat[None, :, :], "vig")
            scores = np.sum(p_a2 == target_a2[None, None, :], axis=2)
            tested += scores.size

            max_s = int(scores.max())
            if max_s >= 8:
                hits = np.argwhere(scores >= max(8, max_s))
                for i1, i2 in hits:
                    sc = int(scores[i1, i2])
                    mid_str = poly_decrypt_scalar(
                        K4_CIPHERTEXT, KEYWORDS[i1], ALPHABETS[a1], "vig", ind=ind1
                    )
                    pt = poly_decrypt_scalar(
                        mid_str, KEYWORDS[i2], ALPHABETS[a2], "vig", ind=ind2
                    )
                    best_candidates.append(
                        Candidate(
                            score=sc,
                            part="B2",
                            desc=f"Q3A[{a1}]({KEYWORDS[i1]})->Q3A[{a2}]({KEYWORDS[i2]})",
                            plaintext=pt,
                        )
                    )

    return tested, best_candidates


# ---------------------------------------------------------------------------
# Part C: Non-Commutative Polyalphabetic + Autokey (Both Layer Orders)
# ---------------------------------------------------------------------------
def run_part_c() -> tuple[int, list[Candidate]]:
    """Run Part C: C1 (Outer=Autokey, Inner=Poly) and C2 (Outer=Poly, Inner=Autokey)."""
    tested = 0
    best_candidates: list[Candidate] = []

    ks_crib = {
        "STD": make_keystream_matrix("STD", CRIB_POS),
        "KRYPTOS": make_keystream_matrix("KRYPTOS", CRIB_POS),
    }
    ks_full = {
        "STD": make_keystream_matrix("STD", np.arange(N_CT, dtype=np.int32)),
        "KRYPTOS": make_keystream_matrix("KRYPTOS", np.arange(N_CT, dtype=np.int32)),
    }

    # Group keyword indices by length for vectorized batch autokey
    len_groups: dict[int, list[int]] = {}
    for idx, kw in enumerate(KEYWORDS):
        len_groups.setdefault(len(kw), []).append(idx)

    # --- C1: Outer decrypt = Autokey(a1, K1), Inner decrypt = Poly(a2, K2) ---
    for a1, a2 in (("STD", "KRYPTOS"), ("KRYPTOS", "STD")):
        c1_full = ALPHA_S2A[a1][CT_STD][None, :]  # (1, 97)
        lut_a1_to_a2 = ALPHA_S2A[a2][ALPHA_A2S[a1]]
        k2_mat = ks_crib[a2]  # (75, 24)
        target_a2 = ALPHA_S2A[a2][CRIB_STD_VALS]

        for am in AUTO_MODES:
            # Decrypt all 75 K1 primers on K4_CIPHERTEXT (fast grouped batch)
            mid_a1_all = np.empty((len(KEYWORDS), N_CRIB), dtype=np.uint8)
            for L, idxs in len_groups.items():
                primers_a1 = np.array(
                    [
                        ALPHA_S2A[a1][
                            np.array([ord(c) - 65 for c in KEYWORDS[i]], dtype=np.uint8)
                        ]
                        for i in idxs
                    ],
                    dtype=np.uint8,
                )  # (B_k, L)
                p_batch = autokey_decrypt_batch(c1_full, primers_a1, am)  # (1, B_k, 97)
                mid_a1_all[idxs] = p_batch[0][:, CRIB_POS]

            mid_a2_all = lut_a1_to_a2[mid_a1_all]  # (75, 24)

            for pm in MODES:
                p_a2 = poly_decrypt_vec(mid_a2_all[:, None, :], k2_mat[None, :, :], pm)
                scores = np.sum(p_a2 == target_a2[None, None, :], axis=2)  # (75, 75)
                tested += scores.size

                max_s = int(scores.max())
                if max_s >= 7:
                    hits = np.argwhere(scores >= max(7, max_s))
                    for i1, i2 in hits:
                        sc = int(scores[i1, i2])
                        mid_str = autokey_decrypt_scalar(
                            K4_CIPHERTEXT, KEYWORDS[i1], ALPHABETS[a1], am
                        )
                        pt = poly_decrypt_scalar(
                            mid_str, KEYWORDS[i2], ALPHABETS[a2], pm
                        )
                        best_candidates.append(
                            Candidate(
                                score=sc,
                                part="C1",
                                desc=f"Auto[{a1}]({am},{KEYWORDS[i1]})->Poly[{a2}]({pm},{KEYWORDS[i2]})",
                                plaintext=pt,
                            )
                        )

    # --- C2: Outer decrypt = Poly(a1, K1), Inner decrypt = Autokey(a2, K2) ---
    # We only need up to max(CRIB_POS)+1 = 74 chars for exact crib evaluation!
    max_crib_len = int(CRIB_POS.max()) + 1  # 74

    for a1, a2 in (("STD", "KRYPTOS"), ("KRYPTOS", "STD")):
        c1_prefix = ALPHA_S2A[a1][CT_STD[:max_crib_len]]  # (74,)
        k1_prefix = ks_full[a1][:, :max_crib_len]  # (75, 74)
        lut_a1_to_a2 = ALPHA_S2A[a2][ALPHA_A2S[a1]]
        target_a2 = ALPHA_S2A[a2][CRIB_STD_VALS]

        # Build all 3 * 75 = 225 intermediate texts in a2 index space: (225, 74)
        mid_blocks = []
        for pm in MODES:
            m_a1 = poly_decrypt_vec(c1_prefix[None, :], k1_prefix, pm).astype(np.uint8)
            mid_blocks.append(lut_a1_to_a2[m_a1])
        mid_a2_225 = np.concatenate(mid_blocks, axis=0)  # (225, 74)

        for am in AUTO_MODES:
            for L, idxs in len_groups.items():
                primers_a2 = np.array(
                    [
                        ALPHA_S2A[a2][
                            np.array([ord(c) - 65 for c in KEYWORDS[i]], dtype=np.uint8)
                        ]
                        for i in idxs
                    ],
                    dtype=np.uint8,
                )  # (B_k, L)
                p_batch = autokey_decrypt_batch(mid_a2_225, primers_a2, am)  # (225, B_k, 74)
                scores = np.sum(
                    p_batch[:, :, CRIB_POS] == target_a2[None, None, :], axis=2
                )  # (225, B_k)
                tested += scores.size

                max_s = int(scores.max())
                if max_s >= 7:
                    hits = np.argwhere(scores >= max(7, max_s))
                    for row, loc_j in hits:
                        pm_idx, i1 = divmod(int(row), len(KEYWORDS))
                        pm = MODES[pm_idx]
                        i2 = idxs[int(loc_j)]
                        sc = int(scores[row, loc_j])
                        mid_str = poly_decrypt_scalar(
                            K4_CIPHERTEXT, KEYWORDS[i1], ALPHABETS[a1], pm
                        )
                        pt = autokey_decrypt_scalar(
                            mid_str, KEYWORDS[i2], ALPHABETS[a2], am
                        )
                        best_candidates.append(
                            Candidate(
                                score=sc,
                                part="C2",
                                desc=f"Poly[{a1}]({pm},{KEYWORDS[i1]})->Auto[{a2}]({am},{KEYWORDS[i2]})",
                                plaintext=pt,
                            )
                        )

    return tested, best_candidates


def enrich_and_dedup(cands: list[Candidate]) -> list[Candidate]:
    """Verify crib scores via k4.check_cribs, compute stats, deduplicate & sort."""
    seen: set[tuple[str, str]] = set()
    out: list[Candidate] = []
    for c in cands:
        key = (c.desc, c.plaintext)
        if key in seen:
            continue
        seen.add(key)
        verified_score, _ = check_cribs(c.plaintext)
        assert verified_score == c.score, (
            f"Score mismatch for {c.desc}: {c.score} vs {verified_score}"
        )
        c.ioc = index_of_coincidence(c.plaintext)
        c.chi2 = chi_squared_english(c.plaintext)
        c.ll = monogram_log_likelihood(c.plaintext)
        out.append(c)
    out.sort(key=lambda x: (-x.score, -x.ioc, x.chi2))
    return out


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Experiment H71: Non-Commutative Mixed-Alphabet Double Polyalphabetic Search")
    print(f"Keywords: {len(KEYWORDS)} ({len(KEYWORDS)**2:,} pairs) | Alphabets: {len(ALPHABETS)}")
    print("=" * 78)

    run_self_tests()

    t_a = time.perf_counter()
    tested_a, cands_a = run_part_a()
    dt_a = time.perf_counter() - t_a
    cands_a = enrich_and_dedup(cands_a)
    best_a = cands_a[0].score if cands_a else 0
    print(f"[Part A] STD<->KRYPTOS + Phase Offsets : tested={tested_a:>10,} | best={best_a:2d}/24 | {dt_a:.2f}s")

    t_b = time.perf_counter()
    tested_b, cands_b = run_part_b()
    dt_b = time.perf_counter() - t_b
    cands_b = enrich_and_dedup(cands_b)
    best_b = cands_b[0].score if cands_b else 0
    print(f"[Part B] Quagmire3 (8x7 alphabets)     : tested={tested_b:>10,} | best={best_b:2d}/24 | {dt_b:.2f}s")

    t_c = time.perf_counter()
    tested_c, cands_c = run_part_c()
    dt_c = time.perf_counter() - t_c
    cands_c = enrich_and_dedup(cands_c)
    best_c = cands_c[0].score if cands_c else 0
    print(f"[Part C] Poly + Autokey (both orders)  : tested={tested_c:>10,} | best={best_c:2d}/24 | {dt_c:.2f}s")

    total_tested = tested_a + tested_b + tested_c
    all_cands = enrich_and_dedup(cands_a + cands_b + cands_c)
    dt_total = time.perf_counter() - t0

    print("-" * 78)
    print(f"TOTAL TESTED: {total_tested:,} configs in {dt_total:.2f}s")
    if all_cands:
        top = all_cands[0]
        max_ioc = max(c.ioc for c in all_cands[:50])
        print(
            f"OVERALL BEST: crib_best={top.score}/24 | top_ioc={top.ioc:.4f} "
            f"| max_ioc(top50)={max_ioc:.4f}"
        )
        print("\nTop 15 Candidates:")
        for rank, c in enumerate(all_cands[:15], 1):
            print(
                f"  {rank:2d}. [{c.part}] {c.score:2d}/24 | IoC={c.ioc:.4f} | "
                f"chi2={c.chi2:6.1f} | {c.desc}"
            )
            print(f"      PT: {c.plaintext}")
    else:
        print("No candidates reached reporting threshold.")
    print("=" * 78)


if __name__ == "__main__":
    main()
