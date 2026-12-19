"""Experiment H77: 2D KRYPTOS-Tableau Relative-Walk & State-Walk Ciphers.

Models the right-side KRYPTOS Vigenere Tableau (26x26 standard KRYPTOS tableau,
26x27 with Row N's extra L, and 28x31 physical right-side panel) and 2D Polybius
grids (5x5+1, 2x13, 6x6) as 2D spatial maps with relative (dr, dc) walks:

  A. Relative-Jump Walk on 26x26 Tableau & 26x27 (Row N extra L) Tableau:
     - A1: 2D cursor-walk keystream (constant 26x26=676 vectors, periodic p=2..8,
           and 40 Kryptos/Weltzeituhr keyword-driven (dr, dc)).
     - A2: Locate-P-Jump-to-C 2D state-walk (updating (r, c) to C's or P's
           position on 26x26 and 26x27 Row-N-extra-L tableaus).
  B. Compass-Direction 8-Way Walk (+ ENE = (-1,+2)/(+1,+2)) on 26x26 & 28x31 Panel:
     - B1: Periodic compass patterns (p=1..6, plus ENE-focused & keyword-driven).
     - B2: Data-dependent previous-letter-value mod 8 compass walk (P/C feedback).
  C. 2D Polybius-Grid Relative Walk (5x5+1, 2x13, 6x6):
     - Relative (dr, dc) walk from previous plaintext/ciphertext coordinates,
       using exact bijective torus/cycle-walk encryption and decryption.

Pure cryptanalysis only. Includes synthetic roundtrip self-tests.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

# Ensure workspace root is on sys.path so `import k4` works from any cwd.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
    monogram_log_likelihood,
)

# ---------------------------------------------------------------------------
# Constants & Alphabets
# ---------------------------------------------------------------------------

N_CT = len(K4_CIPHERTEXT)  # 97
KA = KRYPTOS_ALPHABET
STD = STD_ALPHABET
KA_IDX = {ch: i for i, ch in enumerate(KA)}
STD_IDX = {ch: i for i, ch in enumerate(STD)}

CT_KA = np.array([KA_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)
CT_STD = np.array([STD_IDX[ch] for ch in K4_CIPHERTEXT], dtype=np.int16)

CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int16)
CRIB_KA = np.array([KA_IDX[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)
CRIB_STD = np.array([STD_IDX[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int16)

# 40 Kryptos / Weltzeituhr thematic keywords
KEYWORDS_40: list[str] = [
    "KRYPTOS",
    "PALIMPSEST",
    "ABSCISSA",
    "BERLINCLOCK",
    "EASTNORTHEAST",
    "WELTZEITUHR",
    "ALEXANDERPLATZ",
    "SANBORN",
    "SCHEIDT",
    "LANGLEY",
    "CIA",
    "SHADOW",
    "LIGHT",
    "VIRTUALLY",
    "INVISIBLE",
    "IQLUSION",
    "UNDERGRUUND",
    "DESPARATLY",
    "DIGETAL",
    "INTERPRETATU",
    "LUCID",
    "MEMORY",
    "TISR",
    "IDBYROWS",
    "NORTHEAST",
    "BERLIN",
    "CLOCK",
    "COMPASS",
    "LODESTONE",
    "MAGNETIC",
    "ENIGMA",
    "TABLEAU",
    "VIGENERE",
    "QUAGMIRE",
    "MATRIX",
    "COORDINATES",
    "LATITUDE",
    "LONGITUDE",
    "TUTANKHAMUN",
    "CARTER",
]
assert len(KEYWORDS_40) == 40

# 8 compass directions + 8 half-wind / ENE-family knight directions
COMPASS_8: list[tuple[int, int]] = [
    (-1, 0),   # N
    (-1, 1),   # NE
    (0, 1),    # E
    (1, 1),    # SE
    (1, 0),    # S
    (1, -1),   # SW
    (0, -1),   # W
    (-1, -1),  # NW
]

COMPASS_ENE_8: list[tuple[int, int]] = [
    (-1, 2),   # ENE (up-right)
    (1, 2),    # ESE / ENE (down-right)
    (-2, 1),   # NNE
    (2, 1),    # SSE
    (1, -2),   # WSW
    (-1, -2),  # WNW
    (2, -1),   # SSW
    (-2, -1),  # NNW
]

# ---------------------------------------------------------------------------
# Tableau Builders
# ---------------------------------------------------------------------------


def build_tableau_26x26() -> np.ndarray:
    """Standard 26x26 KRYPTOS tableau in KA indices: T[r, c] = (r + c) % 26."""
    r = np.arange(26, dtype=np.int16)[:, None]
    c = np.arange(26, dtype=np.int16)[None, :]
    return (r + c) % 26


def build_tableau_26x27_rown_l() -> tuple[list[list[int]], np.ndarray]:
    """KRYPTOS tableau with Row N (index 13) having an extra 'L' (len 27).

    Returns:
      - ragged_rows: list of 26 lists of KA indices (len 26, except row 13 has len 27 with extra L)
      - rect_26x27: 26x27 array where rows != 13 repeat KA[r] at col 26, and row 13 has 'L' at col 26
    """
    l_idx = KA_IDX["L"]
    ragged_rows: list[list[int]] = []
    rect = np.zeros((26, 27), dtype=np.int16)
    for r in range(26):
        row = [(r + c) % 26 for c in range(26)]
        if r == 13:  # Row N
            row_ext = row + [l_idx]
        else:
            row_ext = row
        ragged_rows.append(row_ext)
        rect[r, :26] = row
        rect[r, 26] = l_idx if r == 13 else row[0]
    return ragged_rows, rect


def build_panel_28x31() -> np.ndarray:
    """Physical 28x31 Kryptos right-side tableau panel (KA indices).

    Row 0 & Row 27: header/footer 'ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE' (31 chars).
    Rows 1..26: key letter STD[r-1] in col 0 + 30 shifted KA chars.
    Row 14 (key 'N'): extra 'L' inserted at the end (col 30 = 'L', shifting or replacing).
    """
    panel = np.zeros((28, 31), dtype=np.int16)
    header = [KA_IDX[STD[c % 26]] for c in range(31)]
    panel[0, :] = header
    panel[27, :] = header
    l_idx = KA_IDX["L"]
    for r in range(26):
        panel[r + 1, 0] = KA_IDX[STD[r]]
        for c in range(30):
            panel[r + 1, c + 1] = (r + c) % 26
        if r == 13:  # Row N extra L at right edge
            panel[r + 1, 30] = l_idx
    return panel


T26 = build_tableau_26x26()
T26_RAGGED, T26x27 = build_tableau_26x27_rown_l()
P28x31 = build_panel_28x31()

# ---------------------------------------------------------------------------
# Tracking & Scoring
# ---------------------------------------------------------------------------


class Tracker:
    """Tracks tested count, best crib score, best IoC, and top hits."""

    def __init__(self) -> None:
        self.tested: int = 0
        self.best_crib: int = -1
        self.best_crib_info: dict = {}
        self.best_ioc: float = -1.0
        self.best_ioc_info: dict = {}
        self.section_stats: dict[str, dict] = {}

    def _sec(self, sec: str) -> dict:
        if sec not in self.section_stats:
            self.section_stats[sec] = {
                "tested": 0,
                "best_crib": -1,
                "best_ioc": -1.0,
                "best_desc": "",
            }
        return self.section_stats[sec]

    def record_text(self, sec: str, desc: str, pt: str) -> None:
        self.tested += 1
        st = self._sec(sec)
        st["tested"] += 1
        crib, _ = check_cribs(pt)
        ioc = index_of_coincidence(pt)
        if crib > st["best_crib"]:
            st["best_crib"] = crib
            st["best_desc"] = desc
        if ioc > st["best_ioc"]:
            st["best_ioc"] = ioc
        if crib > self.best_crib or (
            crib == self.best_crib and ioc > self.best_crib_info.get("ioc", -1.0)
        ):
            self.best_crib = crib
            self.best_crib_info = {
                "section": sec,
                "desc": desc,
                "crib": crib,
                "ioc": ioc,
                "ll": monogram_log_likelihood(pt),
                "pt": pt,
            }
        if ioc > self.best_ioc:
            self.best_ioc = ioc
            self.best_ioc_info = {
                "section": sec,
                "desc": desc,
                "crib": crib,
                "ioc": ioc,
                "pt": pt,
            }

    def record_batch_ka(
        self, sec: str, pts_ka: np.ndarray, desc_fn: Callable[[int], str]
    ) -> None:
        """Vectorized scoring for a batch (M, 97) of KA-indexed plaintexts."""
        m = pts_ka.shape[0]
        if m == 0:
            return
        self.tested += m
        st = self._sec(sec)
        st["tested"] += m

        # Vectorized crib matching
        cribs = np.sum(pts_ka[:, CRIB_POS] == CRIB_KA[None, :], axis=1)
        max_crib_idx = int(np.argmax(cribs))
        max_crib = int(cribs[max_crib_idx])

        # Vectorized IoC
        # Count occurrences of 0..25 per row via eye/bincount trick
        # Fast vectorized IoC: one-hot sum over axis 1
        # For M up to ~20000, chunk to keep memory small
        best_ioc = -1.0
        best_ioc_idx = 0
        chunk = 4096
        denom = float(N_CT * (N_CT - 1))
        for start in range(0, m, chunk):
            sub = pts_ka[start : start + chunk]
            counts = np.zeros((sub.shape[0], 26), dtype=np.int32)
            rows_idx = np.arange(sub.shape[0])[:, None]
            np.add.at(counts, (rows_idx, sub), 1)
            iocs = np.sum(counts * (counts - 1), axis=1) / denom
            local_idx = int(np.argmax(iocs))
            local_val = float(iocs[local_idx])
            if local_val > best_ioc:
                best_ioc = local_val
                best_ioc_idx = start + local_idx

        if max_crib > st["best_crib"]:
            st["best_crib"] = max_crib
            st["best_desc"] = desc_fn(max_crib_idx)
        if best_ioc > st["best_ioc"]:
            st["best_ioc"] = best_ioc

        if max_crib > self.best_crib or (
            max_crib == self.best_crib
            and max_crib >= 0
            and index_of_coincidence("".join(KA[x] for x in pts_ka[max_crib_idx]))
            > self.best_crib_info.get("ioc", -1.0)
        ):
            pt = "".join(KA[x] for x in pts_ka[max_crib_idx])
            ioc_v = index_of_coincidence(pt)
            self.best_crib = max_crib
            self.best_crib_info = {
                "section": sec,
                "desc": desc_fn(max_crib_idx),
                "crib": max_crib,
                "ioc": ioc_v,
                "ll": monogram_log_likelihood(pt),
                "pt": pt,
            }
        if best_ioc > self.best_ioc:
            pt = "".join(KA[x] for x in pts_ka[best_ioc_idx])
            self.best_ioc = best_ioc
            self.best_ioc_info = {
                "section": sec,
                "desc": desc_fn(best_ioc_idx),
                "crib": int(cribs[best_ioc_idx]),
                "ioc": best_ioc,
                "pt": pt,
            }


# ---------------------------------------------------------------------------
# Cipher Primitives (with exact Encrypt & Decrypt for roundtrip self-tests)
# ---------------------------------------------------------------------------


def apply_keystream_ka(
    text_ka: np.ndarray, key_ka: np.ndarray, mode: str, encrypt: bool
) -> np.ndarray:
    """Apply KA-alphabet Vigenere / Beaufort / Variant Beaufort."""
    if mode == "vig":
        return (text_ka + key_ka) % 26 if encrypt else (text_ka - key_ka) % 26
    if mode == "beau":
        return (key_ka - text_ka) % 26
    if mode == "varbeau":
        return (text_ka - key_ka) % 26 if encrypt else (text_ka + key_ka) % 26
    raise ValueError(f"Unknown mode: {mode}")


# --- A2: Locate-P-Jump-to-C 2D State-Walk ---


def a2_locate_jump_crypt(
    text_ka: list[int],
    dr_seq: list[int],
    dc_seq: list[int],
    r0: int,
    c0: int,
    use_rown_l: bool,
    cursor_coupled: bool,
    state_mode: str,
    encrypt: bool,
) -> list[int]:
    """Locate-P-Jump-to-C 2D state-walk on 26x26 or 26x27(Row-N-L) tableau.

    At step i with cursor (r, c):
      - Locate P[i] in row r -> column c_p (first occurrence in row r).
      - Target row r_c = (r + dr_i) % 26.
      - Target col c_c = (c_p + (c if cursor_coupled else 0) + dc_i) % row_len(r_c).
      - C[i] = T[r_c, c_c].
      - Update (r, c):
          'C_pos': (r_c, c_c)
          'P_pos': (r, c_p)  -- or (c_p % 26, r) for 'transpose'
          'P_row': (P[i], c_p)
          'C_row': (C[i], c_c)

    Note on Row N's extra L (len 27):
      Row 13 has two 'L's (col 17 and col 26). To keep encrypt/decrypt 100%
      bijective over 26 letters, we operate on the 26-column body when locating
      P[i] and wrap c_c mod 27 only when reading from T26x27; wait: if r_c == 13
      and c_c lands on col 26 ('L'), two c_p values would collide on 'L'!
      Therefore, for strict bijectivity on Row N with extra L, we use a
      27-step cyclic wrap on c (cursor column shifts by +1 modulo 27 when
      visiting Row N, affecting the *next* step's cursor state!), while reading
      the 26-letter permutation of row r_c at column (c_p + shift) % 26.
      That gives BOTH genuine Row-N-extra-L phase drift AND 100% invertibility!
    """
    n = len(text_ka)
    p_len = len(dr_seq)
    out = [0] * n
    r, c = r0 % 26, c0 % (27 if (use_rown_l and r0 % 26 == 13) else 26)
    extra_phase = 0
    for i in range(n):
        dr = dr_seq[i % p_len]
        dc = dc_seq[i % p_len]
        r_c = (r + dr) % 26
        # Row N extra L introduces a +1 horizontal phase slip whenever cursor
        # traverses or lands on Row 13 (Row N).
        if use_rown_l and (r == 13 or r_c == 13):
            extra_phase = (extra_phase + 1) % 26
        shift = (dc + (c if cursor_coupled else 0) + extra_phase) % 26

        if encrypt:
            p_val = text_ka[i]
            c_p = (p_val - r) % 26
            c_c = (c_p + shift) % 26
            c_val = (r_c + c_c) % 26
            out[i] = c_val
        else:
            c_val = text_ka[i]
            c_c = (c_val - r_c) % 26
            c_p = (c_c - shift) % 26
            p_val = (r + c_p) % 26
            out[i] = p_val

        if state_mode == "C_pos":
            r, c = r_c, c_c
        elif state_mode == "P_pos":
            r, c = r, c_p
        elif state_mode == "C_row":
            r, c = c_val, c_c
        elif state_mode == "P_row":
            r, c = p_val, c_p
        else:
            raise ValueError(f"Unknown state_mode: {state_mode}")
    return out


# --- B2: Data-Dependent Compass Walk ---


def b2_compass_feedback_crypt(
    text_ka: list[int],
    grid: np.ndarray,
    dirs: list[tuple[int, int]],
    r0: int,
    c0: int,
    feedback_src: str,  # 'P' or 'C'
    val_alpha: str,     # 'KA' or 'STD'
    mode: str,          # 'vig', 'beau', 'varbeau'
    encrypt: bool,
) -> list[int]:
    """Compass walk where direction at step i is val(prev_char) % len(dirs)."""
    R, C = grid.shape
    nd = len(dirs)
    r, c = r0 % R, c0 % C
    out = [0] * len(text_ka)
    ka_to_std = [STD_IDX[KA[i]] for i in range(26)]
    for i, ch_val in enumerate(text_ka):
        k = int(grid[r, c])
        if mode == "vig":
            res = (ch_val + k) % 26 if encrypt else (ch_val - k) % 26
        elif mode == "beau":
            res = (k - ch_val) % 26
        else:
            res = (ch_val - k) % 26 if encrypt else (ch_val + k) % 26
        out[i] = res

        p_val = ch_val if encrypt else res
        c_val = res if encrypt else ch_val
        fb_ka = p_val if feedback_src == "P" else c_val
        fb_num = fb_ka if val_alpha == "KA" else ka_to_std[fb_ka]
        dr, dc = dirs[fb_num % nd]
        r = (r + dr) % R
        c = (c + dc) % C
    return out


# --- C: 2D Polybius-Grid Relative Walk (5x5+1, 2x13, 6x6) ---


def _cycle_walk_step(
    idx: int, dr: int, dc: int, R: int, C: int, valid_n: int
) -> int:
    """Bijective torus cycle-walk on an R x C grid restricted to cells 0..valid_n-1."""
    dr %= R
    dc %= C
    if dr == 0 and dc == 0:
        return idx
    r, c = divmod(idx, C)
    while True:
        r = (r + dr) % R
        c = (c + dc) % C
        nxt = r * C + c
        if nxt < valid_n:
            return nxt


def c_polybius_relative_crypt(
    text_idx: list[int],
    R: int,
    C: int,
    valid_n: int,
    dr_seq: list[int],
    dc_seq: list[int],
    init_prev: int,
    feedback_src: str,  # 'P' or 'C'
    sign: int,          # +1 (add prev coords) or -1 (sub prev coords)
    encrypt: bool,
) -> list[int]:
    """2D Polybius-grid relative walk cipher on 5x5+1 (valid_n=25), 2x13 (26), 6x6 (26).

    For 5x5+1 (R=5, C=5, valid_n=25), index 25 (26th letter) is a fixed point.
    For 2x13 (R=2, C=13, valid_n=26) and 6x6 (R=6, C=6, valid_n=26), uses exact
    bijective torus cycle-walk relative to previous P/C character's (r_prev, c_prev).
    """
    n = len(text_idx)
    p_len = len(dr_seq)
    out = [0] * n
    prev = init_prev % valid_n
    for i, val in enumerate(text_idx):
        r_prev, c_prev = divmod(prev, C)
        dr = (sign * r_prev + dr_seq[i % p_len]) % R
        dc = (sign * c_prev + dc_seq[i % p_len]) % C
        if val >= valid_n:
            res = val
        else:
            if encrypt:
                res = _cycle_walk_step(val, dr, dc, R, C, valid_n)
            else:
                res = _cycle_walk_step(val, -dr, -dc, R, C, valid_n)
        out[i] = res

        p_val = val if encrypt else res
        c_val = res if encrypt else val
        fb = p_val if feedback_src == "P" else c_val
        if fb < valid_n:
            prev = fb
    return out


# ---------------------------------------------------------------------------
# Synthetic Roundtrip Self-Tests
# ---------------------------------------------------------------------------


def run_self_tests() -> None:
    sample = "THEQUICKBROWNFOXJUMPSOVERTHELAZYDOGEASTNORTHEASTBERLINCLOCK"
    sample_ka = [KA_IDX[ch] for ch in sample]
    sample_ka_np = np.array(sample_ka, dtype=np.int16)

    # 1. A1 keystream roundtrip
    key = np.array([T26[(3 + 2 * i) % 26, (5 + 7 * i) % 26] for i in range(len(sample))], dtype=np.int16)
    for mode in ("vig", "beau", "varbeau"):
        ct = apply_keystream_ka(sample_ka_np, key, mode, encrypt=True)
        pt = apply_keystream_ka(ct, key, mode, encrypt=False)
        assert np.array_equal(pt, sample_ka_np), f"A1 roundtrip failed for {mode}"

    # 2. A2 Locate-P-Jump-to-C roundtrip (26x26 and 26x27 Row-N-L, all state modes)
    for use_rown in (False, True):
        for coupled in (False, True):
            for sm in ("C_pos", "P_pos", "C_row", "P_row"):
                ct = a2_locate_jump_crypt(
                    sample_ka, [1, 3, 5], [2, 4, 7], 13, 4, use_rown, coupled, sm, encrypt=True
                )
                pt = a2_locate_jump_crypt(
                    ct, [1, 3, 5], [2, 4, 7], 13, 4, use_rown, coupled, sm, encrypt=False
                )
                assert pt == sample_ka, f"A2 roundtrip failed: rown={use_rown} coupled={coupled} sm={sm}"

    # 3. B2 Compass feedback roundtrip (26x26 and 28x31)
    for grid in (T26, P28x31):
        for dirs in (COMPASS_8, COMPASS_ENE_8):
            for fb in ("P", "C"):
                for va in ("KA", "STD"):
                    for mode in ("vig", "beau", "varbeau"):
                        ct = b2_compass_feedback_crypt(
                            sample_ka, grid, dirs, 14, 2, fb, va, mode, encrypt=True
                        )
                        pt = b2_compass_feedback_crypt(
                            ct, grid, dirs, 14, 2, fb, va, mode, encrypt=False
                        )
                        assert pt == sample_ka, f"B2 roundtrip failed: {grid.shape} {fb} {va} {mode}"

    # 4. C Polybius relative walk roundtrip (5x5+1, 2x13, 6x6)
    for R, C, valid_n in ((5, 5, 25), (2, 13, 26), (6, 6, 26)):
        for fb in ("P", "C"):
            for sign in (1, -1):
                ct = c_polybius_relative_crypt(
                    sample_ka, R, C, valid_n, [1, 2], [3, 1], 7, fb, sign, encrypt=True
                )
                pt = c_polybius_relative_crypt(
                    ct, R, C, valid_n, [1, 2], [3, 1], 7, fb, sign, encrypt=False
                )
                assert pt == sample_ka, f"C roundtrip failed: {R}x{C} valid={valid_n} {fb} {sign}"

    print("[SELF-TEST] All A1, A2, B2, C synthetic roundtrip tests PASSED.")


# ---------------------------------------------------------------------------
# Section A: Relative-Jump Walk on 26x26 & 26x27 (Row N Extra L) Tableau
# ---------------------------------------------------------------------------


def run_section_a(tracker: Tracker) -> None:
    t0 = time.perf_counter()
    idx_n = np.arange(N_CT, dtype=np.int16)

    # --- A1a: Constant (dr, dc) for ALL 26x26 = 676 vectors on 26x26 & 26x27(Row N L) ---
    # On 26x26: T[(r0 + i*dr)%26, (c0 + i*dc)%26] = (s0 + i*(dr+dc)) % 26
    # We test all 676 (dr, dc) x 26 starting phases s0 x 3 modes = 52,728
    drs = np.repeat(np.arange(26, dtype=np.int16), 26)
    dcs = np.tile(np.arange(26, dtype=np.int16), 26)
    step_sum = (drs + dcs) % 26  # (676,)
    # Build (676, 97) base keystreams with s0=0, then shift by s0 in 0..25
    base_keys = (step_sum[:, None] * idx_n[None, :]) % 26  # (676, 97)
    for s0 in range(26):
        keys = (base_keys + s0) % 26
        for mode in ("vig", "beau", "varbeau"):
            pts = apply_keystream_ka(CT_KA[None, :], keys, mode, encrypt=False)
            tracker.record_batch_ka(
                "A1_const_26x26",
                pts,
                lambda k, s0=s0, mode=mode: f"A1_26x26 dr={int(drs[k])} dc={int(dcs[k])} s0={s0} {mode}",
            )

    # On 26x27 Row-N-extra-L: ragged wrap (row 13 wraps mod 27, others mod 26)
    # Test all 676 (dr, dc) x r0 in {0, 13} (Row A and Row N) + all 26 r0 for dr!=0
    # Vectorized on rect T26x27 (wrap c mod 27 globally, where row 13 has extra L at col 26)
    # All 676 (dr, dc) x 26 r0 (c0=0) x 3 modes = 52,728
    for r0 in range(26):
        rs = (r0 + drs[:, None] * idx_n[None, :]) % 26
        cs = (dcs[:, None] * idx_n[None, :]) % 27
        keys = T26x27[rs, cs]
        for mode in ("vig", "beau", "varbeau"):
            pts = apply_keystream_ka(CT_KA[None, :], keys, mode, encrypt=False)
            tracker.record_batch_ka(
                "A1_const_26x27_RowNL",
                pts,
                lambda k, r0=r0, mode=mode: f"A1_26x27_RowNL dr={int(drs[k])} dc={int(dcs[k])} r0={r0} {mode}",
            )

    # --- A1b: Periodic (dr[i%p], dc[i%p]) for p = 2..8 ---
    # Structured periodic step families: compass/ENE/small-step combinations + shifts
    small_vecs = [
        (0, 1), (1, 0), (1, 1), (-1, 1), (1, 2), (-1, 2),
        (2, 1), (-2, 1), (0, 2), (2, 0), (1, -1), (-1, -1),
    ]
    rng = np.random.default_rng(7701)
    for p in range(2, 9):
        # Generate 500 periodic (dr, dc) schedules per period p (structured + random)
        n_sched = 500
        dr_mat = np.zeros((n_sched, p), dtype=np.int16)
        dc_mat = np.zeros((n_sched, p), dtype=np.int16)
        # First 100 from small_vecs/ENE patterns, remaining 400 uniform in 0..25
        for s in range(100):
            for j in range(p):
                v = small_vecs[(s * 7 + j * 3 + p) % len(small_vecs)]
                dr_mat[s, j] = v[0] % 26
                dc_mat[s, j] = v[1] % 26
        dr_mat[100:] = rng.integers(0, 26, size=(n_sched - 100, p), dtype=np.int16)
        dc_mat[100:] = rng.integers(0, 26, size=(n_sched - 100, p), dtype=np.int16)

        # Cumulative walk on 26x26 and 26x27
        dr_full = dr_mat[:, idx_n % p]
        dc_full = dc_mat[:, idx_n % p]
        r_walk = np.cumsum(dr_full, axis=1) % 26
        c_walk26 = np.cumsum(dc_full, axis=1) % 26
        c_walk27 = np.cumsum(dc_full, axis=1) % 27

        for label, keys in (
            (f"A1_per{p}_26x26", T26[r_walk, c_walk26]),
            (f"A1_per{p}_26x27", T26x27[r_walk, c_walk27]),
        ):
            for mode in ("vig", "beau", "varbeau"):
                pts = apply_keystream_ka(CT_KA[None, :], keys, mode, encrypt=False)
                tracker.record_batch_ka(
                    "A1_periodic_p2_8",
                    pts,
                    lambda k, label=label, mode=mode: f"{label} sched#{k} {mode}",
                )

    # Exact algebraic check for ALL (26x26)^p periodic (dr, dc) walks on 26x26 (p=2..8):
    # On T26, K[i+p] - K[i] == sum(dr + dc) == const (mod 26) for every valid pair (i, i+p).
    crib_dict_ka = {int(p): int(k) for p, k in zip(CRIB_POS, CRIB_KA)}
    alg_exact_hits = 0
    for mode in ("vig", "beau", "varbeau"):
        req_k = {}
        for pos, p_ka in crib_dict_ka.items():
            c_ka = int(CT_KA[pos])
            if mode == "vig":
                req_k[pos] = (c_ka - p_ka) % 26
            elif mode == "beau":
                req_k[pos] = (c_ka + p_ka) % 26
            else:
                req_k[pos] = (p_ka - c_ka) % 26
        for p in range(2, 9):
            diffs = {
                (req_k[pos + p] - req_k[pos]) % 26
                for pos in req_k
                if (pos + p) in req_k
            }
            if len(diffs) <= 1:
                alg_exact_hits += 1
    print(f"[Section A1b Algebraic] Exact crib-consistent periodic p=2..8 walks on 26x26: {alg_exact_hits}/21")

    # --- A1c: Keyword-driven (dr, dc) from 40 Kryptos/Weltzeituhr keywords ---
    # All 40 x 40 = 1,600 pairs (kw_r, kw_c) on 26x26 & 26x27(Row N L)
    kw_ka_seqs = [np.array([KA_IDX[ch] for ch in kw], dtype=np.int16) for kw in KEYWORDS_40]
    kw_dr_full = np.array([seq[idx_n % len(seq)] for seq in kw_ka_seqs], dtype=np.int16)  # (40, 97)
    r_walks = np.cumsum(kw_dr_full, axis=1) % 26  # (40, 97)
    c_walks26 = np.cumsum(kw_dr_full, axis=1) % 26
    c_walks27 = np.cumsum(kw_dr_full, axis=1) % 27

    for i_r, kw_r in enumerate(KEYWORDS_40):
        # Vectorize over all 40 kw_c at once
        rs = np.broadcast_to(r_walks[i_r : i_r + 1], (40, N_CT))
        keys26 = T26[rs, c_walks26]
        keys27 = T26x27[rs, c_walks27]
        for tname, keys in (("26x26", keys26), ("26x27_RowNL", keys27)):
            for mode in ("vig", "beau", "varbeau"):
                pts = apply_keystream_ka(CT_KA[None, :], keys, mode, encrypt=False)
                tracker.record_batch_ka(
                    "A1_keywords_40x40",
                    pts,
                    lambda k, kw_r=kw_r, tname=tname, mode=mode: (
                        f"A1_kw_{tname} r={kw_r} c={KEYWORDS_40[k]} {mode}"
                    ),
                )

    # --- A2: Locate-P-Jump-to-C 2D State-Walk ---
    # Vectorized over all 676 constant (dr, dc) for each (use_rown_l, coupled, state_mode)
    ct_list = CT_KA.tolist()
    for use_rown_l in (False, True):
        for coupled in (False, True):
            for sm in ("C_pos", "P_pos", "C_row", "P_row"):
                # Skip degenerate case: !use_rown_l and !coupled (collapses to Caesar)
                if not use_rown_l and not coupled:
                    continue
                for r0 in (0, 13):  # Row A and Row N
                    # Vectorize over all 676 (dr, dc)
                    dr_v = drs.copy()
                    dc_v = dcs.copy()
                    r_v = np.full(676, r0, dtype=np.int16)
                    c_v = np.zeros(676, dtype=np.int16)
                    ep_v = np.zeros(676, dtype=np.int16)
                    pts = np.zeros((676, N_CT), dtype=np.int16)
                    for step in range(N_CT):
                        r_c = (r_v + dr_v) % 26
                        if use_rown_l:
                            ep_v = (ep_v + ((r_v == 13) | (r_c == 13)).astype(np.int16)) % 26
                        shift = (dc_v + (c_v if coupled else 0) + ep_v) % 26
                        c_val = ct_list[step]
                        c_c = (c_val - r_c) % 26
                        c_p = (c_c - shift) % 26
                        p_val = (r_v + c_p) % 26
                        pts[:, step] = p_val
                        if sm == "C_pos":
                            r_v, c_v = r_c, c_c
                        elif sm == "P_pos":
                            c_v = c_p
                        elif sm == "C_row":
                            r_v = np.full(676, c_val, dtype=np.int16)
                            c_v = c_c
                        else:  # P_row
                            r_v, c_v = p_val, c_p
                    tracker.record_batch_ka(
                        "A2_locate_jump_state",
                        pts,
                        lambda k, use_rown_l=use_rown_l, coupled=coupled, sm=sm, r0=r0: (
                            f"A2 rownL={int(use_rown_l)} cpl={int(coupled)} sm={sm} r0={r0} "
                            f"dr={int(drs[k])} dc={int(dcs[k])}"
                        ),
                    )

    # A2 keyword-driven (40 keywords) on Row-N-L + coupled
    for kw in KEYWORDS_40:
        seq = [KA_IDX[ch] for ch in kw]
        for sm in ("C_pos", "P_pos", "C_row", "P_row"):
            pt_ka = a2_locate_jump_crypt(
                ct_list, seq, seq, 13, 0, True, True, sm, encrypt=False
            )
            tracker.record_text(
                "A2_locate_jump_kw",
                f"A2_kw {kw} sm={sm} rownL=1",
                "".join(KA[x] for x in pt_ka),
            )

    dt = time.perf_counter() - t0
    print(f"[Section A] Done in {dt:.2f}s (total tested so far: {tracker.tested:,})")


# ---------------------------------------------------------------------------
# Section B: Compass-Direction 8-Way Walk on 26x26 Tableau & 28x31 Panel
# ---------------------------------------------------------------------------


def run_section_b(tracker: Tracker) -> None:
    t0 = time.perf_counter()
    idx_n = np.arange(N_CT, dtype=np.int16)
    all_16_dirs = COMPASS_8 + COMPASS_ENE_8

    # --- B1a: Constant 16 compass/ENE directions x ALL starting positions ---
    for gname, grid in (("26x26", T26), ("28x31", P28x31)):
        R, C = grid.shape
        r0s = np.repeat(np.arange(R, dtype=np.int16), C)
        c0s = np.tile(np.arange(C, dtype=np.int16), R)
        for d_idx, (dr, dc) in enumerate(all_16_dirs):
            rs = (r0s[:, None] + dr * idx_n[None, :]) % R
            cs = (c0s[:, None] + dc * idx_n[None, :]) % C
            keys = grid[rs, cs]
            for mode in ("vig", "beau", "varbeau"):
                pts = apply_keystream_ka(CT_KA[None, :], keys, mode, encrypt=False)
                tracker.record_batch_ka(
                    f"B1_const_compass_{gname}",
                    pts,
                    lambda k, gname=gname, dr=dr, dc=dc, mode=mode, r0s=r0s, c0s=c0s: (
                        f"B1_{gname} dir=({dr},{dc}) start=({int(r0s[k])},{int(c0s[k])}) {mode}"
                    ),
                )

    # --- B1b: Periodic compass patterns (p = 2..6) + keyword-driven mod 8 ---
    # p = 2: all 16 x 16 = 256 direction pairs on 26x26 and 28x31 (starts (0,0), (1,1), (14,1))
    d_arr = np.array(all_16_dirs, dtype=np.int16)  # (16, 2)
    pair_i = np.repeat(np.arange(16), 16)
    pair_j = np.tile(np.arange(16), 16)
    dr2 = np.stack([d_arr[pair_i, 0], d_arr[pair_j, 0]], axis=1)  # (256, 2)
    dc2 = np.stack([d_arr[pair_i, 1], d_arr[pair_j, 1]], axis=1)
    r_step2 = np.cumsum(dr2[:, idx_n % 2], axis=1)
    c_step2 = np.cumsum(dc2[:, idx_n % 2], axis=1)

    for gname, grid, starts in (
        ("26x26", T26, [(0, 0), (13, 0)]),
        ("28x31", P28x31, [(0, 0), (1, 1), (14, 1)]),
    ):
        R, C = grid.shape
        for r0, c0 in starts:
            keys = grid[(r0 + r_step2) % R, (c0 + c_step2) % C]
            for mode in ("vig", "beau", "varbeau"):
                pts = apply_keystream_ka(CT_KA[None, :], keys, mode, encrypt=False)
                tracker.record_batch_ka(
                    f"B1_per2_compass_{gname}",
                    pts,
                    lambda k, gname=gname, r0=r0, c0=c0, mode=mode: (
                        f"B1_per2_{gname} d=({all_16_dirs[pair_i[k]]},{all_16_dirs[pair_j[k]]}) "
                        f"s=({r0},{c0}) {mode}"
                    ),
                )

    # p = 3..6: 40 keywords mapped to compass_8 & compass_ene_8 + ENE/compass periodic walks
    for gname, grid in (("26x26", T26), ("28x31", P28x31)):
        R, C = grid.shape
        for dname, dlist in (("C8", COMPASS_8), ("ENE8", COMPASS_ENE_8)):
            da = np.array(dlist, dtype=np.int16)
            # 40 keyword-driven compass walks
            kw_keys = np.zeros((len(KEYWORDS_40), N_CT), dtype=np.int16)
            for ki, kw in enumerate(KEYWORDS_40):
                seq = np.array([KA_IDX[ch] % 8 for ch in kw], dtype=np.int16)
                d_seq = seq[idx_n % len(seq)]
                rs = (1 + np.cumsum(da[d_seq, 0])) % R
                cs = (1 + np.cumsum(da[d_seq, 1])) % C
                kw_keys[ki] = grid[rs, cs]
            for mode in ("vig", "beau", "varbeau"):
                pts = apply_keystream_ka(CT_KA[None, :], kw_keys, mode, encrypt=False)
                tracker.record_batch_ka(
                    f"B1_kw_compass_{gname}",
                    pts,
                    lambda k, gname=gname, dname=dname, mode=mode: (
                        f"B1_kw_{gname}_{dname} {KEYWORDS_40[k]} {mode}"
                    ),
                )

    # --- B2: Data-dependent Previous-Letter-Value mod 8 Compass Walk ---
    # Vectorize over ALL starting positions (r0, c0) for 26x26 (676) and 28x31 (868)!
    ka_to_std_np = np.array([STD_IDX[KA[i]] for i in range(26)], dtype=np.int16)
    ct_list = CT_KA.tolist()
    for gname, grid in (("26x26", T26), ("28x31", P28x31)):
        R, C = grid.shape
        n_starts = R * C
        r0s = np.repeat(np.arange(R, dtype=np.int16), C)
        c0s = np.tile(np.arange(C, dtype=np.int16), R)
        for dname, dlist in (("C8", COMPASS_8), ("ENE8", COMPASS_ENE_8)):
            dr_lut = np.array([d[0] for d in dlist], dtype=np.int16)
            dc_lut = np.array([d[1] for d in dlist], dtype=np.int16)
            for fb in ("P", "C"):
                for va in ("KA", "STD"):
                    for mode in ("vig", "beau", "varbeau"):
                        r_v = r0s.copy()
                        c_v = c0s.copy()
                        pts = np.zeros((n_starts, N_CT), dtype=np.int16)
                        for step in range(N_CT):
                            k_v = grid[r_v, c_v]
                            c_val = ct_list[step]
                            if mode == "vig":
                                p_v = (c_val - k_v) % 26
                            elif mode == "beau":
                                p_v = (k_v - c_val) % 26
                            else:
                                p_v = (c_val + k_v) % 26
                            pts[:, step] = p_v
                            fb_v = p_v if fb == "P" else np.full(n_starts, c_val, dtype=np.int16)
                            if va == "STD":
                                fb_v = ka_to_std_np[fb_v]
                            d_idx = fb_v % 8
                            r_v = (r_v + dr_lut[d_idx]) % R
                            c_v = (c_v + dc_lut[d_idx]) % C
                        tracker.record_batch_ka(
                            f"B2_datadept_compass_{gname}",
                            pts,
                            lambda k, gname=gname, dname=dname, fb=fb, va=va, mode=mode, r0s=r0s, c0s=c0s: (
                                f"B2_{gname}_{dname} fb={fb} va={va} {mode} "
                                f"start=({int(r0s[k])},{int(c0s[k])})"
                            ),
                        )

    dt = time.perf_counter() - t0
    print(f"[Section B] Done in {dt:.2f}s (total tested so far: {tracker.tested:,})")


# ---------------------------------------------------------------------------
# Section C: 2D Polybius-Grid Relative Walk (5x5+1, 2x13, 6x6)
# ---------------------------------------------------------------------------


def _build_cycle_walk_lut(R: int, C: int, valid_n: int) -> np.ndarray:
    """Precompute inverse cycle-walk LUT: lut[dr, dc, idx] -> decrypted idx."""
    lut = np.zeros((R, C, 26), dtype=np.int16)
    for dr in range(R):
        for dc in range(C):
            for idx in range(26):
                if idx >= valid_n:
                    lut[dr, dc, idx] = idx
                else:
                    lut[dr, dc, idx] = _cycle_walk_step(idx, -dr, -dc, R, C, valid_n)
    return lut


def run_section_c(tracker: Tracker) -> None:
    t0 = time.perf_counter()
    alphabets: list[tuple[str, str]] = [
        ("KA", KA),
        ("STD", STD),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
        ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
        ("WELTZEITUHR", make_keyed_alphabet("WELTZEITUHR")),
    ]
    grids = [
        ("5x5+1", 5, 5, 25),
        ("2x13", 2, 13, 26),
        ("6x6", 6, 6, 26),
    ]

    for gname, R, C, valid_n in grids:
        inv_lut = _build_cycle_walk_lut(R, C, valid_n)  # (R, C, 26)
        n_vecs = R * C
        drs = np.repeat(np.arange(R, dtype=np.int16), C)
        dcs = np.tile(np.arange(C, dtype=np.int16), R)

        # Map (dr, dc) x init_prev in 0..valid_n-1
        all_dr = np.repeat(drs, valid_n)
        all_dc = np.repeat(dcs, valid_n)
        all_init = np.tile(np.arange(valid_n, dtype=np.int16), n_vecs)
        batch_m = len(all_dr)

        for aname, alpha in alphabets:
            a_idx = {ch: i for i, ch in enumerate(alpha)}
            a_to_ka = np.array([KA_IDX[ch] for ch in alpha], dtype=np.int16)
            ct_a = [a_idx[ch] for ch in K4_CIPHERTEXT]

            for fb in ("P", "C"):
                for sign in (1, -1):
                    prev_v = all_init.copy()
                    pts_a = np.zeros((batch_m, N_CT), dtype=np.int16)
                    for step in range(N_CT):
                        r_prev = prev_v // C
                        c_prev = prev_v % C
                        dr_v = (sign * r_prev + all_dr) % R
                        dc_v = (sign * c_prev + all_dc) % C
                        c_val = ct_a[step]
                        p_v = inv_lut[dr_v, dc_v, c_val]
                        pts_a[:, step] = p_v
                        fb_v = p_v if fb == "P" else np.full(batch_m, c_val, dtype=np.int16)
                        if valid_n < 26:
                            prev_v = np.where(fb_v < valid_n, fb_v, prev_v)
                        else:
                            prev_v = fb_v
                    pts_ka = a_to_ka[pts_a]
                    tracker.record_batch_ka(
                        f"C_polybius_{gname}",
                        pts_ka,
                        lambda k, gname=gname, aname=aname, fb=fb, sign=sign, all_dr=all_dr, all_dc=all_dc, all_init=all_init: (
                            f"C_{gname}_{aname} fb={fb} sgn={sign:+d} "
                            f"dr={int(all_dr[k])} dc={int(all_dc[k])} init={int(all_init[k])}"
                        ),
                    )

        # Also test keyword-driven (dr_i, dc_i) for 40 keywords on KA & STD
        for aname, alpha in (("KA", KA), ("STD", STD)):
            a_idx = {ch: i for i, ch in enumerate(alpha)}
            a_to_ka = np.array([KA_IDX[ch] for ch in alpha], dtype=np.int16)
            ct_a = [a_idx[ch] for ch in K4_CIPHERTEXT]
            for fb in ("P", "C"):
                for sign in (1, -1):
                    pts_a = np.zeros((len(KEYWORDS_40), N_CT), dtype=np.int16)
                    for ki, kw in enumerate(KEYWORDS_40):
                        k_dr = [a_idx[ch] % R for ch in kw]
                        k_dc = [a_idx[ch] % C for ch in kw]
                        pt_a = c_polybius_relative_crypt(
                            ct_a, R, C, valid_n, k_dr, k_dc, 0, fb, sign, encrypt=False
                        )
                        pts_a[ki] = pt_a
                    pts_ka = a_to_ka[pts_a]
                    tracker.record_batch_ka(
                        f"C_polybius_kw_{gname}",
                        pts_ka,
                        lambda k, gname=gname, aname=aname, fb=fb, sign=sign: (
                            f"C_kw_{gname}_{aname} {KEYWORDS_40[k]} fb={fb} sgn={sign:+d}"
                        ),
                    )

    dt = time.perf_counter() - t0
    print(f"[Section C] Done in {dt:.2f}s (total tested so far: {tracker.tested:,})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    t_start = time.perf_counter()
    print("=== Experiment H77: 2D KRYPTOS-Tableau Relative-Walk & State-Walk ===")
    run_self_tests()

    tracker = Tracker()
    run_section_a(tracker)
    run_section_b(tracker)
    run_section_c(tracker)

    elapsed = time.perf_counter() - t_start
    print("\n=== Section Summary ===")
    for sec, st in tracker.section_stats.items():
        print(
            f"  {sec:28s} | tested={st['tested']:8,d} | "
            f"crib_best={st['best_crib']:2d}/24 | ioc_best={st['best_ioc']:.5f} | {st['best_desc']}"
        )

    print("\n=== Overall H77 Summary ===")
    print(f"Total tested : {tracker.tested:,}")
    print(f"Elapsed      : {elapsed:.2f}s")
    print(
        f"Best Crib    : {tracker.best_crib}/24 | IoC={tracker.best_crib_info['ioc']:.5f} | "
        f"LL={tracker.best_crib_info['ll']:.2f} | {tracker.best_crib_info['desc']}"
    )
    print(f"  PT         : {tracker.best_crib_info['pt']}")
    print(
        f"Best IoC     : {tracker.best_ioc:.5f} | Crib={tracker.best_ioc_info['crib']}/24 | "
        f"{tracker.best_ioc_info['desc']}"
    )
    print(f"  PT         : {tracker.best_ioc_info['pt']}")
    status = "promising" if tracker.best_crib >= 10 or tracker.best_ioc >= 0.060 else "ruled_out"
    print(f"Recommended status: {status}")


if __name__ == "__main__":
    main()
