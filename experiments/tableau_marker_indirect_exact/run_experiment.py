"""Exact Verification of Sculpture Marker Coordinates, STD<->KRY Converted Marker Phrases,
Blank-Cell (1,1)/(28,1) Skip/Pass-Through, and '?'-Included 98-Char Tableau Overlays:
  - Part A: Wide single columnar transpositions (W = 15..32 derived deterministically from
            all 28 left/right panel rows including 32-char Row 15 YAR & Extra-L rows, STD<->KRY
            converted marker/instruction phrases, and anomaly-coordinate affine decimations;
            both 97-char and 98-char '?+K4') x all 4 (STD/KRY) alphabet pairs x Periodic (p=1..12
            + BC->ENE holdout) and PT/CT-Autokey (L=1..12, all 32 hybrid feedback configs).
  - Part B: Non-uniform marker-offset cycle extraction keys ([57,116,11], [4,5,7,32], [2,25,6,25,17,28],
            etc.) across all 7 sculpture streams + 2D anomaly-anchor polyline walks x all 32
            fixed-alphabet models (arbitrary constant shift d) x 92 route maps.
  - Part C: Tableau 2D overlays with Blank-Cell (1,1)/(28,1) stream-skip compression or
            pass-through (unshifted cell), plus '?+K4' 98-char [5,31,31,31] 2D tableau overlays
            x all 32 models.

Reads inputs from `k4/data.py` and `k4/sculpture_layout.py`, builds Rust binary in OS temp directory,
verifies 10 blind planted positive controls (with independent Python re-encryption) and 20 shuffles,
and writes `results.json`.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
SOLVER_DIR = HERE / "solver_rs"
MAPS_92_TSV = ROOT / "experiments" / "running_key_followup" / "symbolic_routes" / "maps_92.tsv"

sys.path.insert(0, str(ROOT))
from k4.ciphers import quagmire3_decrypt  # noqa: E402
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, check_cribs  # noqa: E402
from k4.k123 import K2_CIPHERTEXT_RAW, K2_KEY, decrypt_k1, decrypt_k2, decrypt_k3_steps  # noqa: E402
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402

THREADS = 4
SEED_PLANTED = 2026120861
SEED_SHUFFLE = 2026120862

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

TABLEAU_ROWS: list[str] = [
    " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
    "AKRYPTOSABCDEFGHIJLMNQUVWXZKRYP",
    "BRYPTOSABCDEFGHIJLMNQUVWXZKRYPT",
    "CYPTOSABCDEFGHIJLMNQUVWXZKRYPTO",
    "DPTOSABCDEFGHIJLMNQUVWXZKRYPTOS",
    "ETOSABCDEFGHIJLMNQUVWXZKRYPTOSA",
    "FOSABCDEFGHIJLMNQUVWXZKRYPTOSAB",
    "GSABCDEFGHIJLMNQUVWXZKRYPTOSABC",
    "HABCDEFGHIJLMNQUVWXZKRYPTOSABCD",
    "IBCDEFGHIJLMNQUVWXZKRYPTOSABCDE",
    "JCDEFGHIJLMNQUVWXZKRYPTOSABCDEF",
    "KDEFGHIJLMNQUVWXZKRYPTOSABCDEFG",
    "LEFGHIJLMNQUVWXZKRYPTOSABCDEFGH",
    "MFGHIJLMNQUVWXZKRYPTOSABCDEFGHI",
    "NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",
    "OHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",
    "PIJLMNQUVWXZKRYPTOSABCDEFGHIJLM",
    "QJLMNQUVWXZKRYPTOSABCDEFGHIJLMN",
    "RLMNQUVWXZKRYPTOSABCDEFGHIJLMNQ",
    "SMNQUVWXZKRYPTOSABCDEFGHIJLMNQU",
    "TNQUVWXZKRYPTOSABCDEFGHIJLMNQUV",
    "UQUVWXZKRYPTOSABCDEFGHIJLMNQUVW",
    "VUVWXZKRYPTOSABCDEFGHIJLMNQUVWX",
    "WVWXZKRYPTOSABCDEFGHIJLMNQUVWXZ",
    "XWXZKRYPTOSABCDEFGHIJLMNQUVWXZK",
    "YXZKRYPTOSABCDEFGHIJLMNQUVWXZKR",
    "ZZKRYPTOSABCDEFGHIJLMNQUVWXZKRY",
    " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
]


def std_to_kry_str(s: str) -> str:
    return "".join(KRYPTOS_ALPHABET[STD_MAP[ch]] for ch in s if "A" <= ch <= "Z")


def kry_to_std_str(s: str) -> str:
    return "".join(STD_ALPHABET[KRY_MAP[ch]] for ch in s if "A" <= ch <= "Z")


def letters_only(s: str) -> str:
    return "".join(ch for ch in s if "A" <= ch <= "Z")


def keyword_to_col_order(kw: str, tie_right_to_left: bool = False) -> list[int]:
    w = len(kw)
    if not tie_right_to_left:
        ranked = sorted(range(w), key=lambda c: (kw[c], c))
    else:
        ranked = sorted(range(w), key=lambda c: (kw[c], -c))
    return ranked


def build_pt2ct_col(length: int, w: int, col_order: list[int], is_inv: bool) -> tuple[int, ...]:
    full, rem = divmod(length, w)
    pt2ct = [0] * length
    off = 0
    for c in col_order:
        clen = full + 1 if c < rem else full
        for r in range(clen):
            g = r * w + c
            s = off + r
            if not is_inv:
                pt2ct[g] = s
            else:
                pt2ct[s] = g
        off += clen
    return tuple(pt2ct)


def build_wide_columnar_banks() -> tuple[np.ndarray, np.ndarray, list[str], list[str]]:
    """Build deduplicated pt2ct wide columnar permutations (W = 15..32) for N=97 and N=98."""
    # Source strings grounded in sculpture rows, markers, STD<->KRY conversions, and K1-K3 instructions
    base_phrases: list[str] = []
    for r in CIPHER_PANEL_ROWS:
        base_phrases.append(letters_only(r))
    for r in TABLEAU_ROWS:
        base_phrases.append(letters_only(r))
    # Vertical seam edge of tableau ("DPTOSABCDEFGHILLMNQUVWXZKRYD", len 28) & left cipher edge
    base_phrases.append("".join(r[-1] for r in TABLEAU_ROWS))
    base_phrases.append(letters_only("".join(r[-1] for r in CIPHER_PANEL_ROWS)))

    thematic_long = [
        "KRYPTOSPALIMPSESTABSCISSA",
        "PALIMPSESTABSCISSA",
        "ABSCISSAPALIMPSEST",
        "EASTNORTHEASTBERLINCLOCK",
        "BERLINCLOCKEASTNORTHEAST",
        "CANYOUSEEANYTHING",
        "XLAYERTWOIDBYROWS",
        "IDBYROWSXLAYERTWO",
        "SLOWLYDESPARATLYSLOWLY",
        "BETWEENSUBTLESHADING",
        "SUBTLESHADINGANDTHEABSENCEOFLIGHT",
        "LIESTHENUANCEOFIQLUSION",
        "ITWASTOTALLYINVISIBLE",
        "THEEARTHSMAGNETICFIELD",
        "TRANSMITTEDUNDERGRUUND",
        "BURIEDOUTTHERESOMEWHERE",
        "WHOKNOWSTHEEXACTLOCATION",
        "THIRTYEIGHTDEGREESFIFTYSEVENMINUTES",
        "IQLUSIONUNDERGRUUNDDESPARATLY",
        "YARHILLXKLECHBRENDYAHR",
        "ENDYAHRIQLUSIONUNDERGRUUND",
        "WELTZEITUHRALEXANDERPLATZBERLIN",
        "HOWARDCARTERTUTANKHAMUNTOMB",
    ]
    all_seed_strings: list[str] = []
    for p in base_phrases + thematic_long:
        s = letters_only(p)
        if len(s) >= 15:
            all_seed_strings.append(s)
            all_seed_strings.append(std_to_kry_str(s))
            all_seed_strings.append(kry_to_std_str(s))

    anomaly_cols_1idx = [2, 4, 5, 6, 7, 9, 11, 15, 17, 25, 28, 31, 32]

    def build_for_n(length: int) -> tuple[np.ndarray, list[str]]:
        seen: set[tuple[int, ...]] = set()
        out_p: list[tuple[int, ...]] = []
        out_n: list[str] = []

        def add_col_order(tag: str, w: int, order: list[int]) -> None:
            for is_inv in (False, True):
                p2c = build_pt2ct_col(length, w, order, is_inv)
                if p2c not in seen:
                    seen.add(p2c)
                    out_p.append(p2c)
                    out_n.append(f"{tag}_{'inv' if is_inv else 'fwd'}")

        for w in range(15, 33):
            # 1. Seed string prefixes of length w (normal, reversed, tie L-to-R & R-to-L)
            for idx_s, s in enumerate(all_seed_strings):
                rep = (s * ((w // len(s)) + 2))[:w]
                for tie_rl in (False, True):
                    ord1 = keyword_to_col_order(rep, tie_rl)
                    add_col_order(f"kw_w{w}_s{idx_s}_t{int(tie_rl)}", w, ord1)
                    add_col_order(f"kwrev_w{w}_s{idx_s}_t{int(tie_rl)}", w, list(reversed(ord1)))

            # 2. All affine decimation column orders: (a*k + b) % w for gcd(a, w) == 1
            for a in range(1, w):
                if math.gcd(a, w) == 1:
                    for b in range(w):
                        ord_aff = [(a * k + b) % w for k in range(w)]
                        add_col_order(f"aff_w{w}_a{a}_b{b}", w, ord_aff)

            # 3. Anomaly-column-first priority orders (pull anomaly cols first, then remaining cols L->R or R->L)
            anom_in_w = []
            for ac in anomaly_cols_1idx:
                c0 = (ac - 1) % w
                if c0 not in anom_in_w:
                    anom_in_w.append(c0)
            rem_lr = [c for c in range(w) if c not in anom_in_w]
            add_col_order(f"anom_first_lr_w{w}", w, anom_in_w + rem_lr)
            add_col_order(f"anom_first_rl_w{w}", w, anom_in_w + list(reversed(rem_lr)))
            add_col_order(f"anom_last_lr_w{w}", w, rem_lr + anom_in_w)

        return np.array(out_p, dtype=np.uint8), out_n

    arr97, names97 = build_for_n(97)
    arr98, names98 = build_for_n(98)
    return arr97, arr98, names97, names98


def build_sculpture_7_streams() -> dict[str, str]:
    def by_cols(rows: list[str]) -> str:
        mw = max(len(r) for r in rows)
        return "".join(r[c] for c in range(mw) for r in rows if c < len(r))

    ct_k2 = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_fixed = quagmire3_decrypt(ct_k2[:-8] + "S" + ct_k2[-8:], K2_KEY, KRYPTOS_ALPHABET)
    k1, k2, k3 = decrypt_k1(), decrypt_k2(), decrypt_k3_steps()["plaintext"]
    return {
        "left_rows": letters_only("".join(CIPHER_PANEL_ROWS)),
        "left_cols": letters_only(by_cols(CIPHER_PANEL_ROWS)),
        "right_rows": letters_only("".join(TABLEAU_ROWS)),
        "right_cols": letters_only(by_cols(TABLEAU_ROWS)),
        "screen_rows": letters_only("".join(l + r for l, r in zip(CIPHER_PANEL_ROWS, TABLEAU_ROWS))),
        "k123_pt_carved": k1 + k2 + k3,
        "k123_pt_intended": k1 + k2_fixed + k3,
    }


def build_part_b_nonuniform_keys(streams: dict[str, str]) -> np.ndarray:
    """Build non-uniform marker-offset cycle extraction keys + 2D anomaly-anchor polyline walks."""
    step_cycles = [
        [57, 116, 11],       # IQLUSION (57), UNDERGRUUND (116), DESPARATLY (11)
        [57, 115, 11],       # Corr count (115)
        [57, 117, 11],       # '?' included count (117)
        [11, 57, 116],
        [116, 57, 11],
        [57, 116, 11, 32],   # + Extra L col 32
        [57, 116, 11, 15],   # + Row 15
        [4, 5, 7],           # YAR cols
        [4, 5, 7, 32],       # YAR cols + Extra L col 32
        [15, 4, 15, 5, 15, 7, 15, 32],
        [2, 25, 6, 25, 17, 28],
        [2, 25, 6, 25, 15, 4, 15, 5, 15, 7, 15, 32, 17, 28],
        [25, 25, 28, 32],
        [2, 6, 15, 17],
        [1, 2, 1],           # YAR gap increments (4->5=+1, 5->7=+2)
        [1, 2, 25],          # 4->5->7->32 differences!
        [4, 1, 2, 25],
        [1, 1, 15, 32, 28, 1],
        [9, 9, 15, 32],      # Triple fixed point (9,9) + Extra L (15,32)
        [24, 13, 11],        # Crib lengths
    ]

    seen: set[bytes] = set()
    keys_list: list[bytes] = []

    for s_text in streams.values():
        arr = [ord(ch) - 65 for ch in s_text]
        n = len(arr)
        for cyc in step_cycles:
            clen = len(cyc)
            for start in range(n):
                for rev in (False, True):
                    pos = start
                    out = bytearray(97)
                    for i in range(97):
                        out[i] = arr[pos % n]
                        step = cyc[i % clen]
                        pos = (pos - step) if rev else (pos + step)
                    b = bytes(out)
                    if b not in seen:
                        seen.add(b)
                        keys_list.append(b)

    # 2D Anomaly-Anchor Polyline Walks on Right Tableau (28 rows) and Left Cipher Panel (28 rows)
    anchors = [(1, 0), (5, 24), (14, 3), (14, 4), (14, 6), (14, 30), (16, 27), (27, 0), (8, 8), (24, 27)]
    vecs = [(dr, dc) for (r1, c1) in anchors for (r2, c2) in anchors if (r1, c1) != (r2, c2) for dr, dc in [((r2 - r1) % 28, (c2 - c1) % 31)] if (dr, dc) != (0, 0)]
    unique_vecs = sorted(set(vecs))
    tab_clean = [[ord(ch) - 65 if ch != " " else 0 for ch in r] for r in TABLEAU_ROWS]
    left_clean = [[ord(ch) - 65 if ch != "?" else 0 for ch in r] for r in CIPHER_PANEL_ROWS]

    for grid in (tab_clean, left_clean):
        for r0, c0 in anchors:
            # Alternating pairs of anchor-to-anchor vectors
            for idx_v, (dr1, dc1) in enumerate(unique_vecs):
                dr2, dc2 = unique_vecs[(idx_v * 7 + 3) % len(unique_vecs)]
                r, c = r0, c0
                out = bytearray(97)
                for i in range(97):
                    row = grid[r % 28]
                    out[i] = row[c % len(row)]
                    if i % 2 == 0:
                        r, c = (r + dr1) % 28, (c + dc1) % 31
                    else:
                        r, c = (r + dr2) % 28, (c + dc2) % 31
                b = bytes(out)
                if b not in seen:
                    seen.add(b)
                    keys_list.append(b)

    return np.frombuffer(b"".join(keys_list), dtype=np.uint8).reshape(-1, 97)


def build_part_c_blank_and_98_keys() -> tuple[np.ndarray, np.ndarray]:
    """Build:
    1) 97-char 2D tableau overlays where blank cells (1,1) & (28,1) trigger:
         - stream-skip compression (skip blank cell and pull subsequent tableau letters forward!), OR
         - pass-through sentinel `254` (ciphertext char at blank cell is unshifted: r_C(C) == r_P(P)!)
    2) 98-char ('?' + K4 at row 25 cols 27..31 + rows 26..28 cols 1..31) 2D tableau overlays across all
       (dr, dc) shifts x 4 planar symmetries x {blank=0, blank=pass-through 254, blank=skip}.
    """
    k4_coords_97 = [(24, 27 + i) for i in range(4)] + [(25 + (i // 31), i % 31) for i in range(93)]
    k4_coords_98 = [(24, 26 + i) for i in range(5)] + [(25 + (i // 31), i % 31) for i in range(93)]
    assert len(k4_coords_97) == 97 and len(k4_coords_98) == 98

    # Flatten non-blank tableau streams for stream-skip lookup
    seen97: set[bytes] = set()
    list97: list[bytes] = []
    seen98: set[bytes] = set()
    list98: list[bytes] = []

    for ragged in (False, True):
        for orient in range(4):
            for dr in range(28):
                for dc in range(32 if ragged else 31):
                    # Build cyclic 2D stream starting from K4 overlay coordinates + tail for skip compression
                    def sample_coords(coords: list[tuple[int, int]], extra: int = 10) -> list[int]:
                        ext_coords = list(coords)
                        last_r, last_c = coords[-1]
                        for e in range(1, extra + 1):
                            nc = last_c + e
                            ext_coords.append(((last_r + nc // 31) % 28, nc % 31))
                        vals = []
                        for r0, c0 in ext_coords:
                            rr = (27 - r0) if (orient & 2) else r0
                            cc = (30 - c0) if (orient & 1) else c0
                            row_s = TABLEAU_ROWS[(rr + dr) % 28]
                            w = len(row_s) if ragged else 31
                            ch = row_s[(cc + dc) % w]
                            vals.append(-1 if ch == " " else (ord(ch) - 65))
                        return vals

                    v97 = sample_coords(k4_coords_97, extra=10)
                    # Mode 1: Blank-skip compression (only differs from normal overlay when a blank is hit!)
                    if -1 in v97[:97]:
                        comp = [x for x in v97 if x >= 0][:97]
                        b_comp = bytes(comp)
                        if b_comp not in seen97:
                            seen97.add(b_comp)
                            list97.append(b_comp)
                        # Mode 2: Blank pass-through sentinel (254)
                        pt_b = bytes(254 if x < 0 else x for x in v97[:97])
                        if pt_b not in seen97:
                            seen97.add(pt_b)
                            list97.append(pt_b)

                    # 98-char ('?' + K4) overlays: all shifts (blank->0, blank->254, blank->skip)
                    v98 = sample_coords(k4_coords_98, extra=10)
                    b98_0 = bytes(0 if x < 0 else x for x in v98[:98])
                    if b98_0 not in seen98:
                        seen98.add(b98_0)
                        list98.append(b98_0)
                    if -1 in v98[:98]:
                        b98_pt = bytes(254 if x < 0 else x for x in v98[:98])
                        if b98_pt not in seen98:
                            seen98.add(b98_pt)
                            list98.append(b98_pt)
                        b98_sk = bytes([x for x in v98 if x >= 0][:98])
                        if b98_sk not in seen98:
                            seen98.add(b98_sk)
                            list98.append(b98_sk)

    arr97 = np.frombuffer(b"".join(list97), dtype=np.uint8).reshape(-1, 97)
    arr98 = np.frombuffer(b"".join(list98), dtype=np.uint8).reshape(-1, 98)
    return arr97, arr98


def load_maps_92() -> list[dict[str, Any]]:
    maps = []
    for line in MAPS_92_TSV.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        mid, lbl, c24, k24 = line.split("\t")
        maps.append({
            "id": int(mid),
            "label": lbl,
            "c": [int(x) for x in c24.split(",")],
            "k": [int(x) for x in k24.split(",")],
        })
    return maps


def build_32_models_py() -> list[dict[str, Any]]:
    out = []
    mid = 0
    for ac in (0, 1):
        for ap in (0, 1):
            for ak in (0, 1):
                for sp, sk in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
                    out.append({"id": mid, "ac": ac, "ap": ap, "ak": ak, "sp": sp, "sk": sk})
                    mid += 1
    return out


def py_encrypt_wide_periodic(pt: str, pt2ct: list[int], key: list[int], ap: int, beau: bool, tsub: bool) -> str:
    pairs = [(STD_ALPHABET, STD_ALPHABET), (KRYPTOS_ALPHABET, KRYPTOS_ALPHABET), (STD_ALPHABET, KRYPTOS_ALPHABET), (KRYPTOS_ALPHABET, STD_ALPHABET)]
    pa, ca = pairs[ap]
    pm = {ch: i for i, ch in enumerate(pa)}
    n, p = len(pt), len(key)
    ct = [""] * n
    if not tsub:
        for i in range(n):
            kv = key[i % p]
            pi = pm[pt[i]]
            ct[pt2ct[i]] = ca[(kv - pi) % 26 if beau else (pi + kv) % 26]
    else:
        mid = [""] * n
        for i in range(n):
            mid[pt2ct[i]] = pt[i]
        for j in range(n):
            kv = key[j % p]
            pi = pm[mid[j]]
            ct[j] = ca[(kv - pi) % 26 if beau else (pi + kv) % 26]
    return "".join(ct)


def py_encrypt_wide_autokey(pt: str, pt2ct: list[int], primer: list[int], ap: int, ak_kry: bool, sp: int, sk: int, ct_ak: bool, sub_on_ct: bool) -> str:
    pairs = [(STD_ALPHABET, STD_ALPHABET), (KRYPTOS_ALPHABET, KRYPTOS_ALPHABET), (STD_ALPHABET, KRYPTOS_ALPHABET), (KRYPTOS_ALPHABET, STD_ALPHABET)]
    pa, ca = pairs[ap]
    pm = {ch: i for i, ch in enumerate(pa)}
    km = KRY_MAP if ak_kry else STD_MAP
    n, lag = len(pt), len(primer)
    if not sub_on_ct:
        mid = [""] * n
        for i in range(n):
            if i < lag:
                ci = (sp * pm[pt[i]] + primer[i]) % 26
            else:
                f = mid[i - lag] if ct_ak else pt[i - lag]
                ci = (sp * pm[pt[i]] + sk * km[f]) % 26
            mid[i] = ca[ci]
        ct = [""] * n
        for i in range(n):
            ct[pt2ct[i]] = mid[i]
        return "".join(ct)
    else:
        mid = [""] * n
        for i in range(n):
            mid[pt2ct[i]] = pt[i]
        ct = [""] * n
        for j in range(n):
            if j < lag:
                ci = (sp * pm[mid[j]] + primer[j]) % 26
            else:
                f = ct[j - lag] if ct_ak else mid[j - lag]
                ci = (sp * pm[mid[j]] + sk * km[f]) % 26
            ct[j] = ca[ci]
        return "".join(ct)


def py_encrypt_rk_map(rng: random.Random, key_u8: list[int], mp: dict[str, Any], mdl: dict[str, Any], d: int, length: int = 97) -> str:
    alphs = [STD_ALPHABET, KRYPTOS_ALPHABET]
    rmaps = [STD_MAP, KRY_MAP]
    ca = alphs[mdl["ac"]]
    rp = rmaps[mdl["ap"]]
    rk = rmaps[mdl["ak"]]
    crib24 = CRIBS[21] + CRIBS[63]
    ct = [rng.choice(STD_ALPHABET) for _ in range(length)]
    for idx, pch in enumerate(crib24):
        cpos = mp["c"][idx] if length == 97 else ([22 + i for i in range(13)] + [64 + i for i in range(11)])[idx]
        kpos = mp["k"][idx] if length == 97 else cpos
        kv = key_u8[kpos]
        if kv == 254:
            ct[cpos] = ca[rp[pch]]
        else:
            ci = (mdl["sp"] * rp[pch] + mdl["sk"] * rk[STD_ALPHABET[kv]] + d) % 26
            ct[cpos] = ca[ci]
    return "".join(ct)


def main() -> None:
    t0 = time.perf_counter()
    print("=== [1/4] Building Deterministic Wide-Columnar (W=15..32), Non-Uniform Marker & Blank-Skip Banks ===", flush=True)
    perms97, perms98, names97, names98 = build_wide_columnar_banks()
    streams7 = build_sculpture_7_streams()
    keys_b = build_part_b_nonuniform_keys(streams7)
    keys_c, keys98 = build_part_c_blank_and_98_keys()
    maps92 = load_maps_92()
    models32 = build_32_models_py()

    print(
        f"  Wide Perms97={len(perms97):,d}, Perms98={len(perms98):,d} | "
        f"Part B Keys={len(keys_b):,d} | Part C BlankKeys97={len(keys_c):,d}, Keys98={len(keys98):,d}",
        flush=True,
    )

    rng = random.Random(SEED_PLANTED)

    # 10 Planted Positive Controls (4 Part A [2x97, 2x98] + 3 Part B + 3 Part C)
    def rand_pt(n: int) -> str:
        arr = [rng.choice(STD_ALPHABET) for _ in range(n)]
        off = 1 if n == 98 else 0
        for pos, ch in CRIB_CHARS.items():
            arr[pos + off] = ch
        return "".join(arr)

    planted_a97 = []
    # A97_1: Periodic p=8 (Q2: STD->KRY) on wide W=17..32 perm -> also tests BC->ENE holdout!
    pi1 = rng.randrange(len(perms97))
    k1 = [rng.randrange(26) for _ in range(7)]
    ct_a1 = py_encrypt_wide_periodic(rand_pt(97), list(perms97[pi1]), k1, 2, False, False)
    planted_a97.append({"label": "pos_a97_per", "ct": ct_a1})
    # A97_2: PT-Autokey L=9 (Q2 with KRY feedback) on wide perm
    pi2 = rng.randrange(len(perms97))
    pr2 = [rng.randrange(26) for _ in range(9)]
    ct_a2 = py_encrypt_wide_autokey(rand_pt(97), list(perms97[pi2]), pr2, 2, True, 1, -1, False, False)
    planted_a97.append({"label": "pos_a97_ptak", "ct": ct_a2})

    planted_a98 = []
    # A98_1: 98-char ('?' at index 0 of carved CT) Periodic p=6
    pi3 = rng.randrange(len(perms98))
    k3 = [rng.randrange(26) for _ in range(6)]
    full_ct98_1 = py_encrypt_wide_periodic(rand_pt(98), list(perms98[pi3]), k3, 1, True, True)
    planted_a98.append({"label": "pos_a98_per", "ct": "?" + full_ct98_1[1:]})
    # A98_2: 98-char ('?' at index 0) CT-Autokey L=8
    pi4 = rng.randrange(len(perms98))
    pr4 = [rng.randrange(26) for _ in range(8)]
    full_ct98_2 = py_encrypt_wide_autokey(rand_pt(98), list(perms98[pi4]), pr4, 2, False, 1, 1, True, False)
    planted_a98.append({"label": "pos_a98_ctak", "ct": "?" + full_ct98_2[1:]})

    planted_b = []
    for idx in range(3):
        ki = rng.randrange(len(keys_b))
        mp = rng.choice(maps92)
        mdl = rng.choice(models32)
        d = rng.randrange(26)
        ct_b = py_encrypt_rk_map(rng, list(keys_b[ki]), mp, mdl, d, 97)
        planted_b.append({"label": f"pos_b_{idx+1}", "ct": ct_b})

    planted_c97 = []
    for idx in range(2):
        ki = rng.randrange(len(keys_c))
        mp = rng.choice(maps92)
        mdl = rng.choice(models32)
        d = rng.randrange(26)
        ct_c = py_encrypt_rk_map(rng, list(keys_c[ki]), mp, mdl, d, 97)
        planted_c97.append({"label": f"pos_c_{idx+1}", "ct": ct_c})

    ki98 = rng.randrange(len(keys98))
    mdl98 = rng.choice(models32)
    d98 = rng.randrange(26)
    full_c98 = py_encrypt_rk_map(rng, list(keys98[ki98]), maps92[0], mdl98, d98, 98)
    planted_c98 = [{"label": "pos_c98_1", "ct": "?" + full_c98[1:]}]

    # 20 Composition-preserving K4 shuffles
    rng_s = np.random.default_rng(SEED_SHUFFLE)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(20)]

    with tempfile.TemporaryDirectory(prefix="k4_tab_marker_") as tmpdir_str:
        tmpdir = Path(tmpdir_str)
        target_dir = tmpdir / "target"
        print("\n=== [2/4] Compiling Rust Marker-Indirect Solver in OS Temp Directory ===", flush=True)
        subprocess.run(
            ["cargo", "build", "--release", "--target-dir", str(target_dir)],
            cwd=str(SOLVER_DIR),
            check=True,
        )
        exe = target_dir / "release" / ("tableau_marker_solver.exe" if os.name == "nt" else "tableau_marker_solver")

        p97_bin = tmpdir / "perms97.bin"; perms97.tofile(p97_bin)
        p98_bin = tmpdir / "perms98.bin"; perms98.tofile(p98_bin)
        rkb_bin = tmpdir / "keys_b.bin"; keys_b.tofile(rkb_bin)
        rkc_bin = tmpdir / "keys_c.bin"; keys_c.tofile(rkc_bin)
        rk98_bin = tmpdir / "keys98.bin"; keys98.tofile(rk98_bin)
        task_txt = tmpdir / "tasks.txt"
        out_json = tmpdir / "raw_out.json"

        ene_str = ",".join(f"{21 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[21]))
        bc_str = ",".join(f"{63 + i}:{ord(ch) - 65}" for i, ch in enumerate(CRIBS[63]))

        lines = [
            f"THREADS {THREADS}",
            f"STD_ALPHA {STD_ALPHABET}",
            f"KRY_ALPHA {KRYPTOS_ALPHABET}",
            f"PERM97_FILE {p97_bin}",
            f"PERM98_FILE {p98_bin}",
            f"RK_B_FILE {rkb_bin}",
            f"RK_C_FILE {rkc_bin}",
            f"RK98_FILE {rk98_bin}",
            f"MAPS_FILE {MAPS_92_TSV}",
            f"ENE_CRIBS {ene_str}",
            f"BC_CRIBS {bc_str}",
            f"A97_CT K4 {K4_CIPHERTEXT}",
            f"A98_CT K4 ?{K4_CIPHERTEXT}",
            f"B_CT K4 {K4_CIPHERTEXT}",
            f"C_CT K4 {K4_CIPHERTEXT}",
            f"C98_CT K4 ?{K4_CIPHERTEXT}",
        ]
        for x in planted_a97:
            lines.append(f"A97_CT {x['label']} {x['ct']}")
        for x in planted_a98:
            lines.append(f"A98_CT {x['label']} {x['ct']}")
        for x in planted_b:
            lines.append(f"B_CT {x['label']} {x['ct']}")
        for x in planted_c97:
            lines.append(f"C_CT {x['label']} {x['ct']}")
        for x in planted_c98:
            lines.append(f"C98_CT {x['label']} {x['ct']}")
        for si, sh in enumerate(shuffles):
            lines.append(f"A97_CT shuf_{si+1} {sh}")
            if si < 5:
                lines.append(f"A98_CT shuf_{si+1} ?{sh}")
            lines.append(f"B_CT shuf_{si+1} {sh}")
            lines.append(f"C_CT shuf_{si+1} {sh}")
            lines.append(f"C98_CT shuf_{si+1} ?{sh}")

        task_txt.write_text("\n".join(lines) + "\n", encoding="utf-8")

        print("=== [3/4] Running Exact Marker-Indirect & Blank-Skip Scanner ===", flush=True)
        subprocess.run([str(exe), str(task_txt), str(out_json)], check=True)
        raw = json.loads(out_json.read_text(encoding="utf-8"))

    print("=== [4/4] Verifying All 10 Positive Controls & Summarizing Results ===", flush=True)
    by_a97 = {r["label"]: r for r in raw["part_a97"]}
    by_a98 = {r["label"]: r for r in raw["part_a98"]}
    by_b = {r["label"]: r for r in raw["part_b"]}
    by_c = {r["label"]: r for r in raw["part_c"]}
    by_c98 = {r["label"]: r for r in raw["part_c98"]}

    assert by_a97["pos_a97_per"]["periodic_p1_9"] >= 1 and by_a97["pos_a97_per"]["holdout_ene13"] >= 1
    assert by_a97["pos_a97_ptak"]["ak_pt_hits"] >= 1
    assert by_a98["pos_a98_per"]["periodic_p1_9"] >= 1 and by_a98["pos_a98_per"]["holdout_ene13"] >= 1
    assert by_a98["pos_a98_ctak"]["ak_ct_hits"] >= 1
    for x in planted_b:
        assert by_b[x["label"]]["full24_hits"] >= 1
    for x in planted_c97:
        assert by_c[x["label"]]["full24_hits"] >= 1
    for x in planted_c98:
        assert by_c98[x["label"]]["full24_hits"] >= 1

    summary = {
        "experiment": "tableau_marker_indirect_exact",
        "elapsed_total_sec": round(time.perf_counter() - t0, 3),
        "rust_timings_sec": {
            "total": raw["total_elapsed_sec"],
            "part_a": raw["part_a_elapsed_sec"],
            "part_b": raw["part_b_elapsed_sec"],
            "part_c": raw["part_c_elapsed_sec"],
        },
        "bank_sizes": {
            "wide_perms_97": raw["n_perms97"],
            "wide_perms_98": raw["n_perms98"],
            "part_b_keys_97": raw["n_keys_b"],
            "part_c_blank_keys_97": raw["n_keys_c"],
            "part_c_keys_98": raw["n_keys98"],
        },
        "positive_controls_passed": "10/10",
        "k4": {
            "part_a97": by_a97["K4"],
            "part_a98": by_a98["K4"],
            "part_b": by_b["K4"],
            "part_c97": by_c["K4"],
            "part_c98": by_c98["K4"],
        },
        "shuffles_summary": {
            "part_a97_max_holdout_ene": max(by_a97[f"shuf_{i+1}"]["holdout_max_ene"] for i in range(20)),
            "part_a97_mean_p10_12": round(sum(
                sum(by_a97[f"shuf_{i+1}"]["periodic_by_p"][str(p)] for p in (10, 11, 12))
                for i in range(20)
            ) / 20.0, 2),
            "part_a97_p1_9_total": sum(by_a97[f"shuf_{i+1}"]["periodic_p1_9"] for i in range(20)),
            "part_a97_ak_pt_total": sum(by_a97[f"shuf_{i+1}"]["ak_pt_hits"] for i in range(20)),
            "part_a97_ak_ct_total": sum(by_a97[f"shuf_{i+1}"]["ak_ct_hits"] for i in range(20)),
            "part_a98_max_holdout_ene": max(by_a98[f"shuf_{i+1}"]["holdout_max_ene"] for i in range(5)),
            "part_b_full24_total": sum(by_b[f"shuf_{i+1}"]["full24_hits"] for i in range(20)),
            "part_b_bc11_total": sum(by_b[f"shuf_{i+1}"]["bc11_hits"] for i in range(20)),
            "part_c97_full24_total": sum(by_c[f"shuf_{i+1}"]["full24_hits"] for i in range(20)),
            "part_c98_full24_total": sum(by_c98[f"shuf_{i+1}"]["full24_hits"] for i in range(20)),
        },
        "shuffles_raw": {
            "part_a97": [by_a97[f"shuf_{i+1}"] for i in range(20)],
            "part_a98": [by_a98[f"shuf_{i+1}"] for i in range(5)],
            "part_b": [by_b[f"shuf_{i+1}"] for i in range(20)],
            "part_c97": [by_c[f"shuf_{i+1}"] for i in range(20)],
            "part_c98": [by_c98[f"shuf_{i+1}"] for i in range(20)],
        },
    }

    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("  Positive controls: 10/10 PASS")
    print("  K4 A97 p1..9:", by_a97["K4"]["periodic_p1_9"], "holdout max ENE:", by_a97["K4"]["holdout_max_ene"], "AK(CT/PT):", by_a97["K4"]["ak_ct_hits"], by_a97["K4"]["ak_pt_hits"])
    print("  K4 A98 p1..9:", by_a98["K4"]["periodic_p1_9"], "holdout max ENE:", by_a98["K4"]["holdout_max_ene"], "AK(CT/PT):", by_a98["K4"]["ak_ct_hits"], by_a98["K4"]["ak_pt_hits"])
    print("  K4 Part B full24:", by_b["K4"]["full24_hits"], "bc11:", by_b["K4"]["bc11_hits"])
    print("  K4 Part C97 full24:", by_c["K4"]["full24_hits"], "Part C98 full24:", by_c98["K4"]["full24_hits"])
    print(f"Saved {out_file} in {summary['elapsed_total_sec']}s", flush=True)


if __name__ == "__main__":
    main()
