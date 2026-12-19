"""
Physical Kryptos Right-Hand Vigenere Tableau Alignment Audit (K4)
=================================================================
Audits geometrically justified deterministic alignments between the physical
right-hand Vigenere tableau and the left-hand K4 ciphertext panel, grounded in:
  - Official CIA photographs (kryptos_sculpture_5_lg.jpg, kryptos_sculpture_6_lg.jpg)
  - Official CIA panel diagrams (kryptos-panel-cipher.png, kryptos-panel-encoded-text.png)
  - Elonka Dunin's character-by-character transcription (https://www.elonka.com/kryptos/transcript.html)

Protocol:
  - Predeclared physical families (A, B, C, D) only; zero tuned constants.
  - Strict BC-only (BERLINCLOCK, 0-idx 63..73) selection -> ENE (EASTNORTHEAST, 0-idx 21..33) holdout.
  - Fixed-composition whole-pipeline null (B = 999 shuffles of K4 preserving exact multiset; denom = 1000).
  - Positive synthetic reconstruction (round-trip encryption + BC-only recovery -> 13/13 ENE holdout).
  - Single-process, <= 2 cores.
"""

import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

# Add repo root for k4.sculpture_layout verification
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from k4.data import K4_CIPHERTEXT as K4_CT  # noqa: E402
from k4.sculpture_layout import CIPHER_PANEL_ROWS as PANEL_ROWS  # noqa: E402

# ---------------------------------------------------------------------------
# Authoritative 28-row right-hand Vigenere tableau (verified against
# https://www.elonka.com/kryptos/transcript.html and CIA kryptos-panel-cipher.png)
# Row 1 and Row 28 have a leading blank cell at column 1 (' ').
# Row 15 ('N') has 32 characters (includes the substantiated physical extra 'L').
# All other rows have 31 characters.
# ---------------------------------------------------------------------------
TABLEAU_ROWS = [
    " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",   # Row  1 (top header, blank col 1)
    "AKRYPTOSABCDEFGHIJLMNQUVWXZKRYP",   # Row  2 (A)
    "BRYPTOSABCDEFGHIJLMNQUVWXZKRYPT",   # Row  3 (B)
    "CYPTOSABCDEFGHIJLMNQUVWXZKRYPTO",   # Row  4 (C)
    "DPTOSABCDEFGHIJLMNQUVWXZKRYPTOS",   # Row  5 (D)
    "ETOSABCDEFGHIJLMNQUVWXZKRYPTOSA",   # Row  6 (E)
    "FOSABCDEFGHIJLMNQUVWXZKRYPTOSAB",   # Row  7 (F)
    "GSABCDEFGHIJLMNQUVWXZKRYPTOSABC",   # Row  8 (G)
    "HABCDEFGHIJLMNQUVWXZKRYPTOSABCD",   # Row  9 (H)
    "IBCDEFGHIJLMNQUVWXZKRYPTOSABCDE",   # Row 10 (I)
    "JCDEFGHIJLMNQUVWXZKRYPTOSABCDEF",   # Row 11 (J)
    "KDEFGHIJLMNQUVWXZKRYPTOSABCDEFG",   # Row 12 (K)
    "LEFGHIJLMNQUVWXZKRYPTOSABCDEFGH",   # Row 13 (L) - right edge H
    "MFGHIJLMNQUVWXZKRYPTOSABCDEFGHI",   # Row 14 (M) - right edge I (end upper half)
    "NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",  # Row 15 (N) - 32 chars! Extra 'L' at col 32 (start lower half)
    "OHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",   # Row 16 (O) - right edge L (completes H-I-L-L)
    "PIJLMNQUVWXZKRYPTOSABCDEFGHIJLM",   # Row 17 (P)
    "QJLMNQUVWXZKRYPTOSABCDEFGHIJLMN",   # Row 18 (Q)
    "RLMNQUVWXZKRYPTOSABCDEFGHIJLMNQ",   # Row 19 (R)
    "SMNQUVWXZKRYPTOSABCDEFGHIJLMNQU",   # Row 20 (S)
    "TNQUVWXZKRYPTOSABCDEFGHIJLMNQUV",   # Row 21 (T)
    "UQUVWXZKRYPTOSABCDEFGHIJLMNQUVW",   # Row 22 (U)
    "VUVWXZKRYPTOSABCDEFGHIJLMNQUVWX",   # Row 23 (V)
    "WVWXZKRYPTOSABCDEFGHIJLMNQUVWXZ",   # Row 24 (W)
    "XWXZKRYPTOSABCDEFGHIJLMNQUVWXZK",   # Row 25 (X) - same height as K4 row 0 (OBKR)
    "YXZKRYPTOSABCDEFGHIJLMNQUVWXZKR",   # Row 26 (Y) - same height as K4 row 1 (UOXO...KSSO)
    "ZZKRYPTOSABCDEFGHIJLMNQUVWXZKRY",   # Row 27 (Z) - same height as K4 row 2 (TWTQ...BNYP)
    " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",   # Row 28 (bottom footer, blank col 1) - same height as K4 row 3
]

STD_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRY_ALPHA = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
ALPHABETS = {"STD": STD_ALPHA, "KRY": KRY_ALPHA}
ALPHA_IDX = {name: {ch: idx for idx, ch in enumerate(alph)} for name, alph in ALPHABETS.items()}

ENE_START, ENE_TEXT = 21, "EASTNORTHEAST"
BC_START, BC_TEXT = 63, "BERLINCLOCK"
ENE_IDX = list(range(ENE_START, ENE_START + len(ENE_TEXT)))
BC_IDX = list(range(BC_START, BC_START + len(BC_TEXT)))

# Verify physical panel and tableau invariants
assert len(PANEL_ROWS) == 28, f"Expected 28 left-panel rows, got {len(PANEL_ROWS)}"
assert len(TABLEAU_ROWS) == 28, f"Expected 28 right-panel rows, got {len(TABLEAU_ROWS)}"
assert len(K4_CT) == 97
for r_idx, row in enumerate(TABLEAU_ROWS, start=1):
    expected_len = 32 if r_idx == 15 else 31
    assert len(row) == expected_len, f"Row {r_idx} len {len(row)} != {expected_len}"
assert TABLEAU_ROWS[0][0] == " " and TABLEAU_ROWS[27][0] == " "
assert [TABLEAU_ROWS[r][-1] for r in (12, 13, 14, 15)] == ["H", "I", "L", "L"]
assert [TABLEAU_ROWS[r][-1] for r in (24, 25, 26, 27)] == ["K", "R", "Y", "D"]

# Build exact 1-indexed (row, col) coordinates for K4 on the left panel (rows 25..28, cols 1..31)
K4_COORDS = []
for i in range(97):
    if i < 4:
        K4_COORDS.append((25, 28 + i))
    elif i < 35:
        K4_COORDS.append((26, 1 + (i - 4)))
    elif i < 66:
        K4_COORDS.append((27, 1 + (i - 35)))
    else:
        K4_COORDS.append((28, 1 + (i - 66)))

# Cross-check K4_COORDS against PANEL_ROWS
reconstructed = "".join(PANEL_ROWS[r - 1][c - 1] for r, c in K4_COORDS)
assert reconstructed == K4_CT, "K4_COORDS mismatch against k4.sculpture_layout.PANEL_ROWS"


def resolve_cell(row_1idx: int, col_1idx: int, blank_rule: str) -> str:
    """Resolve a 1-indexed (row, col) on the 28-row tableau, handling blank col 1 on rows 1 & 28."""
    row_str = TABLEAU_ROWS[row_1idx - 1]
    # Wrap column cleanly within the row's physical width (31 for all rows except row 15 = 32)
    c0 = (col_1idx - 1) % len(row_str)
    ch = row_str[c0]
    if ch != " ":
        return ch
    if blank_rule == "blank_as_zero":
        return " "  # sentinel for 0-shift in whichever alphabet is active
    elif blank_rule == "blank_left_justify":
        # Treat footer/header as left-justified without the leading blank: col 1='A', ..., col 30='D', col 31='E'
        seq = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE"
        return seq[c0 % 31]
    elif blank_rule == "blank_inherit_above":
        # Inherit physically adjacent cell above (row 27 col 1 = 'Z'; for row 1 inherit row 2 col 1 = 'A')
        adj_row = row_1idx - 1 if row_1idx > 1 else 2
        return TABLEAU_ROWS[adj_row - 1][c0 % len(TABLEAU_ROWS[adj_row - 1])]
    else:
        raise ValueError(f"Unknown blank_rule: {blank_rule}")


def decrypt_stream(ct: str, key_chars: list[str], alpha_name: str, mode: str) -> str:
    """Decrypt ct under key_chars (' ' means 0-shift) with alphabet (STD/KRY) and mode (vig/beau/var)."""
    alph = ALPHABETS[alpha_name]
    idx = ALPHA_IDX[alpha_name]
    out = []
    for c_ch, k_ch in zip(ct, key_chars):
        ci = idx[c_ch]
        ki = 0 if k_ch == " " else idx[k_ch]
        if mode == "vig":
            pi = (ci - ki) % 26
        elif mode == "beau":
            pi = (ki - ci) % 26
        elif mode == "var":
            pi = (ci + ki) % 26
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append(alph[pi])
    return "".join(out)


def encrypt_stream(pt: str, key_chars: list[str], alpha_name: str, mode: str) -> str:
    """Exact inverse of decrypt_stream for positive synthetic reconstruction."""
    alph = ALPHABETS[alpha_name]
    idx = ALPHA_IDX[alpha_name]
    out = []
    for p_ch, k_ch in zip(pt, key_chars):
        pi = idx[p_ch]
        ki = 0 if k_ch == " " else idx[k_ch]
        if mode == "vig":
            ci = (pi + ki) % 26
        elif mode == "beau":
            ci = (ki - pi) % 26
        elif mode == "var":
            ci = (pi - ki) % 26
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append(alph[ci])
    return "".join(out)


def build_predeclared_schedules() -> list[dict]:
    """
    Build all predeclared, geometrically justified 97-char keystream schedules
    across Families A, B, C, and D. Deduplicates identical keystreams within each family.
    """
    schedules = []
    seen_per_family: dict[str, set[tuple[str, ...]]] = {f: set() for f in ("A", "B", "C", "D")}

    def add_sched(family: str, name: str, key_chars: list[str], note: str):
        assert len(key_chars) == 97
        sig = tuple(key_chars)
        if sig in seen_per_family[family]:
            return
        seen_per_family[family].add(sig)
        schedules.append({"family": family, "name": name, "key_chars": key_chars, "note": note})

    # ------------------------------------------------------------------
    # Family A: Same-Height Seam-Aligned Tableau Keystream (r_tab = r_ct)
    # ------------------------------------------------------------------
    for orient in ("fold_seam", "slide_mirror"):
        for dc in (-1, 0, 1):
            for blank_rule in ("blank_as_zero", "blank_left_justify", "blank_inherit_above"):
                kc = []
                for r, c in K4_COORDS:
                    c_base = c if orient == "fold_seam" else (32 - c)
                    c_tab = 1 + ((c_base - 1 + dc) % 31)
                    if blank_rule == "blank_left_justify" and r == 28:
                        seq = "ABCDEFGHIJKLMNOPQRSTUVWXYZABCDE"
                        kc.append(seq[(c_tab - 1) % 31])
                    else:
                        kc.append(resolve_cell(r, c_tab, blank_rule))
                add_sched(
                    "A",
                    f"A_{orient}_dc{dc:+d}_{blank_rule}",
                    kc,
                    f"Same-height row r=25..28, {orient}, dc={dc:+d}, {blank_rule}",
                )

    # Also test 30-col body-only alignment (excluding col 1 index letter, cols 2..31)
    for orient in ("fold_seam_body30", "slide_mirror_body30"):
        kc = []
        for r, c in K4_COORDS:
            body = TABLEAU_ROWS[r - 1][1:31]  # exact 30 body chars
            idx30 = (c - 1) % 30 if orient == "fold_seam_body30" else (30 - c) % 30
            kc.append(body[idx30])
        add_sched("A", f"A_{orient}", kc, f"Same-height 30-col body only ({orient})")

    # ------------------------------------------------------------------
    # Family B: Row-Index, Seam-Edge Column, and Extra-'L' / HILL Keys
    # ------------------------------------------------------------------
    # B1: Row-index letter at col 1 of rows 25..28 (X, Y, Z, blank)
    for r28_key, lbl in ((" ", "blank0"), ("Z", "inheritZ"), ("A", "A"), ("K", "K")):
        row_map = {25: "X", 26: "Y", 27: "Z", 28: r28_key}
        kc = [row_map[r] for r, _ in K4_COORDS]
        add_sched("B", f"B_row_index_{lbl}", kc, f"Row-constant col-1 index key (X,Y,Z,{lbl})")

    # B2: Seam-edge column (col 31) of rows 25..28 (K, R, Y, D)
    row_map_edge = {25: "K", 26: "R", 27: "Y", 28: "D"}
    add_sched("B", "B_seam_edge_rowconst_KRYD", [row_map_edge[r] for r, _ in K4_COORDS],
              "Row-constant seam-edge col-31 key (K,R,Y,D)")
    for phase in range(4):
        seq = "KRYD"
        kc = [seq[(i + phase) % 4] for i in range(97)]
        add_sched("B", f"B_seam_edge_periodic_KRYD_p{phase}", kc,
                  f"Periodic seam-edge key KRYD phase {phase}")

    # B3: Substantiated H-I-L-L right-edge anomaly (rows 13..16)
    row_map_hill = {25: "H", 26: "I", 27: "L", 28: "L"}
    add_sched("B", "B_hill_rowconst", [row_map_hill[r] for r, _ in K4_COORDS],
              "Row-constant HILL anomaly key (H,I,L,L)")
    for phase in range(4):
        seq = "HILL"
        kc = [seq[(i + phase) % 4] for i in range(97)]
        add_sched("B", f"B_hill_periodic_p{phase}", kc, f"Periodic HILL anomaly key phase {phase}")

    # ------------------------------------------------------------------
    # Family C: Upper/Lower Half Mirror & Top-4 Row Symmetry (14+14)
    # ------------------------------------------------------------------
    row_mappings = {
        "midline_mirror_4_3_2_1": {25: 4, 26: 3, 27: 2, 28: 1},
        "top4_1_2_3_4": {25: 1, 26: 2, 27: 3, 28: 4},
        "upper_bottom4_11_12_13_14": {25: 11, 26: 12, 27: 13, 28: 14},
        "lower_top4_15_16_17_18": {25: 15, 26: 16, 27: 17, 28: 18},
    }
    for map_name, rmap in row_mappings.items():
        for orient in ("fold_seam", "slide_mirror"):
            kc = []
            for r, c in K4_COORDS:
                rt = rmap[r]
                c_tab = c if orient == "fold_seam" else (32 - c)
                kc.append(resolve_cell(rt, c_tab, "blank_as_zero"))
            add_sched("C", f"C_{map_name}_{orient}", kc,
                      f"14+14 symmetry {map_name}, {orient}")

    # ------------------------------------------------------------------
    # Family D: Continuous Tableau Running Key from Physical Anchors
    # ------------------------------------------------------------------
    # D1: Linear stream starting at exact K4 start (row 25, col 28)
    tail_rows = "".join(TABLEAU_ROWS[24:28])  # rows 25..28 = 124 chars
    k4_start_stream_keep = tail_rows[27:]  # length 97 (includes row 28 col 1 blank!)
    assert len(k4_start_stream_keep) == 97
    add_sched("D", "D_linear_r25c28_blank0", list(k4_start_stream_keep),
              "Linear tableau stream from (25,28) through end of row 28 (blank=0)")

    # Skip blank version (wraps into row 1 col 2 'A' for 97th char)
    full_no_blank = "".join(TABLEAU_ROWS).replace(" ", "")
    # Find index of row 25 col 28 in full_no_blank
    prefix_24 = "".join(TABLEAU_ROWS[:24]).replace(" ", "")
    pos_r25c28 = len(prefix_24) + 27
    add_sched("D", "D_linear_r25c28_skipblank",
              [full_no_blank[(pos_r25c28 + i) % len(full_no_blank)] for i in range(97)],
              "Linear tableau stream from (25,28) skipping blank cells")

    # D2: Linear stream starting at row 25 col 1 (start of K4's 4-row band)
    add_sched("D", "D_linear_r25c1_blank0", list(tail_rows[:97]),
              "Linear tableau stream from row 25 col 1 (X row)")

    # D3: Linear stream starting at row 15 col 1 (N row, lower-half start with extra L)
    lower_half = "".join(TABLEAU_ROWS[14:28])
    add_sched("D", "D_linear_r15c1_with_extraL", list(lower_half[:97]),
              "Linear tableau stream from row 15 col 1 (N row, with extra L)")
    lower_half_no_extraL = TABLEAU_ROWS[14][:31] + "".join(TABLEAU_ROWS[15:28])
    add_sched("D", "D_linear_r15c1_no_extraL", list(lower_half_no_extraL[:97]),
              "Linear tableau stream from row 15 col 1 (extra L removed)")

    # D4: Vertical seam-adjacent column (rightmost char of all 28 rows) top-down & bottom-up
    seam_col = [row[-1] for row in TABLEAU_ROWS]  # 28 chars: D,P,T,O,...,H,I,L,L,...,K,R,Y,D
    for start_r, lbl in ((1, "r1"), (15, "r15"), (25, "r25")):
        s0 = start_r - 1
        kc_dn = [seam_col[(s0 + i) % 28] for i in range(97)]
        kc_up = [seam_col[(s0 - i) % 28] for i in range(97)]
        add_sched("D", f"D_seamcol_down_{lbl}", kc_dn, f"Seam-edge col read down from {lbl}")
        add_sched("D", f"D_seamcol_up_{lbl}", kc_up, f"Seam-edge col read up from {lbl}")

    return schedules


def build_all_configs(schedules: list[dict]) -> list[dict]:
    """Expand schedules x {STD, KRY} x {vig, beau, var} into concrete evaluation configs."""
    configs = []
    for s in schedules:
        for alpha_name in ("STD", "KRY"):
            for mode in ("vig", "beau", "var"):
                # Precompute integer shifts for fast null evaluation
                idx = ALPHA_IDX[alpha_name]
                k_int = [0 if ch == " " else idx[ch] for ch in s["key_chars"]]
                configs.append({
                    "id": f"{s['name']}|{alpha_name}|{mode}",
                    "family": s["family"],
                    "schedule": s["name"],
                    "alpha": alpha_name,
                    "mode": mode,
                    "key_chars": s["key_chars"],
                    "k_int": k_int,
                    "note": s["note"],
                })
    return configs


def evaluate_ct_fast(ct_ints_by_alpha: dict[str, list[int]],
                     ene_target_by_alpha: dict[str, list[int]],
                     bc_target_by_alpha: dict[str, list[int]],
                     configs: list[dict]):
    """
    Evaluate all configs on a ciphertext, performing strict BC-only selection
    and reporting the held-out ENE score of the BC-selected winner(s).
    Returns:
      - overall summary dict
      - per-family summary dict
      - full per-config scores (only when requested or for real K4)
    """
    best_bc_overall = -1
    best_ene_at_best_bc_overall = -1
    best_bc_configs_overall = []

    fam_best_bc = {f: -1 for f in ("A", "B", "C", "D")}
    fam_best_ene_at_best_bc = {f: -1 for f in ("A", "B", "C", "D")}
    fam_best_configs = {f: [] for f in ("A", "B", "C", "D")}

    all_scores = []

    for cfg in configs:
        a = cfg["alpha"]
        m = cfg["mode"]
        ct_i = ct_ints_by_alpha[a]
        k_i = cfg["k_int"]
        bc_t = bc_target_by_alpha[a]
        ene_t = ene_target_by_alpha[a]

        # Score BC (selection set)
        bc_hits = 0
        if m == "vig":
            for pos, targ in zip(BC_IDX, bc_t):
                if (ct_i[pos] - k_i[pos]) % 26 == targ:
                    bc_hits += 1
        elif m == "beau":
            for pos, targ in zip(BC_IDX, bc_t):
                if (k_i[pos] - ct_i[pos]) % 26 == targ:
                    bc_hits += 1
        else:  # var
            for pos, targ in zip(BC_IDX, bc_t):
                if (ct_i[pos] + k_i[pos]) % 26 == targ:
                    bc_hits += 1

        # Score ENE (holdout set)
        ene_hits = 0
        if m == "vig":
            for pos, targ in zip(ENE_IDX, ene_t):
                if (ct_i[pos] - k_i[pos]) % 26 == targ:
                    ene_hits += 1
        elif m == "beau":
            for pos, targ in zip(ENE_IDX, ene_t):
                if (k_i[pos] - ct_i[pos]) % 26 == targ:
                    ene_hits += 1
        else:  # var
            for pos, targ in zip(ENE_IDX, ene_t):
                if (ct_i[pos] + k_i[pos]) % 26 == targ:
                    ene_hits += 1

        all_scores.append((bc_hits, ene_hits, cfg["id"], cfg["family"]))

        # Overall BC-only selection
        if bc_hits > best_bc_overall:
            best_bc_overall = bc_hits
            best_ene_at_best_bc_overall = ene_hits
            best_bc_configs_overall = [(cfg["id"], bc_hits, ene_hits)]
        elif bc_hits == best_bc_overall:
            best_bc_configs_overall.append((cfg["id"], bc_hits, ene_hits))
            if ene_hits > best_ene_at_best_bc_overall:
                best_ene_at_best_bc_overall = ene_hits

        # Per-family BC-only selection
        fam = cfg["family"]
        if bc_hits > fam_best_bc[fam]:
            fam_best_bc[fam] = bc_hits
            fam_best_ene_at_best_bc[fam] = ene_hits
            fam_best_configs[fam] = [(cfg["id"], bc_hits, ene_hits)]
        elif bc_hits == fam_best_bc[fam]:
            fam_best_configs[fam].append((cfg["id"], bc_hits, ene_hits))
            if ene_hits > fam_best_ene_at_best_bc[fam]:
                fam_best_ene_at_best_bc[fam] = ene_hits

    mean_ene_at_best_bc_overall = sum(x[2] for x in best_bc_configs_overall) / len(best_bc_configs_overall)
    fam_summary = {}
    for f in ("A", "B", "C", "D"):
        tied = fam_best_configs[f]
        fam_summary[f] = {
            "best_bc": fam_best_bc[f],
            "n_tied_at_best_bc": len(tied),
            "max_ene_at_best_bc": fam_best_ene_at_best_bc[f],
            "mean_ene_at_best_bc": sum(x[2] for x in tied) / len(tied),
            "tied_configs": tied[:10],
        }

    overall_summary = {
        "best_bc": best_bc_overall,
        "n_tied_at_best_bc": len(best_bc_configs_overall),
        "max_ene_at_best_bc": best_ene_at_best_bc_overall,
        "mean_ene_at_best_bc": mean_ene_at_best_bc_overall,
        "tied_configs": best_bc_configs_overall[:15],
    }
    return overall_summary, fam_summary, all_scores


def run_positive_synthetic_control(configs: list[dict], rng: random.Random) -> list[dict]:
    """
    Positive synthetic reconstruction test:
    For one representative config from each family (A, B, C, D), generate a random
    97-char plaintext containing EASTNORTHEAST at 21..33 and BERLINCLOCK at 63..73,
    encrypt it, verify exact round-trip decryption, and run the EXACT BC-only selection
    pipeline to verify recovery of the planted config and 13/13 ENE holdout.
    """
    ene_target_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in ENE_TEXT] for a in ALPHABETS}
    bc_target_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in BC_TEXT] for a in ALPHABETS}

    reps = []
    for fam in ("A", "B", "C", "D"):
        # Pick a representative config from this family (prefer KRY vig)
        cand = next(c for c in configs if c["family"] == fam and c["alpha"] == "KRY" and c["mode"] == "vig")
        reps.append(cand)

    results = []
    for cfg in reps:
        pt_chars = [rng.choice(STD_ALPHA) for _ in range(97)]
        pt_chars[ENE_START:ENE_START + len(ENE_TEXT)] = list(ENE_TEXT)
        pt_chars[BC_START:BC_START + len(BC_TEXT)] = list(BC_TEXT)
        pt = "".join(pt_chars)

        ct = encrypt_stream(pt, cfg["key_chars"], cfg["alpha"], cfg["mode"])
        rt_pt = decrypt_stream(ct, cfg["key_chars"], cfg["alpha"], cfg["mode"])
        assert rt_pt == pt, f"Round-trip failed for {cfg['id']}"

        ct_ints_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in ct] for a in ALPHABETS}
        overall, fam_sum, _ = evaluate_ct_fast(ct_ints_by_alpha, ene_target_by_alpha, bc_target_by_alpha, configs)
        recovered_ids = [x[0] for x in overall["tied_configs"]]
        results.append({
            "family": cfg["family"],
            "planted_id": cfg["id"],
            "round_trip_exact": (rt_pt == pt),
            "overall_best_bc": overall["best_bc"],
            "overall_max_ene_at_best_bc": overall["max_ene_at_best_bc"],
            "planted_recovered_in_bc_winners": (cfg["id"] in recovered_ids),
            "n_tied_at_best_bc": overall["n_tied_at_best_bc"],
        })
    return results


def main():
    t0 = time.time()
    schedules = build_predeclared_schedules()
    configs = build_all_configs(schedules)

    fam_counts = Counter(c["family"] for c in configs)
    print(f"Predeclared schedules: {len(schedules)} | Total configs: {len(configs)} | Per family: {dict(fam_counts)}")

    ene_target_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in ENE_TEXT] for a in ALPHABETS}
    bc_target_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in BC_TEXT] for a in ALPHABETS}

    # 1. Positive synthetic control
    rng_ctrl = random.Random(20260401)
    pos_ctrl = run_positive_synthetic_control(configs, rng_ctrl)
    print("\n=== POSITIVE SYNTHETIC RECONSTRUCTION ===")
    for r in pos_ctrl:
        print(f"  Fam {r['family']} ({r['planted_id']}): round_trip={r['round_trip_exact']}, "
              f"best_BC={r['overall_best_bc']}/11, heldout_ENE={r['overall_max_ene_at_best_bc']}/13, "
              f"recovered={r['planted_recovered_in_bc_winners']}")
        assert r["round_trip_exact"] and r["overall_best_bc"] == 11 and r["overall_max_ene_at_best_bc"] == 13

    # 2. Real K4 evaluation
    k4_ints_by_alpha = {a: [ALPHA_IDX[a][ch] for ch in K4_CT] for a in ALPHABETS}
    real_overall, real_fam, all_scores = evaluate_ct_fast(
        k4_ints_by_alpha, ene_target_by_alpha, bc_target_by_alpha, configs
    )

    # Also record global diagnostics (max BC, max ENE, max BC+ENE) transparently
    max_bc_global = max(x[0] for x in all_scores)
    max_ene_global = max(x[1] for x in all_scores)
    max_joint_global = max(x[0] + x[1] for x in all_scores)
    top_joint = sorted(all_scores, key=lambda x: (x[0] + x[1], x[0], x[1]), reverse=True)[:10]

    print("\n=== REAL K4: BC-ONLY SELECTION -> ENE HOLDOUT ===")
    print(f"  Overall: best_BC={real_overall['best_bc']}/11 (ties={real_overall['n_tied_at_best_bc']}), "
          f"max_ENE_at_best_BC={real_overall['max_ene_at_best_bc']}/13, "
          f"mean_ENE_at_best_BC={real_overall['mean_ene_at_best_bc']:.3f}/13")
    for f in ("A", "B", "C", "D"):
        fs = real_fam[f]
        print(f"  Family {f} (n={fam_counts[f]}): best_BC={fs['best_bc']}/11 (ties={fs['n_tied_at_best_bc']}), "
              f"max_ENE_at_best_BC={fs['max_ene_at_best_bc']}/13, "
              f"mean_ENE_at_best_BC={fs['mean_ene_at_best_bc']:.3f}/13")

    # 3. Fixed-composition whole-pipeline null (B = 999 shuffles, denominator = 1000)
    B = 999
    rng_null = random.Random(424242)
    base_chars = list(K4_CT)

    ge_overall_bc = 0
    ge_overall_max_ene = 0
    ge_overall_mean_ene = 0
    ge_overall_joint = 0

    ge_fam_bc = {f: 0 for f in ("A", "B", "C", "D")}
    ge_fam_max_ene = {f: 0 for f in ("A", "B", "C", "D")}
    ge_fam_mean_ene = {f: 0 for f in ("A", "B", "C", "D")}

    null_overall_bc_dist = Counter()
    null_overall_max_ene_dist = Counter()

    for _ in range(B):
        shuf = base_chars[:]
        rng_null.shuffle(shuf)
        shuf_ints = {a: [ALPHA_IDX[a][ch] for ch in shuf] for a in ALPHABETS}
        n_ov, n_fam, n_all = evaluate_ct_fast(shuf_ints, ene_target_by_alpha, bc_target_by_alpha, configs)

        null_overall_bc_dist[n_ov["best_bc"]] += 1
        null_overall_max_ene_dist[n_ov["max_ene_at_best_bc"]] += 1

        if n_ov["best_bc"] >= real_overall["best_bc"]:
            ge_overall_bc += 1
        if n_ov["max_ene_at_best_bc"] >= real_overall["max_ene_at_best_bc"]:
            ge_overall_max_ene += 1
        if n_ov["mean_ene_at_best_bc"] >= real_overall["mean_ene_at_best_bc"] - 1e-12:
            ge_overall_mean_ene += 1
        if max(x[0] + x[1] for x in n_all) >= max_joint_global:
            ge_overall_joint += 1

        for f in ("A", "B", "C", "D"):
            if n_fam[f]["best_bc"] >= real_fam[f]["best_bc"]:
                ge_fam_bc[f] += 1
            if n_fam[f]["max_ene_at_best_bc"] >= real_fam[f]["max_ene_at_best_bc"]:
                ge_fam_max_ene[f] += 1
            if n_fam[f]["mean_ene_at_best_bc"] >= real_fam[f]["mean_ene_at_best_bc"] - 1e-12:
                ge_fam_mean_ene[f] += 1

    denom = B + 1
    p_overall = {
        "p_best_bc": (ge_overall_bc + 1) / denom,
        "p_max_ene_at_best_bc": (ge_overall_max_ene + 1) / denom,
        "p_mean_ene_at_best_bc": (ge_overall_mean_ene + 1) / denom,
        "p_max_joint_bc_plus_ene": (ge_overall_joint + 1) / denom,
        "counts_ge": {
            "best_bc": ge_overall_bc,
            "max_ene_at_best_bc": ge_overall_max_ene,
            "mean_ene_at_best_bc": ge_overall_mean_ene,
            "max_joint": ge_overall_joint,
        },
        "B": B,
        "denominator": denom,
    }

    p_fam = {}
    for f in ("A", "B", "C", "D"):
        p_fam[f] = {
            "p_best_bc": (ge_fam_bc[f] + 1) / denom,
            "p_max_ene_at_best_bc": (ge_fam_max_ene[f] + 1) / denom,
            "p_mean_ene_at_best_bc": (ge_fam_mean_ene[f] + 1) / denom,
            "counts_ge": {
                "best_bc": ge_fam_bc[f],
                "max_ene_at_best_bc": ge_fam_max_ene[f],
                "mean_ene_at_best_bc": ge_fam_mean_ene[f],
            },
        }

    elapsed = time.time() - t0
    print(f"\n=== FIXED-COMPOSITION WHOLE-PIPELINE NULL (B={B}, denom={denom}, {elapsed:.2f}s) ===")
    print(f"  Overall: p(best_BC)={p_overall['p_best_bc']:.4f}, "
          f"p(max_ENE|best_BC)={p_overall['p_max_ene_at_best_bc']:.4f}, "
          f"p(mean_ENE|best_BC)={p_overall['p_mean_ene_at_best_bc']:.4f}, "
          f"p(max_joint)={p_overall['p_max_joint_bc_plus_ene']:.4f}")
    for f in ("A", "B", "C", "D"):
        pf = p_fam[f]
        print(f"  Family {f}: p(best_BC)={pf['p_best_bc']:.4f}, "
              f"p(max_ENE|best_BC)={pf['p_max_ene_at_best_bc']:.4f}, "
              f"p(mean_ENE|best_BC)={pf['p_mean_ene_at_best_bc']:.4f}")

    # Inspect the decryption of the top BC-selected config(s) for reporting
    cfg_by_id = {c["id"]: c for c in configs}
    top_bc_details = []
    for cid, bc_h, ene_h in real_overall["tied_configs"]:
        c = cfg_by_id[cid]
        pt = decrypt_stream(K4_CT, c["key_chars"], c["alpha"], c["mode"])
        top_bc_details.append({
            "id": cid,
            "family": c["family"],
            "note": c["note"],
            "bc_hits": bc_h,
            "ene_hits": ene_h,
            "pt_ene_slice": pt[ENE_START:ENE_START + len(ENE_TEXT)],
            "pt_bc_slice": pt[BC_START:BC_START + len(BC_TEXT)],
        })

    out_data = {
        "meta": {
            "n_schedules": len(schedules),
            "n_configs": len(configs),
            "family_counts": dict(fam_counts),
            "B": B,
            "denominator": denom,
            "elapsed_sec": round(elapsed, 3),
        },
        "positive_synthetic_control": pos_ctrl,
        "real_k4": {
            "overall": real_overall,
            "per_family": real_fam,
            "global_diagnostics": {
                "max_bc": max_bc_global,
                "max_ene": max_ene_global,
                "max_joint_bc_plus_ene": max_joint_global,
                "top_10_joint": [
                    {"id": cid, "family": fam, "bc_hits": b, "ene_hits": e, "joint": b + e}
                    for b, e, cid, fam in top_joint
                ],
            },
            "top_bc_details": top_bc_details,
        },
        "whole_pipeline_null": {
            "overall": p_overall,
            "per_family": p_fam,
            "null_overall_bc_dist": dict(sorted(null_overall_bc_dist.items())),
            "null_overall_max_ene_dist": dict(sorted(null_overall_max_ene_dist.items())),
        },
    }

    out_path = Path(__file__).resolve().parent / "tableau_alignment_results.json"
    out_path.write_text(json.dumps(out_data, indent=2), encoding="utf-8")
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
