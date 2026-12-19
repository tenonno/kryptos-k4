"""Literary & Paper-and-Pencil Techniques Lab — Round 2 (Exp 6–10).

Tests 5 brand-new literary, physical, and human-executable hypotheses:

  Exp 6: Palimpsest Self-Reference & K0 Morse Binary Switch
         - Overlay other rows of the 28-row copper panel (K1-K3 CT & PT) as keys
         - Use K0 Morse dot/dash stream as a binary mode/step switch (Vig vs Beau,
           or key-advance 1 vs 2, or alphabet STD vs KRYPTOS)
  Exp 7: Vowel / Consonant Dual-Channel Linguistic Masking
         - Ciphertext-driven or plaintext-driven split where vowels (AEIOU / AEIOUY)
           and consonants use independent periodic keys or modes
  Exp 8: Antipodes (Mirror / Zipper-Fold / Center-Symmetric / Self-Reverse Key)
         - Fold 97 chars around center (idx 48), zipper-interleave halves from
           opposite ends, or use reversed K4 / shifted K4 as running key
  Exp 9: Ancient Greek Boustrophedon (Ox-Plowing) Serpentine Reading
         - Sculpture's exact 4-row K4 layout (4+31+31+31) and all grid widths w=3..31
           read in alternating left-right / right-left (horizontal & vertical) x Sub
  Exp 10: Alternating Mode/Alphabet Hybrid & Nihilist-Style Coordinate Mixing
         - Alternate between (Vig/Beau/VBeau) or (STD/KRYPTOS) every 1..6 chars
         - 2x13 / 5x5 / base-5 coordinate addition with keywords
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import build_k123_payload
from k4.sculpture_layout import CIPHER_PANEL_ROWS
from k4.stats import index_of_coincidence, monogram_log_likelihood

N = len(K4_CIPHERTEXT)  # 97
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
CRIB_LIST = [CRIB_CHARS[int(p)] for p in CRIB_POS]
E_MASK = CRIB_POS < 40
B_MASK = CRIB_POS >= 40

ALPHAS = {"STD": STD_ALPHABET, "KRY": KRYPTOS_ALPHABET}
A_IDX = {name: {ch: i for i, ch in enumerate(a)} for name, a in ALPHAS.items()}
CT_NUM = {name: np.array([A_IDX[name][c] for c in K4_CIPHERTEXT], dtype=np.int16) for name in ALPHAS}
PT_CRIB_NUM = {name: np.array([A_IDX[name][c] for c in CRIB_LIST], dtype=np.int16) for name in ALPHAS}
MODES = ("vig", "beau", "vbeau")

KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
    "WELTZEITUHR", "EASTNORTHEAST", "POINT", "COMPASS", "ANTIPODES",
    "SHADOW", "LIGHT", "IQLUSION", "LAYERTWO", "LODESTONE", "YAR",
]

MORSE_MAP = {
    "A": ".-", "B": "-...", "C": "-.-.", "D": "-..", "E": ".", "F": "..-.",
    "G": "--.", "H": "....", "I": "..", "J": ".---", "K": "-.-", "L": ".-..",
    "M": "--", "N": "-.", "O": "---", "P": ".--.", "Q": "--.-", "R": ".-.",
    "S": "...", "T": "-", "U": "..-", "V": "...-", "W": ".--", "X": "-..-",
    "Y": "-.--", "Z": "--..",
}
K0_MORSE_TEXT = "VIRTUALLYINVISIBLESHADOWFORCESLUCIDMEMORYTISYOURPOSITIONSOSRQDIGETALINTERPRETATU"


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def decrypt_array(ct_arr: np.ndarray, key: np.ndarray, mode: str) -> np.ndarray:
    p = len(key)
    ks = key[np.arange(len(ct_arr)) % p]
    if mode == "vig":
        return (ct_arr - ks) % 26
    if mode == "beau":
        return (ks - ct_arr) % 26
    return (ct_arr + ks) % 26


def eval_perm_periodic(perm: list[int], periods: range, order: str = "both") -> dict:
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "ll": -99.0, "meta": ""}
    pos_ct = np.array(perm, dtype=np.int32)
    crib_ct_pos = pos_ct[CRIB_POS]
    eval_count = 0

    key_pos_options = []
    if order in ("trans_sub", "both"):
        key_pos_options.append(("T->S", crib_ct_pos))
    if order in ("sub_trans", "both"):
        key_pos_options.append(("S->T", CRIB_POS))

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_at_crib = ct_all[crib_ct_pos]
        pt_at_crib = PT_CRIB_NUM[alpha_name]
        for mode in MODES:
            if mode == "vig":
                req_k = (ct_at_crib - pt_at_crib) % 26
            elif mode == "beau":
                req_k = (ct_at_crib + pt_at_crib) % 26
            else:
                req_k = (pt_at_crib - ct_at_crib) % 26

            for tag, kpos_crib in key_pos_options:
                for p in periods:
                    eval_count += 1
                    residues = kpos_crib % p
                    total_match = 0
                    key = np.zeros(p, dtype=np.int16)
                    for r in range(p):
                        mask = residues == r
                        if np.any(mask):
                            bc = np.bincount(req_k[mask], minlength=26)
                            kv = int(np.argmax(bc))
                            key[r] = kv
                            total_match += int(bc[kv])
                    if total_match >= best["matches"]:
                        cv_key = np.full(p, -1, dtype=np.int16)
                        for r in range(p):
                            m_e = (residues == r) & E_MASK
                            if np.any(m_e):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[m_e], minlength=26)))
                        cv_hits = sum(
                            1 for idx_c in range(24)
                            if B_MASK[idx_c] and cv_key[residues[idx_c]] == req_k[idx_c]
                        )
                        if (total_match, cv_hits) > (best["matches"], best["cv"]):
                            if tag == "T->S":
                                mid = decrypt_array(ct_all, key, mode)
                                pt_arr = mid[pos_ct]
                            else:
                                ks = key[np.arange(N) % p]
                                ct_re = ct_all[pos_ct]
                                if mode == "vig":
                                    pt_arr = (ct_re - ks) % 26
                                elif mode == "beau":
                                    pt_arr = (ks - ct_re) % 26
                                else:
                                    pt_arr = (ct_re + ks) % 26
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": total_match,
                                "cv": cv_hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "ll": round(monogram_log_likelihood(pt_str), 4),
                                "meta": f"{alpha_name}/{mode}/{tag}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }
    best["evals"] = eval_count
    return best


# ---------------------------------------------------------------------------
# Exp 6: Palimpsest Self-Reference & K0 Morse Binary Switch
# ---------------------------------------------------------------------------

def run_exp6() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best_overlay = {"matches": -1, "ioc": 0.0, "meta": ""}
    best_morse = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    # 6A: Palimpsest overlay — slide a 97-char window over K1-K3 CT, K1-K3 PT, and full panel
    payload = build_k123_payload()
    panel_alpha = "".join(ch for row in CIPHER_PANEL_ROWS[:25] for ch in row if ch in STD_ALPHABET)
    pt_all = payload["k1"]["plaintext"] + payload["k2"]["plaintext"] + payload["k3"]["plaintext"]
    sources = [
        ("panel_ct", panel_alpha),
        ("panel_ct_rev", panel_alpha[::-1]),
        ("k123_pt", pt_all),
        ("k123_pt_rev", pt_all[::-1]),
        ("k0_text", (K0_MORSE_TEXT * 3)),
    ]

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]
        for sname, stext in sources:
            s_arr = np.array([amap[c] for c in stext], dtype=np.int16)
            for off in range(0, len(s_arr) - N + 1):
                k_win = s_arr[off : off + N]
                kc = k_win[CRIB_POS]
                for mode in MODES:
                    # Also test with constant Caesar shift 0..25 (checks all 26 shifts in 1 bincount!)
                    total_evals += 26
                    if mode == "vig":
                        diffs = (ct_c - pt_c - kc) % 26
                    elif mode == "beau":
                        diffs = (ct_c + pt_c - kc) % 26
                    else:
                        diffs = (pt_c - ct_c - kc) % 26
                    bc = np.bincount(diffs, minlength=26)
                    sh = int(np.argmax(bc))
                    hits = int(bc[sh])
                    if hits > best_overlay["matches"]:
                        ks = (k_win + sh) % 26
                        pt_arr = decrypt_array(ct_all, ks, mode)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best_overlay = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "ll": round(monogram_log_likelihood(pt_str), 4),
                            "source": f"{sname}@{off}",
                            "meta": f"{alpha_name}/{mode}/shift={sh}",
                            "sample": pt_str,
                        }

    # 6B: K0 Morse dot/dash stream as binary switch:
    #   - dot (0) -> advance key by 1, dash (1) -> advance key by 2 (or 0 = hold)
    #   - dot (0) -> Vig, dash (1) -> Beau (two-mode switch)
    morse_bits = [0 if ch == "." else 1 for c in K0_MORSE_TEXT for ch in MORSE_MAP[c]]
    for start in range(0, min(120, len(morse_bits) - N)):
        bits = morse_bits[start : start + N]
        # Advance-by-(1+bit) or (bit) key index schedule
        for sched_name, step_fn in [
            ("adv12", lambda b: 1 + b),
            ("adv01", lambda b: b),
            ("adv10", lambda b: 1 - b),
        ]:
            k_idx_seq = []
            acc = 0
            for b in bits:
                k_idx_seq.append(acc)
                acc += step_fn(b)
            kpos_crib = np.array([k_idx_seq[int(p)] for p in CRIB_POS], dtype=np.int32)
            for alpha_name, alpha in ALPHAS.items():
                ct_c = CT_NUM[alpha_name][CRIB_POS]
                pt_c = PT_CRIB_NUM[alpha_name]
                for mode in MODES:
                    req_k = (ct_c - pt_c) % 26 if mode == "vig" else ((ct_c + pt_c) % 26 if mode == "beau" else (pt_c - ct_c) % 26)
                    for p in range(2, 12):
                        total_evals += 1
                        res = kpos_crib % p
                        hits = 0
                        for r in range(p):
                            m = res == r
                            if np.any(m):
                                hits += int(np.max(np.bincount(req_k[m], minlength=26)))
                        if hits > best_morse["matches"]:
                            # CV
                            cv_key = np.full(p, -1, dtype=np.int16)
                            key = np.zeros(p, dtype=np.int16)
                            for r in range(p):
                                m = res == r
                                if np.any(m):
                                    key[r] = int(np.argmax(np.bincount(req_k[m], minlength=26)))
                                me = m & E_MASK
                                if np.any(me):
                                    cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                            cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                            k_full = np.array([key[k_idx_seq[i] % p] for i in range(N)], dtype=np.int16)
                            pt_arr = decrypt_array(CT_NUM[alpha_name], k_full, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best_morse = {
                                "matches": hits,
                                "cv": cv,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"morse_{sched_name}@{start}/{alpha_name}/{mode}/p={p}",
                                "key": "".join(alpha[v] for v in key),
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 6: Palimpsest Self-Reference & K0 Morse Binary Switch",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_overlay": best_overlay,
        "best_morse": best_morse,
    }


# ---------------------------------------------------------------------------
# Exp 7: Vowel / Consonant Dual-Channel Linguistic Masking
# ---------------------------------------------------------------------------

def run_exp7() -> dict:
    """Test dual-channel cipher where vowels and consonants use separate keys/modes.

    Channel assignment tested:
      A) Ciphertext-driven: CT[i] in VOWELS -> channel 0, else channel 1
         (advance each channel's own key counter independently, OR use global i % p)
      B) Plaintext-driven: PT[i] in VOWELS -> channel 0, else channel 1
         (each channel has its own periodic key p0, p1 in 1..6)
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    for vset_name, vset in [("AEIOU", set("AEIOU")), ("AEIOUY", set("AEIOUY"))]:
        # Channel A: Ciphertext-driven
        ct_is_v = np.array([1 if ch in vset else 0 for ch in K4_CIPHERTEXT], dtype=np.int32)
        # Local counter per channel
        ch0_cnt = np.cumsum(ct_is_v == 0) - 1
        ch1_cnt = np.cumsum(ct_is_v == 1) - 1
        ct_local_idx = np.where(ct_is_v == 0, ch0_cnt, ch1_cnt)

        # Channel B: Plaintext-driven (on cribs we know exact vowel/consonant status!)
        pt_crib_is_v = np.array([1 if ch in vset else 0 for ch in CRIB_LIST], dtype=np.int32)

        for alpha_name, alpha in ALPHAS.items():
            ct_all = CT_NUM[alpha_name]
            ct_c = ct_all[CRIB_POS]
            pt_c = PT_CRIB_NUM[alpha_name]

            for m0, m1 in itertools.product(MODES, MODES):
                # Mode per channel
                req_k_v0 = (ct_c - pt_c) % 26 if m0 == "vig" else ((ct_c + pt_c) % 26 if m0 == "beau" else (pt_c - ct_c) % 26)
                req_k_v1 = (ct_c - pt_c) % 26 if m1 == "vig" else ((ct_c + pt_c) % 26 if m1 == "beau" else (pt_c - ct_c) % 26)

                for driver, ch_crib, idx_mode_list in [
                    ("CT_drv", ct_is_v[CRIB_POS], [("global", CRIB_POS), ("local", ct_local_idx[CRIB_POS])]),
                    ("PT_drv", pt_crib_is_v, [("global", CRIB_POS)]),
                ]:
                    req_k = np.where(ch_crib == 0, req_k_v0, req_k_v1)
                    for idx_tag, pos_vec in idx_mode_list:
                        for p0 in range(1, 7):
                            for p1 in range(1, 7):
                                if p0 + p1 > 9:  # avoid trivial overfitting (<=9 total key slots for 24 cribs)
                                    continue
                                total_evals += 1
                                hits = 0
                                cv_hits = 0
                                # Channel 0
                                c0_mask = ch_crib == 0
                                c1_mask = ch_crib == 1
                                k0 = np.zeros(p0, dtype=np.int16)
                                k1 = np.zeros(p1, dtype=np.int16)
                                for ch_id, cmask, p, karr in ((0, c0_mask, p0, k0), (1, c1_mask, p1, k1)):
                                    for r in range(p):
                                        m = cmask & ((pos_vec % p) == r)
                                        if np.any(m):
                                            bc = np.bincount(req_k[m], minlength=26)
                                            kv = int(np.argmax(bc))
                                            karr[r] = kv
                                            hits += int(bc[kv])
                                        me = m & E_MASK
                                        mb = m & B_MASK
                                        if np.any(me) and np.any(mb):
                                            kv_e = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                                            cv_hits += int(np.sum(req_k[mb] == kv_e))

                                if (hits, cv_hits) > (best["matches"], best["cv"]):
                                    ioc = 0.0
                                    sample = ""
                                    if driver == "CT_drv":
                                        # Reconstruct full plaintext
                                        pt_out = np.zeros(N, dtype=np.int16)
                                        for i in range(N):
                                            ch_id = ct_is_v[i]
                                            pos_i = i if idx_tag == "global" else ct_local_idx[i]
                                            kv = k0[pos_i % p0] if ch_id == 0 else k1[pos_i % p1]
                                            md = m0 if ch_id == 0 else m1
                                            cval = ct_all[i]
                                            pt_out[i] = (cval - kv) % 26 if md == "vig" else ((kv - cval) % 26 if md == "beau" else (cval + kv) % 26)
                                        sample = "".join(alpha[v] for v in pt_out)
                                        ioc = round(index_of_coincidence(sample), 5)
                                    best = {
                                        "matches": hits,
                                        "cv": cv_hits,
                                        "ioc": ioc,
                                        "meta": f"{vset_name}/{driver}/{idx_tag}/{alpha_name}/{m0}+{m1}/p={p0}+{p1}",
                                        "keys": f"{''.join(alpha[v] for v in k0)} | {''.join(alpha[v] for v in k1)}",
                                        "sample": sample,
                                    }

    return {
        "name": "Exp 7: Vowel / Consonant Dual-Channel Linguistic Masking",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 8: Antipodes (Mirror / Zipper-Fold / Center-Symmetric / Self-Reverse Key)
# ---------------------------------------------------------------------------

def run_exp8() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best_perm = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}
    best_selfkey = {"matches": -1, "ioc": 0.0, "meta": ""}

    # 8A: Mirror & Zipper-fold permutations around center or arbitrary pivot
    perms: list[tuple[str, list[int]]] = []
    # Zipper from outside-in: 0, 96, 1, 95, 2, 94, ...
    zip_out = []
    lo, hi = 0, N - 1
    while lo <= hi:
        zip_out.append(lo)
        if lo != hi:
            zip_out.append(hi)
        lo += 1
        hi -= 1
    perms.append(("zipper_out_in", zip_out))
    perms.append(("zipper_out_in_inv", invert_perm(zip_out)))
    perms.append(("zipper_in_out", list(reversed(zip_out))))
    perms.append(("zipper_in_out_inv", invert_perm(list(reversed(zip_out)))))

    # Fold at every pivot c in 10..87: interleave left (forward or backward) & right (forward or backward)
    for piv in range(10, 88):
        left_f = list(range(0, piv))
        left_r = list(reversed(left_f))
        right_f = list(range(piv, N))
        right_r = list(reversed(right_f))
        for tag, L, R in [
            ("LF_RF", left_f, right_f),
            ("LF_RR", left_f, right_r),
            ("LR_RF", left_r, right_f),
            ("LR_RR", left_r, right_r),
        ]:
            merged = []
            for a, b in itertools.zip_longest(L, R):
                if a is not None:
                    merged.append(a)
                if b is not None:
                    merged.append(b)
            perms.append((f"fold_{piv}_{tag}", merged))
            perms.append((f"fold_{piv}_{tag}_inv", invert_perm(merged)))

    seen = set()
    uniq = []
    for name, p in perms:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq.append((name, p))

    for name, p in uniq:
        res = eval_perm_periodic(p, range(1, 12), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best_perm["matches"], best_perm["cv"], best_perm["ioc"]):
            best_perm = {**res, "transform": name}

    # 8B: Self-reverse & cyclic-shifted K4 ciphertext as its own running key (Antipodes echo)
    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_c = ct_all[CRIB_POS]
        pt_c = PT_CRIB_NUM[alpha_name]
        ct_rev = ct_all[::-1]
        for base_name, base_k in [("self_fwd", ct_all), ("self_rev", ct_rev)]:
            for rot in range(N):
                k_rot = np.roll(base_k, rot)
                kc = k_rot[CRIB_POS]
                for mode in MODES:
                    total_evals += 26
                    if mode == "vig":
                        diffs = (ct_c - pt_c - kc) % 26
                    elif mode == "beau":
                        diffs = (ct_c + pt_c - kc) % 26
                    else:
                        diffs = (pt_c - ct_c - kc) % 26
                    bc = np.bincount(diffs, minlength=26)
                    sh = int(np.argmax(bc))
                    hits = int(bc[sh])
                    if hits > best_selfkey["matches"]:
                        ks = (k_rot + sh) % 26
                        pt_arr = decrypt_array(ct_all, ks, mode)
                        pt_str = "".join(alpha[v] for v in pt_arr)
                        best_selfkey = {
                            "matches": hits,
                            "ioc": round(index_of_coincidence(pt_str), 5),
                            "meta": f"{base_name}_rot{rot}/{alpha_name}/{mode}/sh={sh}",
                            "sample": pt_str,
                        }

    return {
        "name": "Exp 8: Antipodes (Mirror / Zipper-Fold / Self-Reverse Key)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_perm": best_perm,
        "best_selfkey": best_selfkey,
    }


# ---------------------------------------------------------------------------
# Exp 9: Ancient Greek Boustrophedon (Ox-Plowing) Serpentine Reading x Sub
# ---------------------------------------------------------------------------

def boustrophedon_horiz(n: int, cols: int, start_rev: bool = False) -> list[int]:
    rows = (n + cols - 1) // cols
    out: list[int] = []
    for r in range(rows):
        row_idx = [r * cols + c for c in range(cols) if r * cols + c < n]
        if (r % 2 == 1) ^ start_rev:
            row_idx.reverse()
        out.extend(row_idx)
    return out


def boustrophedon_vert(n: int, cols: int, start_rev: bool = False) -> list[int]:
    rows = (n + cols - 1) // cols
    out: list[int] = []
    for c in range(cols):
        col_idx = [r * cols + c for r in range(rows) if r * cols + c < n]
        if (c % 2 == 1) ^ start_rev:
            col_idx.reverse()
        out.extend(col_idx)
    return out


def run_exp9() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    perms: list[tuple[str, list[int]]] = []

    # Exact physical sculpture 4-row layout of K4: [0..3] (len 4), [4..34] (31), [35..65] (31), [66..96] (31)
    phys_rows = [list(range(0, 4)), list(range(4, 35)), list(range(35, 66)), list(range(66, 97))]
    # Test all 16 combinations of reversing each physical row, plus bottom-to-top row order
    for rev_mask in range(16):
        for row_ord_name, rord in [("top2bot", [0, 1, 2, 3]), ("bot2top", [3, 2, 1, 0])]:
            p = []
            for ri in rord:
                row = list(phys_rows[ri])
                if (rev_mask >> ri) & 1:
                    row.reverse()
                p.extend(row)
            perms.append((f"phys4_{row_ord_name}_m{rev_mask:04b}", p))
            perms.append((f"phys4_{row_ord_name}_m{rev_mask:04b}_inv", invert_perm(p)))

    # Horizontal & Vertical Boustrophedon for all widths w=3..31
    for w in range(3, 32):
        for srev in (False, True):
            ph = boustrophedon_horiz(N, w, start_rev=srev)
            pv = boustrophedon_vert(N, w, start_rev=srev)
            perms.append((f"boustro_H_w{w}_r{int(srev)}", ph))
            perms.append((f"boustro_H_w{w}_r{int(srev)}_inv", invert_perm(ph)))
            perms.append((f"boustro_V_w{w}_r{int(srev)}", pv))
            perms.append((f"boustro_V_w{w}_r{int(srev)}_inv", invert_perm(pv)))

    seen = set()
    uniq = []
    for name, p in perms:
        tp = tuple(p)
        if tp not in seen:
            seen.add(tp)
            uniq.append((name, p))

    for name, p in uniq:
        res = eval_perm_periodic(p, range(1, 13), order="both")
        total_evals += res["evals"]
        if (res["matches"], res["cv"], res["ioc"]) > (best["matches"], best["cv"], best["ioc"]):
            best = {**res, "route": name}

    return {
        "name": "Exp 9: Ancient Greek Boustrophedon & Physical 4-Row Layout x Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_routes": len(uniq),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 10: Alternating Mode/Alphabet Hybrid & Base-5/2x13 Coordinate Mixing
# ---------------------------------------------------------------------------

def run_exp10() -> dict:
    """Test alternating cipher modes/alphabets (e.g., even=Vig, odd=Beau; or even=STD, odd=KRY)
    and Nihilist-style coordinate addition on 2x13 and 5x5/base-5 grids.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best_alt = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}
    best_coord = {"matches": -1, "ioc": 0.0, "meta": ""}

    # 10A: Alternating mode/alphabet with cycle length c in 2..4 and key period p in 2..10
    mode_pairs = [
        (("STD", "vig"), ("STD", "beau")),
        (("STD", "vig"), ("STD", "vbeau")),
        (("STD", "beau"), ("STD", "vbeau")),
        (("KRY", "vig"), ("KRY", "beau")),
        (("KRY", "vig"), ("KRY", "vbeau")),
        (("KRY", "beau"), ("KRY", "vbeau")),
        (("STD", "vig"), ("KRY", "vig")),
        (("STD", "beau"), ("KRY", "beau")),
        (("STD", "vig"), ("KRY", "beau")),
        (("KRY", "vig"), ("STD", "beau")),
    ]

    for (a0, m0), (a1, m1) in mode_pairs:
        # Compute required key value under (a0, m0) and (a1, m1) at each crib position
        def req_vec(aname: str, mode: str) -> np.ndarray:
            c = CT_NUM[aname][CRIB_POS]
            p = PT_CRIB_NUM[aname]
            if mode == "vig":
                return (c - p) % 26
            if mode == "beau":
                return (c + p) % 26
            return (p - c) % 26

        rk0 = req_vec(a0, m0)
        rk1 = req_vec(a1, m1)

        # Switch pattern: every `block` chars (block=1..6), switch between spec 0 and spec 1
        for block in range(1, 7):
            for phase in range(block):
                sel_crib = ((CRIB_POS + phase) // block) % 2
                # Use unified key value in 0..25 (or letter-matched across STD/KRY)
                req_k = np.where(sel_crib == 0, rk0, rk1)
                for p in range(2, 11):
                    total_evals += 1
                    res = CRIB_POS % p
                    hits = 0
                    key = np.zeros(p, dtype=np.int16)
                    for r in range(p):
                        m = res == r
                        if np.any(m):
                            bc = np.bincount(req_k[m], minlength=26)
                            kv = int(np.argmax(bc))
                            key[r] = kv
                            hits += int(bc[kv])
                    if hits >= max(best_alt["matches"], 15):
                        cv_key = np.full(p, -1, dtype=np.int16)
                        for r in range(p):
                            me = (res == r) & E_MASK
                            if np.any(me):
                                cv_key[r] = int(np.argmax(np.bincount(req_k[me], minlength=26)))
                        cv = sum(1 for i in range(24) if B_MASK[i] and cv_key[res[i]] == req_k[i])
                        if (hits, cv) > (best_alt["matches"], best_alt["cv"]):
                            # Reconstruct full plaintext
                            pt_chars = []
                            for i in range(N):
                                use1 = ((i + phase) // block) % 2
                                an, md = (a1, m1) if use1 else (a0, m0)
                                cval = CT_NUM[an][i]
                                kv = key[i % p]
                                pv = (cval - kv) % 26 if md == "vig" else ((kv - cval) % 26 if md == "beau" else (cval + kv) % 26)
                                pt_chars.append(ALPHAS[an][pv])
                            pt_str = "".join(pt_chars)
                            best_alt = {
                                "matches": hits,
                                "cv": cv,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{a0}/{m0} <-> {a1}/{m1} blk={block} ph={phase} p={p}",
                                "sample": pt_str,
                            }

    # 10B: 2x13 Nihilist-style coordinate cipher (row in {0,1}, col in 0..12):
    # C_row = (P_row ^ K_row), C_col = (P_col +/- K_col) mod 13
    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        ct_r, ct_c = ct_all // 13, ct_all % 13
        pt_cr, pt_cc = PT_CRIB_NUM[alpha_name] // 13, PT_CRIB_NUM[alpha_name] % 13
        ct_cr, ct_cc = ct_r[CRIB_POS], ct_c[CRIB_POS]
        for col_mode in ("sub", "add"):
            req_kr = ct_cr ^ pt_cr
            req_kc = (ct_cc - pt_cc) % 13 if col_mode == "sub" else (ct_cc + pt_cc) % 13
            req_pair = req_kr * 13 + req_kc  # 0..25
            for p in range(2, 13):
                total_evals += 1
                res = CRIB_POS % p
                hits = 0
                key = np.zeros(p, dtype=np.int16)
                for r in range(p):
                    m = res == r
                    if np.any(m):
                        bc = np.bincount(req_pair[m], minlength=26)
                        kv = int(np.argmax(bc))
                        key[r] = kv
                        hits += int(bc[kv])
                if hits > best_coord["matches"]:
                    pt_out = []
                    for i in range(N):
                        kr, kc = key[i % p] // 13, key[i % p] % 13
                        pr = ct_r[i] ^ kr
                        pc = (ct_c[i] - kc) % 13 if col_mode == "sub" else (kc - ct_c[i]) % 13
                        pt_out.append(alpha[pr * 13 + pc])
                    pt_str = "".join(pt_out)
                    best_coord = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"2x13_{alpha_name}_{col_mode}/p={p}",
                        "sample": pt_str,
                    }

    return {
        "name": "Exp 10: Alternating Mode/Alphabet Hybrid & 2x13 Coordinate Mixing",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best_alt": best_alt,
        "best_coord": best_coord,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp6, run_exp7, run_exp8, run_exp9, run_exp10):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 NEW EXPERIMENTS (EXP 6-10) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results2.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
