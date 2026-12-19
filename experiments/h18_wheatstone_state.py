"""Experiment H18: British Wheatstone Cryptograph (27/26 Clockwork Dial)
& Nonlinear State-Transition Autokey for Kryptos K4.

Part A: British Wheatstone Cryptograph (27-char outer plaintext dial with '+'
        space vs 26-char inner ciphertext dial, geared 27:26 like a clock).
  - Tests 14 alphabets (STD, KRYPTOS, PALIMPSEST, ABSCISSA, BERLINCLOCK,
    MENGENLEHREUHR, EASTNORTHEAST, SHADOW, CLOCK, SANBORN, SCHEIDT,
    WELTZEITUHR, STD_REV, KRYPTOS_REV) for all 14x14 = 196 (outer, inner)
    dial pairs across all 27x26 = 702 initial hand alignments.
  - Tests 4 mechanical stepping variants:
      1. cw_26:    Clockwise decryption (d = (pos_c - cur_c) % 26 or 26; cur_p += d mod 27)
      2. ccw_26:   Counter-clockwise decryption (d = (cur_c - pos_c) % 26 or 26; cur_p -= d mod 27)
      3. cw_0:     Clockwise with d=0 allowed on double CT (d = (pos_c - cur_c) % 26)
      4. swapped:  27-char CT / 26-char PT (Wheatstone encryption applied as decryption,
                   guaranteeing 26-letter plaintext output)
  - Also performs an outer-dial-independent crib bijection check for each inner dial.

Part B: Nonlinear State-Transition Autokey (6 modes: Vigenere, Beaufort, Variant x STD, KRYPTOS).
  - B1: Vowel/Consonant trigger (AEIOU) on PT or CT:
        S <- (S + a) mod 26 if vowel else (S + b) mod 26; all a, b, S0 in 0..25.
  - B2: First-half / Second-half alphabet trigger (pos < 13 vs >= 13) on PT or CT:
        S <- (S + a) mod 26 if pos < 13 else (S + b) mod 26; all a, b, S0 in 0..25.
  - B3: Multiplicative / LCG shift recurrence:
        S[i+1] = (a * S[i] + b) mod 26; all a, b, S0 in 0..25.
  - B4: Running-sum autokey:
        Pure: S[i+1] = (S[i] + PT[i]) mod 26 or (S[i] + CT[i]) mod 26; all S0 in 0..25.
        Generalized: S[i+1] = (S[i] +/- X[i] + c) mod 26; all S0, c in 0..25.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    chi_squared_english,
    index_of_coincidence,
    make_keyed_alphabet,
    recover_key_stream,
)

CRIB_POSITIONS = sorted(CRIB_CHARS.keys())
VOWELS = set("AEIOU")


@dataclass
class Candidate:
    family: str
    subfamily: str
    params: str
    crib_hits: int
    ioc: float
    chi2: float
    plaintext: str


# ---------------------------------------------------------------------------
# Self-tests to verify exact cipher mechanics
# ---------------------------------------------------------------------------

def wheatstone_encrypt_ref(
    plaintext: str,
    outer_27: str,
    inner_26: str,
    p0: int = 0,
    c0: int = 0,
) -> str:
    """Reference clockwise Wheatstone encryption (no consecutive identical PT chars)."""
    p_idx = {ch: i for i, ch in enumerate(outer_27)}
    cur_p = p0 % 27
    cur_c = c0 % 26
    out: list[str] = []
    for ch in plaintext:
        target = p_idx[ch]
        d = (target - cur_p) % 27
        if d == 0:
            raise ValueError("Consecutive identical PT char requires '+' separator in Wheatstone")
        cur_p = target
        cur_c = (cur_c + d) % 26
        out.append(inner_26[cur_c])
    return "".join(out)


def wheatstone_decrypt_ref(
    ciphertext: str,
    outer_27: str,
    inner_26: str,
    p0: int = 0,
    c0: int = 0,
    mode: str = "cw_26",
) -> str:
    """Reference Wheatstone decryption."""
    c_idx = {ch: i for i, ch in enumerate(inner_26)}
    cur_p = p0 % 27
    cur_c = c0 % 26
    out: list[str] = []
    for ch in ciphertext:
        target = c_idx[ch]
        if mode == "cw_26":
            d = (target - cur_c) % 26
            if d == 0:
                d = 26
            cur_c = target
            cur_p = (cur_p + d) % 27
        elif mode == "ccw_26":
            d = (cur_c - target) % 26
            if d == 0:
                d = 26
            cur_c = target
            cur_p = (cur_p - d) % 27
        elif mode == "cw_0":
            d = (target - cur_c) % 26
            cur_c = target
            cur_p = (cur_p + d) % 27
        else:
            raise ValueError(f"Unknown mode: {mode}")
        out.append(outer_27[cur_p])
    return "".join(out)


def run_self_tests() -> None:
    outer = "+" + STD_ALPHABET
    inner = KRYPTOS_ALPHABET
    sample_pt = "EASTNORTHEAST+BERLINCLOCK+TESTING+WHEATSTONE"
    ct = wheatstone_encrypt_ref(sample_pt, outer, inner, p0=0, c0=11)
    pt = wheatstone_decrypt_ref(ct, outer, inner, p0=0, c0=11, mode="cw_26")
    assert pt == sample_pt, f"Wheatstone round-trip failed: {pt} != {sample_pt}"

    # Verify that all 702 (p0, c0) alignments collapse to 27 distinct start-outer states
    unique_pts = set()
    for p0 in range(27):
        for c0 in range(26):
            unique_pts.add(wheatstone_decrypt_ref(ct, outer, inner, p0=p0, c0=c0, mode="cw_26"))
    assert len(unique_pts) == 27, f"Expected 27 unique shifts, got {len(unique_pts)}"


# ---------------------------------------------------------------------------
# Part A: British Wheatstone Cryptograph (27/26 Clockwork Dial)
# ---------------------------------------------------------------------------

def build_wheatstone_alphabets() -> list[tuple[str, str]]:
    keywords = [
        ("STD", STD_ALPHABET),
        ("KRYPTOS", KRYPTOS_ALPHABET),
        ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
        ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
        ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
        ("MENGENLEHREUHR", make_keyed_alphabet("MENGENLEHREUHR")),
        ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
        ("SHADOW", make_keyed_alphabet("SHADOW")),
        ("CLOCK", make_keyed_alphabet("CLOCK")),
        ("SANBORN", make_keyed_alphabet("SANBORN")),
        ("SCHEIDT", make_keyed_alphabet("SCHEIDT")),
        ("WELTZEITUHR", make_keyed_alphabet("WELTZEITUHR")),
        ("STD_REV", STD_ALPHABET[::-1]),
        ("KRYPTOS_REV", KRYPTOS_ALPHABET[::-1]),
    ]
    return keywords


def check_wheatstone_inner_bijection(cumsum_mod27: np.ndarray) -> tuple[int, int]:
    """Check if cumsum_mod27 at the 24 crib positions is consistent with ANY
    arbitrary 27-char outer dial permutation.

    Returns (same_pt_conflicts, diff_pt_conflicts):
      - same_pt_conflicts: pairs (i, j) with PT[i]==PT[j] but cumsum[i]!=cumsum[j]
      - diff_pt_conflicts: pairs (i, j) with PT[i]!=PT[j] but cumsum[i]==cumsum[j]
    """
    same_conf = 0
    diff_conf = 0
    n = len(CRIB_POSITIONS)
    for a in range(n):
        i = CRIB_POSITIONS[a]
        pi = CRIB_CHARS[i]
        vi = int(cumsum_mod27[i])
        for b in range(a + 1, n):
            j = CRIB_POSITIONS[b]
            pj = CRIB_CHARS[j]
            vj = int(cumsum_mod27[j])
            if pi == pj and vi != vj:
                same_conf += 1
            elif pi != pj and vi == vj:
                diff_conf += 1
    return same_conf, diff_conf


def run_part_a() -> dict:
    alphabets = build_wheatstone_alphabets()
    n_ct = len(K4_CIPHERTEXT)
    crib_pos_arr = np.array(CRIB_POSITIONS, dtype=np.int32)

    # Precompute outer_27 arrays (shape (27,) of ASCII uint8) and crib ASCII targets
    crib_ascii = np.array([ord(CRIB_CHARS[p]) for p in CRIB_POSITIONS], dtype=np.uint8)
    outer_tables = {
        name: np.array([ord(ch) for ch in ("+" + alpha)], dtype=np.uint8)
        for name, alpha in alphabets
    }
    inner_26_tables = {
        name: np.array([ord(ch) for ch in alpha], dtype=np.uint8)
        for name, alpha in alphabets
    }

    best: Candidate | None = None
    top_candidates: list[Candidate] = []
    total_tested = 0
    bijection_summary: list[tuple[str, str, int, int]] = []

    shifts_27 = np.arange(27, dtype=np.int32)[:, None]  # (27, 1)
    shifts_26 = np.arange(26, dtype=np.int32)[:, None]  # (26, 1)

    for inner_name, inner_alpha in alphabets:
        c_idx = {ch: i for i, ch in enumerate(inner_alpha)}
        ct_pos = np.array([c_idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)

        # Modes 1..3: standard 27-outer PT / 26-inner CT
        # For i >= 1, step d_i depends only on inner_alpha and K4_CIPHERTEXT.
        # Varying (p0, c0) over 27x26 = 702 alignments yields 27 distinct cur_p[0] values,
        # each occurring exactly 26 times.
        diffs_cw = (ct_pos[1:] - ct_pos[:-1]) % 26
        diffs_cw_26 = np.where(diffs_cw == 0, 26, diffs_cw)

        diffs_ccw = (ct_pos[:-1] - ct_pos[1:]) % 26
        diffs_ccw_26 = np.where(diffs_ccw == 0, 26, diffs_ccw)

        mode_cumsums = {
            "cw_26": np.concatenate(([0], np.cumsum(diffs_cw_26))) % 27,
            "ccw_26": np.concatenate(([0], -np.cumsum(diffs_ccw_26))) % 27,
            "cw_0": np.concatenate(([0], np.cumsum(diffs_cw))) % 27,
        }

        for mode_name, cumsum27 in mode_cumsums.items():
            same_c, diff_c = check_wheatstone_inner_bijection(cumsum27)
            bijection_summary.append((inner_name, mode_name, same_c, diff_c))

            # Positions at cribs for all 27 effective starting outer positions: shape (27, 24)
            crib_p_idx = (shifts_27 + cumsum27[crib_pos_arr][None, :]) % 27

            for outer_name, outer_alpha in alphabets:
                outer_arr = outer_tables[outer_name]
                # Compare outer_arr[crib_p_idx] == crib_ascii
                hits_arr = np.sum(outer_arr[crib_p_idx] == crib_ascii[None, :], axis=1)
                total_tested += 27 * 26  # 702 alignments represented

                max_idx = int(np.argmax(hits_arr))
                max_hits = int(hits_arr[max_idx])

                if best is None or max_hits > best.crib_hits or max_hits >= 5:
                    full_p_idx = (max_idx + cumsum27) % 27
                    pt = "".join(chr(x) for x in outer_arr[full_p_idx])
                    ioc = index_of_coincidence(pt)
                    chi2 = chi_squared_english(pt)
                    # Find a representative (p0, c0) yielding cur_p[0] == max_idx
                    # With c0 = (ct_pos[0] - 1) % 26, d_0 = 1 (for cw), so p0 = (max_idx - 1) % 27
                    cand = Candidate(
                        family="A_Wheatstone",
                        subfamily=mode_name,
                        params=f"outer=+{outer_name}, inner={inner_name}, p_start={max_idx}",
                        crib_hits=max_hits,
                        ioc=ioc,
                        chi2=chi2,
                        plaintext=pt,
                    )
                    if best is None or (cand.crib_hits, cand.ioc) > (best.crib_hits, best.ioc):
                        best = cand
                    if max_hits >= 5:
                        top_candidates.append(cand)

        # Mode 4: swapped (27-char outer CT with '+', 26-char inner PT)
        # CT has no '+', so pos_outer in 1..26. d_i = (pos_outer[i] - pos_outer[i-1]) % 27.
        # Double CT gives d_i = 0 (or 27 -> +1 mod 26). Test d=0->27 (full rev = +1 mod 26).
        ct_pos_27 = ct_pos + 1  # '+' at index 0
        diffs_sw = (ct_pos_27[1:] - ct_pos_27[:-1]) % 27
        diffs_sw_27 = np.where(diffs_sw == 0, 27, diffs_sw)
        cumsum26 = np.concatenate(([0], np.cumsum(diffs_sw_27))) % 26
        crib_c_idx = (shifts_26 + cumsum26[crib_pos_arr][None, :]) % 26

        for pt_name, _ in alphabets:
            pt_arr = inner_26_tables[pt_name]
            hits_arr = np.sum(pt_arr[crib_c_idx] == crib_ascii[None, :], axis=1)
            total_tested += 27 * 26  # 702 alignments represented

            max_idx = int(np.argmax(hits_arr))
            max_hits = int(hits_arr[max_idx])
            if best is None or max_hits > best.crib_hits or max_hits >= 5:
                full_idx = (max_idx + cumsum26) % 26
                pt = "".join(chr(x) for x in pt_arr[full_idx])
                ioc = index_of_coincidence(pt)
                chi2 = chi_squared_english(pt)
                cand = Candidate(
                    family="A_Wheatstone",
                    subfamily="swapped_27ct_26pt",
                    params=f"outer_ct=+{inner_name}, inner_pt={pt_name}, c_start={max_idx}",
                    crib_hits=max_hits,
                    ioc=ioc,
                    chi2=chi2,
                    plaintext=pt,
                )
                if best is None or (cand.crib_hits, cand.ioc) > (best.crib_hits, best.ioc):
                    best = cand
                if max_hits >= 5:
                    top_candidates.append(cand)

    top_candidates.sort(key=lambda c: (c.crib_hits, c.ioc), reverse=True)
    min_bijection_conf = min(s + d for _, _, s, d in bijection_summary)
    return {
        "tested": total_tested,
        "best": best,
        "top": top_candidates[:5],
        "min_bijection_conflicts": min_bijection_conf,
        "bijection_zero_count": sum(1 for _, _, s, d in bijection_summary if s + d == 0),
    }


# ---------------------------------------------------------------------------
# Part B: Nonlinear State-Transition Autokey
# ---------------------------------------------------------------------------

def build_six_modes() -> list[dict]:
    variants = []
    for alpha_name, alpha in [("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)]:
        idx = {ch: i for i, ch in enumerate(alpha)}
        ct_vals = np.array([idx[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)
        crib_targets = {pos: idx[ch] for pos, ch in CRIB_CHARS.items()}
        vowel_mask = np.array([ch in VOWELS for ch in alpha], dtype=bool)
        half_mask = np.array([i < 13 for i in range(26)], dtype=bool)
        for mode in ("vigenere", "beaufort", "variant"):
            req_key = {}
            for start, word in CRIBS.items():
                ct_slice = K4_CIPHERTEXT[start : start + len(word)]
                ks = recover_key_stream(ct_slice, word, alphabet=alpha, mode=mode)
                for offset, kch in enumerate(ks):
                    req_key[start + offset] = idx[kch]
            variants.append(
                {
                    "name": f"{alpha_name}/{mode}",
                    "alpha": alpha,
                    "mode": mode,
                    "ct_vals": ct_vals,
                    "crib_targets": crib_targets,
                    "req_key": req_key,
                    "vowel_mask": vowel_mask,
                    "half_mask": half_mask,
                }
            )
    return variants


def decrypt_vec(c_val: int, s_vec: np.ndarray, mode: str) -> np.ndarray:
    if mode == "vigenere":
        return (c_val - s_vec) % 26
    if mode == "beaufort":
        return (s_vec - c_val) % 26
    if mode == "variant":
        return (c_val + s_vec) % 26
    raise ValueError(mode)


def decrypt_scalar_trigger_rule(
    variant: dict,
    a: int,
    b: int,
    s0: int,
    source: str,
    mask_key: str,
) -> str:
    """Reconstruct plaintext for a single (a, b, s0) binary-trigger rule."""
    alpha = variant["alpha"]
    mode = variant["mode"]
    ct_vals = variant["ct_vals"]
    mask = variant[mask_key]
    s = s0
    out = []
    for c in ct_vals:
        c_int = int(c)
        if mode == "vigenere":
            p = (c_int - s) % 26
        elif mode == "beaufort":
            p = (s - c_int) % 26
        else:
            p = (c_int + s) % 26
        out.append(alpha[p])
        trig = bool(mask[c_int] if source == "CT" else mask[p])
        s = (s + (a if trig else b)) % 26
    return "".join(out)


def run_binary_trigger_family(
    variants: list[dict],
    family_name: str,
    mask_key: str,
) -> dict:
    """Exhaustively test all a, b, S0 in 0..25 across 6 modes x {PT, CT} triggers."""
    grid_a, grid_b, grid_s0 = np.meshgrid(
        np.arange(26, dtype=np.int32),
        np.arange(26, dtype=np.int32),
        np.arange(26, dtype=np.int32),
        indexing="ij",
    )
    a_flat = grid_a.ravel()
    b_flat = grid_b.ravel()
    s0_flat = grid_s0.ravel()
    n_cfg = a_flat.size  # 17,576

    best: Candidate | None = None
    top: list[Candidate] = []
    total_tested = 0

    for v in variants:
        ct_vals = v["ct_vals"]
        crib_targets = v["crib_targets"]
        mode = v["mode"]
        mask = v[mask_key]

        for source in ("PT", "CT"):
            s = s0_flat.copy()
            hits = np.zeros(n_cfg, dtype=np.int32)
            for i in range(len(ct_vals)):
                c_val = int(ct_vals[i])
                p = decrypt_vec(c_val, s, mode)
                if i in crib_targets:
                    hits += (p == crib_targets[i])
                if source == "CT":
                    s = (s + (a_flat if mask[c_val] else b_flat)) % 26
                else:
                    trig = mask[p]
                    s = (s + np.where(trig, a_flat, b_flat)) % 26

            total_tested += n_cfg
            max_idx = int(np.argmax(hits))
            max_hits = int(hits[max_idx])
            a_best = int(a_flat[max_idx])
            b_best = int(b_flat[max_idx])
            s0_best = int(s0_flat[max_idx])

            pt = decrypt_scalar_trigger_rule(v, a_best, b_best, s0_best, source, mask_key)
            check_hits, _ = check_cribs(pt)
            assert check_hits == max_hits, f"Mismatch {check_hits} vs {max_hits}"
            cand = Candidate(
                family=family_name,
                subfamily=f"{v['name']}/{source}",
                params=f"a={a_best}, b={b_best}, S0={s0_best}",
                crib_hits=max_hits,
                ioc=index_of_coincidence(pt),
                chi2=chi_squared_english(pt),
                plaintext=pt,
            )
            if best is None or (cand.crib_hits, cand.ioc) > (best.crib_hits, best.ioc):
                best = cand
            top.append(cand)

    top.sort(key=lambda c: (c.crib_hits, c.ioc), reverse=True)
    return {"tested": total_tested, "best": best, "top": top[:5]}


def run_lcg_family(variants: list[dict]) -> dict:
    """B3: Exhaustive LCG shift recurrence S[i+1] = (a*S[i] + b) mod 26."""
    grid_a, grid_b, grid_s0 = np.meshgrid(
        np.arange(26, dtype=np.int32),
        np.arange(26, dtype=np.int32),
        np.arange(26, dtype=np.int32),
        indexing="ij",
    )
    a_flat = grid_a.ravel()
    b_flat = grid_b.ravel()
    s0_flat = grid_s0.ravel()
    n_cfg = a_flat.size  # 17,576

    # S[i] is independent of PT/CT; evaluate all 6 modes in one pass!
    hits_by_var = [np.zeros(n_cfg, dtype=np.int32) for _ in variants]
    s = s0_flat.copy()
    for i in range(len(K4_CIPHERTEXT)):
        if i in CRIB_CHARS:
            for idx_v, v in enumerate(variants):
                hits_by_var[idx_v] += (s == v["req_key"][i])
        s = (a_flat * s + b_flat) % 26

    best: Candidate | None = None
    top: list[Candidate] = []
    total_tested = n_cfg * len(variants)

    for idx_v, v in enumerate(variants):
        hits = hits_by_var[idx_v]
        max_idx = int(np.argmax(hits))
        max_hits = int(hits[max_idx])
        a_best = int(a_flat[max_idx])
        b_best = int(b_flat[max_idx])
        s0_best = int(s0_flat[max_idx])

        # Reconstruct plaintext
        alpha = v["alpha"]
        mode = v["mode"]
        s_val = s0_best
        out = []
        for c in v["ct_vals"]:
            c_int = int(c)
            if mode == "vigenere":
                p = (c_int - s_val) % 26
            elif mode == "beaufort":
                p = (s_val - c_int) % 26
            else:
                p = (c_int + s_val) % 26
            out.append(alpha[p])
            s_val = (a_best * s_val + b_best) % 26
        pt = "".join(out)
        assert check_cribs(pt)[0] == max_hits

        cand = Candidate(
            family="B3_LCG",
            subfamily=v["name"],
            params=f"a={a_best}, b={b_best}, S0={s0_best}",
            crib_hits=max_hits,
            ioc=index_of_coincidence(pt),
            chi2=chi_squared_english(pt),
            plaintext=pt,
        )
        if best is None or (cand.crib_hits, cand.ioc) > (best.crib_hits, best.ioc):
            best = cand
        top.append(cand)

    top.sort(key=lambda c: (c.crib_hits, c.ioc), reverse=True)
    return {"tested": total_tested, "best": best, "top": top[:5]}


def run_running_sum_family(variants: list[dict]) -> dict:
    """B4: Running-sum autokey S[i+1] = (S[i] + sign*X[i] + c) mod 26.
    Tracks both pure (sign=+1, c=0; 312 configs) and generalized (sign in {+1,-1}, c in 0..25).
    """
    grid_c, grid_s0 = np.meshgrid(
        np.arange(26, dtype=np.int32),
        np.arange(26, dtype=np.int32),
        indexing="ij",
    )
    c_flat = grid_c.ravel()
    s0_flat = grid_s0.ravel()
    n_cfg = c_flat.size  # 676

    best_pure: Candidate | None = None
    best_gen: Candidate | None = None
    top_gen: list[Candidate] = []
    tested_pure = 0
    tested_gen = 0

    for v in variants:
        ct_vals = v["ct_vals"]
        crib_targets = v["crib_targets"]
        mode = v["mode"]
        alpha = v["alpha"]

        for source in ("PT", "CT"):
            for sign in (1, -1):
                s = s0_flat.copy()
                hits = np.zeros(n_cfg, dtype=np.int32)
                for i in range(len(ct_vals)):
                    c_val = int(ct_vals[i])
                    p = decrypt_vec(c_val, s, mode)
                    if i in crib_targets:
                        hits += (p == crib_targets[i])
                    x = c_val if source == "CT" else p
                    s = (s + sign * x + c_flat) % 26

                tested_gen += n_cfg
                # Pure subset: sign == 1 and c == 0 (indices 0..25)
                if sign == 1:
                    pure_hits = hits[:26]
                    tested_pure += 26
                    p_idx = int(np.argmax(pure_hits))
                    p_max = int(pure_hits[p_idx])
                    s_val = int(s0_flat[p_idx])
                    out = []
                    for c in ct_vals:
                        c_int = int(c)
                        p_val = (
                            (c_int - s_val) % 26
                            if mode == "vigenere"
                            else ((s_val - c_int) % 26 if mode == "beaufort" else (c_int + s_val) % 26)
                        )
                        out.append(alpha[p_val])
                        s_val = (s_val + (c_int if source == "CT" else p_val)) % 26
                    pt_pure = "".join(out)
                    assert check_cribs(pt_pure)[0] == p_max
                    cand_p = Candidate(
                        family="B4_RunningSum_Pure",
                        subfamily=f"{v['name']}/{source}",
                        params=f"S0={int(s0_flat[p_idx])}",
                        crib_hits=p_max,
                        ioc=index_of_coincidence(pt_pure),
                        chi2=chi_squared_english(pt_pure),
                        plaintext=pt_pure,
                    )
                    if best_pure is None or (cand_p.crib_hits, cand_p.ioc) > (best_pure.crib_hits, best_pure.ioc):
                        best_pure = cand_p

                max_idx = int(np.argmax(hits))
                max_hits = int(hits[max_idx])
                c_best = int(c_flat[max_idx])
                s0_best = int(s0_flat[max_idx])
                s_val = s0_best
                out = []
                for c in ct_vals:
                    c_int = int(c)
                    p_val = (
                        (c_int - s_val) % 26
                        if mode == "vigenere"
                        else ((s_val - c_int) % 26 if mode == "beaufort" else (c_int + s_val) % 26)
                    )
                    out.append(alpha[p_val])
                    x_val = c_int if source == "CT" else p_val
                    s_val = (s_val + sign * x_val + c_best) % 26
                pt = "".join(out)
                assert check_cribs(pt)[0] == max_hits
                cand = Candidate(
                    family="B4_RunningSum_Gen",
                    subfamily=f"{v['name']}/{source}",
                    params=f"sign={'+' if sign == 1 else '-'}, c={c_best}, S0={s0_best}",
                    crib_hits=max_hits,
                    ioc=index_of_coincidence(pt),
                    chi2=chi_squared_english(pt),
                    plaintext=pt,
                )
                if best_gen is None or (cand.crib_hits, cand.ioc) > (best_gen.crib_hits, best_gen.ioc):
                    best_gen = cand
                top_gen.append(cand)

    top_gen.sort(key=lambda c: (c.crib_hits, c.ioc), reverse=True)
    return {
        "tested_pure": tested_pure,
        "best_pure": best_pure,
        "tested_gen": tested_gen,
        "best_gen": best_gen,
        "top_gen": top_gen[:5],
    }


def main() -> None:
    t0 = time.perf_counter()
    run_self_tests()
    print("=== Experiment H18: Wheatstone 27/26 Clockwork & Nonlinear State-Transition Autokey ===")
    print("Self-tests passed.\n")

    # Part A
    ta = time.perf_counter()
    res_a = run_part_a()
    dt_a = time.perf_counter() - ta
    print(f"[Part A] British Wheatstone Cryptograph (27/26 Dial)  ({dt_a:.2f}s)")
    print(f"  Tested alignments: {res_a['tested']:,} (14x14 dials x 4 modes x 702 alignments)")
    print(
        f"  Outer-dial-independent crib bijection check across 14 inner dials x 3 modes: "
        f"0-conflict solutions = {res_a['bijection_zero_count']}, "
        f"min conflicts = {res_a['min_bijection_conflicts']}"
    )
    ba: Candidate = res_a["best"]
    print(f"  Best: {ba.crib_hits}/24 | IoC={ba.ioc:.4f} | chi2={ba.chi2:.1f} | {ba.subfamily} | {ba.params}")
    print(f"        PT={ba.plaintext}\n")

    # Part B
    variants = build_six_modes()

    tb1 = time.perf_counter()
    res_b1 = run_binary_trigger_family(variants, "B1_VowelConsonant", "vowel_mask")
    dt_b1 = time.perf_counter() - tb1
    b1: Candidate = res_b1["best"]
    print(f"[Part B1] Vowel/Consonant Trigger (PT & CT, all a,b,S0, 6 modes)  ({dt_b1:.2f}s)")
    print(f"  Tested: {res_b1['tested']:,}")
    print(f"  Best: {b1.crib_hits}/24 | IoC={b1.ioc:.4f} | chi2={b1.chi2:.1f} | {b1.subfamily} | {b1.params}")
    print(f"        PT={b1.plaintext}\n")

    tb2 = time.perf_counter()
    res_b2 = run_binary_trigger_family(variants, "B2_HalfAlphabet", "half_mask")
    dt_b2 = time.perf_counter() - tb2
    b2: Candidate = res_b2["best"]
    print(f"[Part B2] First/Second-Half Trigger (pos<13 vs >=13, PT & CT, 6 modes)  ({dt_b2:.2f}s)")
    print(f"  Tested: {res_b2['tested']:,}")
    print(f"  Best: {b2.crib_hits}/24 | IoC={b2.ioc:.4f} | chi2={b2.chi2:.1f} | {b2.subfamily} | {b2.params}")
    print(f"        PT={b2.plaintext}\n")

    tb3 = time.perf_counter()
    res_b3 = run_lcg_family(variants)
    dt_b3 = time.perf_counter() - tb3
    b3: Candidate = res_b3["best"]
    print(f"[Part B3] Multiplicative / LCG Recurrence S[i+1]=(a*S[i]+b) mod 26 (6 modes)  ({dt_b3:.2f}s)")
    print(f"  Tested: {res_b3['tested']:,}")
    print(f"  Best: {b3.crib_hits}/24 | IoC={b3.ioc:.4f} | chi2={b3.chi2:.1f} | {b3.subfamily} | {b3.params}")
    print(f"        PT={b3.plaintext}\n")

    tb4 = time.perf_counter()
    res_b4 = run_running_sum_family(variants)
    dt_b4 = time.perf_counter() - tb4
    b4p: Candidate = res_b4["best_pure"]
    b4g: Candidate = res_b4["best_gen"]
    print(f"[Part B4] Running-Sum Autokey S[i+1]=(S[i] +/- X[i] + c) mod 26 (6 modes)  ({dt_b4:.2f}s)")
    print(f"  Pure (sign=+, c=0) Tested: {res_b4['tested_pure']:,}")
    print(f"    Best: {b4p.crib_hits}/24 | IoC={b4p.ioc:.4f} | chi2={b4p.chi2:.1f} | {b4p.subfamily} | {b4p.params}")
    print(f"          PT={b4p.plaintext}")
    print(f"  Generalized (sign=+/-, c=0..25) Tested: {res_b4['tested_gen']:,}")
    print(f"    Best: {b4g.crib_hits}/24 | IoC={b4g.ioc:.4f} | chi2={b4g.chi2:.1f} | {b4g.subfamily} | {b4g.params}")
    print(f"          PT={b4g.plaintext}\n")

    all_bests = [ba, b1, b2, b3, b4p, b4g]
    overall_best = max(all_bests, key=lambda c: (c.crib_hits, c.ioc))
    total_tested = (
        res_a["tested"]
        + res_b1["tested"]
        + res_b2["tested"]
        + res_b3["tested"]
        + res_b4["tested_gen"]
    )
    dt_total = time.perf_counter() - t0
    status = "promising" if overall_best.crib_hits >= 12 else "ruled_out"

    print("=== OVERALL SUMMARY ===")
    print(f"Total tested:  {total_tested:,}")
    print(f"Overall best:  {overall_best.crib_hits}/24 (IoC={overall_best.ioc:.4f}, chi2={overall_best.chi2:.1f})")
    print(f"Best source:   {overall_best.family} | {overall_best.subfamily} | {overall_best.params}")
    print(f"Best PT:       {overall_best.plaintext}")
    print(f"Runtime:       {dt_total:.2f}s")
    print(f"Status:        {status}")


if __name__ == "__main__":
    main()
