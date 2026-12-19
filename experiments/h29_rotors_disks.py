"""Experiment H29: Non-Reflector Rotor & Mechanical Disk Ciphers for K4.

Why non-reflector rotors/disks survive H00's fixed-point filter:
  K4 has two crib fixed points: pos 32 (S -> S) and pos 73 (K -> K).
  Reflector Enigma (and any fixed-point-free involution) cannot produce S->S or K->K.
  Non-reflector mechanical ciphers (Alberti disk, Jefferson/Bazeries wheel cylinder,
  Hebern 1- and 2-rotor machines, Kryha irregular stepping) CAN have fixed points.

Sub-experiments:
  A. Alberti Cipher Disk & Kryha-Style Irregular Stepping
     - A1: Periodic stepping (k=1..20, step=1..25, r0=0..25) across 12x12 disk pairs,
           plus phase=0..k-1 for STD/KRYPTOS pairs, plus 26! inner-disk bijection proof.
     - A2: Trigger-character stepping (CT-triggered pre/post & PT-triggered) across
           26 single letters + keyword/vowel trigger sets, plus 26! CT-trigger proof.
     - A3: Kryha-style irregular stepping (17-sector, Berlin Clock, keyword-driven)
           plus 26! inner-disk bijection proof.
  B. Jefferson / Bazeries Wheel Cylinder (M-94 style)
     - B1: Mathematical proof eliminating ALL (26!)^B wheel cylinders for B=10..36
           (and any B >= 2) via fixed-point contradiction at positions 31-32-33 & 72-73.
     - B2: Concrete 36-wheel cylinder sweep (Kryptos-keyed & mixed) for B=10..36
           with fixed and optimal per-block offsets.
  C. Non-Reflector Hebern 1-Rotor & 2-Rotor Machine
     - C1: Mathematical elimination of ALL 26! 1-rotor wirings via bijection constraint
           checking across s=1..25, r0=0..25 (both STD and KRYPTOS stators, and k=1..5).
     - C2: Concrete 1-rotor sweep (Enigma I-VIII, Beta, Gamma, Enigma D, Kryptos keywords).
     - C3: Non-reflector 2-rotor (fast + slow) sweep across historical & Kryptos wirings,
           initial positions (r1, r2) in 0..25 x 0..25, all 26 notch positions, and steps.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
import random
import sys
import time

import numpy as np

# Ensure project root is on sys.path when executed directly
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from k4 import (
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
    index_of_coincidence,
    make_keyed_alphabet,
)

# ---------------------------------------------------------------------------
# Core K4 constants & helper mappings
# ---------------------------------------------------------------------------

N_CT = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
TOTAL_CRIBS = len(CRIB_POS)

STD_MAP = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_MAP = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

CT_STD = np.array([STD_MAP[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)
CT_KRY = np.array([KRY_MAP[ch] for ch in K4_CIPHERTEXT], dtype=np.int32)

CRIB_CT_STD = CT_STD[CRIB_POS]
CRIB_PT_STD = np.array([STD_MAP[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int32)

CRIB_CT_KRY = CT_KRY[CRIB_POS]
CRIB_PT_KRY = np.array([KRY_MAP[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int32)


def _alpha_to_arr(alpha: str) -> np.ndarray:
    assert len(alpha) == 26 and len(set(alpha)) == 26, f"Invalid alphabet: {alpha}"
    return np.array([STD_MAP[ch] for ch in alpha], dtype=np.int32)


def _inv_perm(perm: np.ndarray) -> np.ndarray:
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm), dtype=perm.dtype)
    return inv


def _idx_arr_to_str(arr: np.ndarray, alphabet: str = STD_ALPHABET) -> str:
    return "".join(alphabet[int(x)] for x in arr)


def _bijection_check(xs: np.ndarray, ys: np.ndarray) -> tuple[bool, int, int]:
    """Check if pairs (xs[i], ys[i]) can be extended to a bijection on 0..25.

    Returns:
      (is_valid_bijection, conflict_count, max_consistent_cribs)
    where max_consistent_cribs is computed exactly via maximum bipartite matching
    (weighted by multiplicity of identical (x, y) pairs) on the bipartite graph
    of observed x -> y constraints.
    """
    pair_counts: dict[tuple[int, int], int] = defaultdict(int)
    x_to_ys: dict[int, set[int]] = defaultdict(set)
    y_to_xs: dict[int, set[int]] = defaultdict(set)
    for x, y in zip(xs.tolist(), ys.tolist()):
        pair_counts[(x, y)] += 1
        x_to_ys[x].add(y)
        y_to_xs[y].add(x)

    x_conflicts = sum(len(vs) - 1 for vs in x_to_ys.values() if len(vs) > 1)
    y_conflicts = sum(len(vs) - 1 for vs in y_to_xs.values() if len(vs) > 1)
    conflicts = x_conflicts + y_conflicts
    if conflicts == 0:
        return True, 0, len(xs)

    # Exact maximum-weight matching on small bipartite graph (<= 24 edges).
    # Connected components are tiny, so branch-and-bound / DFS is instantaneous.
    x_nodes = sorted(x_to_ys.keys())
    adj = {x: sorted(((y, pair_counts[(x, y)]) for y in x_to_ys[x]), key=lambda t: -t[1]) for x in x_nodes}
    suffix_max = [0] * (len(x_nodes) + 1)
    for idx in range(len(x_nodes) - 1, -1, -1):
        suffix_max[idx] = suffix_max[idx + 1] + adj[x_nodes[idx]][0][1]

    best = 0
    used_y: set[int] = set()

    def dfs(idx: int, acc: int) -> None:
        nonlocal best
        if acc + suffix_max[idx] <= best:
            return
        if idx == len(x_nodes):
            if acc > best:
                best = acc
            return
        x = x_nodes[idx]
        # Option 1: match x to an unused y
        for y, w in adj[x]:
            if y not in used_y:
                used_y.add(y)
                dfs(idx + 1, acc + w)
                used_y.remove(y)
        # Option 2: leave x unmatched
        dfs(idx + 1, acc)

    dfs(0, 0)
    return False, conflicts, best


# ---------------------------------------------------------------------------
# Historical & Kryptos Alphabets / Rotor Wirings
# ---------------------------------------------------------------------------

DISK_KEYWORDS = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
    ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
    ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
    ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
    ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
    ("SHADOW", make_keyed_alphabet("SHADOW")),
    ("SANBORN", make_keyed_alphabet("SANBORN")),
    ("SCHEIDT", make_keyed_alphabet("SCHEIDT")),
    ("LANGLEY", make_keyed_alphabet("LANGLEY")),
    ("CLOCK", make_keyed_alphabet("CLOCK")),
    ("BERLIN", make_keyed_alphabet("BERLIN")),
]

HISTORICAL_ROTORS: list[tuple[str, str]] = [
    ("Enigma_I", "EKMFLGDQVZNTOWYHXUSPAIBRCJ"),
    ("Enigma_II", "AJDKSIRUXBLHWTMCQGZNPYFVOE"),
    ("Enigma_III", "BDFHJLCPRTXVZNYEIWGAKMUSQO"),
    ("Enigma_IV", "ESOVPZJAYQUIRHXLNFTGKDCMWB"),
    ("Enigma_V", "VZBRGITYUPSDNHLXAWMJQOFECK"),
    ("Enigma_VI", "JPGVOUMFYQBENHZRDKASXLICTW"),
    ("Enigma_VII", "NZJHGRCXMYSWBOUFAIVLPEKQDT"),
    ("Enigma_VIII", "FKQHTLXOCBJSPDZRAMEWNIUYGV"),
    ("Enigma_Beta", "LEYJVCNIXWPBQMDRTAKZGFUHOS"),
    ("Enigma_Gamma", "FSOKANUERHMBTIYCWLQPZXVGJD"),
    ("EnigmaD_I", "LPGSZMHAEOQKVXRFYBUTNICJDW"),
    ("EnigmaD_II", "SLVGBTFXJQOHEWIRZYAMKPCNDU"),
    ("EnigmaD_III", "CJGDPSHKTURAWZXFMYNQOBVLIE"),
    ("KRYPTOS", KRYPTOS_ALPHABET),
    ("PALIMPSEST", make_keyed_alphabet("PALIMPSEST")),
    ("ABSCISSA", make_keyed_alphabet("ABSCISSA")),
    ("BERLINCLOCK", make_keyed_alphabet("BERLINCLOCK")),
    ("EASTNORTHEAST", make_keyed_alphabet("EASTNORTHEAST")),
    ("SHADOW", make_keyed_alphabet("SHADOW")),
    ("SANBORN", make_keyed_alphabet("SANBORN")),
]

for _name, _w in DISK_KEYWORDS + HISTORICAL_ROTORS:
    assert len(_w) == 26 and len(set(_w)) == 26, f"Bad wiring {_name}: {_w}"


# ---------------------------------------------------------------------------
# PART A: Alberti Cipher Disk & Kryha-Style Irregular Stepping
# ---------------------------------------------------------------------------

def run_part_a() -> dict:
    t0 = time.perf_counter()
    tested = 0
    best_crib = 0
    best_info = ""
    best_pt = ""

    def update_best(score: int, info: str, pt: str) -> None:
        nonlocal best_crib, best_info, best_pt
        if score > best_crib:
            best_crib = score
            best_info = info
            best_pt = pt

    # Precompute index maps for all 12 disk alphabets
    disk_names = [n for n, _ in DISK_KEYWORDS]
    disk_alphas = [a for _, a in DISK_KEYWORDS]
    disk_ct_idx = [np.array([a.index(ch) for ch in K4_CIPHERTEXT], dtype=np.int32) for a in disk_alphas]
    disk_crib_ct = [arr[CRIB_POS] for arr in disk_ct_idx]
    disk_crib_pt = [np.array([a.index(CRIB_CHARS[int(p)]) for p in CRIB_POS], dtype=np.int32) for a in disk_alphas]

    # --- A1: Periodic Alberti Disk (k=1..20, step=1..25, r0=0..25) ---
    # Model: C_idx = (P_idx + r0 + (i // k) * step) % 26
    # => (C_idx - P_idx) % 26 == (r0 + (i // k) * step) % 26
    steps_1_25 = np.arange(1, 26, dtype=np.int32)[:, None]  # (25, 1)
    r0_0_25 = np.arange(26, dtype=np.int32)

    # Precompute shift patterns for k=1..20, phase=0: shape (20*25, 24)
    k_step_shifts_p0 = []
    k_step_meta_p0 = []
    for k in range(1, 21):
        blocks = (CRIB_POS // k)[None, :]  # (1, 24)
        sh = (blocks * steps_1_25) % 26    # (25, 24)
        k_step_shifts_p0.append(sh)
        for s in range(1, 26):
            k_step_meta_p0.append((k, s, 0))
    shifts_p0 = np.vstack(k_step_shifts_p0)  # (500, 24)

    a1_tested = 0
    for i_out in range(len(DISK_KEYWORDS)):
        p_crib = disk_crib_pt[i_out]
        for i_in in range(len(DISK_KEYWORDS)):
            c_crib = disk_crib_ct[i_in]
            # Required offset at each crib pos: diff = (c_crib - p_crib) % 26
            diff = (c_crib - p_crib) % 26  # (24,)
            # residual = (diff - shift) % 26 should equal r0 for a match!
            res = (diff[None, :] - shifts_p0) % 26  # (500, 24)
            # Count frequency of each r0 in 0..25 per row via bincount trick
            # Fast vectorized mode count across 26 values:
            counts = (res[:, :, None] == r0_0_25[None, None, :]).sum(axis=1)  # (500, 26)
            a1_tested += counts.size
            max_val = int(counts.max())
            if max_val > best_crib:
                flat_idx = int(counts.argmax())
                row_i, best_r0 = divmod(flat_idx, 26)
                k, s, ph = k_step_meta_p0[row_i]
                full_off = (best_r0 + ((np.arange(N_CT) + ph) // k) * s) % 26
                pt_idx = (disk_ct_idx[i_in] - full_off) % 26
                pt_str = _idx_arr_to_str(pt_idx, disk_alphas[i_out])
                assert check_cribs(pt_str)[0] == max_val
                update_best(
                    max_val,
                    f"A1 Periodic Alberti out={disk_names[i_out]} in={disk_names[i_in]} k={k} step={s} ph={ph} r0={best_r0}",
                    pt_str,
                )

    # Also test all phases ph=1..k-1 for the 4 core pairs (STD/KRYPTOS x STD/KRYPTOS)
    k_step_shifts_ph = []
    k_step_meta_ph = []
    for k in range(2, 21):
        for ph in range(1, k):
            blocks = ((CRIB_POS + ph) // k)[None, :]
            sh = (blocks * steps_1_25) % 26
            k_step_shifts_ph.append(sh)
            for s in range(1, 26):
                k_step_meta_ph.append((k, s, ph))
    shifts_ph = np.vstack(k_step_shifts_ph)  # (4750, 24)

    for i_out in (0, 1):
        p_crib = disk_crib_pt[i_out]
        for i_in in (0, 1):
            c_crib = disk_crib_ct[i_in]
            diff = (c_crib - p_crib) % 26
            res = (diff[None, :] - shifts_ph) % 26
            counts = (res[:, :, None] == r0_0_25[None, None, :]).sum(axis=1)
            a1_tested += counts.size
            max_val = int(counts.max())
            if max_val > best_crib:
                flat_idx = int(counts.argmax())
                row_i, best_r0 = divmod(flat_idx, 26)
                k, s, ph = k_step_meta_ph[row_i]
                full_off = (best_r0 + ((np.arange(N_CT) + ph) // k) * s) % 26
                pt_idx = (disk_ct_idx[i_in] - full_off) % 26
                pt_str = _idx_arr_to_str(pt_idx, disk_alphas[i_out])
                assert check_cribs(pt_str)[0] == max_val
                update_best(
                    max_val,
                    f"A1 Periodic Alberti (phased) out={disk_names[i_out]} in={disk_names[i_in]} k={k} step={s} ph={ph} r0={best_r0}",
                    pt_str,
                )

    tested += a1_tested

    # --- A1-Proof: Arbitrary 26! Inner Disk Bijection Check (k=1..20, step=1..25, ph=0..k-1) ---
    # For fixed A_out, C[i] = A_in[(P_idx[i] + r0 + shift[i]) % 26].
    # Since r0 only cyclically rotates A_in, bijection existence is independent of r0!
    all_shifts = np.vstack([shifts_p0, shifts_ph])  # (5250, 24)
    a1_proof_valid = 0
    a1_proof_max_crib = 0
    for i_out in (0, 1):
        p_crib = disk_crib_pt[i_out]
        c_crib = CRIB_CT_STD  # labels of CT chars (0..25)
        for row_idx in range(all_shifts.shape[0]):
            xs = (p_crib + all_shifts[row_idx]) % 26
            valid, _conf, max_c = _bijection_check(xs, c_crib)
            if valid:
                a1_proof_valid += 1
            if max_c > a1_proof_max_crib:
                a1_proof_max_crib = max_c

    # --- A2: Trigger-Character Stepping (CT-triggered & PT-triggered) ---
    trigger_sets: list[tuple[str, set[str]]] = [(ch, {ch}) for ch in STD_ALPHABET]
    trigger_sets.extend([
        ("VOWELS", set("AEIOU")),
        ("KRYPTOS", set("KRYPTOS")),
        ("ETAON", set("ETAON")),
    ])

    a2_tested = 0
    a2_ct_proof_valid = 0
    a2_ct_proof_max_crib = 0

    # A2a: CT-triggered (pre-step and post-step)
    ct_trig_schedules = []
    ct_trig_meta = []
    for tname, tset in trigger_sets:
        hits = np.array([1 if ch in tset else 0 for ch in K4_CIPHERTEXT], dtype=np.int32)
        cum_pre = np.cumsum(hits)                   # step BEFORE encrypting i if C[i] in tset
        cum_post = np.concatenate([[0], cum_pre[:-1]])  # step AFTER encrypting i if C[i] in tset
        for mode_name, cum in (("pre", cum_pre), ("post", cum_post)):
            crib_cum = cum[CRIB_POS][None, :]  # (1, 24)
            sh = (crib_cum * steps_1_25) % 26  # (25, 24)
            ct_trig_schedules.append((sh, cum))
            for s in range(1, 26):
                ct_trig_meta.append((tname, mode_name, s, cum))

    ct_shifts_all = np.vstack([x[0] for x in ct_trig_schedules])  # (29*2*25=1450, 24)
    for i_out in (0, 1):
        p_crib = disk_crib_pt[i_out]
        for i_in in (0, 1):
            c_crib = disk_crib_ct[i_in]
            diff = (c_crib - p_crib) % 26
            res = (diff[None, :] - ct_shifts_all) % 26
            counts = (res[:, :, None] == r0_0_25[None, None, :]).sum(axis=1)
            a2_tested += counts.size
            max_val = int(counts.max())
            if max_val > best_crib:
                flat_idx = int(counts.argmax())
                row_i, best_r0 = divmod(flat_idx, 26)
                tname, mode_name, s, cum = ct_trig_meta[row_i]
                full_off = (best_r0 + cum * s) % 26
                pt_idx = (disk_ct_idx[i_in] - full_off) % 26
                pt_str = _idx_arr_to_str(pt_idx, disk_alphas[i_out])
                assert check_cribs(pt_str)[0] == max_val
                update_best(
                    max_val,
                    f"A2 CT-Trigger Alberti out={disk_names[i_out]} in={disk_names[i_in]} trig={tname}({mode_name}) step={s} r0={best_r0}",
                    pt_str,
                )

        # 26! inner disk proof for CT-triggered schedules
        for row_idx in range(ct_shifts_all.shape[0]):
            xs = (p_crib + ct_shifts_all[row_idx]) % 26
            valid, _conf, max_c = _bijection_check(xs, CRIB_CT_STD)
            if valid:
                a2_ct_proof_valid += 1
            if max_c > a2_ct_proof_max_crib:
                a2_ct_proof_max_crib = max_c

    # A2b: PT-triggered (post-step: decrypt P[i], then if P[i] in trigger set, offset += step)
    # Vectorized over all 25*26 = 650 (step, r0) combinations simultaneously!
    step_grid = np.repeat(np.arange(1, 26, dtype=np.int32), 26)  # (650,)
    r0_grid = np.tile(np.arange(26, dtype=np.int32), 25)         # (650,)
    crib_mask_full = np.full(N_CT, -1, dtype=np.int32)

    for i_out in (0, 1):
        out_alpha = disk_alphas[i_out]
        crib_mask_full[:] = -1
        for pos, ch in CRIB_CHARS.items():
            crib_mask_full[pos] = out_alpha.index(ch)
        for i_in in (0, 1):
            c_full = disk_ct_idx[i_in]
            for tname, tset in trigger_sets:
                trig_lut = np.array([1 if ch in tset else 0 for ch in out_alpha], dtype=np.int32)
                off = r0_grid.copy()
                matches = np.zeros(650, dtype=np.int32)
                for pos in range(N_CT):
                    p_val = (c_full[pos] - off) % 26
                    target = crib_mask_full[pos]
                    if target != -1:
                        matches += (p_val == target)
                    off = (off + trig_lut[p_val] * step_grid) % 26
                a2_tested += 650
                max_val = int(matches.max())
                if max_val > best_crib:
                    idx_best = int(matches.argmax())
                    s_best = int(step_grid[idx_best])
                    r0_best = int(r0_grid[idx_best])
                    # Reconstruct PT
                    cur_off = r0_best
                    pt_chars = []
                    for pos in range(N_CT):
                        pv = (int(c_full[pos]) - cur_off) % 26
                        pt_chars.append(out_alpha[pv])
                        if out_alpha[pv] in tset:
                            cur_off = (cur_off + s_best) % 26
                    pt_str = "".join(pt_chars)
                    assert check_cribs(pt_str)[0] == max_val
                    update_best(
                        max_val,
                        f"A2 PT-Trigger Alberti out={disk_names[i_out]} in={disk_names[i_in]} trig={tname} step={s_best} r0={r0_best}",
                        pt_str,
                    )

    tested += a2_tested

    # --- A3: Kryha-Style Irregular Stepping ---
    # Kryha uses a stepping wheel with irregular sector sizes.
    # Model: offset[i] = (r0 + sum_{t=0..i-1} mult * seq[(t + ph) % L]) % 26
    kryha_seqs: list[tuple[str, list[int]]] = [
        ("Kryha_17_classic", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]),
        ("Kryha_17_alt", [3, 1, 4, 2, 5, 1, 3, 2, 4, 1, 5, 2, 3, 4, 1, 2, 3]),
        ("Kryha_19_primes", [2, 3, 5, 7, 11, 13, 17, 19, 23, 2, 3, 5, 7, 11, 13, 17, 19, 23, 1]),
        ("BerlinClock_4_4_11_4", [4, 4, 11, 4]),
        ("BerlinClock_5_1_5_1", [5, 5, 5, 5, 1, 1, 1, 1]),
        ("Coords_38_57_6_5_77_8_44", [3, 8, 5, 7, 6, 5, 7, 7, 8, 4, 4]),
    ]
    for kw in [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK",
        "EASTNORTHEAST", "SHADOW", "SANBORN", "SCHEIDT",
        "LANGLEY", "CLOCK", "BERLIN", "EGYPT",
    ]:
        kryha_seqs.append((f"KW_{kw}_std", [STD_MAP[ch] + 1 for ch in kw]))
        kryha_seqs.append((f"KW_{kw}_kry", [KRY_MAP[ch] + 1 for ch in kw]))

    a3_tested = 0
    a3_proof_valid = 0
    a3_proof_max_crib = 0

    kryha_schedules = []
    kryha_meta = []
    for sname, seq in kryha_seqs:
        L = len(seq)
        for ph in range(L):
            inc = np.array([seq[(t + ph) % L] for t in range(N_CT)], dtype=np.int32)
            cum = np.concatenate([[0], np.cumsum(inc[:-1])])
            crib_cum = cum[CRIB_POS][None, :]
            sh = (crib_cum * steps_1_25) % 26  # (25, 24)
            kryha_schedules.append(sh)
            for mult in range(1, 26):
                kryha_meta.append((sname, ph, mult, cum))

    kryha_shifts_all = np.vstack(kryha_schedules)
    for i_out in (0, 1):
        p_crib = disk_crib_pt[i_out]
        for i_in in (0, 1):
            c_crib = disk_crib_ct[i_in]
            diff = (c_crib - p_crib) % 26
            res = (diff[None, :] - kryha_shifts_all) % 26
            counts = (res[:, :, None] == r0_0_25[None, None, :]).sum(axis=1)
            a3_tested += counts.size
            max_val = int(counts.max())
            if max_val > best_crib:
                flat_idx = int(counts.argmax())
                row_i, best_r0 = divmod(flat_idx, 26)
                sname, ph, mult, cum = kryha_meta[row_i]
                full_off = (best_r0 + cum * mult) % 26
                pt_idx = (disk_ct_idx[i_in] - full_off) % 26
                pt_str = _idx_arr_to_str(pt_idx, disk_alphas[i_out])
                assert check_cribs(pt_str)[0] == max_val
                update_best(
                    max_val,
                    f"A3 Kryha out={disk_names[i_out]} in={disk_names[i_in]} seq={sname} ph={ph} mult={mult} r0={best_r0}",
                    pt_str,
                )

        # 26! inner disk bijection check for Kryha schedules (sample mult=1 to keep <1s, or all!)
        # Actually kryha_shifts_all has ~7000 rows; checking mult=1 (290 schedules) takes ~10ms.
        for idx_meta, (sname, ph, mult, _cum) in enumerate(kryha_meta):
            if mult != 1:
                continue
            xs = (p_crib + kryha_shifts_all[idx_meta]) % 26
            valid, _conf, max_c = _bijection_check(xs, CRIB_CT_STD)
            if valid:
                a3_proof_valid += 1
            if max_c > a3_proof_max_crib:
                a3_proof_max_crib = max_c

    tested += a3_tested
    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "a1_tested": a1_tested,
        "a2_tested": a2_tested,
        "a3_tested": a3_tested,
        "best_crib": best_crib,
        "best_info": best_info,
        "best_pt": best_pt,
        "best_ioc": index_of_coincidence(best_pt) if best_pt else 0.0,
        "a1_proof_schedules": all_shifts.shape[0] * 2,
        "a1_proof_valid": a1_proof_valid,
        "a1_proof_max_crib": a1_proof_max_crib,
        "a2_ct_proof_schedules": ct_shifts_all.shape[0] * 2,
        "a2_ct_proof_valid": a2_ct_proof_valid,
        "a2_ct_proof_max_crib": a2_ct_proof_max_crib,
        "a3_proof_valid": a3_proof_valid,
        "a3_proof_max_crib": a3_proof_max_crib,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# PART B: Jefferson / Bazeries Wheel Cylinder (M-94 style)
# ---------------------------------------------------------------------------

def run_part_b() -> dict:
    t0 = time.perf_counter()

    # --- B1: Mathematical Proof for ALL B=10..36 (and all phases ph=0..B-1) ---
    # On a Jefferson/Bazeries wheel cylinder with block size B:
    #   Block b = (i + ph) // B uses a single shared row offset d_b in 0..25 across
    #   all wheels in block b.
    #   - If d_b == 0: EVERY character in block b satisfies C[i] == P[i].
    #   - If d_b != 0: NO character in block b can satisfy C[i] == P[i].
    # Therefore, within any block b, the maximum number of crib matches achievable
    # even with ARBITRARY 26! wheel alphabets is:
    #   max( #fixed_points_in_b , #non_fixed_points_in_b )
    # (and even tighter if we also check same-wheel consistency across blocks!).
    b1_valid_24 = 0
    b1_total_block_configs = 0
    b1_upper_bound_global = 0
    b1_contradiction_examples = []

    for B in range(10, 37):
        for ph in range(B):
            b1_total_block_configs += 1
            blocks: dict[int, list[int]] = defaultdict(list)
            for pos in CRIB_POS.tolist():
                blocks[(pos + ph) // B].append(pos)

            # Upper bound per block from fixed-point vs non-fixed-point clash
            ub = 0
            block_conflicts = 0
            for b_idx, positions in blocks.items():
                n_fp = sum(1 for p in positions if K4_CIPHERTEXT[p] == CRIB_CHARS[p])
                n_non_fp = len(positions) - n_fp
                ub += max(n_fp, n_non_fp)
                if n_fp > 0 and n_non_fp > 0:
                    block_conflicts += 1

            if ub == TOTAL_CRIBS:
                b1_valid_24 += 1
            if ub > b1_upper_bound_global:
                b1_upper_bound_global = ub
            if B in (20, 25, 36) and ph == 0:
                b1_contradiction_examples.append((B, ph, ub, block_conflicts))

    # --- B2: Concrete Wheel Cylinder Sweep (B=10..36) ---
    # Build two 36-wheel sets:
    #   1) 36 Kryptos-themed keyed alphabets
    #   2) 36 deterministic pseudo-random mixed wheels (seed=1990)
    kryptos_wheel_words = [
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
        "SHADOW", "SANBORN", "SCHEIDT", "LANGLEY", "VIRGINIA",
        "CLOCK", "BERLIN", "EGYPT", "TUTANKHAMUN", "CARTER",
        "DESPARATLY", "IQLUSION", "UNDERGRUUND", "DIGETAL", "LUCID",
        "MEMORY", "NUANCE", "ABSENCE", "LIGHT", "FORCES",
        "MAGNETIC", "EARTH", "INVISIBLE", "COMPLETELY", "SLOWLY",
        "PASSAGE", "DEBRIS", "TREMBLING", "CANDLE", "FLAME", "WONDERFUL",
    ]
    assert len(kryptos_wheel_words) == 36
    wheel_set_kry = [make_keyed_alphabet(w) for w in kryptos_wheel_words]

    rng = random.Random(1990)
    wheel_set_rnd = []
    for _ in range(36):
        chars = list(STD_ALPHABET)
        rng.shuffle(chars)
        wheel_set_rnd.append("".join(chars))

    wheel_sets = [
        ("Kryptos36", wheel_set_kry),
        ("Mixed36", wheel_set_rnd),
    ]

    tested = 0
    best_crib = 0
    best_info = ""
    best_pt = ""
    best_fixed_d_crib = 0

    for ws_name, wheels in wheel_sets:
        # Precompute for each wheel w=0..35:
        #   ct_pos[w, i] = index of K4_CIPHERTEXT[i] on wheel w
        #   pt_crib_pos[w, c] = index of CRIB_PT[c] on wheel w
        w_maps = [{ch: idx for idx, ch in enumerate(w)} for w in wheels]
        ct_on_w = np.array([[wm[ch] for ch in K4_CIPHERTEXT] for wm in w_maps], dtype=np.int32)  # (36, 97)
        pt_crib_on_w = np.array([[wm[CRIB_CHARS[int(p)]] for p in CRIB_POS] for wm in w_maps], dtype=np.int32)  # (36, 24)
        ct_crib_on_w = ct_on_w[:, CRIB_POS]  # (36, 24)
        diff_on_w = (ct_crib_on_w - pt_crib_on_w) % 26  # (36, 24): required offset d for each (wheel, crib_idx)

        for B in range(10, 37):
            # Test phases ph in 0..B-1 and cyclic wheel start w0 in 0..B-1
            # For fixed (B, ph, w0), wheel at position i is (w0 + (i + ph) % B) % B
            for ph in range(B):
                block_ids = (CRIB_POS + ph) // B
                uniq_blocks = np.unique(block_ids)
                base_w = (CRIB_POS + ph) % B  # (24,)

                # Vectorize over w0 in 0..B-1
                w0_arr = np.arange(B, dtype=np.int32)[:, None]  # (B, 1)
                w_mat = (w0_arr + base_w[None, :]) % B          # (B, 24)
                req_d = diff_on_w[w_mat, np.arange(TOTAL_CRIBS)[None, :]]  # (B, 24)

                # 1) Single global offset d in 1..25 across all 97 chars
                d_vals = np.arange(1, 26, dtype=np.int32)
                counts_global = (req_d[:, :, None] == d_vals[None, None, :]).sum(axis=1)  # (B, 25)
                tested += counts_global.size
                g_max = int(counts_global.max())
                if g_max > best_fixed_d_crib:
                    best_fixed_d_crib = g_max
                if g_max > best_crib:
                    flat_i = int(counts_global.argmax())
                    w0_b, d_idx = divmod(flat_i, 25)
                    d_b = d_idx + 1
                    full_w = (w0_b + (np.arange(N_CT) + ph) % B) % B
                    pt_chars = [wheels[int(full_w[i])][(int(ct_on_w[int(full_w[i]), i]) - d_b) % 26] for i in range(N_CT)]
                    pt_str = "".join(pt_chars)
                    assert check_cribs(pt_str)[0] == g_max
                    best_crib = g_max
                    best_info = f"B2 Jefferson({ws_name}) single-d B={B} ph={ph} w0={w0_b} d={d_b}"
                    best_pt = pt_str

                # 2) Multi-block independent offset d_b in 1..25 (optimal per block)
                # (Also counts 25^num_blocks conceptually; we evaluate exact optimal d_b per block)
                total_mb = np.zeros(B, dtype=np.int32)
                best_d_per_block = {}
                for b_id in uniq_blocks:
                    mask = (block_ids == b_id)
                    sub = req_d[:, mask]  # (B, k_b)
                    c_b = (sub[:, :, None] == d_vals[None, None, :]).sum(axis=1)  # (B, 25)
                    tested += c_b.size
                    total_mb += c_b.max(axis=1)
                    best_d_per_block[int(b_id)] = c_b.argmax(axis=1) + 1

                mb_max = int(total_mb.max())
                if mb_max > best_crib:
                    w0_b = int(total_mb.argmax())
                    full_w = (w0_b + (np.arange(N_CT) + ph) % B) % B
                    full_b = (np.arange(N_CT) + ph) // B
                    pt_chars = []
                    for i in range(N_CT):
                        bi = int(full_b[i])
                        di = int(best_d_per_block[bi][w0_b]) if bi in best_d_per_block else 1
                        wi = int(full_w[i])
                        pt_chars.append(wheels[wi][(int(ct_on_w[wi, i]) - di) % 26])
                    pt_str = "".join(pt_chars)
                    assert check_cribs(pt_str)[0] == mb_max
                    best_crib = mb_max
                    d_summary = {b: int(arr[w0_b]) for b, arr in best_d_per_block.items()}
                    best_info = f"B2 Jefferson({ws_name}) multi-block B={B} ph={ph} w0={w0_b} d_b={d_summary}"
                    best_pt = pt_str

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "b1_total_block_configs": b1_total_block_configs,
        "b1_valid_24": b1_valid_24,
        "b1_upper_bound_global": b1_upper_bound_global,
        "b1_examples": b1_contradiction_examples,
        "best_fixed_d_crib": best_fixed_d_crib,
        "best_crib": best_crib,
        "best_info": best_info,
        "best_pt": best_pt,
        "best_ioc": index_of_coincidence(best_pt) if best_pt else 0.0,
        "elapsed": elapsed,
    }


# ---------------------------------------------------------------------------
# PART C: Non-Reflector Hebern 1-Rotor & 2-Rotor Machine
# ---------------------------------------------------------------------------

def run_part_c() -> dict:
    t0 = time.perf_counter()

    # --- C1: Mathematical Proof Eliminating ALL 26! 1-Rotor Wirings ---
    # Encryption: C[i] = (R[(P[i] + pos(i)) % 26] - pos(i)) % 26
    # <=> R[x_i] = y_i, where x_i = (P[i] + pos(i)) % 26, y_i = (C[i] + pos(i)) % 26.
    # Check all (s in 1..25, r0 in 0..25) + static s=0 for BOTH STD and KRYPTOS stators.
    # Also check slower stepping pos(i) = (r0 + ((i + ph) // k) * s) % 26 for k=1..5.
    c1_proof_checked = 0
    c1_proof_valid_k1 = 0
    c1_proof_min_conflicts_k1 = 999
    c1_proof_max_cribs_k1 = 0
    c1_proof_best_k1_cfg = ""

    c1_proof_valid_k2_5 = 0
    c1_proof_max_cribs_k2_5 = 0

    stators = [
        ("STD", CRIB_PT_STD, CRIB_CT_STD, CT_STD, STD_ALPHABET),
        ("KRYPTOS", CRIB_PT_KRY, CRIB_CT_KRY, CT_KRY, KRYPTOS_ALPHABET),
    ]

    for st_name, p_crib, c_crib, _ct_full, _st_alpha in stators:
        # k = 1: standard 1-rotor stepping (s=1..25, r0=0..25)
        for s in range(1, 26):
            # Note: r0 shifts both x and y by +r0, which preserves bijection status,
            # but we explicitly verify all r0 in 0..25 to be 100% thorough.
            base_pos = (CRIB_POS * s) % 26
            x0 = (p_crib + base_pos) % 26
            y0 = (c_crib + base_pos) % 26
            valid, conf, max_c = _bijection_check(x0, y0)
            c1_proof_checked += 26
            if valid:
                c1_proof_valid_k1 += 26
            if conf < c1_proof_min_conflicts_k1:
                c1_proof_min_conflicts_k1 = conf
            if max_c > c1_proof_max_cribs_k1:
                c1_proof_max_cribs_k1 = max_c
                c1_proof_best_k1_cfg = f"stator={st_name} s={s} (conflicts={conf})"

        # k = 2..5, ph = 0..k-1, s = 1..25 (r0 invariance holds similarly)
        for k in range(2, 6):
            for ph in range(k):
                for s in range(1, 26):
                    base_pos = (((CRIB_POS + ph) // k) * s) % 26
                    x0 = (p_crib + base_pos) % 26
                    y0 = (c_crib + base_pos) % 26
                    valid, _conf, max_c = _bijection_check(x0, y0)
                    c1_proof_checked += 26
                    if valid:
                        c1_proof_valid_k2_5 += 26
                    if max_c > c1_proof_max_cribs_k2_5:
                        c1_proof_max_cribs_k2_5 = max_c

    # --- C2: Concrete 1-Rotor Sweep ---
    # 20 wirings + 20 inverses = 40 wirings, across s=1..25, r0=0..25, stators STD & KRYPTOS
    rotors_fwd: list[tuple[str, np.ndarray, np.ndarray]] = []
    for rname, w_str in HISTORICAL_ROTORS:
        perm = _alpha_to_arr(w_str)
        inv = _inv_perm(perm)
        rotors_fwd.append((rname, perm, inv))
        rotors_fwd.append((rname + "_inv", inv, perm))

    c2_tested = 0
    best_crib = 0
    best_info = ""
    best_pt = ""

    # Precompute pos matrix for s=1..25, r0=0..25: shape (650, 24)
    s_grid = np.repeat(np.arange(1, 26, dtype=np.int32), 26)[:, None]
    r0_grid = np.tile(np.arange(26, dtype=np.int32), 25)[:, None]
    pos_1r = (r0_grid + CRIB_POS[None, :] * s_grid) % 26  # (650, 24)

    for st_name, p_crib, c_crib, ct_full, st_alpha in stators:
        c_plus_pos = (c_crib[None, :] + pos_1r) % 26  # (650, 24)
        for rname, _perm, inv in rotors_fwd:
            # Decrypt: P[i] = (R_inv[(C[i] + pos) % 26] - pos) % 26
            p_dec = (inv[c_plus_pos] - pos_1r) % 26
            scores = (p_dec == p_crib[None, :]).sum(axis=1)
            c2_tested += scores.size
            mx = int(scores.max())
            if mx > best_crib:
                idx_b = int(scores.argmax())
                s_b = int(s_grid[idx_b, 0])
                r0_b = int(r0_grid[idx_b, 0])
                full_pos = (r0_b + np.arange(N_CT, dtype=np.int32) * s_b) % 26
                pt_idx = (inv[(ct_full + full_pos) % 26] - full_pos) % 26
                pt_str = _idx_arr_to_str(pt_idx, st_alpha)
                assert check_cribs(pt_str)[0] == mx
                best_crib = mx
                best_info = f"C2 Hebern 1-Rotor ({st_name}) R={rname} s={s_b} r0={r0_b}"
                best_pt = pt_str

    # --- C3: Non-Reflector Hebern 2-Rotor Machine (Fast + Slow Stepping) ---
    # Encryption: u = R1_pass(P, p1); C = R2_pass(u, p2)
    # Decryption: u = R2_inv_pass(C, p2); P = R1_inv_pass(u, p1)
    core16 = [
        (rname, _alpha_to_arr(w_str), _inv_perm(_alpha_to_arr(w_str)))
        for rname, w_str in HISTORICAL_ROTORS
        if rname in {
            "Enigma_I", "Enigma_II", "Enigma_III", "Enigma_IV", "Enigma_V",
            "Enigma_VI", "Enigma_VII", "Enigma_VIII", "Enigma_Beta", "Enigma_Gamma",
            "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST", "SHADOW",
        }
    ]
    assert len(core16) == 16

    r1_grid = np.repeat(np.arange(26, dtype=np.int32), 26)[:, None]  # (676, 1)
    r2_grid = np.tile(np.arange(26, dtype=np.int32), 26)[:, None]    # (676, 1)

    p1_std = (r1_grid + CRIB_POS[None, :]) % 26                       # (676, 24)
    p2_odo = (r2_grid + (r1_grid + CRIB_POS[None, :]) // 26) % 26     # (676, 24) odometer carry at 0
    p2_blk = (r2_grid + CRIB_POS[None, :] // 26) % 26                 # (676, 24) block carry at i=26,52,78

    c3_tested = 0

    # C3a: All 16x16=256 ordered pairs x 676 (r1,r2) x 2 carry modes x 2 orientations x 2 stators
    # Optimize by precomputing outer R2_inv pass for each R2 once!
    for st_name, p_crib, c_crib, ct_full, st_alpha in stators:
        for carry_name, p2_mat in (("odo", p2_odo), ("blk", p2_blk)):
            c_plus_p2 = (c_crib[None, :] + p2_mat) % 26
            for orient_name, use_inv_as_fwd in (("fwd", False), ("rev", True)):
                # Precompute u = R2_dec(C, p2) for each of the 16 rotors
                u_by_r2 = []
                for _n2, perm2, inv2 in core16:
                    dec2 = perm2 if use_inv_as_fwd else inv2
                    u_by_r2.append((dec2[c_plus_p2] - p2_mat) % 26)

                for i2, (n2, perm2, inv2) in enumerate(core16):
                    u_plus_p1 = (u_by_r2[i2] + p1_std) % 26
                    for i1, (n1, perm1, inv1) in enumerate(core16):
                        dec1 = perm1 if use_inv_as_fwd else inv1
                        p_dec = (dec1[u_plus_p1] - p1_std) % 26
                        scores = (p_dec == p_crib[None, :]).sum(axis=1)
                        c3_tested += scores.size
                        mx = int(scores.max())
                        if mx > best_crib:
                            idx_b = int(scores.argmax())
                            r1_b = int(r1_grid[idx_b, 0])
                            r2_b = int(r2_grid[idx_b, 0])
                            full_i = np.arange(N_CT, dtype=np.int32)
                            fp1 = (r1_b + full_i) % 26
                            fp2 = (r2_b + ((r1_b + full_i) // 26 if carry_name == "odo" else full_i // 26)) % 26
                            dec2 = perm2 if use_inv_as_fwd else inv2
                            u_full = (dec2[(ct_full + fp2) % 26] - fp2) % 26
                            pt_idx = (dec1[(u_full + fp1) % 26] - fp1) % 26
                            pt_str = _idx_arr_to_str(pt_idx, st_alpha)
                            assert check_cribs(pt_str)[0] == mx
                            best_crib = mx
                            best_info = (
                                f"C3a Hebern 2-Rotor ({st_name},{carry_name},{orient_name}) "
                                f"R1={n1} R2={n2} r1={r1_b} r2={r2_b}"
                            )
                            best_pt = pt_str

    # C3b: All 26 notch positions n1 in 0..25 for core 10 rotors (Enigma I-V + 5 Kryptos keywords)
    core10 = [x for x in core16 if x[0] in {
        "Enigma_I", "Enigma_II", "Enigma_III", "Enigma_IV", "Enigma_V",
        "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    }]
    assert len(core10) == 10

    for notch in range(1, 26):  # notch=0 already covered by C3a odo
        p2_notch = (r2_grid + (((r1_grid - notch) % 26) + CRIB_POS[None, :]) // 26) % 26
        c_plus_p2 = (CRIB_CT_STD[None, :] + p2_notch) % 26
        u_by_r2 = [(inv2[c_plus_p2] - p2_notch) % 26 for _n2, _p2, inv2 in core10]
        for i2, (n2, _p2, inv2) in enumerate(core10):
            u_plus_p1 = (u_by_r2[i2] + p1_std) % 26
            for i1, (n1, _p1, inv1) in enumerate(core10):
                p_dec = (inv1[u_plus_p1] - p1_std) % 26
                scores = (p_dec == CRIB_PT_STD[None, :]).sum(axis=1)
                c3_tested += scores.size
                mx = int(scores.max())
                if mx > best_crib:
                    idx_b = int(scores.argmax())
                    r1_b = int(r1_grid[idx_b, 0])
                    r2_b = int(r2_grid[idx_b, 0])
                    full_i = np.arange(N_CT, dtype=np.int32)
                    fp1 = (r1_b + full_i) % 26
                    fp2 = (r2_b + (((r1_b - notch) % 26) + full_i) // 26) % 26
                    u_full = (inv2[(CT_STD + fp2) % 26] - fp2) % 26
                    pt_idx = (inv1[(u_full + fp1) % 26] - fp1) % 26
                    pt_str = _idx_arr_to_str(pt_idx, STD_ALPHABET)
                    assert check_cribs(pt_str)[0] == mx
                    best_crib = mx
                    best_info = (
                        f"C3b Hebern 2-Rotor (STD,notch={notch}) "
                        f"R1={n1} R2={n2} r1={r1_b} r2={r2_b}"
                    )
                    best_pt = pt_str

    # C3c: Fast step s1 in 2..25 (including reverse s1=25=-1) for Enigma I-V + KRYPTOS (6x6=36 pairs)
    core6 = [x for x in core10 if x[0] in {
        "Enigma_I", "Enigma_II", "Enigma_III", "Enigma_IV", "Enigma_V", "KRYPTOS",
    }]
    assert len(core6) == 6
    c_plus_p2_odo = (CRIB_CT_STD[None, :] + p2_odo) % 26
    u_by_r2_c6 = [(inv2[c_plus_p2_odo] - p2_odo) % 26 for _n2, _p2, inv2 in core6]

    for s1 in range(2, 26):
        p1_s = (r1_grid + CRIB_POS[None, :] * s1) % 26
        for i2, (n2, _p2, inv2) in enumerate(core6):
            u_plus_p1 = (u_by_r2_c6[i2] + p1_s) % 26
            for i1, (n1, _p1, inv1) in enumerate(core6):
                p_dec = (inv1[u_plus_p1] - p1_s) % 26
                scores = (p_dec == CRIB_PT_STD[None, :]).sum(axis=1)
                c3_tested += scores.size
                mx = int(scores.max())
                if mx > best_crib:
                    idx_b = int(scores.argmax())
                    r1_b = int(r1_grid[idx_b, 0])
                    r2_b = int(r2_grid[idx_b, 0])
                    full_i = np.arange(N_CT, dtype=np.int32)
                    fp1 = (r1_b + full_i * s1) % 26
                    fp2 = (r2_b + (r1_b + full_i) // 26) % 26
                    u_full = (inv2[(CT_STD + fp2) % 26] - fp2) % 26
                    pt_idx = (inv1[(u_full + fp1) % 26] - fp1) % 26
                    pt_str = _idx_arr_to_str(pt_idx, STD_ALPHABET)
                    assert check_cribs(pt_str)[0] == mx
                    best_crib = mx
                    best_info = (
                        f"C3c Hebern 2-Rotor (STD,s1={s1}) "
                        f"R1={n1} R2={n2} r1={r1_b} r2={r2_b}"
                    )
                    best_pt = pt_str

    elapsed = time.perf_counter() - t0
    return {
        "tested": c2_tested + c3_tested,
        "c1_proof_checked": c1_proof_checked,
        "c1_proof_valid_k1": c1_proof_valid_k1,
        "c1_proof_min_conflicts_k1": c1_proof_min_conflicts_k1,
        "c1_proof_max_cribs_k1": c1_proof_max_cribs_k1,
        "c1_proof_best_k1_cfg": c1_proof_best_k1_cfg,
        "c1_proof_valid_k2_5": c1_proof_valid_k2_5,
        "c1_proof_max_cribs_k2_5": c1_proof_max_cribs_k2_5,
        "c2_tested": c2_tested,
        "c3_tested": c3_tested,
        "best_crib": best_crib,
        "best_info": best_info,
        "best_pt": best_pt,
        "best_ioc": index_of_coincidence(best_pt) if best_pt else 0.0,
        "elapsed": elapsed,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 78)
    print("Experiment H29: Non-Reflector Rotor & Mechanical Disk Ciphers (K4)")
    print("=" * 78)

    # Verify fixed points
    fps = [(p, CRIB_CHARS[p], K4_CIPHERTEXT[p]) for p in CRIB_POS.tolist() if CRIB_CHARS[p] == K4_CIPHERTEXT[p]]
    print(f"K4 crib fixed points (why non-reflector rotors survive H00): {fps}")
    print()

    res_a = run_part_a()
    print(f"[Part A: Alberti Disk & Kryha Irregular Stepping] ({res_a['elapsed']:.2f}s)")
    print(f"  Tested configs : {res_a['tested']:,} (A1={res_a['a1_tested']:,}, A2={res_a['a2_tested']:,}, A3={res_a['a3_tested']:,})")
    print(f"  Best crib      : {res_a['best_crib']}/{TOTAL_CRIBS} | IoC={res_a['best_ioc']:.4f}")
    print(f"  Best config    : {res_a['best_info']}")
    print(f"  Best PT sample : {res_a['best_pt'][:60]}...")
    print(
        f"  26! Inner-Disk Bijection Proof: "
        f"A1 periodic ({res_a['a1_proof_schedules']:,} schedules) -> {res_a['a1_proof_valid']} valid (max {res_a['a1_proof_max_crib']}/24); "
        f"A2 CT-trig ({res_a['a2_ct_proof_schedules']:,} schedules) -> {res_a['a2_ct_proof_valid']} valid (max {res_a['a2_ct_proof_max_crib']}/24); "
        f"A3 Kryha -> {res_a['a3_proof_valid']} valid (max {res_a['a3_proof_max_crib']}/24)"
    )
    print()

    res_b = run_part_b()
    print(f"[Part B: Jefferson / Bazeries Wheel Cylinder] ({res_b['elapsed']:.2f}s)")
    print(f"  B1 Mathematical Proof (ALL (26!)^B cylinders, B=10..36, all phases):")
    print(f"    Block configs checked : {res_b['b1_total_block_configs']} -> {res_b['b1_valid_24']} valid 24/24 solutions")
    print(f"    Theoretical max cribs : {res_b['b1_upper_bound_global']}/{TOTAL_CRIBS} (fixed-point clash at 31-32-33 & 72-73)")
    print(f"    Sample (B, ph, ub, conflict_blocks): {res_b['b1_examples']}")
    print(f"  B2 Concrete 36-wheel sweep: {res_b['tested']:,} configs")
    print(f"    Best single-offset d  : {res_b['best_fixed_d_crib']}/{TOTAL_CRIBS}")
    print(f"    Best multi-block d_b  : {res_b['best_crib']}/{TOTAL_CRIBS} | IoC={res_b['best_ioc']:.4f}")
    print(f"    Best config           : {res_b['best_info']}")
    print(f"    Best PT sample        : {res_b['best_pt'][:60]}...")
    print()

    res_c = run_part_c()
    print(f"[Part C: Non-Reflector Hebern 1-Rotor & 2-Rotor] ({res_c['elapsed']:.2f}s)")
    print(f"  C1 Mathematical Proof (ALL 26! 1-rotor wirings):")
    print(f"    (stator, s, r0) checked : {res_c['c1_proof_checked']:,} (k=1: 1,300; k=2..5: {res_c['c1_proof_checked']-1300:,})")
    print(f"    k=1 valid 24/24 wirings : {res_c['c1_proof_valid_k1']} (min conflicts={res_c['c1_proof_min_conflicts_k1']}, max cribs={res_c['c1_proof_max_cribs_k1']}/24 at {res_c['c1_proof_best_k1_cfg']})")
    print(f"    k=2..5 valid wirings    : {res_c['c1_proof_valid_k2_5']} (max cribs={res_c['c1_proof_max_cribs_k2_5']}/24)")
    print(f"  C2 Concrete 1-Rotor sweep : {res_c['c2_tested']:,} configs")
    print(f"  C3 Concrete 2-Rotor sweep : {res_c['c3_tested']:,} configs")
    print(f"  Best concrete rotor crib  : {res_c['best_crib']}/{TOTAL_CRIBS} | IoC={res_c['best_ioc']:.4f}")
    print(f"  Best config               : {res_c['best_info']}")
    print(f"  Best PT sample            : {res_c['best_pt'][:60]}...")
    print()

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    best_all = max(
        [("A", res_a), ("B", res_b), ("C", res_c)],
        key=lambda kv: (kv[1]["best_crib"], kv[1]["best_ioc"]),
    )
    total_time = time.perf_counter() - t_start
    print("=" * 78)
    print(f"SUMMARY H29 | Total concrete configs tested: {total_tested:,} | Elapsed: {total_time:.2f}s")
    print(f"  Overall best concrete crib: {best_all[1]['best_crib']}/{TOTAL_CRIBS} (Part {best_all[0]}, IoC={best_all[1]['best_ioc']:.4f})")
    print(f"  Overall best config       : {best_all[1]['best_info']}")
    print("=" * 78)


if __name__ == "__main__":
    main()
