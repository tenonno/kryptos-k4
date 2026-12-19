"""Experiment H59: Alternating-Mode / Alternating-Alphabet Masking,
Chunk-Reversal x Polyalphabetic Substitution, and Atbash/Complement Sandwiched
with Columnar Transposition + Periodic Polyalphabetic Substitution for Kryptos K4.

Three creative pen-and-paper masking families tested analytically against all 24 cribs:

  Part A — Alternating Mode / Alternating Alphabet Polyalphabetic:
    * Schedules:
      1. Block alternation every k in 1..14 chars (all phases 0..2k-1)
      2. All non-constant binary patterns of length L in 2..8
      3. Physical sculpture row 25-28 assignments (all 14 non-constant 4-bit masks)
    * Alternating pairs:
      1. Mode alternation: Vig<->Beau, Vig<->Var, Beau<->Var (over STD and KRYPTOS)
      2. Alphabet alternation: STD<->KRYPTOS (Vig, Beau, Var; both shared shift & shared key letter)
      3. Normal<->Atbash: Normal<->Atbash_PT and Normal<->Atbash_CT (STD/KRYPTOS + cross-alphabet STD Atbash w/ KRYPTOS)
    * Periodic keys p = 1..16:
      - Shared key (t % p)
      - Independent keys per mode: global index (m[t], t % p) and local mode-counter (m[t], cnt_m[t] % p)

  Part B — Chunk-Reversal x Periodic Polyalphabetic:
    * Permutations:
      1. Reverse every k-char chunk (k = 2..31; remainder reversed & unreversed)
      2. Reverse alternating chunks (even chunks / odd chunks; remainder reversed & unreversed)
      3. Physical sculpture rows 25-28 ([0:4], [4:35], [35:66], [66:97]): all 15 non-empty subsets reversed
      4. Full 97-char reversal
    * Periodic polyalphabetic p = 1..16, STD/KRYPTOS x Vig/Beau/Var, both Sub->Rev and Rev->Sub.

  Part C — Atbash / Complement Layer Sandwiched with Columnar Transposition (w = 2..7)
           + Periodic Polyalphabetic (p = 1..12):
    * All 5,912 column permutations for w = 2..7 (both enc and dec directions)
    * Atbash_STD and Atbash_KRY applied on PT-side or CT-side (note: monoalphabetic Atbash
      commutes with transposition, so S->A->T == S->T->A and T->A->S == A->T->S)
    * STD/KRYPTOS x Vig/Beau/Var, p = 1..12, both Sub->Trans and Trans->Sub.
    * Bonus: Column-parity Atbash (Atbash on even or odd columns of the transposition grid).

Pure cryptanalysis only.
"""

from __future__ import annotations

from itertools import permutations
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
CT_CHARS = list(K4_CIPHERTEXT)

STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}
KRY_IDX = {ch: i for i, ch in enumerate(KRYPTOS_ALPHABET)}

# Physical sculpture rows 25-28 slices for K4 (0-indexed)
SCULPTURE_ROWS: list[tuple[int, int]] = [(0, 4), (4, 35), (35, 66), (66, 97)]

# Numeric arrays of CT and CRIB_PT in STD and KRYPTOS alphabets
CT_STD = np.array([STD_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int16)
CT_KRY = np.array([KRY_IDX[c] for c in K4_CIPHERTEXT], dtype=np.int16)
PT_CRIB_STD = np.array([STD_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int16)
PT_CRIB_KRY = np.array([KRY_IDX[c] for c in CRIB_PT_CHARS], dtype=np.int16)

# Atbash lookup tables (mapping index in STD -> index in STD, etc.)
ATBASH_STD_MAP = {STD_ALPHABET[i]: STD_ALPHABET[25 - i] for i in range(26)}
ATBASH_KRY_MAP = {KRYPTOS_ALPHABET[i]: KRYPTOS_ALPHABET[25 - i] for i in range(26)}

# Mapping STD index <-> KRY index for the same letter
KRY_TO_STD_ARR = np.array([STD_IDX[ch] for ch in KRYPTOS_ALPHABET], dtype=np.int16)
STD_TO_KRY_ARR = np.array([KRY_IDX[ch] for ch in STD_ALPHABET], dtype=np.int16)


def _req_key(c_val: np.ndarray, p_val: np.ndarray, mode: str) -> np.ndarray:
    """Compute required key shift in 0..25 for arrays c_val, p_val."""
    if mode == "vig":
        return (c_val - p_val) % 26
    if mode == "beau":
        return (c_val + p_val) % 26
    if mode == "var":
        return (p_val - c_val) % 26
    raise ValueError(f"Unknown mode: {mode}")


def _decrypt_char(c_ch: str, k_val: int, alpha: str, mode: str,
                  atbash_pt: str | None = None, atbash_ct: str | None = None) -> str:
    """Decrypt a single character given shift k_val in `alpha`."""
    idx = STD_IDX if alpha == STD_ALPHABET else KRY_IDX
    if atbash_ct == "std":
        c_ch = ATBASH_STD_MAP[c_ch]
    elif atbash_ct == "kry":
        c_ch = ATBASH_KRY_MAP[c_ch]
    cv = idx[c_ch]
    if mode == "vig":
        pv = (cv - k_val) % 26
    elif mode == "beau":
        pv = (k_val - cv) % 26
    elif mode == "var":
        pv = (cv + k_val) % 26
    else:
        raise ValueError(mode)
    p_ch = alpha[pv]
    if atbash_pt == "std":
        p_ch = ATBASH_STD_MAP[p_ch]
    elif atbash_pt == "kry":
        p_ch = ATBASH_KRY_MAP[p_ch]
    return p_ch


def _score_matrix_fixed_classes(k_mat: np.ndarray, cls_ids: np.ndarray) -> np.ndarray:
    """Compute exact max crib matches (0..24) for each row of k_mat (M, 24)
    given fixed class IDs cls_ids (24,).
    """
    m = k_mat.shape[0]
    scores = np.zeros(m, dtype=np.int16)
    unique_cls = np.unique(cls_ids)
    for c in unique_cls:
        members = np.where(cls_ids == c)[0]
        ln = len(members)
        if ln == 1:
            scores += 1
        elif ln == 2:
            scores += 1 + (k_mat[:, members[0]] == k_mat[:, members[1]])
        else:
            vals = k_mat[:, members]  # (M, ln)
            eq = vals[:, :, None] == vals[:, None, :]  # (M, ln, ln)
            scores += np.max(np.sum(eq, axis=2), axis=1)
    return scores


# =============================================================================
# PART A: Alternating Mode / Alternating Alphabet Polyalphabetic
# =============================================================================

def _build_part_a_schedules() -> list[tuple[str, np.ndarray]]:
    """Build unique 97-bit binary schedules for Part A."""
    seen: set[bytes] = set()
    schedules: list[tuple[str, np.ndarray]] = []

    def add(name: str, arr: np.ndarray) -> None:
        if arr.all() or (~arr.astype(bool)).all():
            return
        key = arr.tobytes()
        if key not in seen:
            seen.add(key)
            schedules.append((name, arr))

    t = np.arange(N, dtype=np.int32)

    # 1. Block alternation every k in 1..14 chars, all phases 0..2k-1
    for k in range(1, 15):
        for phase in range(2 * k):
            arr = (((t + phase) // k) % 2).astype(np.int8)
            add(f"block_k{k}_ph{phase}", arr)

    # 2. All non-constant binary patterns of length 2..8
    for L in range(2, 9):
        for mask in range(1, (1 << L) - 1):
            pat = np.array([(mask >> i) & 1 for i in range(L)], dtype=np.int8)
            arr = pat[t % L]
            bits = "".join(str(int(b)) for b in pat)
            add(f"pat_L{L}_{bits}", arr)

    # 3. Physical sculpture rows 25-28 (14 non-constant 4-bit masks)
    for mask in range(1, 15):
        arr = np.zeros(N, dtype=np.int8)
        bits = []
        for r_idx, (s, e) in enumerate(SCULPTURE_ROWS):
            b = (mask >> r_idx) & 1
            arr[s:e] = b
            bits.append(str(b))
        add(f"rows25_28_{''.join(bits)}", arr)

    return schedules


def _build_part_a_pairs() -> list[dict]:
    """Build all alternating mode/alphabet/Atbash pairs.

    Each pair defines mode0 and mode1 specs plus precomputed k0 (24,) and k1 (24,).
    """
    pairs: list[dict] = []

    def make_spec(alpha_name: str, mode: str,
                  atbash_pt: str | None = None, atbash_ct: str | None = None,
                  key_as_letter: bool = False) -> tuple[dict, np.ndarray]:
        alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
        idx = STD_IDX if alpha_name == "STD" else KRY_IDX
        c_list = []
        p_list = []
        for pos, p_ch in zip(CRIB_POS, CRIB_PT_CHARS):
            c_ch = K4_CIPHERTEXT[int(pos)]
            if atbash_ct == "std":
                c_ch = ATBASH_STD_MAP[c_ch]
            elif atbash_ct == "kry":
                c_ch = ATBASH_KRY_MAP[c_ch]
            if atbash_pt == "std":
                p_ch = ATBASH_STD_MAP[p_ch]
            elif atbash_pt == "kry":
                p_ch = ATBASH_KRY_MAP[p_ch]
            c_list.append(idx[c_ch])
            p_list.append(idx[p_ch])
        c_arr = np.array(c_list, dtype=np.int16)
        p_arr = np.array(p_list, dtype=np.int16)
        k_shift = _req_key(c_arr, p_arr, mode)
        if key_as_letter and alpha_name == "KRY":
            # Convert KRY shift index -> actual key letter -> STD index 0..25
            k_out = KRY_TO_STD_ARR[k_shift]
        else:
            k_out = k_shift
        spec = {
            "alpha": alpha,
            "alpha_name": alpha_name,
            "mode": mode,
            "atbash_pt": atbash_pt,
            "atbash_ct": atbash_ct,
            "key_as_letter": key_as_letter,
        }
        return spec, k_out

    # 1. Mode alternation: Vig<->Beau, Vig<->Var, Beau<->Var over STD and KRY
    for alpha_name in ("STD", "KRY"):
        for m0, m1 in (("vig", "beau"), ("vig", "var"), ("beau", "var")):
            s0, k0 = make_spec(alpha_name, m0)
            s1, k1 = make_spec(alpha_name, m1)
            pairs.append({"name": f"{alpha_name}:{m0}<->{m1}", "s0": s0, "s1": s1, "k0": k0, "k1": k1})

    # 2. Alphabet alternation: STD<->KRY for Vig, Beau, Var (both shift-shared and letter-shared)
    for m in ("vig", "beau", "var"):
        s0, k0 = make_spec("STD", m, key_as_letter=False)
        s1, k1 = make_spec("KRY", m, key_as_letter=False)
        pairs.append({"name": f"STD<->KRY:{m}(shift)", "s0": s0, "s1": s1, "k0": k0, "k1": k1})

        s0l, k0l = make_spec("STD", m, key_as_letter=True)
        s1l, k1l = make_spec("KRY", m, key_as_letter=True)
        pairs.append({"name": f"STD<->KRY:{m}(letter)", "s0": s0l, "s1": s1l, "k0": k0l, "k1": k1l})

    # 3. Normal <-> Atbash
    for m in ("vig", "beau", "var"):
        # STD normal <-> STD atbash (PT / CT)
        s0, k0 = make_spec("STD", m)
        s1p, k1p = make_spec("STD", m, atbash_pt="std")
        s1c, k1c = make_spec("STD", m, atbash_ct="std")
        pairs.append({"name": f"STD:{m}:Norm<->AtbPT", "s0": s0, "s1": s1p, "k0": k0, "k1": k1p})
        pairs.append({"name": f"STD:{m}:Norm<->AtbCT", "s0": s0, "s1": s1c, "k0": k0, "k1": k1c})

        # KRY normal <-> KRY atbash (PT / CT) and STD atbash (PT / CT)
        sk0, kk0 = make_spec("KRY", m)
        for ab_type in ("kry", "std"):
            sk1p, kk1p = make_spec("KRY", m, atbash_pt=ab_type)
            sk1c, kk1c = make_spec("KRY", m, atbash_ct=ab_type)
            pairs.append({"name": f"KRY:{m}:Norm<->Atb({ab_type})PT", "s0": sk0, "s1": sk1p, "k0": kk0, "k1": kk1p})
            pairs.append({"name": f"KRY:{m}:Norm<->Atb({ab_type})CT", "s0": sk0, "s1": sk1c, "k0": kk0, "k1": kk1c})

    return pairs


def _decrypt_part_a_candidate(pair: dict, sched: np.ndarray, cls_full: np.ndarray,
                              k_crib: np.ndarray) -> tuple[str, float, float, int]:
    """Reconstruct plaintext for a 24/24 (or best) Part A hit.

    Returns (plaintext, ioc_all, ioc_noncrib_det, n_constraints).
    """
    cls_crib = cls_full[CRIB_POS]
    key_map: dict[int, int] = {}
    for c_id in np.unique(cls_crib):
        members = np.where(cls_crib == c_id)[0]
        vals, counts = np.unique(k_crib[members], return_counts=True)
        key_map[int(c_id)] = int(vals[np.argmax(counts)])

    n_constraints = 24 - len(key_map)
    crib_set = set(int(x) for x in CRIB_POS)

    pt_chars: list[str] = []
    noncrib_det: list[str] = []
    for t in range(N):
        c_id = int(cls_full[t])
        k_val = key_map.get(c_id, 0)
        spec = pair["s0"] if sched[t] == 0 else pair["s1"]
        if spec["key_as_letter"] and spec["alpha_name"] == "KRY":
            k_shift = int(STD_TO_KRY_ARR[k_val])
        else:
            k_shift = k_val
        ch = _decrypt_char(
            K4_CIPHERTEXT[t], k_shift, spec["alpha"], spec["mode"],
            spec["atbash_pt"], spec["atbash_ct"],
        )
        pt_chars.append(ch)
        if c_id in key_map and t not in crib_set:
            noncrib_det.append(ch)

    pt = "".join(pt_chars)
    ioc_all = index_of_coincidence(pt)
    ioc_nc = index_of_coincidence("".join(noncrib_det)) if len(noncrib_det) >= 2 else 0.0
    return pt, ioc_all, ioc_nc, n_constraints


def run_part_a() -> dict:
    t0 = time.perf_counter()
    schedules = _build_part_a_schedules()
    pairs = _build_part_a_pairs()
    n_pairs = len(pairs)

    K0 = np.stack([p["k0"] for p in pairs], axis=0)  # (n_pairs, 24)
    K1 = np.stack([p["k1"] for p in pairs], axis=0)  # (n_pairs, 24)

    tested = 0
    shared_best = 0
    shared_best_info = None
    shared_24_hits: list[dict] = []

    indep_best = 0
    indep_24_count = 0
    indep_24_ge1 = 0
    indep_24_ge4 = 0
    indep_24_ge8 = 0
    indep_max_con_24 = 0
    indep_best_ioc_nc = 0.0
    indep_best_hit = None
    indep_top_hits: list[dict] = []

    # Precompute shared class IDs for p=1..16
    shared_cls_full = {p: (np.arange(N, dtype=np.int32) % p) for p in range(1, 17)}
    shared_cls_crib = {p: (CRIB_POS % p) for p in range(1, 17)}

    for sched_name, sched in schedules:
        m_crib = sched[CRIB_POS]  # (24,)
        k_mat = np.where(m_crib[None, :] == 0, K0, K1)  # (n_pairs, 24)

        # Precompute local mode counter for this schedule
        cnt0 = np.cumsum(sched == 0) - 1
        cnt1 = np.cumsum(sched == 1) - 1
        local_cnt = np.where(sched == 0, cnt0, cnt1)
        local_cnt_crib = local_cnt[CRIB_POS]

        for p in range(1, 17):
            # 1. Shared key
            scores = _score_matrix_fixed_classes(k_mat, shared_cls_crib[p])
            tested += n_pairs
            mx = int(np.max(scores))
            if mx > shared_best:
                shared_best = mx
                bi = int(np.argmax(scores))
                pt, ioc_all, ioc_nc, n_con = _decrypt_part_a_candidate(
                    pairs[bi], sched, shared_cls_full[p], k_mat[bi]
                )
                shared_best_info = {
                    "score": mx, "pair": pairs[bi]["name"], "sched": sched_name,
                    "p": p, "ioc": ioc_all, "ioc_nc": ioc_nc, "n_con": n_con, "pt": pt,
                }
            if mx == 24:
                for bi in np.where(scores == 24)[0]:
                    pt, ioc_all, ioc_nc, n_con = _decrypt_part_a_candidate(
                        pairs[int(bi)], sched, shared_cls_full[p], k_mat[int(bi)]
                    )
                    shared_24_hits.append({
                        "pair": pairs[int(bi)]["name"], "sched": sched_name,
                        "p": p, "ioc": ioc_all, "ioc_nc": ioc_nc, "n_con": n_con, "pt": pt,
                    })

            # 2. Independent keys (global & local)
            for km_name, cls_full, cls_crib in (
                ("indep_global", sched.astype(np.int32) * p + (np.arange(N, dtype=np.int32) % p),
                 m_crib.astype(np.int32) * p + (CRIB_POS % p)),
                ("indep_local", sched.astype(np.int32) * p + (local_cnt % p),
                 m_crib.astype(np.int32) * p + (local_cnt_crib % p)),
            ):
                scores_i = _score_matrix_fixed_classes(k_mat, cls_crib)
                tested += n_pairs
                mxi = int(np.max(scores_i))
                if mxi > indep_best:
                    indep_best = mxi
                if mxi == 24:
                    idxs = np.where(scores_i == 24)[0]
                    cnt_24 = len(idxs)
                    n_con = 24 - len(np.unique(cls_crib))
                    indep_24_count += cnt_24
                    if n_con > indep_max_con_24:
                        indep_max_con_24 = n_con
                    if n_con >= 1:
                        indep_24_ge1 += cnt_24
                    if n_con >= 4:
                        indep_24_ge4 += cnt_24
                    if n_con >= 8:
                        indep_24_ge8 += cnt_24
                    # Decrypt all hits with n_con >= 1 to verify IoC on non-crib chars
                    if n_con >= 1:
                        for bi in idxs:
                            pt, ioc_all, ioc_nc, _ = _decrypt_part_a_candidate(
                                pairs[int(bi)], sched, cls_full, k_mat[int(bi)]
                            )
                            if ioc_nc > indep_best_ioc_nc:
                                indep_best_ioc_nc = ioc_nc
                                indep_best_hit = {
                                    "key_mode": km_name, "pair": pairs[int(bi)]["name"],
                                    "sched": sched_name, "p": p, "ioc": ioc_all,
                                    "ioc_nc": ioc_nc, "n_con": n_con, "pt": pt,
                                }
                            if ioc_nc >= 0.055 or n_con >= 4:
                                indep_top_hits.append({
                                    "key_mode": km_name, "pair": pairs[int(bi)]["name"],
                                    "sched": sched_name, "p": p, "ioc": ioc_all,
                                    "ioc_nc": ioc_nc, "n_con": n_con, "pt": pt,
                                })

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "n_schedules": len(schedules),
        "n_pairs": n_pairs,
        "shared_best": shared_best,
        "shared_best_info": shared_best_info,
        "shared_24_hits": shared_24_hits,
        "indep_best": indep_best,
        "indep_24_count": indep_24_count,
        "indep_24_nontrivial_ge1": indep_24_ge1,
        "indep_24_nontrivial_ge4": indep_24_ge4,
        "indep_24_nontrivial_ge8": indep_24_ge8,
        "indep_max_con_24": indep_max_con_24,
        "indep_best_hit": indep_best_hit,
        "indep_top_ioc_hits": sorted(
            indep_top_hits, key=lambda x: x["ioc_nc"], reverse=True
        )[:5],
        "elapsed": elapsed,
    }


# =============================================================================
# PART B: Chunk-Reversal x Periodic Polyalphabetic
# =============================================================================

def _build_part_b_perms() -> list[tuple[str, np.ndarray]]:
    """Build unique chunk-reversal and sculpture-row-reversal involutions."""
    seen: set[bytes] = set()
    perms: list[tuple[str, np.ndarray]] = []
    ident = np.arange(N, dtype=np.int32)

    def add(name: str, arr: np.ndarray) -> None:
        if np.array_equal(arr, ident):
            return
        key = arr.tobytes()
        if key not in seen:
            seen.add(key)
            perms.append((name, arr))

    # 1. Chunk reversal for k = 2..31
    for k in range(2, 32):
        for mode in ("all", "even", "odd"):
            for rev_rem in (True, False):
                arr = np.arange(N, dtype=np.int32)
                n_chunks = (N + k - 1) // k
                for c_idx in range(n_chunks):
                    s = c_idx * k
                    e = min(s + k, N)
                    is_rem = (e - s) < k
                    if is_rem and not rev_rem:
                        continue
                    if mode == "all" or (mode == "even" and c_idx % 2 == 0) or (mode == "odd" and c_idx % 2 == 1):
                        arr[s:e] = arr[s:e][::-1]
                add(f"chunk_k{k}_{mode}_{'remR' if rev_rem else 'remK'}", arr)

    # 2. Physical sculpture rows 25-28 (15 non-empty subsets)
    for mask in range(1, 16):
        arr = np.arange(N, dtype=np.int32)
        rev_rows = []
        for r_idx, (s, e) in enumerate(SCULPTURE_ROWS):
            if (mask >> r_idx) & 1:
                arr[s:e] = arr[s:e][::-1]
                rev_rows.append(str(25 + r_idx))
        add(f"rows_rev_{'_'.join(rev_rows)}", arr)

    # 3. Full reversal
    add("full_rev_97", np.arange(N - 1, -1, -1, dtype=np.int32))

    return perms


def run_part_b() -> dict:
    t0 = time.perf_counter()
    perms = _build_part_b_perms()
    n_perms = len(perms)
    perm_mat = np.stack([p for _, p in perms], axis=0)  # (n_perms, 97)
    perm_crib = perm_mat[:, CRIB_POS]  # (n_perms, 24), involutions so inv_perm == perm

    # 6 cipher configs: STD/KRY x Vig/Beau/Var
    configs = [
        ("STD", "vig", CT_STD, PT_CRIB_STD),
        ("STD", "beau", CT_STD, PT_CRIB_STD),
        ("STD", "var", CT_STD, PT_CRIB_STD),
        ("KRY", "vig", CT_KRY, PT_CRIB_KRY),
        ("KRY", "beau", CT_KRY, PT_CRIB_KRY),
        ("KRY", "var", CT_KRY, PT_CRIB_KRY),
    ]

    tested = 0
    best_score = 0
    best_info = None
    hits_24: list[dict] = []

    for alpha_name, mode, ct_arr, pt_crib in configs:
        c_mapped = ct_arr[perm_crib]  # (n_perms, 24)
        k_mat = _req_key(c_mapped, pt_crib[None, :], mode)  # (n_perms, 24)
        alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET

        # Order 1: Sub -> Rev (key index = CRIB_POS % p)
        for p in range(1, 17):
            cls_ids = CRIB_POS % p
            scores = _score_matrix_fixed_classes(k_mat, cls_ids)
            tested += n_perms
            mx = int(np.max(scores))
            if mx > best_score:
                best_score = mx
                bi = int(np.argmax(scores))
                best_info = _reconstruct_part_b(
                    perms[bi][0], perms[bi][1], alpha, alpha_name, mode, "Sub->Rev", p, k_mat[bi], mx
                )
            if mx == 24:
                for bi in np.where(scores == 24)[0]:
                    hits_24.append(_reconstruct_part_b(
                        perms[int(bi)][0], perms[int(bi)][1], alpha, alpha_name, mode, "Sub->Rev", p, k_mat[int(bi)], 24
                    ))

        # Order 2: Rev -> Sub (key index = perm[CRIB_POS] % p)
        same_key = (k_mat[:, :, None] == k_mat[:, None, :])  # (n_perms, 24, 24)
        for p in range(1, 17):
            cls_mat = perm_crib % p  # (n_perms, 24)
            same_cls = (cls_mat[:, :, None] == cls_mat[:, None, :])
            agree = np.sum(same_cls & same_key, axis=2)  # (n_perms, 24)
            scores = np.zeros(n_perms, dtype=np.int16)
            for r in range(p):
                scores += np.max(np.where(cls_mat == r, agree, 0), axis=1)
            tested += n_perms
            mx = int(np.max(scores))
            if mx > best_score:
                best_score = mx
                bi = int(np.argmax(scores))
                best_info = _reconstruct_part_b(
                    perms[bi][0], perms[bi][1], alpha, alpha_name, mode, "Rev->Sub", p, k_mat[bi], mx
                )
            if mx == 24:
                for bi in np.where(scores == 24)[0]:
                    hits_24.append(_reconstruct_part_b(
                        perms[int(bi)][0], perms[int(bi)][1], alpha, alpha_name, mode, "Rev->Sub", p, k_mat[int(bi)], 24
                    ))

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested,
        "n_perms": n_perms,
        "best_score": best_score,
        "best_info": best_info,
        "hits_24": hits_24,
        "elapsed": elapsed,
    }


def _reconstruct_part_b(perm_name: str, perm: np.ndarray, alpha: str, alpha_name: str,
                        mode: str, order: str, p: int, k_crib: np.ndarray, score: int) -> dict:
    cls_crib = (CRIB_POS % p) if order == "Sub->Rev" else (perm[CRIB_POS] % p)
    key_map: dict[int, int] = {}
    for r in range(p):
        members = np.where(cls_crib == r)[0]
        if len(members) > 0:
            vals, counts = np.unique(k_crib[members], return_counts=True)
            key_map[r] = int(vals[np.argmax(counts)])
    pt_chars = []
    for i in range(N):
        j = int(perm[i])
        r = (i % p) if order == "Sub->Rev" else (j % p)
        k_val = key_map.get(r, 0)
        pt_chars.append(_decrypt_char(K4_CIPHERTEXT[j], k_val, alpha, mode))
    pt = "".join(pt_chars)
    matched, _ = check_cribs(pt)
    return {
        "score": score, "verified_cribs": matched, "perm": perm_name,
        "alpha": alpha_name, "mode": mode, "order": order, "p": p,
        "ioc": index_of_coincidence(pt), "pt": pt,
    }


# =============================================================================
# PART C: Atbash / Complement Layer Sandwiched with Columnar Transposition
#         (w = 2..7) + Periodic Polyalphabetic (p = 1..12)
# =============================================================================

def _columnar_enc_perm(w: int, col_order: tuple[int, ...]) -> np.ndarray:
    """Gather permutation for irregular columnar transposition of length N=97.
    Write row-by-row into width w, read column-by-column in `col_order`.
    out[j] = inp[perm[j]].
    """
    n_full, rem = divmod(N, w)
    out = []
    for col in col_order:
        col_len = n_full + (1 if col < rem else 0)
        for row in range(col_len):
            out.append(row * w + col)
    return np.array(out, dtype=np.int32)


def _build_part_c_perms() -> tuple[list[tuple[int, tuple[int, ...], str]], np.ndarray]:
    """Build all columnar permutations for w = 2..7 (both enc and dec directions).

    Returns (meta_list, inv_perms_array) where inv_perms[k, i] is the ciphertext
    position j to which plaintext position i maps.
    """
    meta: list[tuple[int, tuple[int, ...], str]] = []
    inv_list: list[np.ndarray] = []
    for w in range(2, 8):
        for col_order in permutations(range(w)):
            enc = _columnar_enc_perm(w, col_order)
            inv_enc = np.argsort(enc).astype(np.int32)
            # Direction 1: T = enc -> inv_perm = inv_enc
            meta.append((w, col_order, "enc"))
            inv_list.append(inv_enc)
            # Direction 2: T = dec (= inv_enc) -> inv_perm = enc
            meta.append((w, col_order, "dec"))
            inv_list.append(enc)
    return meta, np.stack(inv_list, axis=0)


def run_part_c() -> dict:
    t0 = time.perf_counter()
    meta, inv_perms = _build_part_c_perms()
    n_perms = inv_perms.shape[0]
    inv_crib = inv_perms[:, CRIB_POS]  # (n_perms, 24)

    # Precompute transformed CT and PT arrays for Atbash_STD and Atbash_KRY
    ct_atb_std = "".join(ATBASH_STD_MAP[c] for c in K4_CIPHERTEXT)
    ct_atb_kry = "".join(ATBASH_KRY_MAP[c] for c in K4_CIPHERTEXT)
    pt_atb_std = [ATBASH_STD_MAP[c] for c in CRIB_PT_CHARS]
    pt_atb_kry = [ATBASH_KRY_MAP[c] for c in CRIB_PT_CHARS]

    ct_variants = {
        ("STD", None): CT_STD,
        ("STD", "std"): np.array([STD_IDX[c] for c in ct_atb_std], dtype=np.int16),
        ("STD", "kry"): np.array([STD_IDX[c] for c in ct_atb_kry], dtype=np.int16),
        ("KRY", None): CT_KRY,
        ("KRY", "std"): np.array([KRY_IDX[c] for c in ct_atb_std], dtype=np.int16),
        ("KRY", "kry"): np.array([KRY_IDX[c] for c in ct_atb_kry], dtype=np.int16),
    }
    pt_variants = {
        ("STD", None): PT_CRIB_STD,
        ("STD", "std"): np.array([STD_IDX[c] for c in pt_atb_std], dtype=np.int16),
        ("STD", "kry"): np.array([STD_IDX[c] for c in pt_atb_kry], dtype=np.int16),
        ("KRY", None): PT_CRIB_KRY,
        ("KRY", "std"): np.array([KRY_IDX[c] for c in pt_atb_std], dtype=np.int16),
        ("KRY", "kry"): np.array([KRY_IDX[c] for c in pt_atb_kry], dtype=np.int16),
    }

    # All (atbash_type, side, alpha_name, mode) configs:
    # 2 atbash types (std, kry) x 2 sides (PT, CT) x 2 alphas x 3 modes = 24 configs
    # Note: we deduplicate mathematically identical (c_arr, p_arr, mode) key-difference
    # classes for speed? No, 24 configs with chunked NumPy is fast enough to test ALL 24,
    # and we only need to avoid redundant work if runtime exceeds budget. Let's check:
    # For same-alphabet Atbash (e.g. STD + Atb_STD), Vig(Atb(P)) = (C - (25-P)) = (C+P+1)
    # which has identical same_key matrix to Beau! Still, testing all 24 directly is clean.
    c_configs: list[tuple[str, str | None, str | None, str, str]] = []
    for ab in ("std", "kry"):
        for side in ("PT", "CT"):
            ab_pt = ab if side == "PT" else None
            ab_ct = ab if side == "CT" else None
            for alpha_name in ("STD", "KRY"):
                for mode in ("vig", "beau", "var"):
                    label = f"Atb({ab})_{side}+{alpha_name}_{mode}"
                    c_configs.append((label, ab_pt, ab_ct, alpha_name, mode))

    tested = 0
    best_score = 0
    best_info = None
    hits_24: list[dict] = []

    # Precompute Sub->Trans fixed class IDs for p = 1..12
    sub_first_cls = {p: (CRIB_POS % p) for p in range(1, 13)}

    # Process in chunks for cache-friendly Trans->Sub vectorized scoring
    chunk_size = 2000
    for start in range(0, n_perms, chunk_size):
        end = min(start + chunk_size, n_perms)
        ic_chunk = inv_crib[start:end]  # (B, 24)
        B = end - start

        # Precompute same_cls and per-residue masks for p = 1..12 on this chunk
        same_cls_by_p = {}
        res_masks_by_p = {}
        for p in range(1, 13):
            cm = ic_chunk % p
            same_cls_by_p[p] = (cm[:, :, None] == cm[:, None, :])
            res_masks_by_p[p] = [(cm == r) for r in range(p)]

        for label, ab_pt, ab_ct, alpha_name, mode in c_configs:
            ct_arr = ct_variants[(alpha_name, ab_ct)]
            pt_arr = pt_variants[(alpha_name, ab_pt)]
            c_mapped = ct_arr[ic_chunk]  # (B, 24)
            k_mat = _req_key(c_mapped, pt_arr[None, :], mode)  # (B, 24)

            # Order 1: Sub -> Trans (key index = CRIB_POS % p)
            for p in range(1, 13):
                scores = _score_matrix_fixed_classes(k_mat, sub_first_cls[p])
                tested += B
                mx = int(np.max(scores))
                if mx > best_score:
                    best_score = mx
                    bi = int(np.argmax(scores))
                    best_info = _reconstruct_part_c(
                        meta[start + bi], inv_perms[start + bi],
                        label, ab_pt, ab_ct, alpha_name, mode, "Sub->Trans", p, k_mat[bi], mx
                    )
                if mx == 24:
                    for bi in np.where(scores == 24)[0]:
                        hits_24.append(_reconstruct_part_c(
                            meta[start + int(bi)], inv_perms[start + int(bi)],
                            label, ab_pt, ab_ct, alpha_name, mode, "Sub->Trans", p, k_mat[int(bi)], 24
                        ))

            # Order 2: Trans -> Sub (key index = inv_perm[CRIB_POS] % p)
            same_key = (k_mat[:, :, None] == k_mat[:, None, :])  # (B, 24, 24)
            for p in range(1, 13):
                sc = same_cls_by_p[p]
                agree = np.sum(sc & same_key, axis=2, dtype=np.int16)  # (B, 24)
                scores = np.zeros(B, dtype=np.int16)
                for mask_r in res_masks_by_p[p]:
                    scores += np.max(agree * mask_r, axis=1)
                tested += B
                mx = int(np.max(scores))
                if mx > best_score:
                    best_score = mx
                    bi = int(np.argmax(scores))
                    best_info = _reconstruct_part_c(
                        meta[start + bi], inv_perms[start + bi],
                        label, ab_pt, ab_ct, alpha_name, mode, "Trans->Sub", p, k_mat[bi], mx
                    )
                if mx == 24:
                    for bi in np.where(scores == 24)[0]:
                        hits_24.append(_reconstruct_part_c(
                            meta[start + int(bi)], inv_perms[start + int(bi)],
                            label, ab_pt, ab_ct, alpha_name, mode, "Trans->Sub", p, k_mat[int(bi)], 24
                        ))

    # Bonus: Column-parity Atbash (apply Atbash to even/odd columns in the grid)
    # for w = 2..7, enc & dec, STD/KRY x Vig/Beau/Var, p = 1..12 (Sub->Trans & Trans->Sub)
    bonus_tested = 0
    bonus_best = 0
    bonus_hits_24 = 0
    for w in range(2, 8):
        w_indices = [idx for idx, m in enumerate(meta) if m[0] == w]
        ic_w = inv_crib[w_indices]  # (Bw, 24)
        Bw = len(w_indices)
        col_parity_crib = (CRIB_POS % w) % 2  # (24,)

        same_cls_by_p_w = {}
        res_masks_by_p_w = {}
        for p in range(1, 13):
            cm = ic_w % p
            same_cls_by_p_w[p] = (cm[:, :, None] == cm[:, None, :])
            res_masks_by_p_w[p] = [(cm == r) for r in range(p)]

        for parity_target in (0, 1):
            mask_ab = (col_parity_crib == parity_target)
            for ab in ("std", "kry"):
                for alpha_name in ("STD", "KRY"):
                    pt_norm = pt_variants[(alpha_name, None)]
                    pt_ab = pt_variants[(alpha_name, ab)]
                    pt_mix = np.where(mask_ab, pt_ab, pt_norm)
                    ct_arr = ct_variants[(alpha_name, None)]
                    c_mapped = ct_arr[ic_w]
                    for mode in ("vig", "beau", "var"):
                        k_mat = _req_key(c_mapped, pt_mix[None, :], mode)
                        # Sub->Trans
                        for p in range(1, 13):
                            scores = _score_matrix_fixed_classes(k_mat, sub_first_cls[p])
                            bonus_tested += Bw
                            mx = int(np.max(scores))
                            if mx > bonus_best:
                                bonus_best = mx
                            if mx == 24:
                                bonus_hits_24 += int(np.sum(scores == 24))
                        # Trans->Sub
                        same_key = (k_mat[:, :, None] == k_mat[:, None, :])
                        for p in range(1, 13):
                            sc = same_cls_by_p_w[p]
                            agree = np.sum(sc & same_key, axis=2, dtype=np.int16)
                            scores = np.zeros(Bw, dtype=np.int16)
                            for mask_r in res_masks_by_p_w[p]:
                                scores += np.max(agree * mask_r, axis=1)
                            bonus_tested += Bw
                            mx = int(np.max(scores))
                            if mx > bonus_best:
                                bonus_best = mx
                            if mx == 24:
                                bonus_hits_24 += int(np.sum(scores == 24))

    elapsed = time.perf_counter() - t0
    return {
        "tested": tested + bonus_tested,
        "main_tested": tested,
        "bonus_tested": bonus_tested,
        "n_perms": n_perms,
        "best_score": max(best_score, bonus_best),
        "main_best_score": best_score,
        "bonus_best_score": bonus_best,
        "best_info": best_info,
        "hits_24": hits_24,
        "bonus_hits_24": bonus_hits_24,
        "elapsed": elapsed,
    }


def _reconstruct_part_c(perm_meta: tuple[int, tuple[int, ...], str], inv_perm: np.ndarray,
                        label: str, ab_pt: str | None, ab_ct: str | None,
                        alpha_name: str, mode: str, order: str, p: int,
                        k_crib: np.ndarray, score: int) -> dict:
    alpha = STD_ALPHABET if alpha_name == "STD" else KRYPTOS_ALPHABET
    cls_crib = (CRIB_POS % p) if order == "Sub->Trans" else (inv_perm[CRIB_POS] % p)
    key_map: dict[int, int] = {}
    for r in range(p):
        members = np.where(cls_crib == r)[0]
        if len(members) > 0:
            vals, counts = np.unique(k_crib[members], return_counts=True)
            key_map[r] = int(vals[np.argmax(counts)])
    pt_chars = []
    for i in range(N):
        j = int(inv_perm[i])
        r = (i % p) if order == "Sub->Trans" else (j % p)
        k_val = key_map.get(r, 0)
        pt_chars.append(_decrypt_char(K4_CIPHERTEXT[j], k_val, alpha, mode, ab_pt, ab_ct))
    pt = "".join(pt_chars)
    matched, _ = check_cribs(pt)
    w, col_order, direction = perm_meta
    return {
        "score": score, "verified_cribs": matched,
        "w": w, "col_order": col_order, "dir": direction,
        "label": label, "order": order, "p": p,
        "ioc": index_of_coincidence(pt), "pt": pt,
    }


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 72)
    print("Experiment H59: Alternating-Mode/Alphabet, Chunk-Reversal, Atbash+Columnar")
    print("=" * 72)

    res_a = run_part_a()
    print(f"\n[Part A] Alternating Mode / Alphabet / Atbash (p=1..16)")
    print(f"  Schedules: {res_a['n_schedules']}, Pairs: {res_a['n_pairs']}, Tested: {res_a['tested']:,} ({res_a['elapsed']:.2f}s)")
    print(f"  Shared-key crib_best: {res_a['shared_best']}/24 | 24/24 hits: {len(res_a['shared_24_hits'])}")
    if res_a["shared_best_info"]:
        b = res_a["shared_best_info"]
        print(f"    Best shared: {b['score']}/24 | {b['pair']} | {b['sched']} | p={b['p']} | IoC={b['ioc']:.4f} (non-crib={b['ioc_nc']:.4f})")
        print(f"    PT: {b['pt']}")
    print(f"  Indep-key crib_best:  {res_a['indep_best']}/24 | total 24/24 (incl. 0-constraint): {res_a['indep_24_count']:,}")
    print(f"    24/24 with >=1 constraint: {res_a['indep_24_nontrivial_ge1']:,} | >=4: {res_a['indep_24_nontrivial_ge4']:,} | >=8: {res_a['indep_24_nontrivial_ge8']:,} | max constraints: {res_a['indep_max_con_24']}")
    if res_a["indep_best_hit"]:
        h = res_a["indep_best_hit"]
        print(f"    Best indep 24/24 (con>=1) by non-crib IoC: IoC_nc={h['ioc_nc']:.4f} IoC_all={h['ioc']:.4f} con={h['n_con']} p={h['p']} {h['key_mode']} {h['pair']} {h['sched']}")
        print(f"      PT: {h['pt']}")
    if res_a["indep_top_ioc_hits"]:
        print("    Indep 24/24 hits with IoC_nc >= 0.055 or con >= 4:")
        for h in res_a["indep_top_ioc_hits"]:
            print(f"      IoC_nc={h['ioc_nc']:.4f} IoC_all={h['ioc']:.4f} con={h['n_con']} p={h['p']} {h['key_mode']} {h['pair']} {h['sched']}")
            print(f"        PT: {h['pt']}")

    res_b = run_part_b()
    print(f"\n[Part B] Chunk-Reversal (k=2..31, rows 25-28, full) x Polyalphabetic (p=1..16)")
    print(f"  Unique perms: {res_b['n_perms']}, Tested: {res_b['tested']:,} ({res_b['elapsed']:.2f}s)")
    print(f"  crib_best: {res_b['best_score']}/24 | 24/24 hits: {len(res_b['hits_24'])}")
    if res_b["best_info"]:
        b = res_b["best_info"]
        print(f"    Best: {b['score']}/24 (verified {b['verified_cribs']}/24) | {b['perm']} | {b['alpha']}_{b['mode']} | {b['order']} | p={b['p']} | IoC={b['ioc']:.4f}")
        print(f"    PT: {b['pt']}")

    res_c = run_part_c()
    print(f"\n[Part C] Atbash/Complement + Columnar Transposition (w=2..7) + Polyalphabetic (p=1..12)")
    print(f"  Perms: {res_c['n_perms']:,}, Tested: {res_c['tested']:,} (main={res_c['main_tested']:,}, col-parity bonus={res_c['bonus_tested']:,}) ({res_c['elapsed']:.2f}s)")
    print(f"  crib_best: {res_c['best_score']}/24 (main={res_c['main_best_score']}/24, bonus={res_c['bonus_best_score']}/24) | 24/24 hits: {len(res_c['hits_24'])} (bonus: {res_c['bonus_hits_24']})")
    if res_c["best_info"]:
        b = res_c["best_info"]
        print(f"    Best: {b['score']}/24 (verified {b['verified_cribs']}/24) | w={b['w']} {b['col_order']} ({b['dir']}) | {b['label']} | {b['order']} | p={b['p']} | IoC={b['ioc']:.4f}")
        print(f"    PT: {b['pt']}")

    total_tested = res_a["tested"] + res_b["tested"] + res_c["tested"]
    total_time = time.perf_counter() - t_start
    print("\n" + "=" * 72)
    print(f"SUMMARY: total_tested={total_tested:,} | total_time={total_time:.2f}s")
    print("=" * 72)


if __name__ == "__main__":
    main()
