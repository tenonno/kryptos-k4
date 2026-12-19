"""Preregistered evaluation of 4 hand-operated displacement families evading ST->RV/SS.

Follows experiments/dial_independent/SPEC.md strictly:
  - F1: Periodic-key dial (p in {2,4,5,6,7,8}) + binary PT-trigger stepping (3,000 configs)
  - F2: Alternating multiplicative unit a_{i mod 2} + unrestricted w(P_i) (288 configs)
  - F3: Periodic-sign dial (p in {2,4,5,6}) + unrestricted w(P_i) (216 configs)
  - F4: Linear PT+CT feedback dial s_{i+1} = s_i + a*P_i + b*C_i + c (67,600 configs)

Includes 80 planted synthetic generated-text validations (20 per family) and matched
fixed-composition shuffled null controls (N=1000 for F1/F2/F3/F4).
"""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from collections import Counter, defaultdict
from itertools import product
import json
from pathlib import Path
import random
import sys
import time
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

OUT_DIR = Path(__file__).resolve().parent
N_LEN = len(K4_CIPHERTEXT)
CRIB_POS = np.array(sorted(CRIB_CHARS.keys()), dtype=np.int32)
ENE_POS = np.array(list(range(21, 34)), dtype=np.int32)
BC_POS = np.array(list(range(63, 74)), dtype=np.int32)

# Adjacent within-crib transition start indices: 21..32 (12) + 63..72 (10) = 22
TRANS_POS = np.array(list(range(21, 33)) + list(range(63, 73)), dtype=np.int32)
assert len(TRANS_POS) == 22

ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}
ALPHA_IDX = {name: {ch: i for i, ch in enumerate(alpha)} for name, alpha in ALPHABETS.items()}
UNITS = tuple(a for a in range(26) if a % 2 == 1 and a % 13 != 0)
assert len(UNITS) == 12

# Precompute repeated plaintext event groups among TRANS_POS
# For each repeated event P_i, we check if all occurrences give the same w(P_i).
# Total excess equations = sum(len(occ) - 1) = 10 across 9 repeated events!
EVENT_GROUPS: list[tuple[str, list[int]]] = []
_tmp_g: dict[str, list[int]] = defaultdict(list)
for idx_t, pos in enumerate(TRANS_POS.tolist()):
    _tmp_g[CRIB_CHARS[pos]].append(idx_t)
for ch, idxs in sorted(_tmp_g.items()):
    if len(idxs) >= 2:
        EVENT_GROUPS.append((ch, idxs))
TOTAL_LOCAL_EQS = sum(len(idxs) - 1 for _, idxs in EVENT_GROUPS)
assert len(EVENT_GROUPS) == 9 and TOTAL_LOCAL_EQS == 10

# Trigger sets for F1 (defined by plaintext character/rank in active alphabet)
TRIGGER_NAMES = ("AEIOU", "AEIOUY", "KRYPTOS", "FIRST_HALF", "EVEN_RANK")


def make_trigger_set(tname: str, alpha: str) -> set[int]:
    idx = {ch: i for i, ch in enumerate(alpha)}
    if tname == "AEIOU":
        return {idx[c] for c in "AEIOU"}
    if tname == "AEIOUY":
        return {idx[c] for c in "AEIOUY"}
    if tname == "KRYPTOS":
        return {idx[c] for c in "KRYPTOS"}
    if tname == "FIRST_HALF":
        return set(range(13))
    if tname == "EVEN_RANK":
        return set(range(0, 26, 2))
    raise ValueError(tname)


def encode_ct(ct: str, alpha_name: str) -> np.ndarray:
    mp = ALPHA_IDX[alpha_name]
    return np.array([mp[c] for c in ct], dtype=np.int32)


def encode_crib_pt(alpha_name: str) -> np.ndarray:
    mp = ALPHA_IDX[alpha_name]
    return np.array([mp[CRIB_CHARS[int(p)]] for p in CRIB_POS], dtype=np.int32)


# ---------------------------------------------------------------------------
# Family F1: Periodic-key dial (p in {2,4,5,6,7,8}) + binary PT-trigger stepping
# ---------------------------------------------------------------------------

F1_PERIODS = (2, 4, 5, 6, 7, 8)


def _f1_precompute() -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Precompute cumulative trigger counts inside ENE (rel to pos 21) and BC (rel to pos 63)."""
    out = {}
    for aname, alpha in ALPHABETS.items():
        mp = ALPHA_IDX[aname]
        for tname in TRIGGER_NAMES:
            tset = make_trigger_set(tname, alpha)
            # Cumulative count of triggers BEFORE pos i, relative to block start
            c_ene = [0]
            for pos in range(21, 33):
                c_ene.append(c_ene[-1] + (1 if mp[CRIB_CHARS[pos]] in tset else 0))
            c_bc = [0]
            for pos in range(63, 73):
                c_bc.append(c_bc[-1] + (1 if mp[CRIB_CHARS[pos]] in tset else 0))
            out[(aname, tname)] = (np.array(c_ene, dtype=np.int32), np.array(c_bc, dtype=np.int32))
    return out


F1_CUM = _f1_precompute()
F1_DELTAS = np.arange(1, 26, dtype=np.int32)[:, None]  # (25, 1)
F1_GAPS = np.arange(26, dtype=np.int32)[:, None, None]  # (26, 1, 1)


def eval_f1(ct: str) -> dict[str, Any]:
    """Exact evaluation of all 3,000 F1 configs over all 26 gap-shifts & all 26^p keys."""
    best_score = -1
    best_cfg: dict[str, Any] = {}
    survivors: list[dict[str, Any]] = []
    configs = 0

    for aname in ("STD", "KRYPTOS"):
        c_full = encode_ct(ct, aname)
        c_crib = c_full[CRIB_POS]
        p_crib = encode_crib_pt(aname)
        for sign in (1, -1):
            # Target: k_{pos mod p} + s_pos = (C_pos - sign * P_pos) mod 26
            base_req = (c_crib - sign * p_crib) % 26  # (24,)
            req_ene = base_req[:13]
            req_bc = base_req[13:]
            for tname in TRIGGER_NAMES:
                c_ene, c_bc = F1_CUM[(aname, tname)]
                # For each delta in 1..25:
                #   eff_ene[d, i] = (req_ene[i] - d * c_ene[i]) % 26  (shape 25 x 13)
                #   eff_bc[d, j]  = (req_bc[j]  - d * c_bc[j])  % 26  (shape 25 x 11)
                eff_ene = (req_ene[None, :] - F1_DELTAS * c_ene[None, :]) % 26  # (25, 13)
                eff_bc_0 = (req_bc[None, :] - F1_DELTAS * c_bc[None, :]) % 26  # (25, 11)
                # Shift BC by gap g in 0..25: shape (26, 25, 11)
                eff_bc_g = (eff_bc_0[None, :, :] - F1_GAPS) % 26
                eff_ene_g = np.broadcast_to(eff_ene[None, :, :], (26, 25, 13))
                # Combined (26*25=650, 24)
                eff_all = np.concatenate([eff_ene_g, eff_bc_g], axis=2).reshape(650, 24)
                row_idx = np.arange(650, dtype=np.int32)[:, None]

                for p in F1_PERIODS:
                    configs += 25
                    res = (CRIB_POS % p).astype(np.int32)[None, :]
                    stride = p * 26
                    flat = (row_idx * stride + res * 26 + eff_all).ravel()
                    counts = np.bincount(flat, minlength=650 * stride).reshape(650, p, 26)
                    scores = counts.max(axis=2).sum(axis=1)  # (650,)
                    mx = int(scores.max())
                    if mx > best_score:
                        bi = int(scores.argmax())
                        g_b, d_idx = divmod(bi, 25)
                        best_score = mx
                        best_cfg = {
                            "alphabet": aname,
                            "sign": sign,
                            "trigger": tname,
                            "period": p,
                            "delta": d_idx + 1,
                            "gap_shift": g_b,
                            "score": mx,
                        }
                    if mx == 24:
                        for bi in np.where(scores == 24)[0].tolist():
                            g_b, d_idx = divmod(bi, 25)
                            survivors.append({
                                "alphabet": aname,
                                "sign": sign,
                                "trigger": tname,
                                "period": p,
                                "delta": d_idx + 1,
                                "gap_shift": g_b,
                            })

    return {
        "configs": configs,
        "best_score": best_score,
        "max_possible": 24,
        "survivors_count": len(survivors),
        "survivors": survivors[:20],
        "best_cfg": best_cfg,
    }


# ---------------------------------------------------------------------------
# Family F2: Alternating unit a_{i mod 2} + unrestricted w(P_i)
# Family F3: Periodic sign sigma_{i mod p} + unrestricted w(P_i)
# ---------------------------------------------------------------------------

def _score_unrestricted_local(w_mat: np.ndarray) -> np.ndarray:
    """Given w_mat (B, 22) of implied w(P_i) at TRANS_POS, count satisfied local eqs (out of 10)."""
    # For each event group of size k, max_agreement - 1 is the number of satisfied equations
    # (out of k - 1). Wait: if k == 2, satisfied = (w[:, i0] == w[:, i1]). If k == 3, max_count - 1!
    B = w_mat.shape[0]
    sat = np.zeros(B, dtype=np.int32)
    for _, idxs in EVENT_GROUPS:
        if len(idxs) == 2:
            sat += (w_mat[:, idxs[0]] == w_mat[:, idxs[1]])
        else:
            # k == 3 (only 'E' has 3 occurrences: 21, 30, 64)
            a, b, c = w_mat[:, idxs[0]], w_mat[:, idxs[1]], w_mat[:, idxs[2]]
            ab = (a == b)
            ac = (a == c)
            bc = (b == c)
            # If all 3 equal -> 2 eqs satisfied; if exactly one pair equal -> 1 eq; else 0
            sat += np.where(ab & ac, 2, np.where(ab | ac | bc, 1, 0))
    return sat


def eval_f2(ct: str) -> dict[str, Any]:
    """Exact local test of all 288 F2 configs (2 alphabets x 144 (a0, a1) pairs)."""
    pairs = np.array([(a0, a1) for a0 in UNITS for a1 in UNITS], dtype=np.int32)  # (144, 2)
    par0 = (TRANS_POS % 2).astype(np.int32)       # (22,)
    par1 = ((TRANS_POS + 1) % 2).astype(np.int32)  # (22,)
    a_cur = pairs[:, par0]  # (144, 22)
    a_nxt = pairs[:, par1]  # (144, 22)

    best_score = -1
    best_cfg: dict[str, Any] = {}
    survivors: list[dict[str, Any]] = []

    for aname in ("STD", "KRYPTOS"):
        c_full = encode_ct(ct, aname)
        mp = ALPHA_IDX[aname]
        p0 = np.array([mp[CRIB_CHARS[int(p)]] for p in TRANS_POS], dtype=np.int32)
        p1 = np.array([mp[CRIB_CHARS[int(p) + 1]] for p in TRANS_POS], dtype=np.int32)
        c0 = c_full[TRANS_POS]
        c1 = c_full[TRANS_POS + 1]

        w_mat = ((c1[None, :] - a_nxt * p1[None, :]) - (c0[None, :] - a_cur * p0[None, :])) % 26
        sat = _score_unrestricted_local(w_mat)
        mx = int(sat.max())
        if mx > best_score:
            bi = int(sat.argmax())
            best_score = mx
            best_cfg = {
                "alphabet": aname,
                "a0": int(pairs[bi, 0]),
                "a1": int(pairs[bi, 1]),
                "local_eqs_satisfied": mx,
            }
        for bi in np.where(sat == TOTAL_LOCAL_EQS)[0].tolist():
            survivors.append({
                "alphabet": aname,
                "a0": int(pairs[bi, 0]),
                "a1": int(pairs[bi, 1]),
            })

    return {
        "configs": 2 * len(pairs),
        "best_score": best_score,
        "max_possible": TOTAL_LOCAL_EQS,
        "survivors_count": len(survivors),
        "survivors": survivors[:20],
        "best_cfg": best_cfg,
    }


def _build_f3_masks() -> list[tuple[int, tuple[int, ...]]]:
    masks = []
    for p in (2, 4, 5, 6):
        for m in product((1, -1), repeat=p):
            if len(set(m)) > 1:  # non-constant
                masks.append((p, m))
    return masks


F3_MASKS = _build_f3_masks()
assert len(F3_MASKS) == 108


def eval_f3(ct: str) -> dict[str, Any]:
    """Exact local test of all 216 F3 configs (2 alphabets x 108 periodic sign masks)."""
    sig_cur = np.array([[m[int(pos) % p] for pos in TRANS_POS] for p, m in F3_MASKS], dtype=np.int32)
    sig_nxt = np.array([[m[(int(pos) + 1) % p] for pos in TRANS_POS] for p, m in F3_MASKS], dtype=np.int32)

    best_score = -1
    best_cfg: dict[str, Any] = {}
    survivors: list[dict[str, Any]] = []

    for aname in ("STD", "KRYPTOS"):
        c_full = encode_ct(ct, aname)
        mp = ALPHA_IDX[aname]
        p0 = np.array([mp[CRIB_CHARS[int(p)]] for p in TRANS_POS], dtype=np.int32)
        p1 = np.array([mp[CRIB_CHARS[int(p) + 1]] for p in TRANS_POS], dtype=np.int32)
        c0 = c_full[TRANS_POS]
        c1 = c_full[TRANS_POS + 1]

        w_mat = ((c1[None, :] - sig_nxt * p1[None, :]) - (c0[None, :] - sig_cur * p0[None, :])) % 26
        sat = _score_unrestricted_local(w_mat)
        mx = int(sat.max())
        if mx > best_score:
            bi = int(sat.argmax())
            p, m = F3_MASKS[bi]
            best_score = mx
            best_cfg = {
                "alphabet": aname,
                "period": p,
                "mask": list(m),
                "local_eqs_satisfied": mx,
            }
        for bi in np.where(sat == TOTAL_LOCAL_EQS)[0].tolist():
            p, m = F3_MASKS[bi]
            survivors.append({"alphabet": aname, "period": p, "mask": list(m)})

    return {
        "configs": 2 * len(F3_MASKS),
        "best_score": best_score,
        "max_possible": TOTAL_LOCAL_EQS,
        "survivors_count": len(survivors),
        "survivors": survivors[:20],
        "best_cfg": best_cfg,
    }


# ---------------------------------------------------------------------------
# Family F4: Linear PT+CT feedback dial s_{i+1} = s_i + a*P_i + b*C_i + c
# ---------------------------------------------------------------------------

F4_AB = np.array([(a, b) for a in range(26) for b in range(1, 26)], dtype=np.int32)  # (650, 2)
F4_ROW_IDX = np.arange(len(F4_AB), dtype=np.int32)[:, None]


def eval_f4(ct: str) -> dict[str, Any]:
    """Exact evaluation of all 67,600 F4 configs across all 22 within-crib transitions."""
    best_score = -1
    best_cfg: dict[str, Any] = {}
    survivors: list[dict[str, Any]] = []

    for aname in ("STD", "KRYPTOS"):
        c_full = encode_ct(ct, aname)
        mp = ALPHA_IDX[aname]
        p0 = np.array([mp[CRIB_CHARS[int(p)]] for p in TRANS_POS], dtype=np.int32)
        p1 = np.array([mp[CRIB_CHARS[int(p) + 1]] for p in TRANS_POS], dtype=np.int32)
        c0 = c_full[TRANS_POS]
        c1 = c_full[TRANS_POS + 1]

        # Precompute a*p0 + b*c0 mod 26 for all 650 (a, b): shape (650, 22)
        lin = (F4_AB[:, 0:1] * p0[None, :] + F4_AB[:, 1:2] * c0[None, :]) % 26

        for sign in (1, -1):
            ds = ((c1 - sign * p1) - (c0 - sign * p0)) % 26  # (22,)
            # Required constant gamma = (ds - lin) % 26
            gam = (ds[None, :] - lin) % 26  # (650, 22)
            flat = (F4_ROW_IDX * 26 + gam).ravel()
            counts = np.bincount(flat, minlength=len(F4_AB) * 26).reshape(len(F4_AB), 26)
            scores = counts.max(axis=1)  # (650,)
            mx = int(scores.max())
            if mx > best_score:
                bi = int(scores.argmax())
                g_b = int(counts[bi].argmax())
                best_score = mx
                best_cfg = {
                    "alphabet": aname,
                    "sign": sign,
                    "alpha": int(F4_AB[bi, 0]),
                    "beta": int(F4_AB[bi, 1]),
                    "gamma": g_b,
                    "transitions_matched": mx,
                }
            if mx == 22:
                for bi in np.where(scores == 22)[0].tolist():
                    g_b = int(counts[bi].argmax())
                    # Verify full 97-char trajectory from pos 21 to pos 63!
                    s = int((c_full[21] - sign * mp[CRIB_CHARS[21]]) % 26)
                    a_v, b_v = int(F4_AB[bi, 0]), int(F4_AB[bi, 1])
                    ok_gap = True
                    for pos in range(21, 74):
                        pv = (sign * (int(c_full[pos]) - s)) % 26
                        if pos in CRIB_CHARS and pv != mp[CRIB_CHARS[pos]]:
                            ok_gap = False
                            break
                        s = (s + a_v * pv + b_v * int(c_full[pos]) + g_b) % 26
                    survivors.append({
                        "alphabet": aname,
                        "sign": sign,
                        "alpha": a_v,
                        "beta": b_v,
                        "gamma": g_b,
                        "full_trajectory_consistent": ok_gap,
                    })

    return {
        "configs": 2 * 2 * len(F4_AB) * 26,
        "best_score": best_score,
        "max_possible": 22,
        "survivors_count": len(survivors),
        "survivors": survivors[:20],
        "best_cfg": best_cfg,
    }


# ---------------------------------------------------------------------------
# Synthetic Generated-Text Validation (20 planted encryptions per family)
# ---------------------------------------------------------------------------

def _make_pt(rng: random.Random) -> str:
    chars = [rng.choice(STD_ALPHABET) for _ in range(N_LEN)]
    for pos, ch in CRIB_CHARS.items():
        chars[pos] = ch
    return "".join(chars)


def run_synthetic_validation() -> dict[str, Any]:
    rng = random.Random(19901103)
    passed = {"F1": 0, "F2": 0, "F3": 0, "F4": 0}

    # F1: 20 planted cases
    for _ in range(20):
        aname = rng.choice(("STD", "KRYPTOS"))
        alpha = ALPHABETS[aname]
        mp = ALPHA_IDX[aname]
        sign = rng.choice((1, -1))
        p = rng.choice(F1_PERIODS)
        tname = rng.choice(TRIGGER_NAMES)
        tset = make_trigger_set(tname, alpha)
        delta = rng.randint(1, 25)
        key = [rng.randrange(26) for _ in range(p)]
        s = rng.randrange(26)
        pt = _make_pt(rng)
        ct_chars = []
        for i, ch in enumerate(pt):
            pv = mp[ch]
            ct_chars.append(alpha[(sign * pv + key[i % p] + s) % 26])
            if pv in tset:
                s = (s + delta) % 26
        res = eval_f1("".join(ct_chars))
        assert res["best_score"] == 24 and res["survivors_count"] >= 1
        passed["F1"] += 1

    # F2: 20 planted cases
    for _ in range(20):
        aname = rng.choice(("STD", "KRYPTOS"))
        alpha = ALPHABETS[aname]
        mp = ALPHA_IDX[aname]
        a0 = rng.choice(UNITS)
        a1 = rng.choice([u for u in UNITS if u != a0])
        weights = [rng.randrange(26) for _ in range(26)]
        s = rng.randrange(26)
        pt = _make_pt(rng)
        ct_chars = []
        for i, ch in enumerate(pt):
            pv = mp[ch]
            a_i = a0 if (i % 2 == 0) else a1
            ct_chars.append(alpha[(a_i * pv + s) % 26])
            s = (s + weights[pv]) % 26
        res = eval_f2("".join(ct_chars))
        assert res["best_score"] == TOTAL_LOCAL_EQS and any(
            x["alphabet"] == aname and x["a0"] == a0 and x["a1"] == a1 for x in res["survivors"]
        )
        passed["F2"] += 1

    # F3: 20 planted cases
    for _ in range(20):
        aname = rng.choice(("STD", "KRYPTOS"))
        alpha = ALPHABETS[aname]
        mp = ALPHA_IDX[aname]
        p, mask = rng.choice(F3_MASKS)
        weights = [rng.randrange(26) for _ in range(26)]
        s = rng.randrange(26)
        pt = _make_pt(rng)
        ct_chars = []
        for i, ch in enumerate(pt):
            pv = mp[ch]
            ct_chars.append(alpha[(mask[i % p] * pv + s) % 26])
            s = (s + weights[pv]) % 26
        res = eval_f3("".join(ct_chars))
        assert res["best_score"] == TOTAL_LOCAL_EQS and any(
            x["alphabet"] == aname and x["period"] == p and x["mask"] == list(mask) for x in res["survivors"]
        )
        passed["F3"] += 1

    # F4: 20 planted cases
    for _ in range(20):
        aname = rng.choice(("STD", "KRYPTOS"))
        alpha = ALPHABETS[aname]
        mp = ALPHA_IDX[aname]
        sign = rng.choice((1, -1))
        a_v = rng.randrange(26)
        b_v = rng.randint(1, 25)
        g_v = rng.randrange(26)
        s = rng.randrange(26)
        pt = _make_pt(rng)
        ct_chars = []
        for ch in pt:
            pv = mp[ch]
            cv = (sign * pv + s) % 26
            ct_chars.append(alpha[cv])
            s = (s + a_v * pv + b_v * cv + g_v) % 26
        res = eval_f4("".join(ct_chars))
        assert res["best_score"] == 22 and any(
            x["alphabet"] == aname
            and x["sign"] == sign
            and x["alpha"] == a_v
            and x["beta"] == b_v
            and x["gamma"] == g_v
            and x["full_trajectory_consistent"]
            for x in res["survivors"]
        )
        passed["F4"] += 1

    return {"planted_per_family": 20, "passed": passed, "all_passed": all(v == 20 for v in passed.values())}


# ---------------------------------------------------------------------------
# Main K4 Scan & Matched Fixed-Composition Shuffled Null (N=1000)
# ---------------------------------------------------------------------------

def main() -> None:
    t0 = time.perf_counter()
    print("=== 1. Synthetic Generated-Text Validation (80 planted cases) ===")
    synth = run_synthetic_validation()
    print("Synthetic validation:", synth)

    print("\n=== 2. K4 Preregistered Displacement-Family Evaluation ===")
    k4_res = {
        "F1": eval_f1(K4_CIPHERTEXT),
        "F2": eval_f2(K4_CIPHERTEXT),
        "F3": eval_f3(K4_CIPHERTEXT),
        "F4": eval_f4(K4_CIPHERTEXT),
    }
    for fname, r in k4_res.items():
        print(
            f"  {fname}: configs={r['configs']:5d} | best={r['best_score']:2d}/{r['max_possible']:2d} | "
            f"survivors={r['survivors_count']} | best_cfg={r['best_cfg']}"
        )

    # Run matched null (1000 fixed-composition shuffles) for all 4 families
    n_null = 1000
    print(f"\n=== 3. Matched Fixed-Composition Shuffled Null (N={n_null}, seed=20261207) ===")
    rng = random.Random(20261207)
    base_chars = list(K4_CIPHERTEXT)
    null_scores: dict[str, list[int]] = {f: [] for f in ("F1", "F2", "F3", "F4")}
    null_surv: dict[str, list[int]] = {f: [] for f in ("F1", "F2", "F3", "F4")}

    t_null = time.perf_counter()
    for _ in range(n_null):
        shuf = base_chars.copy()
        rng.shuffle(shuf)
        ct_s = "".join(shuf)
        for fname, fn in (("F1", eval_f1), ("F2", eval_f2), ("F3", eval_f3), ("F4", eval_f4)):
            rr = fn(ct_s)
            null_scores[fname].append(rr["best_score"])
            null_surv[fname].append(rr["survivors_count"])
    null_elapsed = round(time.perf_counter() - t_null, 3)
    print(f"Null controls completed in {null_elapsed}s")

    null_summary: dict[str, Any] = {"n_controls": n_null, "seed": 20261207, "elapsed_sec": null_elapsed, "families": {}}
    for fname in ("F1", "F2", "F3", "F4"):
        arr = sorted(null_scores[fname])
        k4_b = k4_res[fname]["best_score"]
        ge = sum(1 for v in arr if v >= k4_b)
        p_val = (1 + ge) / (n_null + 1)
        s_any = sum(1 for v in null_surv[fname] if v > 0)
        null_summary["families"][fname] = {
            "k4_best": k4_b,
            "k4_survivors": k4_res[fname]["survivors_count"],
            "ctrl_mean_best": round(sum(arr) / len(arr), 4),
            "ctrl_median_best": arr[len(arr) // 2],
            "ctrl_p95_best": arr[int(0.95 * len(arr))],
            "ctrl_max_best": arr[-1],
            "ctrl_with_any_survivor": s_any,
            "empirical_p_ge": round(p_val, 5),
        }
        print(
            f"  {fname}: K4={k4_b:2d}/{k4_res[fname]['max_possible']:2d} | "
            f"ctrl mean={null_summary['families'][fname]['ctrl_mean_best']:.3f} "
            f"med={arr[len(arr)//2]:2d} p95={arr[int(0.95*len(arr))]:2d} max={arr[-1]:2d} | "
            f"ctrl_surv={s_any}/{n_null} | p={p_val:.5f}"
        )

    payload = {
        "spec_file": "experiments/dial_independent/SPEC.md",
        "synthetic_validation": synth,
        "k4_results": k4_res,
        "null_controls": null_summary,
        "total_elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_path = OUT_DIR / "displacement_results.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved results to {out_path} (total {payload['total_elapsed_sec']}s)")


if __name__ == "__main__":
    main()
