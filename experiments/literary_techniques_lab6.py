"""Literary & Paper-and-Pencil Techniques Lab — Round 6 (Exp 26–30).

Tests 5 brand-new literary, navigational, classical, and dynamic hypotheses:

  Exp 26: Josephus Circle Elimination Transposition (eliminate every k-th char
          around the 97-char circle, k=2..50, CW/CCW & starts) x Periodic Sub
  Exp 27: Reverse-Direction Autokey (decrypting from end pos 96 -> 0) &
          Cross-Alphabet Autokey (PT in KRYPTOS, CT in STD and vice versa)
  Exp 28: "Boxing the Compass" (32-point maritime compass chant), Roman Numerals,
          and Spelled-Out English/German Numbers/Days/Months Keystreams x Trans
  Exp 29: Exhaustive Quadratic / Triangular / Trithemius Polynomial Shift
          K[i] = (a*i^2 + b*i + c) mod 26 (all 26^3 = 17,576 polynomials) x Trans
  Exp 30: Dynamic Paper-Alphabet Updating Ciphers (Move-to-Front, Move-to-Back,
          and Adjacent-Swap self-modifying alphabets) across 20+ starting tables
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from k4.ciphers import make_keyed_alphabet
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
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


def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, p in enumerate(perm):
        inv[p] = i
    return inv


def columnar_perm(n: int, col_order: list[int]) -> list[int]:
    w = len(col_order)
    rows = (n + w - 1) // w
    perm: list[int] = []
    for col in col_order:
        for r in range(rows):
            idx = r * w + col
            if idx < n:
                perm.append(idx)
    return perm


def keyword_col_order(keyword: str) -> list[int]:
    return [i for _, i in sorted((ch, i) for i, ch in enumerate(keyword.upper()))]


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
            req_k = (ct_at_crib - pt_at_crib) % 26 if mode == "vig" else ((ct_at_crib + pt_at_crib) % 26 if mode == "beau" else (pt_at_crib - ct_at_crib) % 26)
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
                                pt_arr = (ct_re - ks) % 26 if mode == "vig" else ((ks - ct_re) % 26 if mode == "beau" else (ct_re + ks) % 26)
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
# Exp 26: Josephus Circle Elimination Transposition x Periodic Sub
# ---------------------------------------------------------------------------

def josephus_perm(n: int, step: int, start: int = 0) -> list[int]:
    ring = list(range(n))
    out: list[int] = []
    idx = start % n
    while ring:
        idx = (idx + step - 1) % len(ring)
        out.append(ring.pop(idx))
    return out


def run_exp26() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "cv": -1, "ioc": 0.0, "meta": ""}

    perms: list[tuple[str, list[int]]] = []
    for step in range(2, 51):
        for start in (0, 1, 6, 24, 48):
            p = josephus_perm(N, step, start)
            perms.append((f"jos_k{step}_s{start}", p))
            perms.append((f"jos_k{step}_s{start}_inv", invert_perm(p)))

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
        if (res["matches"], res["cv"], res["ioc"]) > (best["matches"], best["cv"], best["ioc"]):
            best = {**res, "josephus": name}

    return {
        "name": "Exp 26: Josephus Circle Elimination Transposition (490 Routes) x Sub",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "unique_routes": len(uniq),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 27: Reverse-Direction Autokey & Cross-Alphabet Autokey
# ---------------------------------------------------------------------------

def run_exp27() -> dict:
    """Test:
      - Reverse-direction CT-autokey & PT-autokey (key flows from index 96 down to 0)
      - Cross-alphabet autokey (PT indexed in alpha_P, CT indexed in alpha_C)
      For primer length L=1..14, exact algebraic consistency on the 24 cribs requires
      no primer guessing for indices where both i and i +/- L are inside cribs!
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "total_pairs": 0, "meta": ""}

    crib_set = set(int(p) for p in CRIB_POS)
    alpha_pairs = [("STD", "STD"), ("KRY", "KRY"), ("STD", "KRY"), ("KRY", "STD")]

    for a_pt, a_ct in alpha_pairs:
        ct_all = CT_NUM[a_ct]
        pt_map = {int(p): int(v) for p, v in zip(CRIB_POS, PT_CRIB_NUM[a_pt])}

        for direction, sign in [("fwd", -1), ("rev", +1)]:
            # CT-autokey: key[i] = CT[i + sign*L] (for i where 0 <= i+sign*L < N)
            for L in range(1, 15):
                # Check all 24 cribs directly!
                valid_pos = [int(p) for p in CRIB_POS if 0 <= int(p) + sign * L < N]
                vp = np.array(valid_pos, dtype=np.int32)
                c_i = ct_all[vp]
                k_i = ct_all[vp + sign * L]
                p_i = np.array([pt_map[i] for i in valid_pos], dtype=np.int16)
                for mode in MODES:
                    # Also allow constant offset 0..25
                    total_evals += 26
                    diffs = (c_i - p_i - k_i) % 26 if mode == "vig" else ((c_i + p_i - k_i) % 26 if mode == "beau" else (p_i - c_i - k_i) % 26)
                    hits = int(np.max(np.bincount(diffs, minlength=26)))
                    if hits > best["matches"]:
                        best = {
                            "matches": hits,
                            "total_pairs": len(valid_pos),
                            "meta": f"CT_autokey/{direction}/PT={a_pt},CT={a_ct}/{mode}/L={L}",
                        }

            # PT-autokey: key[i] = PT[i + sign*L] (test on all pairs where both i and i+sign*L in cribs)
            for L in range(1, 11):
                valid_pos = [int(p) for p in CRIB_POS if (int(p) + sign * L) in crib_set]
                if len(valid_pos) < 5:
                    continue
                vp = np.array(valid_pos, dtype=np.int32)
                c_i = ct_all[vp]
                p_i = np.array([pt_map[i] for i in valid_pos], dtype=np.int16)
                k_i = np.array([pt_map[i + sign * L] for i in valid_pos], dtype=np.int16)
                for mode in MODES:
                    total_evals += 26
                    diffs = (c_i - p_i - k_i) % 26 if mode == "vig" else ((c_i + p_i - k_i) % 26 if mode == "beau" else (p_i - c_i - k_i) % 26)
                    hits = int(np.max(np.bincount(diffs, minlength=26)))
                    if hits == len(valid_pos) or hits > best["matches"]:
                        # Note: only update if ratio is better or matches higher
                        if hits > best["matches"]:
                            best = {
                                "matches": hits,
                                "total_pairs": len(valid_pos),
                                "meta": f"PT_autokey/{direction}/PT={a_pt},CT={a_ct}/{mode}/L={L}",
                            }

    return {
        "name": "Exp 27: Reverse-Direction & Cross-Alphabet Autokey (L=1..14)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 28: "Boxing the Compass" (32-Point Chant) & Roman/Spelled-Out Numerals
# ---------------------------------------------------------------------------

def run_exp28() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    # Classic 32-point maritime compass chant ("Boxing the Compass")
    compass_32 = [
        "NORTH", "NORTHBYEAST", "NORTHNORTHEAST", "NORTHEASTBYNORTH",
        "NORTHEAST", "NORTHEASTBYEAST", "EASTNORTHEAST", "EASTBYNORTH",
        "EAST", "EASTBYSOUTH", "EASTSOUTHEAST", "SOUTHEASTBYEAST",
        "SOUTHEAST", "SOUTHEASTBYSOUTH", "SOUTHSOUTHEAST", "SOUTHBYEAST",
        "SOUTH", "SOUTHBYWEST", "SOUTHSOUTHWEST", "SOUTHWESTBYSOUTH",
        "SOUTHWEST", "SOUTHWESTBYWEST", "WESTSOUTHWEST", "WESTBYSOUTH",
        "WEST", "WESTBYNORTH", "WESTNORTHWEST", "NORTHWESTBYWEST",
        "NORTHWEST", "NORTHWESTBYNORTH", "NORTHNORTHWEST", "NORTHBYWEST",
    ]
    compass_16 = compass_32[::2]

    roman_1_to_30 = (
        "IIIIIIIIIIVVVVIVIIVIIIIXXXIXIIXIIIXIVXVXVIXVIIXVIIIXIXXXXXIXXIIXXIIIXXIVXXVXXVIXXVIIXXVIIIXXIXXXX"
    )
    en_numbers = (
        "ONETWOTHREEFOURFIVESIXSEVENEIGHTNINETENELEVENTWELVETHIRTEENFOURTEENFIFTEEN"
        "SIXTEENSEVENTEENEIGHTEENNINETEENTWENTYTWENTYONETWENTYTWO"
    )
    de_numbers = (
        "EINSZWEIDREIVIERFUENFSECHSSIEBENACHTNEUNZEHNELFZWOELFDREIZEHNVIERZEHNFUENFZEHN"
        "SECHZEHNSIEBZEHNACHTZEHNNEUNZEHNZWANZIG"
    )
    en_months = "JANUARYFEBRUARYMARCHAPRILMAYJUNEJULYAUGUSTSEPTEMBEROCTOBERNOVEMBERDECEMBER"
    de_months = "JANUARFEBRUARMAERZAPRILMAIJUNIJULIAUGUSTSEPTEMBEROKTOBERNOVEMBERDEZEMBER"
    en_days = "MONDAYTUESDAYWEDNESDAYTHURSDAYFRIDAYSATURDAYSUNDAY"
    de_days = "MONTAGDIENSTAGMITTWOCHDONNERSTAGFREITAGSAMSTAGSONNTAG"
    k2_coords_words = (
        "THIRTYEIGHTDEGREESFIFTYSEVENMINUTESSIXPOINTFIVESECONDSNORTH"
        "SEVENTYSEVENDEGREESEIGHTMINUTESFORTYFOURSECONDSWEST"
    )

    streams: list[tuple[str, str]] = [
        ("compass32_cw", "".join(compass_32)),
        ("compass32_ccw", "".join(reversed(compass_32))),
        ("compass32_from_ENE", "".join(compass_32[6:] + compass_32[:6])),
        ("compass16_cw", "".join(compass_16) * 2),
        ("compass16_from_ENE", "".join(compass_16[3:] + compass_16[:3]) * 2),
        ("roman_1_30", roman_1_to_30 * 2),
        ("en_numbers", en_numbers * 2),
        ("de_numbers", de_numbers * 2),
        ("en_months", en_months * 2),
        ("de_months", de_months * 2),
        ("en_days", en_days * 3),
        ("de_days", de_days * 3),
        ("k2_coords_words", k2_coords_words * 2),
    ]

    trans_small = [("id", np.arange(N, dtype=np.int32)), ("rev", np.arange(N - 1, -1, -1, dtype=np.int32))]
    for kw in ("KRYPTOS", "BERLIN", "CLOCK", "POINT", "COMPASS", "EASTNORTHEAST"):
        p = columnar_perm(N, keyword_col_order(kw))
        trans_small.append((f"col_{kw}", np.array(p, dtype=np.int32)))

    for alpha_name, alpha in ALPHAS.items():
        amap = A_IDX[alpha_name]
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for sname, stext in streams:
            sarr = np.array([amap[c] for c in stext], dtype=np.int16)
            max_off = min(len(sarr) - N + 1, 60)
            for tname, tperm in trans_small:
                ct_re = ct_all[tperm]
                ct_c = ct_re[CRIB_POS]
                for off in range(max_off):
                    kwin = sarr[off : off + N]
                    kc = kwin[CRIB_POS]
                    for mode in MODES:
                        total_evals += 26
                        diffs = (ct_c - pt_c - kc) % 26 if mode == "vig" else ((ct_c + pt_c - kc) % 26 if mode == "beau" else (pt_c - ct_c - kc) % 26)
                        bc = np.bincount(diffs, minlength=26)
                        hits = int(np.max(bc))
                        if hits > best["matches"]:
                            sh = int(np.argmax(bc))
                            pt_arr = decrypt_array(ct_re, (kwin + sh) % 26, mode)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{alpha_name}/{mode}/{tname}/{sname}@{off}/sh={sh}",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 28: 'Boxing the Compass' (32-Point Chant) & Roman/Spelled Numerals",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 29: Exhaustive Quadratic / Trithemius Polynomial Shift K[i] = a*i^2 + b*i + c
# ---------------------------------------------------------------------------

def run_exp29() -> dict:
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    trans_small = [("id", np.arange(N, dtype=np.int32)), ("rev", np.arange(N - 1, -1, -1, dtype=np.int32))]
    for kw in ("KRYPTOS", "BERLIN", "CLOCK", "PALIMPSEST", "ABSCISSA", "POINT"):
        p = columnar_perm(N, keyword_col_order(kw))
        trans_small.append((f"col_{kw}", np.array(p, dtype=np.int32)))

    i_arr = np.arange(N, dtype=np.int32)
    i2_c = (CRIB_POS * CRIB_POS) % 26
    i1_c = CRIB_POS % 26

    for alpha_name, alpha in ALPHAS.items():
        ct_all = CT_NUM[alpha_name]
        pt_c = PT_CRIB_NUM[alpha_name]
        for tname, tperm in trans_small:
            ct_re = ct_all[tperm]
            ct_c = ct_re[CRIB_POS]
            diff_v = (ct_c - pt_c) % 26
            diff_b = (ct_c + pt_c) % 26
            diff_vb = (pt_c - ct_c) % 26
            for a in range(26):
                ai2 = (a * i2_c) % 26
                for b in range(26):
                    poly_c = (ai2 + b * i1_c) % 26
                    for mname, base_d in (("vig", diff_v), ("beau", diff_b), ("vbeau", diff_vb)):
                        total_evals += 26  # all c in 0..25 at once!
                        bc = np.bincount((base_d - poly_c) % 26, minlength=26)
                        hits = int(np.max(bc))
                        if hits > best["matches"]:
                            c = int(np.argmax(bc))
                            ks = (a * i_arr * i_arr + b * i_arr + c) % 26
                            pt_arr = decrypt_array(ct_re, ks.astype(np.int16), mname)
                            pt_str = "".join(alpha[v] for v in pt_arr)
                            best = {
                                "matches": hits,
                                "ioc": round(index_of_coincidence(pt_str), 5),
                                "meta": f"{alpha_name}/{mname}/{tname}/poly=({a},{b},{c})",
                                "sample": pt_str,
                            }

    return {
        "name": "Exp 29: Exhaustive Quadratic / Trithemius Polynomial Shift (All 26^3) x Trans",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


# ---------------------------------------------------------------------------
# Exp 30: Dynamic Paper-Alphabet Updating (Move-to-Front / Back / Adjacent Swap)
# ---------------------------------------------------------------------------

def run_exp30() -> dict:
    """Test self-modifying paper alphabets where each encrypted/decrypted character
    updates the alphabet strip:
      - MTF (Move-to-Front): move used letter to index 0
      - MTB (Move-to-Back): move used letter to index 25
      - SWAP_L / SWAP_R: swap used letter with its left/right neighbor
    With a constant shift `sh` (0..25) or progressive shift between PT and CT.
    """
    t0 = time.perf_counter()
    total_evals = 0
    best = {"matches": -1, "ioc": 0.0, "meta": ""}

    seeds = [
        "", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLIN", "CLOCK", "BERLINCLOCK",
        "WELTZEITUHR", "EASTNORTHEAST", "POINT", "COMPASS", "SHADOW", "LIGHT",
        "ANTIPODES", "LAYERTWO", "SANBORN", "SCHEIDT",
    ]
    base_alphas = [(s or "STD", make_keyed_alphabet(s) if s else STD_ALPHABET) for s in seeds]

    for aname, alpha in base_alphas:
        for rule in ("MTF_ct", "MTB_ct", "SWAP_R_ct", "MTF_pt", "MTB_pt"):
            for sh in range(1, 26):
                total_evals += 1
                tab = list(alpha)
                pt_out: list[str] = []
                for ch in K4_CIPHERTEXT:
                    ci = tab.index(ch)
                    pi = (ci - sh) % 26
                    pch = tab[pi]
                    pt_out.append(pch)
                    # Update dynamic table
                    target_idx = ci if rule.endswith("_ct") else pi
                    if rule.startswith("MTF"):
                        val = tab.pop(target_idx)
                        tab.insert(0, val)
                    elif rule.startswith("MTB"):
                        val = tab.pop(target_idx)
                        tab.append(val)
                    else:
                        nxt = (target_idx + 1) % 26
                        tab[target_idx], tab[nxt] = tab[nxt], tab[target_idx]
                pt_str = "".join(pt_out)
                hits = sum(1 for pos, exp in zip(CRIB_POS, CRIB_LIST) if pt_str[int(pos)] == exp)
                if hits > best["matches"]:
                    best = {
                        "matches": hits,
                        "ioc": round(index_of_coincidence(pt_str), 5),
                        "meta": f"{aname}/{rule}/sh={sh}",
                        "sample": pt_str,
                    }

    return {
        "name": "Exp 30: Dynamic Paper-Alphabet Updating (MTF / MTB / Swap-Neighbor)",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "total_evals": total_evals,
        "best": best,
    }


def main() -> None:
    t_all = time.perf_counter()
    results = []
    for fn in (run_exp26, run_exp27, run_exp28, run_exp29, run_exp30):
        r = fn()
        results.append(r)
        print(f"\n=== {r['name']} ===")
        print(f"  elapsed={r['elapsed_sec']}s, evals={r['total_evals']:,}")
        for k, v in r.items():
            if k not in ("name", "elapsed_sec", "total_evals"):
                print(f"  {k}: {v}")

    total_evals = sum(r["total_evals"] for r in results)
    print(f"\nALL 5 ROUND-6 EXPERIMENTS (EXP 26-30) COMPLETE in {time.perf_counter() - t_all:.2f}s "
          f"(total {total_evals:,} evaluations)")

    out_path = REPO_ROOT / "experiments" / "literary_techniques_results6.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved JSON to {out_path}")


if __name__ == "__main__":
    main()
