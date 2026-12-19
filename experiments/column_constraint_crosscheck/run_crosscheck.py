"""
Independent Sentinel Crosscheck Orchestrator & Verifier
=======================================================
Reads frozen protocol_frozen.json and runs:
  1. Tiny-analog exhaustive brute-force equivalence tests (widths (3,4) N=17 and (4,5) N=20)
     across all 12 (invert x sub_on_ct x mode) settings: planted positives, UNSAT counterexamples,
     and layer-order/inversion swap verification.
  2. Large-width 97-letter benchmark across the 8 predeclared parameter tuples (2 per width pair:
     (7,8), (8,9), (9,10), (10,11)):
       - 8 planted 97-letter positives (exact column_calibration conventions)
       - 8 paired fixed-composition shuffled-CT 97-letter null controls
       - 8 real K4 instances
Strictly single-threaded (<= 1 core), never treats UNKNOWN (timeout/node limit) as UNSAT.
"""

from __future__ import annotations

import itertools
import json
import os
import random
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from k4.data import K4_CIPHERTEXT  # noqa: E402

BASE_DIR = Path(__file__).resolve().parent
SOLVER_EXE = BASE_DIR / "sentinel_solver.exe"
PROTOCOL_PATH = BASE_DIR / "protocol_frozen.json"

STD_ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
KRYPTOS_ALPHABET = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

# 8 fresh 97-letter A-Z plaintexts (distinct from K4; exact length 97)
FRESH_PT97 = [
    "THEMOUNTAINOBSERVATORYRECORDEDCLEARWINTERSKIESABOVETHEFROZENVALLEYTHROUGHALLNIGHTLONGOBSERVATIONS",
    "ANCIENTMARINERSCHARTEDCOASTALCURRENTSUSINGBRASSCOMPASSESANDSTARCHARTSACROSSTHEWIDEWESTERNOCEANWAY",
    "SILVERCLOCKWORKMECHANISMSTURNEDWITHSTEADYPRECISIONINSIDETHETALLGRANITETOWEROVERLOOKINGTHESQUARENW",
    "CARTOGRAPHERSDRAWNARROWCONTOURLINESONHEAVYLINENPAPERTOCAPTUREEVERYRIDGEANDCANYONINTHEHIGHLANDAREA",
    "BOTANICALILLUSTRATORSPAINTEDDELICATEALPINEBLOSSOMSWITHNATURALPIGMENTSCOLLECTEDFROMDISTANTVALLEYSX",
    "TELEGRAPHSTATIONSALONGTHERAILWAYCORRIDORRELAYEDWEATHERREPORTSAHEADOFAPPROACHINGAUTUMNSTORMSFASTLY",
    "GLASSMAKERSWORKEDBYGLOWINGFURNACESTOFORMTHINOPTICALPRISMSCAPABLEOFSPLITTINGWHITEBEAMSINTOSPECTRUM",
    "ARCHAEOLOGISTSCATALOGUEDPOTTERYSHARDSANDCARVEDSTONETABLETSFOUNDDEEPBENEATHDESERTSANDDUNESYESTERDA",
]
for idx_p, p in enumerate(FRESH_PT97):
    assert len(p) == 97 and all("A" <= ch <= "Z" for ch in p), f"Bad PT97 #{idx_p}: len={len(p)}"


# ---------------------------------------------------------------------------
# Independent pure-Python reference implementation matching column_calibration
# ---------------------------------------------------------------------------
def invert_perm(perm: list[int]) -> list[int]:
    inv = [0] * len(perm)
    for i, v in enumerate(perm):
        inv[v] = i
    return inv


def columnar_perm(n: int, width: int, col_order: list[int]) -> list[int]:
    out: list[int] = []
    for col in col_order:
        idx = col
        while idx < n:
            out.append(idx)
            idx += width
    return out


def build_double_col_route(
    n: int, w1: int, w2: int, order_a: list[int], order_b: list[int], invert: bool
) -> list[int]:
    a = columnar_perm(n, w1, order_a)
    b = columnar_perm(n, w2, order_b)
    f = [a[b[i]] for i in range(n)]
    return invert_perm(f) if invert else f


def encrypt_ref(
    pt: str, f: list[int], alphabet: str, mode: int, key: str, sub_on_ct: bool
) -> str:
    n = len(pt)
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    ct = [""] * n
    for i in range(n):
        p = idx_map[pt[i]]
        pos = f[i] if sub_on_ct else i
        k = idx_map[key[pos % period]]
        if mode == 0:
            c = (p + k) % 26
        elif mode == 1:
            c = (k - p) % 26
        elif mode == 2:
            c = (p - k) % 26
        else:
            raise ValueError(mode)
        ct[f[i]] = alphabet[c]
    return "".join(ct)


def decrypt_ref(
    ct: str, f: list[int], alphabet: str, mode: int, key: str, sub_on_ct: bool
) -> str:
    n = len(ct)
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    period = len(key)
    pt = [""] * n
    for i in range(n):
        c = idx_map[ct[f[i]]]
        pos = f[i] if sub_on_ct else i
        k = idx_map[key[pos % period]]
        if mode == 0:
            p = (c - k) % 26
        elif mode == 1:
            p = (k - c) % 26
        elif mode == 2:
            p = (c + k) % 26
        else:
            raise ValueError(mode)
        pt[i] = alphabet[p]
    return "".join(pt)


def verify_witness_independently(
    ct: str,
    crib_pos: list[int],
    crib_pt: str,
    w1: int,
    w2: int,
    alphabet: str,
    mode: int,
    sub_on_ct: bool,
    invert: bool,
    witness: dict,
) -> bool:
    """Completely independent source-mapping verification of a recovered witness."""
    order_a = witness["order_a"]
    order_b = witness["order_b"]
    key_nums = witness["key_nums"]
    if sorted(order_a) != list(range(w1)) or sorted(order_b) != list(range(w2)):
        return False
    key = "".join(alphabet[v] for v in key_nums)
    f = build_double_col_route(len(ct), w1, w2, order_a, order_b, invert)
    pt = decrypt_ref(ct, f, alphabet, mode, key, sub_on_ct)
    return all(pt[pos] == expected for pos, expected in zip(crib_pos, crib_pt))


def brute_force_tiny(
    ct: str,
    crib_pos: list[int],
    crib_pt: str,
    w1: int,
    w2: int,
    period: int,
    alphabet: str,
    mode: int,
    sub_on_ct: bool,
    invert: bool,
) -> tuple[str, int]:
    """Exhaustive naive brute force over all w1! * w2! routes (independent reference)."""
    n = len(ct)
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    ct_i = [idx_map[ch] for ch in ct]
    pt_i = [idx_map[ch] for ch in crib_pt]
    sol_count = 0

    for oa in itertools.permutations(range(w1)):
        oa_l = list(oa)
        a = columnar_perm(n, w1, oa_l)
        for ob in itertools.permutations(range(w2)):
            ob_l = list(ob)
            b = columnar_perm(n, w2, ob_l)
            f = [a[b[i]] for i in range(n)]
            if invert:
                f = invert_perm(f)
            key_slot: dict[int, int] = {}
            ok = True
            for pos, p_val in zip(crib_pos, pt_i):
                j = f[pos]
                c_val = ct_i[j]
                if mode == 0:
                    k_val = (c_val - p_val) % 26
                elif mode == 1:
                    k_val = (c_val + p_val) % 26
                else:
                    k_val = (p_val - c_val) % 26
                slot = (j % period) if sub_on_ct else (pos % period)
                prev = key_slot.get(slot)
                if prev is None:
                    key_slot[slot] = k_val
                elif prev != k_val:
                    ok = False
                    break
            if ok:
                sol_count += 1
    return ("SAT" if sol_count > 0 else "UNSAT"), sol_count


def run_sentinel(
    ct: str,
    crib_pos: list[int],
    crib_pt: str,
    w1: int,
    w2: int,
    period: int,
    alphabet: str,
    mode: int,
    sub_on_ct: bool,
    invert: bool,
    time_limit_ms: int,
    node_limit: int,
    count_all: bool = False,
) -> dict:
    idx_map = {ch: i for i, ch in enumerate(alphabet)}
    ct_csv = ",".join(str(idx_map[ch]) for ch in ct)
    pos_csv = ",".join(str(p) for p in crib_pos)
    pt_csv = ",".join(str(idx_map[ch]) for ch in crib_pt)
    cmd = [
        str(SOLVER_EXE),
        str(w1),
        str(w2),
        str(period),
        str(mode),
        "1" if sub_on_ct else "0",
        "1" if invert else "0",
        str(time_limit_ms),
        str(node_limit),
        "1" if count_all else "0",
        ct_csv,
        pos_csv,
        pt_csv,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(res.stdout.strip())


def run_tiny_analog_suite(seed: int) -> dict:
    """
    Exhaustive tiny-analog brute-force comparison across all 12 (invert x sub_on_ct x mode)
    settings on (3,4) N=17 and (4,5) N=20:
      - 24 planted positives (exact SAT agreement + witness verification)
      - 24 shuffled-CT counterexamples (exact SAT/UNSAT agreement)
      - 12 layer-order / inversion swap checks (verifying wrong layer/invert breaks planted truth)
    """
    rng = random.Random(seed)
    configs = [
        {"name": "tiny_3x4_N17", "n": 17, "w1": 3, "w2": 4, "period": 3,
         "crib_pos": [4, 5, 6, 7, 11, 12, 13, 14]},
        {"name": "tiny_4x5_N20", "n": 20, "w1": 4, "w2": 5, "period": 3,
         "crib_pos": [4, 5, 6, 7, 8, 13, 14, 15, 16, 17]},
    ]

    total_checks = 0
    agreements = 0
    witness_verified = 0
    unsat_counterexamples_verified = 0
    layer_swap_checks = []
    details = []

    for cfg in configs:
        n, w1, w2, period, crib_pos = cfg["n"], cfg["w1"], cfg["w2"], cfg["period"], cfg["crib_pos"]
        for invert in (False, True):
            for sub_on_ct in (False, True):
                for mode in (0, 1, 2):
                    alpha_name = "KRYPTOS" if (mode + int(invert)) % 2 == 1 else "STD"
                    alphabet = ALPHABETS[alpha_name]
                    pt = "".join(rng.choice(STD_ALPHABET) for _ in range(n))
                    crib_pt = "".join(pt[p] for p in crib_pos)
                    oa = list(range(w1))
                    ob = list(range(w2))
                    rng.shuffle(oa)
                    rng.shuffle(ob)
                    key = "".join(rng.choice(alphabet) for _ in range(period))
                    f = build_double_col_route(n, w1, w2, oa, ob, invert)
                    ct = encrypt_ref(pt, f, alphabet, mode, key, sub_on_ct)
                    assert decrypt_ref(ct, f, alphabet, mode, key, sub_on_ct) == pt

                    # 1. Positive case: brute force vs sentinel
                    bf_st, bf_cnt = brute_force_tiny(
                        ct, crib_pos, crib_pt, w1, w2, period, alphabet, mode, sub_on_ct, invert
                    )
                    sn = run_sentinel(
                        ct, crib_pos, crib_pt, w1, w2, period, alphabet, mode, sub_on_ct, invert,
                        time_limit_ms=30000, node_limit=100000000, count_all=False
                    )
                    assert bf_st == "SAT" and sn["status"] == "SAT", f"Positive mismatch: {bf_st} vs {sn}"
                    v_ok = verify_witness_independently(
                        ct, crib_pos, crib_pt, w1, w2, alphabet, mode, sub_on_ct, invert, sn["witness"]
                    )
                    assert v_ok, f"Witness failed independent verification: {sn}"
                    total_checks += 1
                    agreements += 1
                    witness_verified += 1

                    # 2. Counterexample (shuffled CT): brute force vs sentinel
                    ct_shuf = list(ct)
                    rng.shuffle(ct_shuf)
                    ct_shuf_s = "".join(ct_shuf)
                    bf_st2, bf_cnt2 = brute_force_tiny(
                        ct_shuf_s, crib_pos, crib_pt, w1, w2, period, alphabet, mode, sub_on_ct, invert
                    )
                    sn2 = run_sentinel(
                        ct_shuf_s, crib_pos, crib_pt, w1, w2, period, alphabet, mode, sub_on_ct, invert,
                        time_limit_ms=30000, node_limit=100000000, count_all=False
                    )
                    assert bf_st2 == sn2["status"], f"Counterexample mismatch: {bf_st2} vs {sn2}"
                    if sn2["status"] == "SAT":
                        assert verify_witness_independently(
                            ct_shuf_s, crib_pos, crib_pt, w1, w2, alphabet, mode, sub_on_ct, invert, sn2["witness"]
                        )
                    else:
                        unsat_counterexamples_verified += 1
                    total_checks += 1
                    agreements += 1

                    # 3. Layer-order & inversion swap check on tiny_4x5_N20 mode=0
                    if cfg["name"] == "tiny_4x5_N20" and mode == 0:
                        for test_sub in (False, True):
                            for test_inv in (False, True):
                                if test_sub == sub_on_ct and test_inv == invert:
                                    continue
                                bf_sw, _ = brute_force_tiny(
                                    ct, crib_pos, crib_pt, w1, w2, period, alphabet, mode, test_sub, test_inv
                                )
                                sn_sw = run_sentinel(
                                    ct, crib_pos, crib_pt, w1, w2, period, alphabet, mode, test_sub, test_inv,
                                    time_limit_ms=30000, node_limit=100000000, count_all=False
                                )
                                assert bf_sw == sn_sw["status"], f"Swap mismatch: {bf_sw} vs {sn_sw}"
                                total_checks += 1
                                agreements += 1
                                layer_swap_checks.append({
                                    "planted": {"sub_on_ct": sub_on_ct, "invert": invert},
                                    "tested": {"sub_on_ct": test_sub, "invert": test_inv},
                                    "brute_force": bf_sw,
                                    "sentinel": sn_sw["status"],
                                    "match": (bf_sw == sn_sw["status"]),
                                })

                    details.append({
                        "analog": cfg["name"],
                        "invert": invert,
                        "sub_on_ct": sub_on_ct,
                        "mode": mode,
                        "alphabet": alpha_name,
                        "pos_bf": bf_st,
                        "pos_bf_count": bf_cnt,
                        "pos_sentinel": sn["status"],
                        "pos_witness_verified": v_ok,
                        "neg_bf": bf_st2,
                        "neg_sentinel": sn2["status"],
                    })

    return {
        "total_bf_vs_sentinel_checks": total_checks,
        "exact_agreements": agreements,
        "positive_witnesses_verified": witness_verified,
        "unsat_counterexamples_verified": unsat_counterexamples_verified,
        "layer_swap_checks_count": len(layer_swap_checks),
        "layer_swap_all_matched": all(x["match"] for x in layer_swap_checks),
        "layer_swap_unsat_count": sum(1 for x in layer_swap_checks if x["sentinel"] == "UNSAT"),
        "layer_swap_checks": layer_swap_checks,
        "details_count": len(details),
    }


def main():
    t0 = time.time()
    proto = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    crib_pos = proto["model_conventions"]["crib_positions_0idx"]
    k4_crib_pt = proto["model_conventions"]["k4_crib_text"]
    time_limit_ms = int(proto["solver_limits"]["per_case_time_limit_sec"] * 1000)
    node_limit = int(proto["solver_limits"]["per_case_node_limit"])

    print("=== PART 1: TINY-ANALOG BRUTE-FORCE EQUIVALENCE & LAYER/INVERSION CHECKS ===")
    tiny_res = run_tiny_analog_suite(proto["tiny_analog_verification"]["seed"])
    print(
        f"  Checks: {tiny_res['exact_agreements']}/{tiny_res['total_bf_vs_sentinel_checks']} exact BF==Sentinel agreements | "
        f"Positives verified: {tiny_res['positive_witnesses_verified']} | "
        f"UNSAT counterexamples verified: {tiny_res['unsat_counterexamples_verified']} | "
        f"Layer/invert swaps: {tiny_res['layer_swap_checks_count']} (all matched={tiny_res['layer_swap_all_matched']}, "
        f"UNSAT on wrong quadrant={tiny_res['layer_swap_unsat_count']}/{tiny_res['layer_swap_checks_count']})"
    )

    print("\n=== PART 2: 97-LETTER BENCHMARK (8 PREDECLARED TUPLES x {POSITIVE, NULL, K4}) ===")
    rng = random.Random(proto["controls_97"]["seed"])
    large_results = []

    for idx_t, tup in enumerate(proto["predeclared_tuples"]):
        tid = tup["tuple_id"]
        w1, w2 = tup["w1"], tup["w2"]
        alpha_name = tup["alphabet"]
        alphabet = ALPHABETS[alpha_name]
        mode = tup["mode"]
        period = tup["period"]
        sub_on_ct = tup["sub_on_ct"]
        invert = tup["invert"]

        # Generate planted 97-letter positive using exact column_calibration conventions
        pt97 = FRESH_PT97[idx_t]
        crib_pt97 = "".join(pt97[p] for p in crib_pos)
        oa_true = list(range(w1))
        ob_true = list(range(w2))
        rng.shuffle(oa_true)
        rng.shuffle(ob_true)
        key_true = "".join(rng.choice(alphabet) for _ in range(period))
        f_true = build_double_col_route(97, w1, w2, oa_true, ob_true, invert)
        ct_pos = encrypt_ref(pt97, f_true, alphabet, mode, key_true, sub_on_ct)
        assert decrypt_ref(ct_pos, f_true, alphabet, mode, key_true, sub_on_ct) == pt97

        # Paired fixed-composition shuffled-CT null control
        ct_null_chars = list(ct_pos)
        rng.shuffle(ct_null_chars)
        ct_null = "".join(ct_null_chars)
        while ct_null == ct_pos:
            rng.shuffle(ct_null_chars)
            ct_null = "".join(ct_null_chars)

        cases = [
            ("positive_97", ct_pos, crib_pt97),
            ("null_shuffle_97", ct_null, crib_pt97),
            ("real_k4", K4_CIPHERTEXT, k4_crib_pt),
        ]

        row_entry = {
            "tuple_id": tid,
            "params": tup,
            "planted_truth": {
                "order_a": oa_true,
                "order_b": ob_true,
                "key": key_true,
            },
            "cases": {},
        }

        for case_kind, ct_str, c_pt in cases:
            out = run_sentinel(
                ct_str, crib_pos, c_pt, w1, w2, period, alphabet, mode, sub_on_ct, invert,
                time_limit_ms=time_limit_ms, node_limit=node_limit, count_all=False
            )
            verified = None
            if out["status"] == "SAT" and out["witness"] is not None:
                verified = verify_witness_independently(
                    ct_str, crib_pos, c_pt, w1, w2, alphabet, mode, sub_on_ct, invert, out["witness"]
                )
                assert verified, f"Recovered witness FAILED verification on {tid}/{case_kind}!"
                out["witness"]["key_str"] = "".join(alphabet[v] for v in out["witness"]["key_nums"])
            out["witness_independently_verified"] = verified
            row_entry["cases"][case_kind] = out
            print(
                f"  {tid} ({w1}x{w2} {alpha_name} m={mode} P={period} subCT={int(sub_on_ct)} inv={int(invert)}) "
                f"| {case_kind:15s} -> {out['status']:7s} ({out['stop_reason']:13s}) "
                f"outer={out['outer_states']:8d} nodes={out['nodes']:11d} time={out['elapsed_ms']:6d}ms"
                + (f" verified={verified}" if verified is not None else "")
            )

        large_results.append(row_entry)

    # Aggregate SAT/UNSAT/UNKNOWN distributions by case kind and invert flag
    dist_by_kind = {}
    for kind in ("positive_97", "null_shuffle_97", "real_k4"):
        c = Counter(r["cases"][kind]["status"] for r in large_results)
        dist_by_kind[kind] = {"SAT": c["SAT"], "UNSAT": c["UNSAT"], "UNKNOWN": c["UNKNOWN"]}

    dist_by_invert = {}
    for inv_lbl, inv_val in (("invert_false", False), ("invert_true", True)):
        sub = [r for r in large_results if r["params"]["invert"] == inv_val]
        dist_by_invert[inv_lbl] = {}
        for kind in ("positive_97", "null_shuffle_97", "real_k4"):
            c = Counter(r["cases"][kind]["status"] for r in sub)
            dist_by_invert[inv_lbl][kind] = {"SAT": c["SAT"], "UNSAT": c["UNSAT"], "UNKNOWN": c["UNKNOWN"]}

    total_elapsed = time.time() - t0
    print(f"\n=== SUMMARY DISTRIBUTIONS (total elapsed: {total_elapsed:.2f}s) ===")
    for kind, d in dist_by_kind.items():
        print(f"  {kind:15s}: SAT={d['SAT']}  UNSAT={d['UNSAT']}  UNKNOWN={d['UNKNOWN']}")

    out_payload = {
        "meta": {
            "total_elapsed_sec": round(total_elapsed, 3),
            "per_case_time_limit_ms": time_limit_ms,
            "per_case_node_limit": node_limit,
            "max_cores": 1,
        },
        "tiny_analog_verification": tiny_res,
        "distributions_by_case_kind": dist_by_kind,
        "distributions_by_invert": dist_by_invert,
        "large_97_results": large_results,
    }
    out_path = BASE_DIR / "crosscheck_results.json"
    out_path.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
