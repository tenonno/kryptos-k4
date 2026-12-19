"""
Execute the frozen 256-schedule canonical invert=False expansion, per-width controls,
W1011_T2 invert=True P=7 completion (with positive distinctness), and 4 higher-period
invert=True (10,11) K4 probes. Strictly <= 1 core, zero changes to other directories.
"""

from __future__ import annotations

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

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR.parents[1]))

from k4.data import K4_CIPHERTEXT  # noqa: E402
from run_crosscheck import (  # noqa: E402
    ALPHABETS,
    FRESH_PT97,
    build_double_col_route,
    decrypt_ref,
    encrypt_ref,
    run_sentinel,
    verify_witness_independently,
)

EXP_PROTO_PATH = BASE_DIR / "expansion_protocol_frozen.json"
BASE_PROTO_PATH = BASE_DIR / "protocol_frozen.json"
CRIB_POS = list(range(21, 34)) + list(range(63, 74))
K4_CRIB_PT = "EASTNORTHEASTBERLINCLOCK"


def main():
    t0 = time.time()
    proto = json.loads(EXP_PROTO_PATH.read_text(encoding="utf-8"))
    lim = proto["limits"]
    inv0_ms = int(lim["inv0_per_case_time_limit_sec"] * 1000)
    inv0_nodes = int(lim["inv0_per_case_node_limit"])

    # ------------------------------------------------------------------
    # PART A: Per-Width Controls + Vig <-> Var Canonical Symmetry Check
    # ------------------------------------------------------------------
    print("=== PART A: PER-WIDTH CONTROLS (8 POSITIVES + 8 NULLS + 4 VIG<->VAR CHECKS) ===", flush=True)
    rng = random.Random(proto["control_seed"])
    ctrl_results = []
    var_equiv_checks = []

    for idx_c, ctrl in enumerate(proto["per_width_controls"]):
        cid = ctrl["ctrl_id"]
        w1, w2 = ctrl["w1"], ctrl["w2"]
        alpha_name = ctrl["alphabet"]
        alphabet = ALPHABETS[alpha_name]
        mode = ctrl["mode"]
        period = ctrl["period"]
        sub_on_ct = ctrl["sub_on_ct"]
        invert = ctrl["invert"]

        pt97 = FRESH_PT97[idx_c]
        crib_pt97 = "".join(pt97[p] for p in CRIB_POS)
        oa = list(range(w1))
        ob = list(range(w2))
        rng.shuffle(oa)
        rng.shuffle(ob)
        key = "".join(rng.choice(alphabet) for _ in range(period))
        f_true = build_double_col_route(97, w1, w2, oa, ob, invert)
        ct_pos = encrypt_ref(pt97, f_true, alphabet, mode, key, sub_on_ct)
        assert decrypt_ref(ct_pos, f_true, alphabet, mode, key, sub_on_ct) == pt97

        ct_null_chars = list(ct_pos)
        rng.shuffle(ct_null_chars)
        ct_null = "".join(ct_null_chars)

        out_pos = run_sentinel(
            ct_pos, CRIB_POS, crib_pt97, w1, w2, period, alphabet, mode, sub_on_ct, invert,
            time_limit_ms=inv0_ms, node_limit=inv0_nodes, count_all=False
        )
        assert out_pos["status"] == "SAT"
        ver_pos = verify_witness_independently(
            ct_pos, CRIB_POS, crib_pt97, w1, w2, alphabet, mode, sub_on_ct, invert, out_pos["witness"]
        )
        assert ver_pos, f"Control positive failed verification: {cid}"
        out_pos["witness"]["key_str"] = "".join(alphabet[v] for v in out_pos["witness"]["key_nums"])
        out_pos["witness_independently_verified"] = ver_pos

        out_null = run_sentinel(
            ct_null, CRIB_POS, crib_pt97, w1, w2, period, alphabet, mode, sub_on_ct, invert,
            time_limit_ms=inv0_ms, node_limit=inv0_nodes, count_all=False
        )
        ver_null = None
        if out_null["status"] == "SAT":
            ver_null = verify_witness_independently(
                ct_null, CRIB_POS, crib_pt97, w1, w2, alphabet, mode, sub_on_ct, invert, out_null["witness"]
            )
            assert ver_null
        out_null["witness_independently_verified"] = ver_null

        # Explicit Vig <-> Var canonical bijection verification
        if ctrl["test_var_equiv"]:
            # Encrypt under Variant (mode=2) with key, solve with canonical Vigenere (mode=0)
            ct_var = encrypt_ref(pt97, f_true, alphabet, 2, key, sub_on_ct)
            out_var_via_vig = run_sentinel(
                ct_var, CRIB_POS, crib_pt97, w1, w2, period, alphabet, 0, sub_on_ct, invert,
                time_limit_ms=inv0_ms, node_limit=inv0_nodes, count_all=False
            )
            assert out_var_via_vig["status"] == "SAT"
            # Verify negated key recovers exact plaintext under Variant (mode=2)
            neg_key_nums = [(-v) % 26 for v in out_var_via_vig["witness"]["key_nums"]]
            w_var = {
                "order_a": out_var_via_vig["witness"]["order_a"],
                "order_b": out_var_via_vig["witness"]["order_b"],
                "key_nums": neg_key_nums,
            }
            ver_var = verify_witness_independently(
                ct_var, CRIB_POS, crib_pt97, w1, w2, alphabet, 2, sub_on_ct, invert, w_var
            )
            assert ver_var, f"Vig<->Var bijection failed on {cid}"
            var_equiv_checks.append({
                "ctrl_id": cid,
                "w1": w1, "w2": w2, "period": period,
                "vig_status_on_var_ct": out_var_via_vig["status"],
                "negated_key_verified_under_var": ver_var,
            })

        print(
            f"  {cid:14s} ({w1}x{w2} {alpha_name:7s} m={mode} P={period:2d} sub={int(sub_on_ct)}) | "
            f"pos={out_pos['status']} ({out_pos['elapsed_ms']}ms) | "
            f"null={out_null['status']} ({out_null['elapsed_ms']}ms, nodes={out_null['nodes']})",
            flush=True,
        )
        ctrl_results.append({
            "ctrl_id": cid,
            "params": ctrl,
            "positive": out_pos,
            "null_shuffle": out_null,
        })

    # ------------------------------------------------------------------
    # PART B: All 256 Canonical invert=False Schedules on Real K4
    # ------------------------------------------------------------------
    print("\n=== PART B: ALL 256 CANONICAL invert=False SCHEDULES ON REAL K4 ===", flush=True)
    k4_inv0_results = []
    t_b = time.time()
    for i_s, sched in enumerate(proto["canonical_inv0_grid"]):
        w1, w2 = sched["w1"], sched["w2"]
        alphabet = ALPHABETS[sched["alphabet"]]
        out = run_sentinel(
            K4_CIPHERTEXT, CRIB_POS, K4_CRIB_PT,
            w1, w2, sched["period"], alphabet, sched["mode"], sched["sub_on_ct"], False,
            time_limit_ms=inv0_ms, node_limit=inv0_nodes, count_all=False,
        )
        ver = None
        if out["status"] == "SAT" and out["witness"] is not None:
            ver = verify_witness_independently(
                K4_CIPHERTEXT, CRIB_POS, K4_CRIB_PT,
                w1, w2, alphabet, sched["mode"], sched["sub_on_ct"], False, out["witness"]
            )
            assert ver, f"K4 SAT witness FAILED verification on {sched['canon_id']}"
            out["witness"]["key_str"] = "".join(alphabet[v] for v in out["witness"]["key_nums"])
        out["witness_independently_verified"] = ver

        k4_inv0_results.append({
            "canon_id": sched["canon_id"],
            "primary_schedule_id": sched["primary_schedule_id"],
            "covered_schedule_ids": sched["covered_schedule_ids"],
            "w1": w1, "w2": w2,
            "alphabet": sched["alphabet"],
            "mode": sched["mode"],
            "mode_name": sched["mode_name"],
            "period": sched["period"],
            "sub_on_ct": sched["sub_on_ct"],
            "invert": False,
            **out,
        })
        if (i_s + 1) % 32 == 0 or out["status"] != "UNSAT":
            st_cnt = Counter(x["status"] for x in k4_inv0_results)
            print(
                f"  [{i_s+1:3d}/256] {sched['canon_id']} -> {out['status']} ({out['elapsed_ms']}ms) | "
                f"running: SAT={st_cnt['SAT']} UNSAT={st_cnt['UNSAT']} UNKNOWN={st_cnt['UNKNOWN']} "
                f"({time.time()-t_b:.1f}s)",
                flush=True,
            )

    # ------------------------------------------------------------------
    # PART C: W1011_T2 (10x11 invert=True P=7) Completion + Distinctness
    # ------------------------------------------------------------------
    print("\n=== PART C: W1011_T2 (10x11 invert=True P=7) COMPLETION & DISTINCTNESS ===", flush=True)
    # Reconstruct exact same W1011_T2 positive & null from protocol_frozen.json seed (2026120788)
    base_proto = json.loads(BASE_PROTO_PATH.read_text(encoding="utf-8"))
    rng_base = random.Random(base_proto["controls_97"]["seed"])
    w1011_t2_pos_ct = None
    w1011_t2_null_ct = None
    w1011_t2_crib = None
    w1011_t2_truth = None
    for idx_t, tup in enumerate(base_proto["predeclared_tuples"]):
        w1_b, w2_b = tup["w1"], tup["w2"]
        alph_b = ALPHABETS[tup["alphabet"]]
        oa_b = list(range(w1_b))
        ob_b = list(range(w2_b))
        rng_base.shuffle(oa_b)
        rng_base.shuffle(ob_b)
        key_b = "".join(rng_base.choice(alph_b) for _ in range(tup["period"]))
        f_b = build_double_col_route(97, w1_b, w2_b, oa_b, ob_b, tup["invert"])
        ct_p = encrypt_ref(FRESH_PT97[idx_t], f_b, alph_b, tup["mode"], key_b, tup["sub_on_ct"])
        ct_n_ch = list(ct_p)
        rng_base.shuffle(ct_n_ch)
        ct_n = "".join(ct_n_ch)
        while ct_n == ct_p:
            rng_base.shuffle(ct_n_ch)
            ct_n = "".join(ct_n_ch)
        if tup["tuple_id"] == "W1011_T2":
            w1011_t2_pos_ct = ct_p
            w1011_t2_null_ct = ct_n
            w1011_t2_crib = "".join(FRESH_PT97[idx_t][p] for p in CRIB_POS)
            w1011_t2_truth = {"order_a": oa_b, "order_b": ob_b, "key": key_b}

    t2_cfg = proto["w1011_inv1_completion"]
    t2_ms = int(lim["w1011_t2_time_limit_sec"] * 1000)
    t2_nodes = int(lim["w1011_t2_node_limit"])
    t2_alpha = ALPHABETS[t2_cfg["alphabet"]]

    w1011_t2_runs = {}
    for label, ct_s, c_pt, c_all in [
        ("real_k4", K4_CIPHERTEXT, K4_CRIB_PT, False),
        ("null_shuffle_97", w1011_t2_null_ct, w1011_t2_crib, False),
        ("positive_97_count_all", w1011_t2_pos_ct, w1011_t2_crib, True),
    ]:
        out = run_sentinel(
            ct_s, CRIB_POS, c_pt,
            10, 11, t2_cfg["period"], t2_alpha, t2_cfg["mode"], t2_cfg["sub_on_ct"], True,
            time_limit_ms=t2_ms, node_limit=t2_nodes, count_all=c_all,
        )
        ver = None
        if out["status"] == "SAT" and out["witness"] is not None:
            ver = verify_witness_independently(
                ct_s, CRIB_POS, c_pt, 10, 11, t2_alpha, t2_cfg["mode"], t2_cfg["sub_on_ct"], True, out["witness"]
            )
            assert ver
            out["witness"]["key_str"] = "".join(t2_alpha[v] for v in out["witness"]["key_nums"])
        out["witness_independently_verified"] = ver
        w1011_t2_runs[label] = out
        print(
            f"  W1011_T2 | {label:22s} -> {out['status']:7s} ({out['stop_reason']:13s}) "
            f"sols={out['solutions']} outer={out['outer_states']}/3628800 "
            f"nodes={out['nodes']} time={out['elapsed_ms']}ms",
            flush=True,
        )

    # ------------------------------------------------------------------
    # PART D: 4 Preselected Higher-Period invert=True (10,11) K4 Probes
    # ------------------------------------------------------------------
    print("\n=== PART D: 4 PRESELECTED HIGHER-PERIOD invert=True (10,11) K4 PROBES ===", flush=True)
    hi_ms = int(lim["w1011_inv1_higher_period_time_limit_sec"] * 1000)
    hi_nodes = int(lim["w1011_inv1_higher_period_node_limit"])
    hi_inv1_results = []
    for item in proto["w1011_inv1_higher_period"]:
        alph = ALPHABETS[item["alphabet"]]
        out = run_sentinel(
            K4_CIPHERTEXT, CRIB_POS, K4_CRIB_PT,
            10, 11, item["period"], alph, item["mode"], item["sub_on_ct"], True,
            time_limit_ms=hi_ms, node_limit=hi_nodes, count_all=False,
        )
        ver = None
        if out["status"] == "SAT" and out["witness"] is not None:
            ver = verify_witness_independently(
                K4_CIPHERTEXT, CRIB_POS, K4_CRIB_PT,
                10, 11, alph, item["mode"], item["sub_on_ct"], True, out["witness"]
            )
            assert ver
            out["witness"]["key_str"] = "".join(alph[v] for v in out["witness"]["key_nums"])
        out["witness_independently_verified"] = ver
        hi_inv1_results.append({**item, **out})
        print(
            f"  {item['tuple_id']:14s} (10x11 {item['alphabet']:7s} {item['mode_name']} P={item['period']:2d} sub={int(item['sub_on_ct'])} inv=1) -> "
            f"{out['status']:7s} ({out['stop_reason']:10s}) outer={out['outer_states']}/3628800 "
            f"nodes={out['nodes']} time={out['elapsed_ms']}ms",
            flush=True,
        )

    total_elapsed = time.time() - t0
    inv0_dist = Counter(x["status"] for x in k4_inv0_results)
    inv0_by_width = {}
    for w1, w2 in ((7, 8), (8, 9), (9, 10), (10, 11)):
        sub = [x for x in k4_inv0_results if x["w1"] == w1 and x["w2"] == w2]
        c = Counter(x["status"] for x in sub)
        inv0_by_width[f"{w1}x{w2}"] = {
            "total_canonical": len(sub),
            "total_full_grid_covered": sum(len(x["covered_schedule_ids"]) for x in sub),
            "SAT": c["SAT"], "UNSAT": c["UNSAT"], "UNKNOWN": c["UNKNOWN"],
            "total_elapsed_ms": sum(x["elapsed_ms"] for x in sub),
            "max_elapsed_ms": max(x["elapsed_ms"] for x in sub),
        }

    print(f"\n=== EXPANSION SUMMARY ({total_elapsed:.2f}s total) ===", flush=True)
    print(f"  256 canonical inv=0 K4: SAT={inv0_dist['SAT']} UNSAT={inv0_dist['UNSAT']} UNKNOWN={inv0_dist['UNKNOWN']}", flush=True)
    for wk, wd in inv0_by_width.items():
        print(f"    {wk}: SAT={wd['SAT']} UNSAT={wd['UNSAT']} UNKNOWN={wd['UNKNOWN']} (covers {wd['total_full_grid_covered']} full-grid IDs, {wd['total_elapsed_ms']/1000:.2f}s)", flush=True)

    payload = {
        "meta": {
            "total_elapsed_sec": round(total_elapsed, 3),
            "max_cores": 1,
            "canonical_grid_sha256": proto["canonical_grid_sha256"],
        },
        "part_a_controls": {
            "per_width_controls": ctrl_results,
            "vig_var_bijection_checks": var_equiv_checks,
        },
        "part_b_k4_inv0_256": {
            "summary": {"SAT": inv0_dist["SAT"], "UNSAT": inv0_dist["UNSAT"], "UNKNOWN": inv0_dist["UNKNOWN"]},
            "by_width": inv0_by_width,
            "results": k4_inv0_results,
        },
        "part_c_w1011_t2_completion": {
            "config": t2_cfg,
            "planted_truth": w1011_t2_truth,
            "runs": w1011_t2_runs,
        },
        "part_d_w1011_inv1_higher_period": hi_inv1_results,
    }

    out_path = BASE_DIR / "expansion_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved expansion results to {out_path}", flush=True)


if __name__ == "__main__":
    main()
