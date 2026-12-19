"""Exact solver & blind holdout evaluator for plaintext-triggered periodic key stepping
followed by final K4 copper-panel column-route transposition (Sub -> Trans).

Protocol (fixed in SPEC.md before inspecting any K4 candidates):
  1. Run Mode A (BERLINCLOCK-only selection across all 6 target routes) and Mode B
     (separate 24-char joint consistency check) on 24 blind synthetic benchmarks.
  2. Enforce Go/No-Go gate: require >= 12/24 synthetics to recover >= 60/73 unknown chars
     in Mode A top-1 before proceeding to 100 shuffles and Real K4.
  3. On Real K4, save Mode A top-1 (and top-50) 13-char EASTNORTHEAST predictions to
     k4_berlinclock_predictions.json BEFORE comparing against EASTNORTHEAST.
  4. Apply identical multi-route Mode A selection (and separate Mode B) to all 100
     fixed-composition K4 shuffles to quantify the multiple-testing null distribution.
"""

from __future__ import annotations

import itertools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.pt_step_panel_routes.build_routes_and_verify import (
    encrypt_sub_then_trans,
    untranspose,
)
from experiments.pt_triggered_key_step.solve_pt_step import (
    ALPHA_IDX,
    ALPHABETS,
    CRIB1_START,
    CRIB1_STR,
    CRIB2_START,
    CRIB2_STR,
    MODES,
    PERIODS,
    RULES,
    TRIGGERS,
    UNK_POSITIONS,
    decrypt_full,
    score_unknown_73,
    simulate_crib_slots,
)
from k4.data import K4_CIPHERTEXT

TIMEOUT_SEC_PER_CT = 300.0
MAX_FREE_EXPAND_A = 2
MAX_FREE_EXPAND_B = 3

# Precompute crib slot trajectories & trigger bitmasks once per process
PRECOMP_SLOTS_BC: dict[tuple[int, str, str, int], list[int]] = {}
PRECOMP_SLOTS_EN: dict[tuple[int, str, str, int], list[int]] = {}
PRECOMP_TRIG_MASK: dict[tuple[str, str], int] = {}
TRIG_SET_BY_NAME: dict[str, frozenset[str]] = {tname: tset for tname, tset in TRIGGERS}

for _p in PERIODS:
    for _rule in RULES:
        for _tname, _tset in TRIGGERS:
            for _u in range(_p):
                PRECOMP_SLOTS_BC[(_p, _rule, _tname, _u)] = simulate_crib_slots(
                    CRIB2_STR, _u, _tset, _rule, _p
                )[0]
                PRECOMP_SLOTS_EN[(_p, _rule, _tname, _u)] = simulate_crib_slots(
                    CRIB1_STR, _u, _tset, _rule, _p
                )[0]

for _an, _amap in ALPHA_IDX.items():
    for _tname, _tset in TRIGGERS:
        _mask = 0
        for _ch in _tset:
            _mask |= 1 << _amap[_ch]
        PRECOMP_TRIG_MASK[(_an, _tname)] = _mask

BC_PT_BY_ALPHA = {an: [ALPHA_IDX[an][ch] for ch in CRIB2_STR] for an in ALPHABETS}
EN_PT_BY_ALPHA = {an: [ALPHA_IDX[an][ch] for ch in CRIB1_STR] for an in ALPHABETS}


@dataclass
class RouteCandidate:
    score_unk73: float
    ioc_unk73: float
    route_name: str
    alpha: str
    mode: str
    p: int
    rule: str
    trigger: str
    s0: int
    u2: int
    n_free_bc: int
    key: list[int]
    key_str: str
    plaintext: str
    pred_eastnortheast: str


def _cand_sort_key(c: RouteCandidate) -> tuple:
    return (
        -c.score_unk73,
        c.p,
        c.route_name,
        c.alpha,
        c.mode,
        c.rule,
        c.trigger,
        c.s0,
        c.u2,
        c.key_str,
    )


def run_mode_a_multi_route(
    ct: str,
    routes: list[dict[str, Any]],
    max_free_expand: int = MAX_FREE_EXPAND_A,
    timeout_sec: float = TIMEOUT_SEC_PER_CT,
) -> dict[str, Any]:
    """Run Mode A (BERLINCLOCK-only selection) across all target routes."""
    t_start = time.perf_counter()
    timed_out = False

    stats: dict[str, Any] = {
        "routes_total": len(routes),
        "configs_total": 0,
        "bc_slot_consistent": 0,
        "bc_free_0": 0,
        "bc_free_1": 0,
        "bc_free_2": 0,
        "bc_free_ge3_unexpanded": 0,
        "fulltext_consistent_candidates": 0,
        "timed_out": False,
        "per_route_fulltext_candidates": {},
        "per_route_bc_slot_consistent": {},
        "per_route_free_ge3": {},
    }

    candidates: list[RouteCandidate] = []

    for r_item in routes:
        rname = r_item["name"]
        perm = r_item["perm"]
        mid = untranspose(ct, perm)
        mid_by_alpha = {an: [ALPHA_IDX[an][ch] for ch in mid] for an in ALPHABETS}

        r_slot_cons = 0
        r_full_cands = 0
        r_ge3 = 0

        for alpha_name, alpha in ALPHABETS.items():
            mid_idx = mid_by_alpha[alpha_name]
            bc_pt = BC_PT_BY_ALPHA[alpha_name]

            for mode in MODES:
                if mode == "vigenere":
                    k_req_bc = [(mid_idx[CRIB2_START + j] - bc_pt[j]) % 26 for j in range(11)]
                else:
                    k_req_bc = [(mid_idx[CRIB2_START + j] + bc_pt[j]) % 26 for j in range(11)]

                for p in PERIODS:
                    if time.perf_counter() - t_start > timeout_sec:
                        timed_out = True
                        break
                    for rule in RULES:
                        for tname, _ in TRIGGERS:
                            stats["configs_total"] += 1
                            trig_mask = PRECOMP_TRIG_MASK[(alpha_name, tname)]

                            for u2 in range(p):
                                slots_bc = PRECOMP_SLOTS_BC[(p, rule, tname, u2)]
                                key_fixed = [-1] * p
                                ok = True
                                for j in range(11):
                                    sl = slots_bc[j]
                                    kv = k_req_bc[j]
                                    cur = key_fixed[sl]
                                    if cur == -1:
                                        key_fixed[sl] = kv
                                    elif cur != kv:
                                        ok = False
                                        break
                                if not ok:
                                    continue

                                stats["bc_slot_consistent"] += 1
                                r_slot_cons += 1
                                free_slots = [sl for sl in range(p) if key_fixed[sl] == -1]
                                nf = len(free_slots)
                                if nf == 0:
                                    stats["bc_free_0"] += 1
                                elif nf == 1:
                                    stats["bc_free_1"] += 1
                                elif nf == 2:
                                    stats["bc_free_2"] += 1
                                else:
                                    stats["bc_free_ge3_unexpanded"] += 1
                                    r_ge3 += 1
                                    continue

                                if nf > max_free_expand:
                                    continue

                                for vals in itertools.product(range(26), repeat=nf):
                                    key = key_fixed.copy()
                                    for sl, v in zip(free_slots, vals):
                                        key[sl] = v

                                    for s0 in range(p):
                                        pt_idx, states = decrypt_full(
                                            mid_idx, alpha_name, mode, key, rule, trig_mask, s0
                                        )
                                        if states[CRIB2_START] != u2:
                                            continue
                                        sc, ioc = score_unknown_73(pt_idx, alpha_name)
                                        pt_str = "".join(alpha[v] for v in pt_idx)
                                        stats["fulltext_consistent_candidates"] += 1
                                        r_full_cands += 1
                                        candidates.append(
                                            RouteCandidate(
                                                score_unk73=sc,
                                                ioc_unk73=ioc,
                                                route_name=rname,
                                                alpha=alpha_name,
                                                mode=mode,
                                                p=p,
                                                rule=rule,
                                                trigger=tname,
                                                s0=s0,
                                                u2=u2,
                                                n_free_bc=nf,
                                                key=key,
                                                key_str="".join(alpha[v] for v in key),
                                                plaintext=pt_str,
                                                pred_eastnortheast=pt_str[CRIB1_START : CRIB1_START + 13],
                                            )
                                        )
                    if timed_out:
                        break
                if timed_out:
                    break
            if timed_out:
                break

        stats["per_route_bc_slot_consistent"][rname] = r_slot_cons
        stats["per_route_fulltext_candidates"][rname] = r_full_cands
        stats["per_route_free_ge3"][rname] = r_ge3
        if timed_out:
            break

    stats["timed_out"] = timed_out
    candidates.sort(key=_cand_sort_key)

    # Independent forward re-encryption verification on top-5 candidates (exact 97-char match)
    perm_by_name = {r["name"]: r["perm"] for r in routes}
    for c in candidates[:5]:
        assert c.plaintext[CRIB2_START : CRIB2_START + 11] == CRIB2_STR
        _, ct_check = encrypt_sub_then_trans(
            c.plaintext,
            c.alpha,
            c.mode,
            c.key,
            c.rule,
            TRIG_SET_BY_NAME[c.trigger],
            c.s0,
            perm_by_name[c.route_name],
        )
        assert ct_check == ct, f"Independent re-encryption failed for {c.route_name} {c.key_str}"

    return {"stats": stats, "candidates": candidates}


def run_mode_b_multi_route(
    ct: str,
    routes: list[dict[str, Any]],
    max_free_expand: int = MAX_FREE_EXPAND_B,
    timeout_sec: float = TIMEOUT_SEC_PER_CT,
) -> dict[str, Any]:
    """Run Mode B (24-char joint consistency + full-text 0..96 verification) across all target routes."""
    t_start = time.perf_counter()
    timed_out = False

    stats: dict[str, Any] = {
        "routes_total": len(routes),
        "configs_total": 0,
        "joint24_slot_consistent": 0,
        "joint24_free_0": 0,
        "joint24_free_1": 0,
        "joint24_free_2": 0,
        "joint24_free_3": 0,
        "joint24_free_ge4": 0,
        "fulltext_24_exact_survivors": 0,
        "timed_out": False,
    }
    survivors: list[dict[str, Any]] = []
    undetermined_ge4: list[dict[str, Any]] = []

    for r_item in routes:
        rname = r_item["name"]
        perm = r_item["perm"]
        mid = untranspose(ct, perm)
        mid_by_alpha = {an: [ALPHA_IDX[an][ch] for ch in mid] for an in ALPHABETS}

        for alpha_name, alpha in ALPHABETS.items():
            mid_idx = mid_by_alpha[alpha_name]
            c1_pt = EN_PT_BY_ALPHA[alpha_name]
            c2_pt = BC_PT_BY_ALPHA[alpha_name]

            for mode in MODES:
                if mode == "vigenere":
                    k_req_1 = [(mid_idx[CRIB1_START + j] - c1_pt[j]) % 26 for j in range(13)]
                    k_req_2 = [(mid_idx[CRIB2_START + j] - c2_pt[j]) % 26 for j in range(11)]
                else:
                    k_req_1 = [(mid_idx[CRIB1_START + j] + c1_pt[j]) % 26 for j in range(13)]
                    k_req_2 = [(mid_idx[CRIB2_START + j] + c2_pt[j]) % 26 for j in range(11)]

                for p in PERIODS:
                    if time.perf_counter() - t_start > timeout_sec:
                        timed_out = True
                        break
                    for rule in RULES:
                        for tname, tset in TRIGGERS:
                            stats["configs_total"] += 1
                            trig_mask = PRECOMP_TRIG_MASK[(alpha_name, tname)]

                            for u1 in range(p):
                                slots_1 = PRECOMP_SLOTS_EN[(p, rule, tname, u1)]
                                key1 = [-1] * p
                                ok1 = True
                                for j in range(13):
                                    sl = slots_1[j]
                                    kv = k_req_1[j]
                                    cur = key1[sl]
                                    if cur == -1:
                                        key1[sl] = kv
                                    elif cur != kv:
                                        ok1 = False
                                        break
                                if not ok1:
                                    continue

                                for u2 in range(p):
                                    slots_2 = PRECOMP_SLOTS_BC[(p, rule, tname, u2)]
                                    key_fixed = key1.copy()
                                    ok2 = True
                                    for j in range(11):
                                        sl = slots_2[j]
                                        kv = k_req_2[j]
                                        cur = key_fixed[sl]
                                        if cur == -1:
                                            key_fixed[sl] = kv
                                        elif cur != kv:
                                            ok2 = False
                                            break
                                    if not ok2:
                                        continue

                                    stats["joint24_slot_consistent"] += 1
                                    free_slots = [sl for sl in range(p) if key_fixed[sl] == -1]
                                    nf = len(free_slots)
                                    if nf == 0:
                                        stats["joint24_free_0"] += 1
                                    elif nf == 1:
                                        stats["joint24_free_1"] += 1
                                    elif nf == 2:
                                        stats["joint24_free_2"] += 1
                                    elif nf == 3:
                                        stats["joint24_free_3"] += 1
                                    else:
                                        stats["joint24_free_ge4"] += 1
                                        undetermined_ge4.append(
                                            {
                                                "route_name": rname,
                                                "alpha": alpha_name,
                                                "mode": mode,
                                                "p": p,
                                                "rule": rule,
                                                "trigger": tname,
                                                "u1": u1,
                                                "u2": u2,
                                                "n_free": nf,
                                            }
                                        )
                                        continue

                                    if nf > max_free_expand:
                                        continue

                                    for vals in itertools.product(range(26), repeat=nf):
                                        key = key_fixed.copy()
                                        for sl, v in zip(free_slots, vals):
                                            key[sl] = v
                                        for s0 in range(p):
                                            pt_idx, states = decrypt_full(
                                                mid_idx, alpha_name, mode, key, rule, trig_mask, s0
                                            )
                                            if states[CRIB1_START] != u1 or states[CRIB2_START] != u2:
                                                continue
                                            sc, ioc = score_unknown_73(pt_idx, alpha_name)
                                            pt_str = "".join(alpha[v] for v in pt_idx)
                                            assert pt_str[CRIB1_START : CRIB1_START + 13] == CRIB1_STR
                                            assert pt_str[CRIB2_START : CRIB2_START + 11] == CRIB2_STR
                                            _, ct_check = encrypt_sub_then_trans(
                                                pt_str, alpha_name, mode, key, rule, tset, s0, perm
                                            )
                                            assert ct_check == ct
                                            stats["fulltext_24_exact_survivors"] += 1
                                            survivors.append(
                                                {
                                                    "score_unk73": sc,
                                                    "ioc_unk73": ioc,
                                                    "route_name": rname,
                                                    "alpha": alpha_name,
                                                    "mode": mode,
                                                    "p": p,
                                                    "rule": rule,
                                                    "trigger": tname,
                                                    "s0": s0,
                                                    "u1": u1,
                                                    "u2": u2,
                                                    "n_free": nf,
                                                    "key": key,
                                                    "key_str": "".join(alpha[v] for v in key),
                                                    "plaintext": pt_str,
                                                }
                                            )
                    if timed_out:
                        break
                if timed_out:
                    break
            if timed_out:
                break
        if timed_out:
            break

    stats["timed_out"] = timed_out
    survivors.sort(
        key=lambda x: (
            -x["score_unk73"],
            x["p"],
            x["route_name"],
            x["alpha"],
            x["mode"],
            x["rule"],
            x["trigger"],
            x["s0"],
            x["u1"],
            x["u2"],
            x["key_str"],
        )
    )
    return {"stats": stats, "survivors": survivors, "undetermined_ge4": undetermined_ge4}


def score_eastnortheast(pred: str) -> int:
    return sum(1 for a, b in zip(pred, CRIB1_STR) if a == b)


def score_unknown_recovery(pred_pt: str, true_pt: str) -> int:
    return sum(1 for pos in UNK_POSITIONS if pred_pt[pos] == true_pt[pos])


def _eval_one_case(args: tuple[str, str, list[dict[str, Any]]]) -> dict[str, Any]:
    cid, ct, routes = args
    res_a = run_mode_a_multi_route(ct, routes)
    res_b = run_mode_b_multi_route(ct, routes)
    cands: list[RouteCandidate] = res_a["candidates"]
    top1 = asdict(cands[0]) if cands else None
    b_top1 = res_b["survivors"][0] if res_b["survivors"] else None
    return {
        "id": cid,
        "mode_a_stats": res_a["stats"],
        "mode_a_top1": top1,
        "mode_b_stats": res_b["stats"],
        "mode_b_top1": b_top1,
        "mode_b_undetermined_ge4_count": len(res_b["undetermined_ge4"]),
    }


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    t0 = time.perf_counter()

    routes_doc = json.loads((out_dir / "panel_routes.json").read_text(encoding="utf-8"))
    target_routes = routes_doc["target_routes"]
    assert len(target_routes) == 6

    n_workers = min(os.cpu_count() or 4, 12)

    # =========================================================================
    # STAGE 1: 24 Blind Synthetic Benchmarks + Go/No-Go Gate (>= 12/24 with >= 60/73)
    # =========================================================================
    pub = json.loads((out_dir / "benchmarks_public.json").read_text(encoding="utf-8"))
    sec = {x["id"]: x for x in json.loads((out_dir / "benchmarks_secret.json").read_text(encoding="utf-8"))}

    print(f"=== Stage 1: 24 Blind Synthetic Benchmarks across 6 panel routes (workers={n_workers}) ===")
    t1 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        syn_raw = list(ex.map(_eval_one_case, [(x["id"], x["ciphertext"], target_routes) for x in pub]))

    syn_results = []
    n_pass_60 = 0
    n_exact_73 = 0
    n_en_13 = 0
    n_syn_abstain = 0

    for item in syn_raw:
        cid = item["id"]
        truth = sec[cid]
        top1 = item["mode_a_top1"]
        if top1 is not None:
            en_m = score_eastnortheast(top1["pred_eastnortheast"])
            unk_m = score_unknown_recovery(top1["plaintext"], truth["plaintext"])
            route_match = top1["route_name"] == truth["route"]
            if unk_m >= 60:
                n_pass_60 += 1
            if unk_m == 73:
                n_exact_73 += 1
            if en_m == 13:
                n_en_13 += 1
            top1_summary = {
                "score_unk73": round(top1["score_unk73"], 4),
                "ioc_unk73": round(top1["ioc_unk73"], 4),
                "route": top1["route_name"],
                "route_correct": route_match,
                "config": f"{top1['alpha']}/{top1['mode']}/p={top1['p']}/{top1['rule']}/T={top1['trigger']}/s0={top1['s0']}",
                "key_str": top1["key_str"],
                "pred_eastnortheast": top1["pred_eastnortheast"],
                "en_match_13": en_m,
                "unk_match_73": unk_m,
            }
        else:
            n_syn_abstain += 1
            top1_summary = None

        b_top = item["mode_b_top1"]
        b_unk_m = score_unknown_recovery(b_top["plaintext"], truth["plaintext"]) if b_top else -1

        row = {
            "id": cid,
            "truth_route": truth["route"],
            "truth_config": f"{truth['alpha']}/{truth['mode']}/p={truth['p']}/{truth['rule']}/T={truth['trigger']}/s0={truth['s0']}",
            "mode_a_stats": item["mode_a_stats"],
            "mode_a_top1": top1_summary,
            "mode_b_stats": item["mode_b_stats"],
            "mode_b_top1_unk_match_73": b_unk_m,
        }
        syn_results.append(row)
        en_s = f"{top1_summary['en_match_13']}/13" if top1_summary else "ABST"
        unk_s = f"{top1_summary['unk_match_73']}/73" if top1_summary else "ABST"
        r_ok = "OK" if (top1_summary and top1_summary["route_correct"]) else "NO"
        print(
            f"  {cid} ({truth['route'].split('/')[-2]}/{truth['route'].split('/')[-1]:<3} {row['truth_config']:<35}): "
            f"A_cands={item['mode_a_stats']['fulltext_consistent_candidates']:>5} "
            f"A_top1_EN={en_s:<5} A_top1_UNK={unk_s:<5} route={r_ok} | "
            f"B_surv={item['mode_b_stats']['fulltext_24_exact_survivors']:>3} B_UNK={b_unk_m}/73"
        )

    syn_elapsed = time.perf_counter() - t1
    gate_passed = n_pass_60 >= 12
    print(
        f"\n[SYNTHETIC GATE] unk>=60/73: {n_pass_60}/24 (threshold >= 12/24 -> {'PASS' if gate_passed else 'FAIL'}), "
        f"exact 73/73: {n_exact_73}/24, EN 13/13: {n_en_13}/24, abstentions: {n_syn_abstain}/24 "
        f"({syn_elapsed:.2f}s)"
    )

    if not gate_passed:
        out_doc = {
            "gate_passed": False,
            "synthetic_gate_summary": {
                "n_pass_60": n_pass_60,
                "n_exact_73": n_exact_73,
                "n_en_13": n_en_13,
                "n_abstain": n_syn_abstain,
            },
            "synthetic_24": syn_results,
            "elapsed_s": round(time.perf_counter() - t0, 3),
        }
        (out_dir / "pt_step_panel_routes_results.json").write_text(
            json.dumps(out_doc, indent=2), encoding="utf-8"
        )
        print("Gate NOT passed. Stopping before Real K4 per SPEC.md.")
        return

    # =========================================================================
    # STAGE 2: 100 Matched Fixed-Composition Shuffles of K4
    # =========================================================================
    print(f"\n=== Stage 2: 100 Matched Shuffles across 6 panel routes (workers={n_workers}) ===")
    t2 = time.perf_counter()
    shufs = json.loads((out_dir / "shuffles_public.json").read_text(encoding="utf-8"))
    with ProcessPoolExecutor(max_workers=n_workers) as ex:
        shuf_raw = list(ex.map(_eval_one_case, [(x["id"], x["ciphertext"], target_routes) for x in shufs]))

    shuf_results = []
    shuf_abstentions = 0
    shuf_timeouts_a = 0
    shuf_timeouts_b = 0
    for item in shuf_raw:
        top1 = item["mode_a_top1"]
        abstained = top1 is None
        if abstained:
            shuf_abstentions += 1
        if item["mode_a_stats"]["timed_out"]:
            shuf_timeouts_a += 1
        if item["mode_b_stats"]["timed_out"]:
            shuf_timeouts_b += 1
        en_m = score_eastnortheast(top1["pred_eastnortheast"]) if top1 else None
        shuf_results.append(
            {
                "id": item["id"],
                "abstained": abstained,
                "mode_a_cands": item["mode_a_stats"]["fulltext_consistent_candidates"],
                "mode_a_bc_slot_consistent": item["mode_a_stats"]["bc_slot_consistent"],
                "mode_a_ge3_unexpanded": item["mode_a_stats"]["bc_free_ge3_unexpanded"],
                "mode_a_timed_out": item["mode_a_stats"]["timed_out"],
                "mode_a_top1_route": top1["route_name"] if top1 else None,
                "mode_a_top1_score": round(top1["score_unk73"], 4) if top1 else None,
                "mode_a_top1_en_match": en_m,
                "mode_a_top1_pred_en": top1["pred_eastnortheast"] if top1 else None,
                "mode_b_joint24_slot": item["mode_b_stats"]["joint24_slot_consistent"],
                "mode_b_fulltext_surv": item["mode_b_stats"]["fulltext_24_exact_survivors"],
                "mode_b_ge4_unexpanded": item["mode_b_stats"]["joint24_free_ge4"],
                "mode_b_timed_out": item["mode_b_stats"]["timed_out"],
            }
        )

    shuf_elapsed = time.perf_counter() - t2
    non_abst_en = [r["mode_a_top1_en_match"] for r in shuf_results if not r["abstained"]]
    non_abst_sc = [r["mode_a_top1_score"] for r in shuf_results if not r["abstained"]]
    print(
        f"  Shuffles done in {shuf_elapsed:.2f}s | Mode A non-abstained: {100 - shuf_abstentions}/100, "
        f"abstentions: {shuf_abstentions}/100, timeouts_A: {shuf_timeouts_a}, "
        f"total_ge3_unexpanded: {sum(r['mode_a_ge3_unexpanded'] for r in shuf_results)}"
    )
    if non_abst_en:
        print(
            f"  Shuffles Mode A top1 EN match (non-abstained): min={min(non_abst_en)}/13, "
            f"max={max(non_abst_en)}/13, mean={sum(non_abst_en)/len(non_abst_en):.2f}/13"
        )
        print(
            f"  Shuffles Mode A top1 score_unk73: min={min(non_abst_sc):.4f}, max={max(non_abst_sc):.4f}"
        )
    print(
        f"  Shuffles Mode B (separate 24-crib): joint24_slot_total={sum(r['mode_b_joint24_slot'] for r in shuf_results)}, "
        f"fulltext_24_survivors_total={sum(r['mode_b_fulltext_surv'] for r in shuf_results)}, "
        f"ge4_unexpanded_total={sum(r['mode_b_ge4_unexpanded'] for r in shuf_results)}, "
        f"timeouts_B={shuf_timeouts_b}"
    )

    # =========================================================================
    # STAGE 3: Real K4 Evaluation (Save Mode A predictions BEFORE scoring EASTNORTHEAST)
    # =========================================================================
    print("\n=== Stage 3: Real K4 Evaluation across 6 panel routes ===")
    k4_a = run_mode_a_multi_route(K4_CIPHERTEXT, target_routes)
    k4_a_cands: list[RouteCandidate] = k4_a["candidates"]
    k4_abstained = len(k4_a_cands) == 0

    # SAVE BERLINCLOCK-selected top-1 & top-50 predictions BEFORE comparing to EASTNORTHEAST
    pred_file = out_dir / "k4_berlinclock_predictions.json"
    pred_doc = {
        "note": "Saved strictly BEFORE comparing pred_eastnortheast against EASTNORTHEAST.",
        "abstained": k4_abstained,
        "top1_pred_eastnortheast": k4_a_cands[0].pred_eastnortheast if k4_a_cands else None,
        "top1_candidate": asdict(k4_a_cands[0]) if k4_a_cands else None,
        "stats": k4_a["stats"],
        "top50_candidates": [asdict(c) for c in k4_a_cands[:50]],
    }
    pred_file.write_text(json.dumps(pred_doc, indent=2), encoding="utf-8")
    print(f"  Saved pre-scoring K4 predictions to {pred_file}")

    # NOW compare saved top-1 prediction against EASTNORTHEAST
    if not k4_abstained:
        top1 = k4_a_cands[0]
        k4_top1_en = score_eastnortheast(top1.pred_eastnortheast)
        k4_max_en = max(score_eastnortheast(c.pred_eastnortheast) for c in k4_a_cands)
        shuf_ge_k4 = sum(
            1
            for r in shuf_results
            if (not r["abstained"]) and r["mode_a_top1_en_match"] >= k4_top1_en
        )
        print(
            f"  K4 Mode A: {len(k4_a_cands)} candidates (bc_slot_consistent={k4_a['stats']['bc_slot_consistent']}, "
            f"ge3_unexpanded={k4_a['stats']['bc_free_ge3_unexpanded']}, timed_out={k4_a['stats']['timed_out']})"
        )
        print(
            f"  K4 Mode A Top-1: route={top1.route_name}, {top1.alpha}/{top1.mode}/p={top1.p}/{top1.rule}/"
            f"T={top1.trigger}/s0={top1.s0}, key={top1.key_str}, score_unk73={top1.score_unk73:.4f}, ioc={top1.ioc_unk73:.4f}"
        )
        print(
            f"  K4 Mode A Top-1 held-out EASTNORTHEAST: {top1.pred_eastnortheast} -> {k4_top1_en}/13 "
            f"(shuffles >= {k4_top1_en}/13: {shuf_ge_k4}/100; shuffle abstentions: {shuf_abstentions}/100)"
        )
        print(f"  K4 Mode A max EN across all {len(k4_a_cands)} candidates: {k4_max_en}/13")
        for rank, c in enumerate(k4_a_cands[:10], start=1):
            em = score_eastnortheast(c.pred_eastnortheast)
            print(
                f"    #{rank}: sc={c.score_unk73:.4f} ioc={c.ioc_unk73:.4f} EN={em}/13 "
                f"{c.route_name} {c.alpha}/{c.mode}/p={c.p}/{c.rule}/T={c.trigger}/s0={c.s0} "
                f"key={c.key_str} pred_EN={c.pred_eastnortheast}"
            )
    else:
        k4_top1_en = None
        k4_max_en = None
        shuf_ge_k4 = 100 - shuf_abstentions  # all non-abstained shuffles beat abstention
        print(
            f"  K4 Mode A: ABSTAINED (0 candidates; bc_slot_consistent={k4_a['stats']['bc_slot_consistent']}, "
            f"ge3_unexpanded={k4_a['stats']['bc_free_ge3_unexpanded']}, timed_out={k4_a['stats']['timed_out']})"
        )
        print(
            f"  Shuffles non-abstained: {100 - shuf_abstentions}/100, shuffle abstentions: {shuf_abstentions}/100"
        )

    # Separate Mode B (24-char joint consistency) on K4
    k4_b = run_mode_b_multi_route(K4_CIPHERTEXT, target_routes)
    print(f"\n  K4 Mode B (separate 24-crib check) stats: {k4_b['stats']}")
    if k4_b["survivors"]:
        print(f"  K4 Mode B exact 24-crib survivors: {len(k4_b['survivors'])}")
        for s in k4_b["survivors"][:10]:
            print(
                f"    sc={s['score_unk73']:.4f} ioc={s['ioc_unk73']:.4f} {s['route_name']} "
                f"{s['alpha']}/{s['mode']}/p={s['p']}/{s['rule']}/T={s['trigger']}/s0={s['s0']} "
                f"key={s['key_str']} PT={s['plaintext']}"
            )

    elapsed = time.perf_counter() - t0
    full_out = {
        "elapsed_s": round(elapsed, 3),
        "gate_passed": True,
        "synthetic_gate_summary": {
            "n_pass_60": n_pass_60,
            "n_exact_73": n_exact_73,
            "n_en_13": n_en_13,
            "n_abstain": n_syn_abstain,
            "mean_unk_match_73": round(
                sum(r["mode_a_top1"]["unk_match_73"] for r in syn_results if r["mode_a_top1"])
                / max(1, 24 - n_syn_abstain),
                3,
            ),
        },
        "synthetic_24": syn_results,
        "shuffles_100_summary": {
            "total": 100,
            "abstentions": shuf_abstentions,
            "non_abstained": 100 - shuf_abstentions,
            "timeouts_mode_a": shuf_timeouts_a,
            "timeouts_mode_b": shuf_timeouts_b,
            "total_mode_a_ge3_unexpanded": sum(r["mode_a_ge3_unexpanded"] for r in shuf_results),
            "total_mode_b_joint24_slot": sum(r["mode_b_joint24_slot"] for r in shuf_results),
            "total_mode_b_fulltext_surv": sum(r["mode_b_fulltext_surv"] for r in shuf_results),
            "total_mode_b_ge4_unexpanded": sum(r["mode_b_ge4_unexpanded"] for r in shuf_results),
            "en_match_histogram": {
                str(k): sum(1 for r in shuf_results if r["mode_a_top1_en_match"] == k)
                for k in range(14)
                if any(r["mode_a_top1_en_match"] == k for r in shuf_results)
            },
            "shuffles_ge_k4_top1_en": shuf_ge_k4,
        },
        "shuffles_100": shuf_results,
        "k4_mode_a": {
            "abstained": k4_abstained,
            "top1_en_match_13": k4_top1_en,
            "max_en_match_13": k4_max_en,
            "shuffles_ge_k4_en_out_of_100": shuf_ge_k4,
            "stats": k4_a["stats"],
            "top20": [
                {**asdict(c), "en_match_13": score_eastnortheast(c.pred_eastnortheast)}
                for c in k4_a_cands[:20]
            ],
        },
        "k4_mode_b": k4_b,
    }
    res_path = out_dir / "pt_step_panel_routes_results.json"
    res_path.write_text(json.dumps(full_out, indent=2), encoding="utf-8")
    print(f"\nDone in {elapsed:.2f}s. Saved results to {res_path}")


if __name__ == "__main__":
    main()
