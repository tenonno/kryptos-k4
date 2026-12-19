"""Frontier AMSCO (w=12..16, p=2..16) analysis, independent 97-char verification,
disjoint 14-book quadgram scoring, matched null calibration, and blind positive controls.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4 import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET, index_of_coincidence
from experiments.amsco_exact_recovery.verify_solver import (
    amsco_enc_perm,
    build_planted_english_pt,
    decrypt_amsco_periodic,
    encrypt_amsco_periodic,
)

FRONTIER_DIR = ROOT / "experiments/amsco_exact_recovery/frontier"
SOLVER_BIN = FRONTIER_DIR / "solver_rs/target/release/amsco_frontier_solver.exe"
CORPUS_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"
HELD_OUT_BOOKS = {"pg120.alpha", "pg36.alpha"}

N = 97
NON_CRIB_SEGMENTS = [(0, 21), (34, 63), (74, 97)]  # 21 + 29 + 23 = 73 chars


def build_disjoint_quadgram_table() -> np.ndarray:
    """Build 26^4 log10-prob table strictly from the 14 training books (excluding pg120, pg36)."""
    counts = np.zeros(26 ** 4, dtype=np.float64)
    books_used = 0
    for p in sorted(CORPUS_DIR.glob("*.alpha")):
        if p.name in HELD_OUT_BOOKS:
            continue
        raw = p.read_bytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        arr = arr[(arr >= 65) & (arr <= 90)] - 65
        if len(arr) < 4:
            continue
        idx = (
            arr[:-3].astype(np.int32) * (26 ** 3)
            + arr[1:-2].astype(np.int32) * (26 ** 2)
            + arr[2:-1].astype(np.int32) * 26
            + arr[3:].astype(np.int32)
        )
        np.add.at(counts, idx, 1.0)
        books_used += 1
    assert books_used == 14, f"Expected 14 disjoint training books, got {books_used}"
    total = counts.sum() + 0.01 * (26 ** 4)
    logp = np.log10((counts + 0.01) / total).astype(np.float32)
    return logp


def score_non_crib_quadgrams(pt: str, qtable: np.ndarray) -> dict:
    """Score strictly on the 3 non-crib segments (0..20, 34..62, 74..96) without crossing cribs."""
    total_lp = 0.0
    total_q = 0
    seg_scores = {}
    non_crib_chars = []
    for label, (a, b) in zip(("pre_ENE_0_20", "mid_ENE_BC_34_62", "post_BC_74_96"), NON_CRIB_SEGMENTS):
        seg = pt[a:b]
        non_crib_chars.append(seg)
        vals = [ord(ch) - 65 for ch in seg]
        s_lp = 0.0
        n_q = max(0, len(vals) - 3)
        for i in range(n_q):
            idx = ((vals[i] * 26 + vals[i + 1]) * 26 + vals[i + 2]) * 26 + vals[i + 3]
            s_lp += float(qtable[idx])
        total_lp += s_lp
        total_q += n_q
        seg_scores[label] = round(s_lp / n_q, 4) if n_q > 0 else None
    nc_str = "".join(non_crib_chars)
    return {
        "non_crib_q_per_char": round(total_lp / total_q, 4),
        "non_crib_ioc": round(index_of_coincidence(nc_str), 4),
        "segments": seg_scores,
        "hidden_text_segments": [pt[a:b] for a, b in NON_CRIB_SEGMENTS],
    }


def verify_and_analyze_survivor(ct: str, rec: dict, sol: dict, qtable: np.ndarray) -> dict:
    w = rec["w"]
    s = rec["start_size"]
    is_chk = rec["grid_mode"] == "chk"
    direction = rec["dir"]
    order = rec["order"]
    alpha = rec["alphabet"]
    sub_mode = rec["sub_mode"]
    p = rec["period"]
    perm = sol["perm"]
    key_res = sol["key_res"]

    forced_slots = [i for i, v in enumerate(key_res) if v is not None]
    unknown_slots = [i for i, v in enumerate(key_res) if v is None]

    # Fill unknown slots with 0 for canonical check; also report exact forced vs unknown mask
    canon_key = [0 if v is None else int(v) for v in key_res]
    pt = decrypt_amsco_periodic(ct, perm, s, is_chk, direction, order, alpha, sub_mode, canon_key)

    # Independent crib verification
    crib_ok = all(pt[pos] == ch for pos, ch in CRIB_CHARS.items())
    # Independent 97-char re-encryption verification
    re_ct = encrypt_amsco_periodic(
        pt, perm, s, is_chk, direction, order, alpha,
        "Vig" if sub_mode == "Vig/VarBeau" else "Beau",
        canon_key,
    )
    regen_ok = re_ct == ct
    assert crib_ok and regen_ok, f"Independent verification failed for {rec}"

    # Determine which of the 73 non-crib plaintext positions are forced vs affected by unknown key slots
    enc = amsco_enc_perm(perm, s, is_chk, N)
    if direction == "fwd":
        inv_enc = [0] * N
        for j, i in enumerate(enc):
            inv_enc[i] = j
        pt_to_ct = inv_enc
    else:
        pt_to_ct = enc

    forced_non_crib_count = 0
    for pos in range(N):
        if pos in CRIB_CHARS:
            continue
        res = (pos % p) if order == "Sub->Trans" else (pt_to_ct[pos] % p)
        if key_res[res] is not None:
            forced_non_crib_count += 1

    # If there are <= 2 unknown key slots, optimize them for non-crib LM score (upper bound!)
    best_pt = pt
    best_lm = score_non_crib_quadgrams(pt, qtable)
    if 1 <= len(unknown_slots) <= 2:
        import itertools
        for vals in itertools.product(range(26), repeat=len(unknown_slots)):
            k_try = list(canon_key)
            for sl, val in zip(unknown_slots, vals):
                k_try[sl] = val
            pt_try = decrypt_amsco_periodic(ct, perm, s, is_chk, direction, order, alpha, sub_mode, k_try)
            lm_try = score_non_crib_quadgrams(pt_try, qtable)
            if lm_try["non_crib_q_per_char"] > best_lm["non_crib_q_per_char"]:
                best_lm = lm_try
                best_pt = pt_try

    return {
        "tuple": {
            "w": w, "start_size": s, "grid_mode": rec["grid_mode"], "dir": direction,
            "order": order, "alphabet": alpha, "sub_mode": sub_mode, "period": p,
        },
        "fit_label": "joint-fit (route selected using both ENE and BC cribs)",
        "perm": perm,
        "key_res": key_res,
        "forced_key_slots": len(forced_slots),
        "unknown_key_slots": len(unknown_slots),
        "forced_non_crib_chars": forced_non_crib_count,
        "crib_24_verified": crib_ok,
        "ct_97_regen_verified": regen_ok,
        "nodes_to_first_sat": rec["nodes"],
        "elapsed_ms": rec["elapsed_ms"],
        "lm_canon": score_non_crib_quadgrams(pt, qtable),
        "lm_best_unknown_fill": best_lm,
        "best_pt_preview": best_pt,
    }


def run_frontier_solver(
    ct: str,
    widths: list[int],
    periods: list[int],
    max_nodes: int,
    max_ms: int,
    stop_on_first_sat: bool = True,
) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd = [
            str(SOLVER_BIN),
            "--ct", ct,
            "--widths", ",".join(str(w) for w in widths),
            "--periods", ",".join(str(p) for p in periods),
            "--threads", "2",
            "--max-nodes", str(max_nodes),
            "--max-ms", str(max_ms),
            "--max-store-sols", "5",
            "--out", str(tmp_path),
        ]
        if stop_on_first_sat:
            cmd.append("--stop-on-first-sat")
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(tmp_path.read_text(encoding="utf-8"))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def main() -> None:
    qtable = build_disjoint_quadgram_table()
    print("Built disjoint 14-book quadgram table.")

    # 1. Load all K4 frontier result files present
    k4_files = sorted(FRONTIER_DIR.glob("k4_w*_p2_16.json"))
    by_width = {}
    all_k4_survivors = []

    for f in k4_files:
        data = json.loads(f.read_text(encoding="utf-8"))
        res = data["results"]
        w = res[0]["w"]
        sat_recs = [r for r in res if r["status"] in ("SAT", "SAT_FIRST")]
        unsat_recs = [r for r in res if r["status"] == "UNSAT"]
        unk_recs = [r for r in res if r["status"] == "UNKNOWN"]

        by_p = {}
        for p in range(2, 17):
            sub = [r for r in res if r["period"] == p]
            by_p[str(p)] = {
                "sat": sum(1 for r in sub if r["status"] in ("SAT", "SAT_FIRST")),
                "unsat": sum(1 for r in sub if r["status"] == "UNSAT"),
                "unknown": sum(1 for r in sub if r["status"] == "UNKNOWN"),
                "unk_fwd": sum(1 for r in sub if r["status"] == "UNKNOWN" and r["dir"] == "fwd"),
                "unk_inv": sum(1 for r in sub if r["status"] == "UNKNOWN" and r["dir"] == "inv"),
            }

        by_width[str(w)] = {
            "w": w,
            "file": f.name,
            "protocol": {
                "max_nodes": data["summary"]["max_nodes"],
                "max_ms": data["summary"]["max_ms"],
                "stop_on_first_sat": data["summary"]["stop_on_first_sat"],
                "threads": data["summary"]["threads"],
            },
            "total_tuples": len(res),
            "sat": len(sat_recs),
            "unsat": len(unsat_recs),
            "unknown": len(unk_recs),
            "elapsed_sec": data["summary"]["elapsed_sec"],
            "total_nodes": data["summary"]["total_nodes"],
            "by_period": by_p,
        }
        print(
            f"[K4 w={w}] tuples={len(res)} SAT={len(sat_recs)} UNSAT={len(unsat_recs)} "
            f"UNKNOWN={len(unk_recs)} elapsed={data['summary']['elapsed_sec']}s"
        )
        for r in sat_recs:
            for sol in r["solutions"]:
                all_k4_survivors.append(verify_and_analyze_survivor(K4_CIPHERTEXT, r, sol, qtable))

    # Sort K4 survivors by best non-crib quadgram score descending
    all_k4_survivors.sort(key=lambda x: x["lm_best_unknown_fill"]["non_crib_q_per_char"], reverse=True)
    print(f"Total verified K4 frontier survivors: {len(all_k4_survivors)}")
    for s in all_k4_survivors[:10]:
        print(
            f"  SURVIVOR: {s['tuple']} forced_slots={s['forced_key_slots']}/{s['tuple']['period']} "
            f"nc_q={s['lm_best_unknown_fill']['non_crib_q_per_char']} "
            f"ioc={s['lm_best_unknown_fill']['non_crib_ioc']} "
            f"nodes={s['nodes_to_first_sat']}"
        )

    # 2. Blind positive controls at achieved widths (w = 12, 13, 14, 15) under IDENTICAL stopping protocol
    achieved_widths = sorted(int(k) for k in by_width.keys())
    pos_specs = [
        ("pos_w12_fwd_ST_STD_Vig_p12", 20000, 12, [7, 2, 11, 4, 0, 9, 1, 10, 5, 3, 8, 6], 1, True, "fwd", "Sub->Trans", "STD", "Vig", [4, 19, 2, 11, 25, 7, 14, 0, 18, 9, 6, 21], 50000000, 2000),
        ("pos_w13_fwd_TS_KRY_Beau_p13", 21000, 13, [8, 3, 12, 5, 0, 10, 1, 11, 6, 2, 9, 4, 7], 2, True, "fwd", "Trans->Sub", "KRYPTOS", "Beau", [11, 3, 20, 6, 15, 1, 24, 9, 13, 4, 18, 7, 22], 50000000, 2000),
        ("pos_w14_fwd_ST_STD_Vig_p14", 22000, 14, [9, 4, 13, 6, 0, 11, 1, 12, 7, 2, 10, 3, 8, 5], 1, False, "fwd", "Sub->Trans", "STD", "Vig", [5, 17, 2, 23, 8, 14, 0, 19, 11, 3, 21, 7, 15, 6], 25000000, 1000),
        ("pos_w15_fwd_TS_KRY_Beau_p14", 23000, 15, [10, 4, 14, 6, 0, 12, 1, 13, 7, 2, 11, 3, 9, 5, 8], 1, True, "fwd", "Trans->Sub", "KRYPTOS", "Beau", [12, 5, 19, 8, 24, 1, 16, 3, 21, 9, 14, 2, 18, 7], 25000000, 1000),
        ("pos_w16_fwd_ST_STD_Vig_p12", 24000, 16, [11, 4, 15, 6, 0, 13, 1, 14, 7, 2, 12, 3, 9, 5, 10, 8], 1, True, "fwd", "Sub->Trans", "STD", "Vig", [7, 14, 2, 21, 9, 3, 18, 11, 0, 24, 5, 16], 25000000, 1000),
    ]
    blind_positives = []
    for name, off, w, perm, s, is_chk, direction, order, alpha, sub_fam, key, mn, mm in pos_specs:
        if w not in achieved_widths:
            continue
        pt = build_planted_english_pt(off)
        ct = encrypt_amsco_periodic(pt, perm, s, is_chk, direction, order, alpha, sub_fam, key)
        p = len(key)
        expected_sub_mode = "Vig/VarBeau" if sub_fam in ("Vig", "VarBeau") else "Beau"
        res = run_frontier_solver(ct, [w], [p], max_nodes=mn, max_ms=mm, stop_on_first_sat=True)
        matched = [
            r for r in res["results"]
            if r["w"] == w and r["start_size"] == s and r["grid_mode"] == ("chk" if is_chk else "seq")
            and r["dir"] == direction and r["order"] == order and r["alphabet"] == alpha
            and r["sub_mode"] == expected_sub_mode and r["period"] == p
        ]
        assert len(matched) == 1
        r = matched[0]
        rec_out = {
            "case": name, "w": w, "period": p, "status": r["status"], "cap_reason": r["cap_reason"],
            "nodes": r["nodes"], "elapsed_ms": r["elapsed_ms"],
            "true_english_non_crib_lm": score_non_crib_quadgrams(pt, qtable),
        }
        if r["solutions"]:
            an = verify_and_analyze_survivor(ct, r, r["solutions"][0], qtable)
            rec_out["recovered_exact_perm"] = (r["solutions"][0]["perm"] == perm)
            rec_out["recovered_lm"] = an["lm_best_unknown_fill"]
            rec_out["ct_97_regen_verified"] = an["ct_97_regen_verified"]
        else:
            rec_out["recovered_exact_perm"] = False
        blind_positives.append(rec_out)
        print(
            f"[BLIND POS] {name}: status={r['status']} exact_perm={rec_out['recovered_exact_perm']} "
            f"nodes={r['nodes']} ms={r['elapsed_ms']:.1f} "
            f"true_nc_q={rec_out['true_english_non_crib_lm']['non_crib_q_per_char']}"
        )

    # 3. Matched null calibration (5 K4-frequency-matched shuffles, identical stopping protocol)
    # Calibrate on the slice where K4 had SAT survivors, or highest achieved width p=15,16
    if all_k4_survivors:
        cal_widths = sorted({s["tuple"]["w"] for s in all_k4_survivors})
        cal_periods = sorted({s["tuple"]["period"] for s in all_k4_survivors})
    else:
        cal_widths = [max(achieved_widths)]
        cal_periods = [15, 16]

    cal_w_ref = str(cal_widths[0])
    cal_mn = by_width[cal_w_ref]["protocol"]["max_nodes"]
    cal_mm = by_width[cal_w_ref]["protocol"]["max_ms"]

    null_cal = []
    for seed in (101, 102, 103, 104, 105):
        rng = random.Random(seed)
        chars = list(K4_CIPHERTEXT)
        rng.shuffle(chars)
        null_ct = "".join(chars)
        res = run_frontier_solver(null_ct, cal_widths, cal_periods, max_nodes=cal_mn, max_ms=cal_mm, stop_on_first_sat=True)
        sat_recs = [r for r in res["results"] if r["status"] in ("SAT", "SAT_FIRST")]
        unk_recs = [r for r in res["results"] if r["status"] == "UNKNOWN"]
        unsat_recs = [r for r in res["results"] if r["status"] == "UNSAT"]
        best_q = None
        best_ioc = None
        for r in sat_recs:
            for sol in r["solutions"]:
                an = verify_and_analyze_survivor(null_ct, r, sol, qtable)
                q = an["lm_best_unknown_fill"]["non_crib_q_per_char"]
                if best_q is None or q > best_q:
                    best_q = q
                    best_ioc = an["lm_best_unknown_fill"]["non_crib_ioc"]
        null_rec = {
            "seed": seed,
            "widths": cal_widths,
            "periods": cal_periods,
            "sat": len(sat_recs),
            "unsat": len(unsat_recs),
            "unknown": len(unk_recs),
            "best_non_crib_q_per_char": best_q,
            "best_non_crib_ioc": best_ioc,
            "elapsed_sec": res["summary"]["elapsed_sec"],
        }
        null_cal.append(null_rec)
        print(
            f"[NULL seed={seed}] w={cal_widths} p={cal_periods} SAT={len(sat_recs)} "
            f"UNSAT={len(unsat_recs)} UNK={len(unk_recs)} best_nc_q={best_q}"
        )

    out = {
        "k4_by_width": by_width,
        "k4_survivors": all_k4_survivors,
        "blind_positives": blind_positives,
        "null_calibration": {
            "widths": cal_widths,
            "periods": cal_periods,
            "max_nodes": cal_mn,
            "max_ms": cal_mm,
            "runs": null_cal,
        },
    }
    out_path = FRONTIER_DIR / "frontier_analysis.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved frontier analysis to {out_path}")


if __name__ == "__main__":
    main()
