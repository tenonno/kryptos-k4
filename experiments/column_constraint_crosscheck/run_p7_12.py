"""
Resumable 2-thread orchestrator for remaining (10, 11) invert=True P=7..12 K4 closure.
Runs P=7, 8, 9, 10, 11, 12 sequentially via fast_inv1_p7_12.exe (<= 2 threads),
writing resumable 90-shard JSONL checkpoints to p7_12_checkpoints/p{P}.jsonl,
with a strict global wall-clock guard (3300s = 55 min) so P=7..11 can complete 90/90
and P=12 makes forward resumable progress within the 75-min task window.
Any witness found is immediately verified via independent 97-letter re-encryption and
24-crib projection. Never treats <90/90 shards as UNSAT.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR.parents[1]))

from k4.data import K4_CIPHERTEXT  # noqa: E402
from run_crosscheck import (  # noqa: E402
    ALPHABETS,
    STD_ALPHABET,
    build_double_col_route,
    decrypt_ref,
    encrypt_ref,
    verify_witness_independently,
)

FAST_EXE = BASE_DIR / "fast_inv1_p7_12.exe"
CKPT_DIR = BASE_DIR / "p7_12_checkpoints"
CRIB_POS = list(range(21, 34)) + list(range(63, 74))
K4_CRIB_PT = "EASTNORTHEASTBERLINCLOCK"
STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}

GLOBAL_BUDGET_SEC = 3300.0  # 55 min guard (leaves buffer inside 75 min task window)
THREADS = 2


def setting_meta(idx: int, period: int) -> dict:
    use_kry = bool((idx >> 2) & 1)
    mode = (idx >> 1) & 1
    sub_on_ct = bool(idx & 1)
    return {
        "idx": idx,
        "w1": 10,
        "w2": 11,
        "invert": True,
        "alphabet": "KRYPTOS" if use_kry else "STD",
        "mode": mode,
        "mode_name": "Vig" if mode == 0 else "Beau",
        "sub_on_ct": sub_on_ct,
        "period": period,
    }


def summarize_period_ckpt(period: int, ckpt_path: Path) -> dict:
    shards = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            shards[obj["shard"]] = obj

    n_shards = len(shards)
    complete = (n_shards == 90)
    settings_summary = []

    for idx in range(8):
        meta = setting_meta(idx, period)
        tot_nodes = sum(s["nodes"][idx] for s in shards.values())
        tot_pruned0 = sum(s["pruned0"][idx] for s in shards.values())
        wits = [s["witnesses"][idx] for s in shards.values() if s["witnesses"][idx] is not None]
        if wits:
            w = wits[0]
            alph = ALPHABETS[meta["alphabet"]]
            ver = verify_witness_independently(
                K4_CIPHERTEXT, CRIB_POS, K4_CRIB_PT,
                10, 11, alph, meta["mode"], meta["sub_on_ct"], True, w
            )
            key_str = "".join(alph[v] for v in w["key_nums"])
            f_rec = build_double_col_route(97, 10, 11, w["order_a"], w["order_b"], True)
            pt_rec = decrypt_ref(K4_CIPHERTEXT, f_rec, alph, meta["mode"], key_str, meta["sub_on_ct"])
            ct_reenc = encrypt_ref(pt_rec, f_rec, alph, meta["mode"], key_str, meta["sub_on_ct"])
            w_rec = {
                **w,
                "key_str": key_str,
                "crib_24_verified": ver,
                "reenc_97_exact": (ct_reenc == K4_CIPHERTEXT),
            }
            status = "SAT"
        elif complete:
            w_rec = None
            status = "UNSAT"
        else:
            w_rec = None
            status = "UNKNOWN"

        settings_summary.append({
            **meta,
            "status": status,
            "shards_completed": n_shards,
            "total_shards": 90,
            "nodes": tot_nodes,
            "pruned_zero_node": tot_pruned0,
            "witness": w_rec,
        })

    return {
        "period": period,
        "shards_completed": n_shards,
        "total_shards": 90,
        "complete": complete,
        "settings": settings_summary,
    }


def main():
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ct_csv = ",".join(str(STD_IDX[ch]) for ch in K4_CIPHERTEXT)
    pt_csv = ",".join(str(STD_IDX[ch]) for ch in K4_CRIB_PT)

    t_global = time.time()
    period_summaries = []

    print(f"=== (10,11) invert=True P=7..12 K4 RUN (threads={THREADS}, budget={GLOBAL_BUDGET_SEC:.0f}s) ===", flush=True)
    for p in range(7, 13):
        elapsed = time.time() - t_global
        rem = GLOBAL_BUDGET_SEC - elapsed
        ckpt_path = CKPT_DIR / f"p{p}.jsonl"
        if rem < 15.0:
            print(f"  P={p:2d}: global budget exhausted ({elapsed:.1f}s), summarizing existing shards only.", flush=True)
            period_summaries.append(summarize_period_ckpt(p, ckpt_path))
            continue

        t_p = time.time()
        cmd = [
            str(FAST_EXE), "run",
            str(p), str(THREADS), f"{rem:.1f}", str(ckpt_path), ct_csv, pt_csv, "0"
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        run_info = json.loads(res.stdout.strip())
        ps = summarize_period_ckpt(p, ckpt_path)
        ps["run_elapsed_sec"] = round(time.time() - t_p, 2)
        ps["timed_out"] = run_info["timed_out"]
        period_summaries.append(ps)

        sat_c = sum(1 for x in ps["settings"] if x["status"] == "SAT")
        unsat_c = sum(1 for x in ps["settings"] if x["status"] == "UNSAT")
        unk_c = sum(1 for x in ps["settings"] if x["status"] == "UNKNOWN")
        tot_nodes = sum(x["nodes"] for x in ps["settings"])
        print(
            f"  P={p:2d}: shards={ps['shards_completed']:2d}/90 | SAT={sat_c} UNSAT={unsat_c} UNKNOWN={unk_c} | "
            f"nodes={tot_nodes:12d} | dt={ps['run_elapsed_sec']:6.1f}s (total={time.time()-t_global:6.1f}s)",
            flush=True,
        )

    out_path = BASE_DIR / "p7_12_results.json"
    payload = {
        "meta": {
            "threads": THREADS,
            "global_budget_sec": GLOBAL_BUDGET_SEC,
            "total_elapsed_sec": round(time.time() - t_global, 2),
        },
        "periods": period_summaries,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved P=7..12 summary to {out_path}", flush=True)


if __name__ == "__main__":
    main()
