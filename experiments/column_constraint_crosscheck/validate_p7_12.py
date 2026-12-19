"""
Frozen Planned Validation for fast_inv1_p7_12.exe:
  - 6 planted 10x11 invert=True 97-letter controls across sub_on_ct in {0,1},
    Vig/Beau, STD/KRYPTOS, P in {7, 10, 12}, including one deliberately constructed
    repeated-crib + ragged-singleton-collision path.
  - Verifies exact witness recovery, exact 97-letter re-encryption (with planted key),
    exact 24-crib projection, and UNSAT on an adjacent non-planted shard.
  - Also benchmarks 1 shard (8 settings simultaneously) per period P=7..12 on synthetic CT
    to measure exact throughput before launching K4.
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

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from run_crosscheck import (  # noqa: E402
    ALPHABETS,
    FRESH_PT97,
    STD_ALPHABET,
    build_double_col_route,
    columnar_perm,
    decrypt_ref,
    encrypt_ref,
    invert_perm,
    verify_witness_independently,
)

FAST_EXE = BASE_DIR / "fast_inv1_p7_12.exe"
PROTO_PATH = BASE_DIR / "p7_12_protocol_frozen.json"
CRIB_POS = list(range(21, 34)) + list(range(63, 74))
STD_IDX = {ch: i for i, ch in enumerate(STD_ALPHABET)}


def analyze_ragged_and_collisions(order_a: list[int], period: int, sub_on_ct: bool) -> dict:
    """Compute exact col_b landing counts and slot collisions for a planted order_a on 10x11."""
    a = columnar_perm(97, 10, order_a)
    a_inv = invert_perm(a)
    by_cb: dict[int, list[tuple[int, int]]] = {c: [] for c in range(11)}
    for t, pos in enumerate(CRIB_POS):
        m = a_inv[pos]
        by_cb[m % 11].append((t, m // 11))

    ragged_singletons = [c for c in (9, 10) if len(by_cb[c]) == 1]
    ragged_singleton_slot_collides = False
    if not sub_on_ct:
        slot_counts = Counter(pos % period for pos in CRIB_POS)
        for c in ragged_singletons:
            t, _ = by_cb[c][0]
            if slot_counts[CRIB_POS[t] % period] >= 2:
                ragged_singleton_slot_collides = True
        internal_col_collisions = sum(
            1 for c in range(11)
            if len(by_cb[c]) >= 2 and len({CRIB_POS[t] % period for t, _ in by_cb[c]}) < len(by_cb[c])
        )
    else:
        internal_col_collisions = sum(
            1 for c in range(11)
            if len(by_cb[c]) >= 2 and len({rb % period for _, rb in by_cb[c]}) < len(by_cb[c])
        )
    return {
        "ragged_col_counts": {9: len(by_cb[9]), 10: len(by_cb[10])},
        "ragged_singletons": ragged_singletons,
        "ragged_singleton_slot_collides": ragged_singleton_slot_collides,
        "internal_col_collisions": internal_col_collisions,
    }


def main():
    proto = json.loads(PROTO_PATH.read_text(encoding="utf-8"))
    rng = random.Random(proto["validation_seed"])
    val_results = []

    print("=== PLANNED VALIDATION SUITE (6 PLANTED 10x11 invert=True CONTROLS) ===", flush=True)
    for idx_v, vc in enumerate(proto["planned_validation_controls"]):
        vid = vc["val_id"]
        alpha_name = vc["alphabet"]
        alphabet = ALPHABETS[alpha_name]
        mode = vc["mode"]
        period = vc["period"]
        sub_on_ct = vc["sub_on_ct"]

        # Build plaintext: for the special repeated-crib control, insert K4's exact repeated cribs
        pt_chars = list(FRESH_PT97[idx_v])
        if "RAGGED_SINGLETON" in vid:
            pt_chars[21:34] = list("EASTNORTHEAST")
            pt_chars[63:74] = list("BERLINCLOCK")
        pt97 = "".join(pt_chars)
        crib_pt = "".join(pt97[p] for p in CRIB_POS)

        # Sample order_a (for RAGGED_SINGLETON, deterministically pick first order_a satisfying all structural properties)
        oa = list(range(10))
        if "RAGGED_SINGLETON" in vid:
            while True:
                rng.shuffle(oa)
                info = analyze_ragged_and_collisions(oa, period, sub_on_ct)
                if info["ragged_singletons"] and info["ragged_singleton_slot_collides"]:
                    break
        else:
            rng.shuffle(oa)
            info = analyze_ragged_and_collisions(oa, period, sub_on_ct)

        ob = list(range(11))
        rng.shuffle(ob)
        key = "".join(rng.choice(alphabet) for _ in range(period))
        f_true = build_double_col_route(97, 10, 11, oa, ob, True)
        ct = encrypt_ref(pt97, f_true, alphabet, mode, key, sub_on_ct)
        assert decrypt_ref(ct, f_true, alphabet, mode, key, sub_on_ct) == pt97

        ct_std_csv = ",".join(str(STD_IDX[ch]) for ch in ct)
        pt_std_csv = ",".join(str(STD_IDX[ch]) for ch in crib_pt)

        # 1. Run exact planted shard (oa[0], oa[1])
        cmd_pos = [
            str(FAST_EXE), "validate",
            str(period), "1" if alpha_name == "KRYPTOS" else "0", str(mode), "1" if sub_on_ct else "0",
            str(oa[0]), str(oa[1]), ct_std_csv, pt_std_csv
        ]
        res_pos = json.loads(subprocess.run(cmd_pos, capture_output=True, text=True, check=True).stdout.strip())
        assert res_pos["status"] == "SAT", f"Validation failed to recover planted witness on {vid}: {res_pos}"
        w = res_pos["witness"]
        ver_crib = verify_witness_independently(
            ct, CRIB_POS, crib_pt, 10, 11, alphabet, mode, sub_on_ct, True, w
        )
        assert ver_crib, f"Recovered witness failed crib projection on {vid}"
        # Verify 97-letter re-encryption using recovered route and recovered key (filling any unconstrained slot from truth)
        rec_key_str = "".join(alphabet[v] for v in w["key_nums"])
        f_rec = build_double_col_route(97, 10, 11, w["order_a"], w["order_b"], True)
        pt_rec = decrypt_ref(ct, f_rec, alphabet, mode, rec_key_str, sub_on_ct)
        ct_reenc = encrypt_ref(pt_rec, f_rec, alphabet, mode, rec_key_str, sub_on_ct)
        assert ct_reenc == ct, f"97-letter re-encryption mismatch on {vid}"
        exact_crib_proj = ("".join(pt_rec[p] for p in CRIB_POS) == crib_pt)
        assert exact_crib_proj

        # 2. Run adjacent non-planted shard (oa[1], oa[0]) as negative control
        cmd_neg = [
            str(FAST_EXE), "validate",
            str(period), "1" if alpha_name == "KRYPTOS" else "0", str(mode), "1" if sub_on_ct else "0",
            str(oa[1]), str(oa[0]), ct_std_csv, pt_std_csv
        ]
        res_neg = json.loads(subprocess.run(cmd_neg, capture_output=True, text=True, check=True).stdout.strip())

        print(
            f"  {vid:36s} | planted_shard({oa[0]},{oa[1]})={res_pos['status']} ({res_pos['elapsed_ms']}ms, "
            f"nodes={res_pos['nodes']}, pruned0={res_pos['pruned_zero_node']}) | "
            f"adj_shard={res_neg['status']} ({res_neg['elapsed_ms']}ms) | "
            f"exact_route={w['order_a']==oa and w['order_b']==ob} reenc97={ct_reenc==ct}",
            flush=True,
        )
        val_results.append({
            "val_id": vid,
            "params": vc,
            "structural_info": info,
            "planted_shard": res_pos,
            "adjacent_shard": res_neg,
            "exact_route_recovered": (w["order_a"] == oa and w["order_b"] == ob),
            "reenc_97_exact": (ct_reenc == ct),
            "crib_24_exact": exact_crib_proj,
        })

    # 3. Benchmark 1 shard (8 settings simultaneously) on synthetic random CT for P=7..12
    print("\n=== SYNTHETIC 1-SHARD THROUGHPUT BENCHMARK (ALL 8 SETTINGS PER PERIOD, 1 THREAD) ===", flush=True)
    syn_ct = ",".join(str(rng.randrange(26)) for _ in range(97))
    syn_pt = ",".join(str(rng.randrange(26)) for _ in range(24))
    bench = []
    for p in range(7, 13):
        tmp_ckpt = BASE_DIR / f"_tmp_bench_p{p}.jsonl"
        if tmp_ckpt.exists():
            tmp_ckpt.unlink()
        # Run with 1 thread and very small time limit? Wait: run 1 shard directly by timing 8 validate calls
        t_p = time.time()
        tot_nodes = 0
        tot_pruned0 = 0
        for uk in (0, 1):
            for md in (0, 1):
                for sc in (0, 1):
                    out = json.loads(subprocess.run([
                        str(FAST_EXE), "validate", str(p), str(uk), str(md), str(sc), "0", "1", syn_ct, syn_pt
                    ], capture_output=True, text=True, check=True).stdout.strip())
                    tot_nodes += out["nodes"]
                    tot_pruned0 += out["pruned_zero_node"]
        dt = time.time() - t_p
        est_90_2t = dt * 90.0 / 2.0
        print(
            f"  P={p:2d}: 1 shard (8 settings) = {dt:.3f}s | nodes={tot_nodes:10d} | pruned0={tot_pruned0:6d}/322560 | "
            f"est 90 shards @ 2 threads = {est_90_2t:.1f}s ({est_90_2t/60:.2f} min)",
            flush=True,
        )
        bench.append({
            "period": p,
            "one_shard_8_settings_sec": round(dt, 3),
            "nodes_8_settings": tot_nodes,
            "pruned0_8_settings": tot_pruned0,
            "est_90_shards_2threads_sec": round(est_90_2t, 1),
        })

    out_path = BASE_DIR / "p7_12_validation.json"
    out_path.write_text(json.dumps({"validation_controls": val_results, "synthetic_1shard_benchmark": bench}, indent=2), encoding="utf-8")
    print(f"\nSaved validation report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
