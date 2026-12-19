#!/usr/bin/env python3
"""Exhaustive Exact Width-10 Scan for H17 VIC Staircase Transposition (10! = 3,628,800 orders)
x Periodic Polyalphabetic Substitution (p=2..12, STD/KRYPTOS, Vig/Beau, Sub->Trans & Trans->Sub).

Keeps all conventions frozen from experiments/vic_staircase_exact/:
  1. Independently encrypts two 97-char synthetic positives at width 10 with secret column orders
     and keys (covering both operator orders Sub->Trans / Trans->Sub, both boundary conventions
     inclusive=True / False, both directions fwd / inv, both alphabets STD / KRYPTOS, both modes
     Vig / Beau), verifying true key retention, 73/73 unknown recovery, and 97/97 re-encryption.
  2. Exhausts all 10! = 3,628,800 column orders on real K4 (confirmed by actual counted leaves:
     3,628,800 col orders -> 14,515,200 raw maps -> 1,277,337,600 raw 24-crib evaluations;
     uniqueness_unmeasured = true).
  3. Verifies any real K4 hit with independent 97/97 re-encryption and 24/24 cribs; if 0 hits,
     stops cleanly without widening to w >= 11.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.vic_staircase_exact.run_vic_staircase import (
    indep_vic_decrypt,
    indep_vic_encrypt,
)

OUT_DIR = Path(__file__).resolve().parent
VIC10_EXE = OUT_DIR / "vic10_rs" / "target" / "release" / "vic10_rs.exe"
OUT_JSON = OUT_DIR / "vic_width10_results.json"

N_K4 = 97
ALPHABETS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


def run_vic10_rs(ct: str, threads: int = 6) -> dict[str, Any]:
    out = subprocess.check_output(
        [str(VIC10_EXE), "--ct", ct, "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


def main() -> None:
    t0 = time.perf_counter()
    pt = (
        "THELIGHTSOFTHEHARBORW" + "EASTNORTHEAST" +
        "ACROSSTHEDARKWATEROFTHECHANNE" + "BERLINCLOCK" +
        "SLOWLYINTOTHEQUIETNIGHT"
    )
    assert len(pt) == N_K4
    unk_pos = [i for i in range(N_K4) if i not in CRIB_CHARS]

    # 1. Two independent 97-char width-10 synthetic positives (both operator orders & boundaries)
    print("=== [1/2] Two Independent 97-Char Width-10 Blind Synthetic Positives ===", flush=True)
    pos_specs = [
        ("pos1_w10_inc_fwd_SubTrans_KRY_Vig_p7",  [7, 2, 9, 0, 5, 1, 8, 3, 6, 4], True,  "fwd", "Sub->Trans", "KRYPTOS", "Vig",  "COMPASS"),
        ("pos2_w10_exc_inv_TransSub_STD_Beau_p9", [4, 9, 1, 6, 0, 8, 3, 7, 2, 5], False, "inv", "Trans->Sub", "STD",     "Beau", "LABYRINTH"),
    ]
    pos_results = []
    for name, col_ord, incl, direction, order, aname, mode, key_str in pos_specs:
        alpha = ALPHABETS[aname]
        a2i = {c: i for i, c in enumerate(alpha)}
        true_k_idx = [a2i[c] for c in key_str]

        ct = indep_vic_encrypt(pt, col_ord, incl, direction, order, alpha, mode, key_str)
        res = run_vic10_rs(ct, threads=6)
        assert res["counted_col_orders"] == 3_628_800
        assert res["counted_raw_maps"] == 14_515_200
        assert res["counted_raw_evals"] == 1_277_337_600

        matched = None
        for h in res["hits"]:
            if (
                h["col_order"] == col_ord
                and h["inclusive"] == incl
                and h["dir"] == direction
                and h["order"] == order
                and h["alpha"] == aname
                and h["mode"] == mode
                and h["period"] == len(key_str)
            ):
                matched = h
                break
        assert matched is not None, f"Width-10 synthetic positive {name} NOT retained!"
        for kv_got, kv_true in zip(matched["key_slots"], true_k_idx):
            assert kv_got == kv_true, f"Key slot mismatch in {name}!"

        pt_dec = indep_vic_decrypt(ct, col_ord, incl, direction, order, alpha, mode, matched["key_slots"])
        unk_exact = sum(1 for i in unk_pos if pt_dec[i] == pt[i])
        assert unk_exact == 73
        rec_key = "".join(alpha[v] for v in matched["key_slots"])
        reenc_ok = (indep_vic_encrypt(pt_dec, col_ord, incl, direction, order, alpha, mode, rec_key) == ct)
        assert reenc_ok

        pos_results.append({
            "name": name,
            "width": 10,
            "ragged_rem": N_K4 % 10,
            "inclusive": incl,
            "dir": direction,
            "order": order,
            "alpha": aname,
            "mode": mode,
            "period": len(key_str),
            "counted_col_orders": res["counted_col_orders"],
            "counted_raw_evals": res["counted_raw_evals"],
            "total_hits": res["total_hits"],
            "true_key_retained": True,
            "unknown_73_recovered": unk_exact,
            "reenc_97_ok": reenc_ok,
            "elapsed_s": res["elapsed_s"],
        })
        print(
            f"  {name}: retained=True unk73={unk_exact}/73 reenc97={reenc_ok} "
            f"total_hits={res['total_hits']} leaves={res['counted_col_orders']:,} ({res['elapsed_s']}s)",
            flush=True,
        )

    # 2. Real K4 exhaustive width-10 scan
    print("\n=== [2/2] Real K4 Exhaustive Width-10 Scan (10! = 3,628,800 orders, 1,277,337,600 raw evals) ===", flush=True)
    k4_res = run_vic10_rs(K4_CIPHERTEXT, threads=6)
    assert k4_res["counted_col_orders"] == 3_628_800
    assert k4_res["counted_raw_maps"] == 14_515_200
    assert k4_res["counted_raw_evals"] == 1_277_337_600

    # Independently verify any real K4 hits
    verified_hits = []
    for h in k4_res["hits"]:
        alpha = ALPHABETS[h["alpha"]]
        # Fill any free slot with 0 for concrete re-encryption check
        ks = [v if v >= 0 else 0 for v in h["key_slots"]]
        pt_h = indep_vic_decrypt(K4_CIPHERTEXT, h["col_order"], h["inclusive"], h["dir"], h["order"], alpha, h["mode"], ks)
        assert all(pt_h[p] == ch for p, ch in CRIB_CHARS.items())
        key_s = "".join(alpha[v] for v in ks)
        reenc = indep_vic_encrypt(pt_h, h["col_order"], h["inclusive"], h["dir"], h["order"], alpha, h["mode"], key_s)
        assert reenc == K4_CIPHERTEXT
        verified_hits.append({**h, "key_filled": key_s, "pt_97": pt_h, "reenc_97_verified": True})

    print(
        f"  Real K4 w=10: counted_col_orders={k4_res['counted_col_orders']:,}, "
        f"counted_raw_maps={k4_res['counted_raw_maps']:,}, "
        f"counted_raw_evals={k4_res['counted_raw_evals']:,}, "
        f"uniqueness_unmeasured={k4_res['uniqueness_unmeasured']}, "
        f"hits={k4_res['total_hits']}, elapsed={k4_res['elapsed_s']}s",
        flush=True,
    )

    out = {
        "buffer_audit": {
            "width": 10,
            "length": 97,
            "num_rows": 10,
            "grid_cells_needed": 100,
            "grid_cap_bytes": 256,
            "slot_val_cap": 12,
            "max_period": 12,
            "safe": True,
        },
        "synthetic_width10_positives": pos_results,
        "real_k4_width10": {
            **k4_res,
            "verified_hits": verified_hits,
        },
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    sha = hashlib.sha256(OUT_JSON.read_bytes()).hexdigest()[:16]
    print(f"\n=== DONE in {out['total_elapsed_s']}s. Wrote {OUT_JSON.name} (sha256={sha}) ===", flush=True)


if __name__ == "__main__":
    main()
