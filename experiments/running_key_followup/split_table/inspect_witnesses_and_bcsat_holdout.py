#!/usr/bin/env python3
"""Extract verified random witnesses from unrelated books and compute BC-SAT-conditioned
13-char ENE holdout comparison (planted vs unrelated BC-SAT windows).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from experiments.running_key_followup.split_table.run_identifiability_study import (
    BC_START,
    CRIB_POSITIONS,
    ENE_START,
    PG_DIR,
    SMITH_PATH,
    az,
    evaluate_bc_to_ene_holdout,
    run_rust_batch,
    verify_reencrypt_split,
)
from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent


def main() -> None:
    res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    pg120 = (PG_DIR / "pg120.alpha").read_text(encoding="ascii").strip()

    # 1. Print concrete verified random witnesses from Treasure Island (pg120) for both models
    witnesses = {}
    for model in ("split_ct_out", "aca_quag4_pt_out"):
        hit = res["stage1_unrelated_5k"][model]["pg120_5k"]["sat_sample"][0]
        off = hit["offset"]
        win = pg120[off : off + 97]
        eqs = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in CRIB_POSITIONS]
        assert verify_reencrypt_split(eqs, hit["alpha_in"], hit["alpha_out"], 26, model)
        # Compute free completion letters for both alphabets
        rin_used = set()
        rout_used = set()
        for pos in CRIB_POSITIONS:
            c, p, k = K4_CIPHERTEXT[pos], CRIB_CHARS[pos], win[pos]
            if model == "split_ct_out":
                rin_used.update([p, k])
                rout_used.add(c)
            else:
                rin_used.update([c, k])
                rout_used.add(p)
        witnesses[model] = {
            "source_book": "pg120 (Treasure Island, unrelated to K4)",
            "offset": off,
            "key_ene_21_33": win[21:34],
            "key_bc_63_73": win[63:74],
            "alpha_in": hit["alpha_in"],
            "alpha_out": hit["alpha_out"],
            "active_in_letters": len(rin_used),
            "free_in_letters": "".join(sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - rin_used)),
            "active_out_letters": len(rout_used),
            "free_out_letters": "".join(sorted(set("ABCDEFGHIJKLMNOPQRSTUVWXYZ") - rout_used)),
            "nullity_p": hit["nullity_p"],
            "nodes": hit["nodes"],
            "verified_reencrypt_24cribs": True,
        }
        print(f"=== VERIFIED RANDOM WITNESS [{model}] ===")
        print(json.dumps(witnesses[model], indent=2))

    # 2. Apples-to-apples BC-SAT-conditioned 13-char ENE holdout on 20 BC-SAT unrelated pg120 windows
    bcsat_holdout = {}
    for model in ("split_ct_out", "aca_quag4_pt_out"):
        bcsat_cases = []
        off = 0
        while len(bcsat_cases) < 20 and off < 4000:
            win = pg120[off : off + 97]
            bc_eqs = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(BC_START, BC_START + 11)]
            chk = run_rust_batch([(13, model, bc_eqs)], max_nodes=10_000, seed=101 + off)[0]
            if chk["status"] == "SAT":
                ene_triples = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(ENE_START, ENE_START + 13)]
                bcsat_cases.append((bc_eqs, ene_triples))
            off += 17
        bcsat_holdout[model] = evaluate_bc_to_ene_holdout(bcsat_cases, model, max_nodes=5_000)
        print(f"=== BC-SAT-CONDITIONED UNRELATED PG120 ENE HOLDOUT [{model}] ===")
        print(json.dumps(bcsat_holdout[model], indent=2))

    out_path = OUT_DIR / "nonidentifiability_audit.json"
    out_path.write_text(json.dumps({"verified_random_witnesses": witnesses, "bcsat_unrelated_ene_holdout": bcsat_holdout}, indent=2), encoding="utf-8")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
