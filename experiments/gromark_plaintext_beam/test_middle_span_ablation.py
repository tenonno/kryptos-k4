#!/usr/bin/env python3
"""Diagnostic Ablation: Frozen Middle Span (34..62, anchored at ENE tail 'ST') -> Held-Out 0..20 & 74..96.

Tests whether removing the unconstrained 0..20 prefix eliminates the left-to-right dead-end
failure mode on the 6 planted free-two-alphabet Gromark passages, and evaluates logically
forced accuracy on the remaining 44 hidden positions (0..20 and 74..96).
"""

from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["NUMEXPR_NUM_THREADS"] = "2"

import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.gromark_structured_recovery.run_gromark_structured import (
    BC_START,
    BC_WORD,
    ENE_START,
    ENE_WORD,
    enumerate_surviving_primers,
    train_local_trigram,
)
from experiments.gromark_plaintext_beam.run_plaintext_beam import (
    CRIB_POS_SET,
    build_initial_crib_state,
    complete_global_bijection,
)

OUT_JSON = Path(__file__).resolve().parent / "middle_span_ablation.json"


def run_middle_span_beam(ct_u8, k_vec, lp1, lp2, lp3, beam_w=128):
    init_st = build_initial_crib_state(ct_u8, k_vec)
    if init_st is None:
        return {"feasible": False}
    # Start right after EASTNORTHEAST (pos 32='S', 33='T') -> decode pos 34..62 (29 hidden chars)!
    beam = [(0.0, ord("S") - 65, ord("T") - 65, init_st, [])]
    for t in range(34, 63):
        c_t, k_t = ct_u8[t], k_vec[t]
        next_map = {}
        for sc, p2, p1, st, path in beam:
            fp = st.forced_pt_at(c_t, k_t)
            cands = (fp,) if fp is not None else range(26)
            for p_ch in cands:
                nst = st.try_add_edge(p_ch, c_t, k_t)
                if nst is None:
                    continue
                nsc = sc + float(lp3[p2, p1, p_ch])
                key = (p1, p_ch, nst.comp, nst.off)
                prev = next_map.get(key)
                if prev is None or nsc > prev[0]:
                    next_map[key] = (nsc, p1, p_ch, nst, path + [p_ch])
        if not next_map:
            return {"feasible": False, "dead_end_at": t}
        items = sorted(next_map.values(), key=lambda x: -x[0])
        new_beam, gc = [], {}
        for it in items:
            gk = (it[3].comp, it[3].off)
            if gc.get(gk, 0) < 3:
                gc[gk] = gc.get(gk, 0) + 1
                new_beam.append(it)
                if len(new_beam) >= beam_w:
                    break
        beam = new_beam

    for sc, _, _, st, path in beam:
        if complete_global_bijection(st) is None:
            continue
        heldout_forced = {}
        for pos in list(range(0, 21)) + list(range(74, 97)):
            fp = st.forced_pt_at(ct_u8[pos], k_vec[pos])
            if fp is not None:
                heldout_forced[pos] = fp
        return {
            "feasible": True,
            "mid_pt": "".join(chr(x + 65) for x in path),
            "mid_tri_per_char": round(sc / 29.0, 5),
            "heldout_forced": heldout_forced,
        }
    return {"feasible": False, "dead_end_at": "global_completion"}


def main():
    t0 = time.perf_counter()
    lp1, lp2, lp3, eval_texts = train_local_trigram()
    k4_p = enumerate_surviving_primers(10, 5)
    rng = random.Random(0x4245414D47524F4D)
    rows = []
    for idx in range(6):
        src = "carroll" if idx < 3 else "conrad"
        seg = list(eval_texts[src][12000 + idx * 900 : 12000 + idx * 900 + 97])
        seg[ENE_START:ENE_START+13] = list(ENE_WORD)
        seg[BC_START:BC_START+11] = list(BC_WORD)
        pt_s = "".join(seg)
        pt_u8 = [ord(c) - 65 for c in pt_s]
        pr = k4_p[idx * 5]
        pa, ca = list(range(26)), list(range(26))
        rng.shuffle(pa); rng.shuffle(ca)
        prk = {c: r for r, c in enumerate(pa)}
        ct_u8 = [ca[(prk[pt_u8[i]] + pr["key"][i]) % 26] for i in range(97)]

        r = run_middle_span_beam(ct_u8, pr["key"], lp1, lp2, lp3, beam_w=128)
        if r["feasible"]:
            mid_acc = sum(a == b for a, b in zip(r["mid_pt"], pt_s[34:63])) / 29.0
            hf = r["heldout_forced"]
            hf_hits = sum(chr(ch + 65) == pt_s[pos] for pos, ch in hf.items())
            rows.append({"id": f"planted_{idx:02d}_{src}", "feasible": True, "mid_acc29": round(mid_acc, 4), "heldout_forced_hits": hf_hits, "heldout_forced_total": len(hf)})
            print(f"  planted_{idx:02d}_{src}: feasible=True, mid_acc29={mid_acc*100:5.1f}%, heldout(0..20,74..96)={hf_hits}/{len(hf)}")
        else:
            rows.append({"id": f"planted_{idx:02d}_{src}", "feasible": False, "dead_end_at": r.get("dead_end_at")})
            print(f"  planted_{idx:02d}_{src}: feasible=False, dead_end_at={r.get('dead_end_at')}")

    out = {"beam_w": 128, "rows": rows, "n_feasible": sum(x["feasible"] for x in rows), "elapsed_s": round(time.perf_counter() - t0, 2)}
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[Middle-Span Ablation] {out['n_feasible']}/6 feasible in {out['elapsed_s']}s")


if __name__ == "__main__":
    main()
