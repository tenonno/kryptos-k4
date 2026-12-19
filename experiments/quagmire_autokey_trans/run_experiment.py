"""Run blind 97-char synthetic positive controls, Real K4 full sweep, and matched K4 shuffle controls
for exact 26! Quagmire III CT-Autokey x 20,860 Transpositions (3,003,840 settings x 26! alphabets).
"""

from __future__ import annotations

import json
import math
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

HERE = Path(__file__).resolve().parent
BIN = HERE / "q3_trans_rs" / "target" / "release" / "q3_trans_solver.exe"
TRANS_FILE = HERE / "transpositions_bank.tsv"
A2I = {ch: i for i, ch in enumerate(STD_ALPHABET)}


def load_trans_dict() -> dict[str, list[int]]:
    out = {}
    with TRANS_FILE.open(encoding="utf-8") as f:
        for line in f:
            name, vals = line.strip().split("\t")
            out[name] = [int(x) for x in vals.split(",")]
    return out


def apply_perm(text: str, perm: list[int]) -> str:
    return "".join(text[p] for p in perm)


def encrypt_q3_ct(pt: str, x_map: list[int], lag: int, mode: str, primer: str, reverse: bool) -> str:
    inv_x = [""] * 26
    for i, v in enumerate(x_map):
        inv_x[v] = STD_ALPHABET[i]
    n = len(pt)
    ct = [""] * n
    indices = range(n - 1, -1, -1) if reverse else range(n)
    for step, pos in enumerate(indices):
        pv = x_map[A2I[pt[pos]]]
        if step < lag:
            kv = x_map[A2I[primer[step]]]
        else:
            k_pos = pos + lag if reverse else pos - lag
            kv = x_map[A2I[ct[k_pos]]]
        cv = (pv + kv) % 26 if mode == "Vig" else ((kv - pv) % 26 if mode == "Beau" else (pv - kv) % 26)
        ct[pos] = inv_x[cv]
    return "".join(ct)


def encrypt_combined(
    pt: str, perm: list[int], order: str, x_map: list[int], lag: int, mode: str, primer: str, reverse: bool
) -> str:
    if order == "Sub->Trans":
        mid = encrypt_q3_ct(pt, x_map, lag, mode, primer, reverse)
        return apply_perm(mid, perm)
    else:
        mid = apply_perm(pt, perm)
        return encrypt_q3_ct(mid, x_map, lag, mode, primer, reverse)


def build_bigram_model() -> list[list[float]]:
    counts = [[1.0] * 26 for _ in range(26)]
    words_file = ROOT / "data" / "enable1_4_16.txt"
    with words_file.open(encoding="utf-8") as f:
        for line in f:
            w = line.strip().upper()
            for a, b in zip(w, w[1:]):
                if a in A2I and b in A2I:
                    counts[A2I[a]][A2I[b]] += 1.0
    total = sum(sum(r) for r in counts)
    return [[math.log(c / total) for c in r] for r in counts]


def unk_bigram_score(pt: str, bg: list[list[float]]) -> float:
    tot = 0.0
    cnt = 0
    for i in range(len(pt) - 1):
        if i in CRIB_CHARS and (i + 1) in CRIB_CHARS:
            continue
        a, b = pt[i], pt[i + 1]
        if a != "?" and b != "?":
            tot += bg[A2I[a]][A2I[b]]
            cnt += 1
    return tot / cnt if cnt > 0 else -99.0


def run_solver(ct: str, max_lag: int = 12, threads: int = 8) -> dict:
    out = subprocess.check_output(
        [str(BIN), "--trans-file", str(TRANS_FILE), "--ct", ct, "--max-lag", str(max_lag), "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


def main() -> None:
    trans_dict = load_trans_dict()
    bg = build_bigram_model()
    rng = random.Random(20261207)

    # Real English 97-char plaintext with official K4 cribs at 21..33 and 63..73
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Four completely blind synthetic positive controls
    print("=== 1. BLIND SYNTHETIC POSITIVE CONTROLS (3,003,840 settings x 26! alphabets each) ===")
    mysz_name = next(k for k in trans_dict if k.startswith("mysz_w6_") and not k.endswith("_inv"))
    ctrl_specs = [
        ("col_w7_3051624", "Sub->Trans", False, 5, "Vig"),
        ("amsco_w6_s2_chk_415032", "Trans->Sub", False, 7, "Beau"),
        (mysz_name, "Sub->Trans", True, 9, "VarBeau"),
        ("dbl_rotCW10_rotCCW11", "Trans->Sub", True, 4, "Vig"),
    ]
    ctrl_results = []
    for idx, (tname, order, rev, lag, mode) in enumerate(ctrl_specs, 1):
        perm = trans_dict[tname]
        true_x = list(range(26))
        rng.shuffle(true_x)
        primer = "".join(rng.choice(STD_ALPHABET) for _ in range(lag))
        ct = encrypt_combined(pt_true, perm, order, true_x, lag, mode, primer, rev)
        res = run_solver(ct, max_lag=12, threads=8)
        for c in res["top_candidates"]:
            c["unk_bg"] = unk_bigram_score(c["pt"], bg)
        # Rank by unknown-region English bigram score (requiring unk_known >= 35)
        eligible = [c for c in res["top_candidates"] if c["unk_known"] >= 35]
        eligible.sort(key=lambda c: c["unk_bg"], reverse=True)
        top1 = eligible[0]
        # Verify recovery of unknown positions
        unk_known = sum(1 for i in range(97) if i not in CRIB_CHARS and top1["pt"][i] != "?")
        unk_match = sum(1 for i in range(97) if i not in CRIB_CHARS and top1["pt"][i] == pt_true[i])
        bg1 = top1["unk_bg"]
        print(
            f"[PASS] Control {idx} ({tname}, {order}, {'rev' if rev else 'fwd'}, L={lag}, {mode}): "
            f"wall={res['elapsed_s']:.2f}s, sat={res['sat_settings']}, "
            f"RANK#1=({top1['trans']}, {top1['order']}, {top1['dir']}, L={top1['lag']}, {top1['mode']}), "
            f"score={top1['score']:.3f}, ioc={top1['ioc']:.4f}, bg={bg1:.3f}, "
            f"unk_recovered={unk_match}/{unk_known}"
        )
        assert unk_match == unk_known and unk_match >= 35, f"Control {idx} did not recover true plaintext at rank #1!"
        ctrl_results.append({
            "control": idx,
            "true_spec": [tname, order, "rev" if rev else "fwd", lag, mode],
            "rank1_spec": [top1["trans"], top1["order"], top1["dir"], top1["lag"], top1["mode"]],
            "unk_recovered": unk_match,
            "unk_known": unk_known,
            "score": top1["score"],
            "ioc": top1["ioc"],
            "unk_bg": round(bg1, 4),
            "elapsed_s": res["elapsed_s"],
            "sat_settings": res["sat_settings"],
        })

    # 2. Real K4 full sweep
    print("\n=== 2. REAL K4 FULL SWEEP (3,003,840 settings x 26! alphabets) ===")
    k4_res = run_solver(K4_CIPHERTEXT, max_lag=12, threads=8)
    for c in k4_res["top_candidates"]:
        c["unk_bg"] = round(unk_bigram_score(c["pt"], bg), 4)
    print(
        f"K4 DONE: wall={k4_res['elapsed_s']:.2f}s, total={k4_res['total_settings']}, "
        f"gf2_unsat={k4_res['gf2_unsat']}, gf2_tl={k4_res['gf2_too_large']}, "
        f"gf13_unsat={k4_res['gf13_unsat']}, gf13_tl={k4_res['gf13_too_large']}, "
        f"crt_unsat={k4_res['crt_unsat']}, sat={k4_res['sat_settings']}"
    )
    print("Top 5 K4 candidates by unknown-region score:")
    for i, c in enumerate(k4_res["top_candidates"][:5], 1):
        print(
            f"  #{i}: score={c['score']:.4f} ioc={c['ioc']:.4f} bg={c['unk_bg']:.4f} "
            f"({c['trans']}, {c['order']}, {c['dir']}, L={c['lag']}, {c['mode']}, eqs={c['num_eqs']}) "
            f"pt={c['pt']}"
        )

    # 3. Matched composition-preserving K4 shuffles (3 controls)
    print("\n=== 3. MATCHED K4 SHUFFLE CONTROLS (3 shuffles, same 3,003,840 settings each) ===")
    shuf_summaries = []
    for si in range(1, 4):
        chars = list(K4_CIPHERTEXT)
        rng.shuffle(chars)
        shuf_ct = "".join(chars)
        sres = run_solver(shuf_ct, max_lag=12, threads=8)
        top_sc = sres["top_candidates"][0]["score"] if sres["top_candidates"] else -999.0
        top_ioc = sres["top_candidates"][0]["ioc"] if sres["top_candidates"] else 0.0
        top_bg = max((unk_bigram_score(c["pt"], bg) for c in sres["top_candidates"]), default=-99.0)
        print(
            f"  Shuffle {si}: wall={sres['elapsed_s']:.2f}s, sat={sres['sat_settings']}, "
            f"max_score={top_sc:.4f}, top_ioc={top_ioc:.4f}, max_bg_in_top60={top_bg:.4f}"
        )
        shuf_summaries.append({
            "shuffle": si,
            "elapsed_s": sres["elapsed_s"],
            "sat_settings": sres["sat_settings"],
            "gf13_too_large": sres["gf13_too_large"],
            "max_score": top_sc,
            "top_ioc": top_ioc,
            "max_bg_in_top60": round(top_bg, 4),
        })

    # Save full output
    out_obj = {
        "positive_controls": ctrl_results,
        "real_k4": k4_res,
        "shuffle_controls": shuf_summaries,
    }
    out_path = HERE / "q3_trans_exact_results.json"
    out_path.write_text(json.dumps(out_obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[OK] Saved full results to {out_path}")


if __name__ == "__main__":
    main()
