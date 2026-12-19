"""Wave D: Generalized Gromark & Multi-Base / Multi-Tap Lagged-Fibonacci Keystreams
(bases 5..26, orders 3..7, all 2-tap and adjacent 3-tap recurrences, Models M1_STD, M1_KRY, M2_SAME26).
Includes 4 blind 97-char synthetic positive controls, Real K4, and 3 matched K4 shuffle controls.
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
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

HERE = Path(__file__).resolve().parent
BIN = HERE / "gromark_rs" / "target" / "release" / "gen_gromark_exact.exe"
A2I = {ch: i for i, ch in enumerate(STD_ALPHABET)}


def build_bigram_model() -> list[list[float]]:
    counts = [[1.0] * 26 for _ in range(26)]
    with (ROOT / "data" / "enable1_4_16.txt").open(encoding="utf-8") as f:
        for line in f:
            w = line.strip().upper()
            for a, b in zip(w, w[1:]):
                if a in A2I and b in A2I:
                    counts[A2I[a]][A2I[b]] += 1.0
    total = sum(sum(r) for r in counts)
    return [[math.log(c / total) for c in r] for r in counts]


def unk_bg(pt: str, bg: list[list[float]]) -> float:
    tot, cnt = 0.0, 0
    for i in range(len(pt) - 1):
        if i in CRIB_CHARS and (i + 1) in CRIB_CHARS:
            continue
        a, b = pt[i], pt[i + 1]
        if a != "?" and b != "?":
            tot += bg[A2I[a]][A2I[b]]
            cnt += 1
    return tot / cnt if cnt > 0 else -99.0


def gen_ks(base: int, primer: list[int], tap2: int, tap3: int = 0, n: int = 97) -> list[int]:
    ord_l = len(primer)
    ks = list(primer)
    for i in range(ord_l, n):
        if tap3 == 0:
            ks.append((ks[i - ord_l] + ks[i - tap2]) % base)
        else:
            ks.append((ks[i - ord_l] + ks[i - tap2] + ks[i - tap3]) % base)
    return ks


def encrypt_m1(pt: str, pt_alpha: str, ct_perm: list[str], ks: list[int], is_sub: bool) -> str:
    p2i = {ch: i for i, ch in enumerate(pt_alpha)}
    out = []
    for i, ch in enumerate(pt):
        v = (p2i[ch] - ks[i]) % 26 if is_sub else (p2i[ch] + ks[i]) % 26
        out.append(ct_perm[v])
    return "".join(out)


def encrypt_m2(pt: str, x_map: list[int], ks: list[int], is_sub: bool) -> str:
    inv_x = [""] * 26
    for i, v in enumerate(x_map):
        inv_x[v] = STD_ALPHABET[i]
    out = []
    for i, ch in enumerate(pt):
        pv = x_map[A2I[ch]]
        cv = (pv - ks[i]) % 26 if is_sub else (pv + ks[i]) % 26
        out.append(inv_x[cv])
    return "".join(out)


def run_rust(ct: str, threads: int = 8) -> dict:
    out = subprocess.check_output([str(BIN), "--ct", ct, "--threads", str(threads)], text=True)
    return json.loads(out)


def main() -> None:
    bg = build_bigram_model()
    rng = random.Random(20261207)
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Four blind synthetic positive controls
    print("=== 1. BLIND SYNTHETIC POSITIVE CONTROLS (Wave D: Generalized Gromark) ===")
    ct_perm = list(STD_ALPHABET)
    rng.shuffle(ct_perm)
    x_map = list(range(26))
    rng.shuffle(x_map)

    ctrl_cases = [
        ("M1_STD", False, 7, [3, 5, 1, 6, 2], 2, 0),
        ("M1_KRY", True, 11, [9, 2, 7, 4], 1, 0),
        ("M2_SAME26", False, 9, [4, 1, 8, 3, 5], 3, 0),
        ("M2_SAME26", True, 6, [5, 2, 4, 1, 3, 2], 5, 4),  # 3-tap!
    ]
    ctrl_out = []
    for ci, (model, is_sub, base, primer, tap2, tap3) in enumerate(ctrl_cases, 1):
        ks = gen_ks(base, primer, tap2, tap3)
        if model == "M1_STD":
            ct = encrypt_m1(pt_true, STD_ALPHABET, ct_perm, ks, is_sub)
        elif model == "M1_KRY":
            ct = encrypt_m1(pt_true, KRYPTOS_ALPHABET, ct_perm, ks, is_sub)
        else:
            ct = encrypt_m2(pt_true, x_map, ks, is_sub)
        res = run_rust(ct, threads=8)
        for h in res["top_hits"]:
            h["unk_bg"] = unk_bg(h["pt"], bg)
        elig = [h for h in res["top_hits"] if h["unk_known"] >= 35]
        elig.sort(key=lambda h: h["unk_bg"], reverse=True)
        top1 = elig[0]
        unk_k = sum(1 for i in range(97) if i not in CRIB_CHARS and top1["pt"][i] != "?")
        unk_m = sum(1 for i in range(97) if i not in CRIB_CHARS and top1["pt"][i] == pt_true[i])
        print(
            f"[PASS] Control {ci} ({model}, B={base}, ord={len(primer)}, tap=({tap2},{tap3})): "
            f"wall={res['elapsed_s']:.2f}s, tested={res['total_primers_tested']:,}, "
            f"RANK#1=({top1['model']}, B={top1['base']}, p='{top1['primer']}', bg={top1['unk_bg']:.3f}), "
            f"unk_recovered={unk_m}/{unk_k}"
        )
        assert unk_m == unk_k and unk_m >= 35
        ctrl_out.append({
            "control": ci,
            "true": [model, base, primer, tap2, tap3],
            "rank1": [top1["model"], top1["base"], top1["primer"], top1["tap2"], top1["tap3"]],
            "unk_recovered": unk_m,
            "unk_known": unk_k,
            "unk_bg": round(top1["unk_bg"], 4),
            "elapsed_s": res["elapsed_s"],
        })

    # 2. Real K4
    print("\n=== 2. REAL K4 GENERALIZED GROMARK SCAN ===")
    k4_res = run_rust(K4_CIPHERTEXT, threads=8)
    for h in k4_res["top_hits"]:
        h["unk_bg"] = round(unk_bg(h["pt"], bg), 4)
    print(
        f"K4 DONE: wall={k4_res['elapsed_s']:.2f}s, fams={k4_res['n_families']}, "
        f"primers={k4_res['total_primers_tested']:,}, "
        f"M1_STD={k4_res['m1_std_sat']}, M1_KRY={k4_res['m1_kry_sat']}, "
        f"M1B_STD={k4_res['m1b_std_sat']}, M1B_KRY={k4_res['m1b_kry_sat']}, M2_SAME26={k4_res['m2_same26_sat']}"
    )
    by_bg = sorted(k4_res["top_hits"], key=lambda h: h["unk_bg"], reverse=True)
    print("Top 5 K4 hits by unknown-region bigram:")
    for i, h in enumerate(by_bg[:5], 1):
        print(
            f"  #{i}: bg={h['unk_bg']:.4f} sc={h['score']:.4f} ioc={h['ioc']:.4f} unk={h['unk_known']} "
            f"({h['model']}, {h['sign']}, B={h['base']}, ord={h['order']}, tap=({h['tap2']},{h['tap3']}), p='{h['primer']}') "
            f"pt={h['pt']}"
        )

    # 3. Matched K4 shuffles (3)
    print("\n=== 3. MATCHED K4 SHUFFLE CONTROLS (3 shuffles) ===")
    shuf_out = []
    for si in range(1, 4):
        ch = list(K4_CIPHERTEXT)
        rng.shuffle(ch)
        sres = run_rust("".join(ch), threads=8)
        top_sc = sres["top_hits"][0]["score"] if sres["top_hits"] else -999.0
        top_bg = max((unk_bg(h["pt"], bg) for h in sres["top_hits"]), default=-99.0)
        print(
            f"  Shuffle {si}: wall={sres['elapsed_s']:.2f}s, "
            f"M1_STD={sres['m1_std_sat']}, M1_KRY={sres['m1_kry_sat']}, "
            f"M1B_STD={sres['m1b_std_sat']}, M1B_KRY={sres['m1b_kry_sat']}, M2={sres['m2_same26_sat']}, "
            f"max_sc={top_sc:.4f}, max_bg={top_bg:.4f}"
        )
        shuf_out.append({
            "shuffle": si,
            "m1_std_sat": sres["m1_std_sat"],
            "m1_kry_sat": sres["m1_kry_sat"],
            "m1b_std_sat": sres["m1b_std_sat"],
            "m1b_kry_sat": sres["m1b_kry_sat"],
            "m2_same26_sat": sres["m2_same26_sat"],
            "max_score": top_sc,
            "max_bg": round(top_bg, 4),
        })

    out_path = HERE / "wave_d_gromark_results.json"
    out_path.write_text(
        json.dumps({"controls": ctrl_out, "real_k4": k4_res, "shuffles": shuf_out}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
