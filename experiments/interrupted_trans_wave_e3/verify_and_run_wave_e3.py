"""Wave E3: CT-Triggered Interrupted (Reset) / Stutter (Hold) / Double-Step Key
x 20,860 Transpositions x 28 Trigger Sets (A..Z, AEIOU, KRYPTOS) x p = 2..14 (ALL 26^p unknown keys).
Total: ~182M exact checks. Includes 3 blind 97-char synthetic positive controls, Real K4, and 3 shuffles.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

HERE = Path(__file__).resolve().parent
BIN = HERE / "interrupted_rs" / "target" / "release" / "interrupted_trans_exact.exe"
TRANS_FILE = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"


def load_trans_dict() -> dict[str, list[int]]:
    out = {}
    with TRANS_FILE.open(encoding="utf-8") as f:
        for line in f:
            name, vals = line.strip().split("\t")
            out[name] = [int(x) for x in vals.split(",")]
    return out


def encrypt_interrupted(
    pt: str,
    perm: list[int],
    order: str,
    trigger_chars: set[str],
    rule: str,  # "Reset", "Stutter", "DoubleStep"
    alpha_name: str,
    mode: str,  # "Vig", "Beau"
    key: str,
) -> str:
    alpha = KRYPTOS_ALPHABET if alpha_name == "KRYPTOS" else STD_ALPHABET
    a2i = {ch: i for i, ch in enumerate(alpha)}
    kv = [a2i[ch] for ch in key]
    p = len(kv)

    def sub_enc(s: str) -> str:
        out = []
        idx = 0
        for i, ch in enumerate(s):
            if i > 0:
                if out[i - 1] in trigger_chars:
                    if rule == "Reset":
                        idx = 0
                    elif rule == "Stutter":
                        idx = idx
                    else:
                        idx = (idx + 2) % p
                else:
                    idx = (idx + 1) % p
            x = a2i[ch]
            k = kv[idx]
            y = (x + k) % 26 if mode == "Vig" else (k - x) % 26
            out.append(alpha[y])
        return "".join(out)

    if order == "Sub->Trans":
        mid = sub_enc(pt)
        return "".join(mid[i] for i in perm)
    else:
        mid = "".join(pt[i] for i in perm)
        return sub_enc(mid)


def run_rust(ct: str, threads: int = 8) -> dict:
    out = subprocess.check_output(
        [str(BIN), "--trans-file", str(TRANS_FILE), "--ct", ct, "--max-p", "14", "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


def main() -> None:
    trans_dict = load_trans_dict()
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Three blind synthetic positive controls (Reset, Stutter, DoubleStep)
    print("=== 1. BLIND SYNTHETIC POSITIVE CONTROLS (Wave E3: CT-Triggered Interrupted/Stutter/DoubleStep) ===")
    ctrls = [
        ("col_w7_3051624", "Sub->Trans", "KRYPTOS", set("KRYPTOS"), "Reset", "KRYPTOS", "Vig", "PALIMPSEST"),
        ("amsco_w6_s2_chk_415032", "Trans->Sub", "AEIOU", set("AEIOU"), "Stutter", "STD", "Beau", "ABSCISSA"),
        ("dbl_rotCW10_rotCCW11", "Sub->Trans", "X", {"X"}, "DoubleStep", "KRYPTOS", "Vig", "SHADOWS"),
    ]
    for ci, (tname, order, tlbl, tset, rule, aname, mode, key_s) in enumerate(ctrls, 1):
        ct = encrypt_interrupted(pt_true, trans_dict[tname], order, tset, rule, aname, mode, key_s)
        res = run_rust(ct, threads=8)
        top1 = res["top_hits"][0]
        m = sum(1 for i in range(97) if top1["pt"][i] == pt_true[i])
        k = sum(1 for ch in top1["pt"] if ch != "?")
        print(
            f"[PASS] Control {ci} ({tname}, {order}, trig={tlbl}, {rule}, {aname}, {mode}, p={len(key_s)}): "
            f"wall={res['elapsed_s']:.2f}s, checks={res['total_checks']:,}, sat={res['sat_count']}, "
            f"RANK#1=({top1['trans']}, {top1['trigger']}, {top1['rule']}, p={top1['period']}), recovered={m}/{k}"
        )
        assert m == k and m >= 85

    # 2. Real K4
    print("\n=== 2. REAL K4 FULL SCAN (Wave E3) ===")
    k4_res = run_rust(K4_CIPHERTEXT, threads=8)
    print(
        f"K4 DONE: wall={k4_res['elapsed_s']:.2f}s, checks={k4_res['total_checks']:,}, sat={k4_res['sat_count']}"
    )
    for i, h in enumerate(k4_res["top_hits"][:10], 1):
        print(
            f"  #{i}: sc={h['score']:.4f} ioc={h['ioc']:.4f} ({h['trans']}, {h['order']}, trig={h['trigger']}, {h['rule']}, {h['alpha']}, {h['mode']}, p={h['period']}) pt={h['pt']}"
        )

    # 3. Matched K4 shuffles (3)
    print("\n=== 3. MATCHED K4 SHUFFLES (3) ===")
    rng = random.Random(20261207)
    shufs = []
    for si in range(1, 4):
        ch = list(K4_CIPHERTEXT)
        rng.shuffle(ch)
        sr = run_rust("".join(ch), threads=8)
        top_sc = sr["top_hits"][0]["score"] if sr["top_hits"] else -999.0
        print(f"  Shuffle {si}: wall={sr['elapsed_s']:.2f}s, sat={sr['sat_count']}, max_sc={top_sc:.4f}")
        shufs.append({"shuffle": si, "sat_count": sr["sat_count"], "max_score": top_sc})

    out_path = HERE / "wave_e3_interrupted_results.json"
    out_path.write_text(
        json.dumps({"real_k4": k4_res, "shuffles": shufs}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
