"""Wave B: Blind synthetic positive controls + Real K4 scan for:
- Part B1: Same-alphabet exact bipartite 3-stage sandwich across ALL 20,860 transpositions
  (p1, p2 in 2..9, p1+p2 <= 14, covering ALL 26^(p1+p2) unknown key pairs analytically).
- Part B2: Non-commuting STD <-> KRYPTOS 3-stage sandwich with ALL arbitrary unknown
  p2 in {2, 3} outer keys (18,252 keys) x priority transpositions x ALL p1 in 2..10 inner keys.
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
BIN = HERE / "sandwich_rs" / "target" / "release" / "sandwich_exact.exe"
TRANS_FILE = ROOT / "experiments" / "quagmire_autokey_trans" / "transpositions_bank.tsv"


def load_trans_dict() -> dict[str, list[int]]:
    out = {}
    with TRANS_FILE.open(encoding="utf-8") as f:
        for line in f:
            name, vals = line.strip().split("\t")
            out[name] = [int(x) for x in vals.split(",")]
    return out


def sub_enc(text: str, alpha: str, mode: str, key: str) -> str:
    a2i = {ch: i for i, ch in enumerate(alpha)}
    kv = [a2i[ch] for ch in key]
    p = len(kv)
    out = []
    for i, ch in enumerate(text):
        x = a2i[ch]
        k = kv[i % p]
        y = (x + k) % 26 if mode == "Vig" else (k - x) % 26
        out.append(alpha[y])
    return "".join(out)


def encrypt_sandwich(pt: str, a1: str, m1: str, k1: str, perm: list[int], a2: str, m2: str, k2: str) -> str:
    s1 = sub_enc(pt, a1, m1, k1)
    tr = "".join(s1[p] for p in perm)
    return sub_enc(tr, a2, m2, k2)


def run_rust(ct: str, part: str = "both", threads: int = 8) -> dict:
    out = subprocess.check_output(
        [str(BIN), "--trans-file", str(TRANS_FILE), "--ct", ct, "--part", part, "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


def main() -> None:
    trans_dict = load_trans_dict()
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Blind synthetic control for B1 (same-alphabet KRY->KRY, w=7 columnar, p1=7, p2=6)
    print("=== 1. BLIND SYNTHETIC POSITIVE CONTROLS (Wave B) ===")
    ct_b1 = encrypt_sandwich(
        pt_true, KRYPTOS_ALPHABET, "Vig", "SHADOWS", trans_dict["col_w7_3051624"], KRYPTOS_ALPHABET, "Beau", "BERLIN"
    )
    res_b1 = run_rust(ct_b1, part="b1", threads=8)
    top_b1 = res_b1["top_hits"][0]
    match_b1 = sum(1 for i in range(97) if top_b1["pt"][i] == pt_true[i])
    print(
        f"[PASS] Control B1 (KRY->KRY, col_w7_3051624, p1=7, p2=6): wall={res_b1['b1_elapsed_s']:.2f}s, "
        f"checks={res_b1['b1_checks']:,}, sat={res_b1['b1_sat']}, "
        f"RANK#1=({top_b1['trans']}, p1={top_b1['p1']}, p2={top_b1['p2']}, score={top_b1['score']:.3f}), "
        f"recovered={match_b1}/97"
    )
    assert match_b1 == 97

    # 2. Blind synthetic control for B2 (non-commuting KRY->STD, K3 dbl rot, p1=8, non-dict outer key 'YAR' p2=3)
    ct_b2 = encrypt_sandwich(
        pt_true, KRYPTOS_ALPHABET, "Beau", "ABSCISSA", trans_dict["dbl_rotCW10_rotCCW11"], STD_ALPHABET, "Vig", "YAR"
    )
    res_b2 = run_rust(ct_b2, part="b2", threads=8)
    top_b2 = res_b2["top_hits"][0]
    match_b2 = sum(1 for i in range(97) if top_b2["pt"][i] == pt_true[i])
    print(
        f"[PASS] Control B2 (KRY->STD, dbl_rotCW10_rotCCW11, p1=8, outer='YAR'): wall={res_b2['b2_elapsed_s']:.2f}s, "
        f"checks={res_b2['b2_checks']:,}, sat={res_b2['b2_sat']}, "
        f"RANK#1=({top_b2['trans']}, outer='{top_b2['outer_key']}', p1={top_b2['p1']}, score={top_b2['score']:.3f}), "
        f"recovered={match_b2}/97"
    )
    assert match_b2 == 97

    # 3. Real K4 full scan (B1 + B2)
    print("\n=== 2. REAL K4 FULL SCAN (Wave B1 + B2) ===")
    k4_res = run_rust(K4_CIPHERTEXT, part="both", threads=8)
    print(
        f"K4 B1: checks={k4_res['b1_checks']:,}, sat={k4_res['b1_sat']}, wall={k4_res['b1_elapsed_s']:.2f}s\n"
        f"K4 B2: checks={k4_res['b2_checks']:,}, sat={k4_res['b2_sat']}, wall={k4_res['b2_elapsed_s']:.2f}s"
    )
    for i, h in enumerate(k4_res["top_hits"][:10], 1):
        print(
            f"  #{i}: [{h['part']}] score={h['score']:.4f} ioc={h['ioc']:.4f} "
            f"({h['trans']}, {h['alpha_pair']}, {h['mode_pair']}, p1={h['p1']}, p2={h['p2']}, ok='{h['outer_key']}') "
            f"pt={h['pt']}"
        )

    out_path = HERE / "k4_sandwich_wave_b_results.json"
    out_path.write_text(
        json.dumps({"ctrl_b1": res_b1, "ctrl_b2": res_b2, "real_k4": k4_res}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Saved {out_path}")


if __name__ == "__main__":
    main()
