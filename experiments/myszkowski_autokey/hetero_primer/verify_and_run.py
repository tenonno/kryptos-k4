"""Wave A: Blind synthetic positive controls (L != w) + Exact Real K4 scan for
Tied-Column Myszkowski (150,311 routes: w=4..7 all arbitrary + w=8..16 all dict/sculpture)
x Arbitrary Unknown-Primer PT/CT-Autokey (ALL primer lengths L = 1..16, all 26^L primers).
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.myszkowski_recovery.run_myszkowski import myszkowski_perm
from experiments.myszkowski_autokey.run_myszkowski_autokey import autokey_decrypt_scalar, autokey_encrypt_scalar

HERE = Path(__file__).resolve().parent
BIN = HERE / "hetero_rs" / "target" / "release" / "mysz_hetero_autokey.exe"
ROUTES_BIN = HERE / "mysz_routes.bin"
ROUTES_META = HERE / "mysz_routes_meta.tsv"


def load_meta() -> list[tuple[int, int, str, tuple[int, ...]]]:
    out = []
    with ROUTES_META.open(encoding="utf-8") as f:
        for line in f:
            idx_s, w_s, label, wo_s = line.strip().split("\t")
            out.append((int(idx_s), int(w_s), label, tuple(int(x) for x in wo_s.split(","))))
    return out


def encrypt_mysz_autokey(
    pt: str,
    wo: tuple[int, ...],
    primer: str,
    ak_type: str,  # "PT" or "CT"
    alpha: str,
    mode: str,     # "Vig", "Beau", "VarBeau"
    order: str,    # "Sub->Trans", "Trans->Sub"
    direction: str # "fwd", "inv"
) -> str:
    amap = {ch: i for i, ch in enumerate(alpha)}
    pt_idx = [amap[ch] for ch in pt]
    pr_idx = [amap[ch] for ch in primer]
    perm = myszkowski_perm(wo, len(pt))
    inv = [0] * len(pt)
    for j, orig in enumerate(perm):
        inv[orig] = j
    t_arr = perm if direction == "fwd" else inv
    ak_m = "pt" if ak_type == "PT" else "ct"
    mode_m = "var" if mode == "VarBeau" else mode.lower()
    if order == "Sub->Trans":
        mid = autokey_encrypt_scalar(pt_idx, pr_idx, ak_m, mode_m)
        out = [mid[i] for i in t_arr]
    else:
        mid = [pt_idx[i] for i in t_arr]
        out = autokey_encrypt_scalar(mid, pr_idx, ak_m, mode_m)
    return "".join(alpha[x] for x in out)


def run_rust(ct: str, max_lag: int = 16, threads: int = 8) -> dict:
    out = subprocess.check_output(
        [str(BIN), "--routes-bin", str(ROUTES_BIN), "--ct", ct, "--max-lag", str(max_lag), "--threads", str(threads)],
        text=True,
    )
    return json.loads(out)


def main() -> None:
    meta = load_meta()
    rng = random.Random(20261207)
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Four blind synthetic positive controls with L != w
    print("=== 1. BLIND SYNTHETIC POSITIVE CONTROLS (L != w, 115,438,848 checks each) ===")
    # Pick 4 distinct routes from meta (w=7, w=10, w=6, w=12)
    r_w7 = next(m for m in meta if m[1] == 7 and m[0] > 5000)
    r_w10 = next(m for m in meta if m[1] == 10 and "PALIMPSEST" in m[2])
    r_w6 = next(m for m in meta if m[1] == 6 and m[0] > 1000)
    r_w12 = next(m for m in meta if m[1] == 12)

    controls = [
        (r_w7, "PT", "Sub->Trans", "fwd", "KRYPTOS", "Vig", 11),
        (r_w10, "CT", "Trans->Sub", "inv", "STD", "Beau", 6),
        (r_w6, "PT", "Trans->Sub", "fwd", "STD", "VarBeau", 13),
        (r_w12, "CT", "Sub->Trans", "inv", "KRYPTOS", "Vig", 5),
    ]
    ctrl_out = []
    for ci, (rm, ak_type, order, direction, alpha_name, mode, lag) in enumerate(controls, 1):
        r_idx, w, label, wo = rm
        alpha = KRYPTOS_ALPHABET if alpha_name == "KRYPTOS" else STD_ALPHABET
        primer = "".join(rng.choice(alpha) for _ in range(lag))
        ct = encrypt_mysz_autokey(pt_true, wo, primer, ak_type, alpha, mode, order, direction)
        res = run_rust(ct, max_lag=16, threads=8)
        matched = [
            s for s in res["survivors"]
            if s["route_idx"] == r_idx and s["ak_type"] == ak_type and s["order"] == order
            and s["dir"] == direction and s["alpha"] == alpha_name and s["mode"] == mode and s["lag"] == lag
        ]
        assert len(matched) == 1, f"Control {ci} failed to recover exact route/lag: {res}"
        print(
            f"[PASS] Control {ci} ({label} w={w}, L={lag}, {ak_type}, {order}, {direction}, {alpha_name}, {mode}): "
            f"wall={res['elapsed_s']:.2f}s, total_survivors={res['survivor_count']}, exact_match=1/1"
        )
        ctrl_out.append({
            "control": ci,
            "route": label,
            "w": w,
            "lag": lag,
            "ak_type": ak_type,
            "order": order,
            "dir": direction,
            "alpha": alpha_name,
            "mode": mode,
            "elapsed_s": res["elapsed_s"],
            "total_survivors": res["survivor_count"],
        })

    # 2. Real K4 exact scan across ALL 150,311 routes x L=1..16 x 48 settings
    print("\n=== 2. REAL K4 EXACT SCAN (115,438,848 exact checks) ===")
    k4_res = run_rust(K4_CIPHERTEXT, max_lag=16, threads=8)
    print(
        f"K4 DONE: wall={k4_res['elapsed_s']:.2f}s, n_routes={k4_res['n_routes']}, "
        f"total_checks={k4_res['total_checks']:,}, survivors={k4_res['survivor_count']}"
    )
    for s in k4_res["survivors"][:20]:
        rm = meta[s["route_idx"]]
        s["route_label"] = rm[2]
        s["w"] = rm[1]
        print("  SURVIVOR:", s)

    out_json = HERE / "k4_mysz_hetero_results.json"
    out_json.write_text(
        json.dumps({"controls": ctrl_out, "real_k4": k4_res}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"[OK] Saved {out_json}")


if __name__ == "__main__":
    main()
