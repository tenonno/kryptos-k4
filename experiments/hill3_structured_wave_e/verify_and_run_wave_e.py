"""Wave E: Blind synthetic positive controls + Real K4 + Matched K4 Shuffles for
Linear & Affine 3x3 Hill over ALL 26! arbitrary shared secret alphabets pi in S_26:
1. ALL 1,360,832 Involutory 3x3 matrices in GL_3(Z_26) (A^2 = I mod 26).
2. ALL 85,440 invertible small-entry {-1, 0, 1, 2} 3x3 matrices in GL_3(Z_26).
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
BIN = HERE / "hill3_rs" / "target" / "release" / "hill3_structured_exact.exe"
A2I = {ch: i for i, ch in enumerate(STD_ALPHABET)}


def encrypt_hill3(pt: str, x_map: list[int], mat26: list[list[int]], b26: list[int], align: int) -> str:
    inv_x = [""] * 26
    for i, v in enumerate(x_map):
        inv_x[v] = STD_ALPHABET[i]
    out = list(pt)
    pos = align
    while pos + 2 < len(pt):
        pv = [x_map[A2I[pt[pos + j]]] for j in range(3)]
        for r in range(3):
            cv = (sum(mat26[r][j] * pv[j] for j in range(3)) + b26[r]) % 26
            out[pos + r] = inv_x[cv]
        pos += 3
    return "".join(out)


def run_rust(ct: str, linear_only: bool, threads: int = 8) -> dict:
    cmd = [str(BIN), "--ct", ct, "--threads", str(threads)]
    if linear_only:
        cmd.append("--linear-only")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def main() -> None:
    rng = random.Random(20261207)
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Blind Linear positive control 1: Involutory 3x3 matrix mod 26 (A^2 = I) + unknown random 26! alpha
    u, v = [1, 1, 2], [1, 2, 25]
    inv_mat26 = [[((1 if r == c else 0) - 2 * u[r] * v[c]) % 26 for c in range(3)] for r in range(3)]
    true_x = list(range(26))
    rng.shuffle(true_x)
    ct_inv = encrypt_hill3(pt_true, true_x, inv_mat26, [0, 0, 0], align=1)
    r_inv = run_rust(ct_inv, linear_only=True)
    exact_hits_inv = [h for h in r_inv["top_hits"] if h["family"] == "involutory_z26" and h["align"] == 1 and h["mat26"] == inv_mat26]
    assert len(exact_hits_inv) >= 1, f"Failed involutory linear control: {r_inv}"
    h1 = exact_hits_inv[0]
    m1 = sum(1 for i in range(97) if i not in CRIB_CHARS and h1["pt"][i] == pt_true[i])
    k1 = sum(1 for i in range(97) if i not in CRIB_CHARS and h1["pt"][i] != "?")
    print(f"[PASS] Blind Linear Involutory Control (align=1): crt_sat={r_inv['involutory_z26']['crt_sat']}, exact_mat_found=YES, unk_recovered={m1}/{k1}")
    assert m1 == k1 and m1 > 0

    # 2. Blind Linear positive control 2: Small-entry {-1,0,1,2} 3x3 matrix + unknown random 26! alpha
    small_mat26 = [[1, 2, 0], [25, 1, 1], [0, 1, 2]]
    rng.shuffle(true_x)
    ct_sm = encrypt_hill3(pt_true, true_x, small_mat26, [0, 0, 0], align=0)
    r_sm = run_rust(ct_sm, linear_only=True)
    exact_hits_sm = [h for h in r_sm["top_hits"] if h["family"] == "small_entry_z26" and h["align"] == 0 and h["mat26"] == small_mat26]
    assert len(exact_hits_sm) >= 1, f"Failed small-entry linear control: {r_sm}"
    h2 = exact_hits_sm[0]
    m2 = sum(1 for i in range(97) if i not in CRIB_CHARS and h2["pt"][i] == pt_true[i])
    k2 = sum(1 for i in range(97) if i not in CRIB_CHARS and h2["pt"][i] != "?")
    print(f"[PASS] Blind Linear Small-Entry Control (align=0): crt_sat={r_sm['small_entry_z26']['crt_sat']}, exact_mat_found=YES, unk_recovered={m2}/{k2}")
    assert m2 == k2 and m2 > 0

    # 3. Real K4 Linear (exact proof!) & Affine (comparison with 3 matched shuffles)
    k4_lin = run_rust(K4_CIPHERTEXT, linear_only=True)
    k4_aff = run_rust(K4_CIPHERTEXT, linear_only=False)
    print("\n=== REAL K4 LINEAR 3x3 HILL ===")
    print("involutory_z26:", k4_lin["involutory_z26"])
    print("small_entry_z26:", k4_lin["small_entry_z26"])

    print("\n=== REAL K4 AFFINE 3x3 HILL vs 3 SHUFFLES ===")
    print("K4 affine inv_crt_sat:", k4_aff["involutory_z26"]["crt_sat"], "sm_crt_sat:", k4_aff["small_entry_z26"]["crt_sat"],
          "max_score:", k4_aff["top_hits"][0]["score"] if k4_aff["top_hits"] else -999.0)
    shufs = []
    for si in range(1, 4):
        ch = list(K4_CIPHERTEXT)
        rng.shuffle(ch)
        s_lin = run_rust("".join(ch), linear_only=True)
        s_aff = run_rust("".join(ch), linear_only=False)
        print(
            f"  Shuffle {si}: lin=(inv:{s_lin['involutory_z26']['crt_sat']}, sm:{s_lin['small_entry_z26']['crt_sat']}), "
            f"aff=(inv:{s_aff['involutory_z26']['crt_sat']}, sm:{s_aff['small_entry_z26']['crt_sat']}, "
            f"max_sc={s_aff['top_hits'][0]['score'] if s_aff['top_hits'] else -999.0:.4f})"
        )
        shufs.append({"shuffle": si, "linear": {"inv": s_lin["involutory_z26"], "sm": s_lin["small_entry_z26"]},
                      "affine": {"inv_sat": s_aff["involutory_z26"]["crt_sat"], "sm_sat": s_aff["small_entry_z26"]["crt_sat"],
                                 "max_score": s_aff["top_hits"][0]["score"] if s_aff["top_hits"] else -999.0}})

    out = {"k4_linear": k4_lin, "k4_affine": k4_aff, "shuffles": shufs}
    (HERE / "wave_e_hill3_results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[OK] Saved {HERE / 'wave_e_hill3_results.json'}")


if __name__ == "__main__":
    main()
