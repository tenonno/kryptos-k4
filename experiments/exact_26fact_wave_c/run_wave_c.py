"""Wave C: Exact 26! Alphabet Algebraic CRT Verification for:
- Part C1: Quagmire III Progressive Key (p = 1..8, ALL delta in 0..25, {Vig, Beau}, ALL 26! alphabets).
- Part C2: K1/K2/K3 Plaintext & Ciphertext Running Key (all 2,688 forward & reverse 97-char windows,
  {Vig, Beau, VarBeau}, ALL 26! alphabets + all 26 indicator shifts).

Predicted unknown positions:
- Part C1: Any valid bijection pi in S_26 determines all periodic base shifts k_r for occupied
  residue classes and immediately predicts 65..73 of K4's 73 unknown positions.
- Part C2: Any valid bijection pi in S_26 immediately predicts ALL 73/73 unknown K4 positions.
"""

from __future__ import annotations

import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET
from k4.k123 import K1_CIPHERTEXT, K2_CIPHERTEXT_RAW, K3_CIPHERTEXT_RAW, decrypt_k1, decrypt_k2, decrypt_k3_steps

# Reuse exact GF(2) + GF(13) + CRT solver from quagmire_autokey_exact
sys.path.insert(0, str(ROOT / "experiments" / "quagmire_autokey_exact"))
from solve_quagmire_autokey_exact import (
    A2I,
    combine_crt_used,
    solve_gf13_used,
    solve_gf2_used,
    solve_system_z26,
)

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Part C1: Quagmire III Progressive Key (exact 26! via residue differences)
# ---------------------------------------------------------------------------

def build_progressive_diff_eqs(
    ct: str,
    cribs: dict[int, str],
    period: int,
    mode: str,   # "Vig" or "Beau"
    delta_val: int,
) -> tuple[list[list[int]], list[int]]:
    """Within each residue class r = pos % period, anchor at first crib pos0;
    for each subsequent crib pos in the same residue class:
      Vig:  (x[C_pos] - x[P_pos]) - (x[C_pos0] - x[P_pos0]) == delta * ((pos - pos0) // p)
      Beau: (x[C_pos] + x[P_pos]) - (x[C_pos0] + x[P_pos0]) == delta * ((pos - pos0) // p)
    """
    by_res: dict[int, list[tuple[int, str]]] = defaultdict(list)
    for pos, ch in sorted(cribs.items()):
        by_res[pos % period].append((pos, ch))

    rows: list[list[int]] = []
    rhs: list[int] = []
    for r, items in sorted(by_res.items()):
        if len(items) < 2:
            continue
        p0, ch0 = items[0]
        c0 = A2I[ct[p0]]
        x0 = A2I[ch0]
        for pos, ch in items[1:]:
            ci = A2I[ct[pos]]
            xi = A2I[ch]
            row = [0] * 26
            if mode == "Vig":
                row[ci] += 1
                row[xi] -= 1
                row[c0] -= 1
                row[x0] += 1
            else:  # Beau
                row[ci] += 1
                row[xi] += 1
                row[c0] -= 1
                row[x0] -= 1
            step_diff = (pos - p0) // period
            rows.append(row)
            rhs.append((delta_val * step_diff) % 26)
    return rows, rhs


def encrypt_q3_progressive(pt: str, x_map: list[int], key_vals: list[int], delta: int, mode: str) -> str:
    inv_x = [""] * 26
    for i, v in enumerate(x_map):
        inv_x[v] = STD_ALPHABET[i]
    p = len(key_vals)
    out = []
    for i, ch in enumerate(pt):
        pv = x_map[A2I[ch]]
        kv = (key_vals[i % p] + delta * (i // p)) % 26
        cv = (pv + kv) % 26 if mode == "Vig" else (kv - pv) % 26
        out.append(inv_x[cv])
    return "".join(out)


def decrypt_q3_progressive_partial(
    ct: str,
    cribs: dict[int, str],
    partial_x: dict[int, int],
    period: int,
    delta: int,
    mode: str,
) -> str:
    inv_x = {v: STD_ALPHABET[k] for k, v in partial_x.items()}
    # Recover base k_r from cribs
    k_res: dict[int, int] = {}
    for pos, ch in cribs.items():
        ci, pi = A2I[ct[pos]], A2I[ch]
        cv, pv = partial_x[ci], partial_x[pi]
        tot_k = (cv - pv) % 26 if mode == "Vig" else (cv + pv) % 26
        kr = (tot_k - delta * (pos // period)) % 26
        r = pos % period
        if r in k_res and k_res[r] != kr:
            return "?" * len(ct)
        k_res[r] = kr
    out = []
    for i, ch in enumerate(ct):
        r = i % period
        ci = A2I[ch]
        if r not in k_res or ci not in partial_x:
            out.append("?")
            continue
        kv = (k_res[r] + delta * (i // period)) % 26
        cv = partial_x[ci]
        pv = (cv - kv) % 26 if mode == "Vig" else (kv - cv) % 26
        out.append(inv_x.get(pv, "?"))
    return "".join(out)


def solve_progressive_exact(ct: str, cribs: dict[int, str], period: int, mode: str) -> dict:
    """Solve Quagmire III Progressive Key over ALL 26! alphabets and ALL delta in 0..25.
    By scaling gauge in GF(13), delta_13 in {0, 1} covers ALL 13 residues mod 13!
    In GF(2), delta_2 in {0, 1} covers both parities.
    """
    any_large = False
    sat_details = []
    for d2 in (0, 1):
        rows2, rhs2 = build_progressive_diff_eqs(ct, cribs, period, mode, d2)
        st2, used, m2_list = solve_gf2_used(rows2, [v % 2 for v in rhs2], max_dim=18)
        if st2 == "TOO_LARGE":
            any_large = True
            continue
        if st2 != "SAT":
            continue
        for d13 in (0, 1):
            rows13, rhs13 = build_progressive_diff_eqs(ct, cribs, period, mode, d13)
            st13, used13, v13_list = solve_gf13_used(
                rows13, [v % 13 for v in rhs13], homogeneous=(d13 == 0), max_enum=300_000
            )
            assert used == used13
            if st13 == "TOO_LARGE":
                any_large = True
                continue
            if st13 != "SAT":
                continue
            bijs = combine_crt_used(used, m2_list, v13_list)
            if bijs:
                delta_canon = (13 * d2 + 14 * d13) % 26
                sat_details.append({"d2": d2, "d13": d13, "delta_canon": delta_canon, "bijs": bijs, "n_used": len(used)})
    if sat_details:
        return {"status": "SAT", "details": sat_details}
    if any_large:
        return {"status": "TOO_LARGE", "details": []}
    return {"status": "UNSAT", "details": []}


# ---------------------------------------------------------------------------
# Part C2: K1/K2/K3 Running Key over ALL 26! arbitrary alphabets
# ---------------------------------------------------------------------------

def build_rk_eqs(ct: str, cribs: dict[int, str], rk_win: str, mode: str) -> tuple[list[list[int]], list[int]]:
    rows, rhs = [], []
    for pos, p_ch in sorted(cribs.items()):
        ci, pi, ki = A2I[ct[pos]], A2I[p_ch], A2I[rk_win[pos]]
        row = [0] * 26
        if mode == "Vig":
            row[ci] += 1; row[pi] -= 1; row[ki] -= 1
        elif mode == "Beau":
            row[ci] += 1; row[pi] += 1; row[ki] -= 1
        else:
            row[ci] += 1; row[pi] -= 1; row[ki] += 1
        rows.append(row); rhs.append(0)
    return rows, rhs


def encrypt_q3_rk(pt: str, rk_win: str, x_map: list[int], mode: str) -> str:
    inv_x = [""] * 26
    for i, v in enumerate(x_map):
        inv_x[v] = STD_ALPHABET[i]
    out = []
    for p_ch, k_ch in zip(pt, rk_win):
        pv, kv = x_map[A2I[p_ch]], x_map[A2I[k_ch]]
        cv = (pv + kv) % 26 if mode == "Vig" else ((kv - pv) % 26 if mode == "Beau" else (pv - kv) % 26)
        out.append(inv_x[cv])
    return "".join(out)


def decrypt_q3_rk_partial(ct: str, rk_win: str, partial_x: dict[int, int], mode: str) -> str:
    inv_x = {v: STD_ALPHABET[k] for k, v in partial_x.items()}
    out = []
    for c_ch, k_ch in zip(ct, rk_win):
        ci, ki = A2I[c_ch], A2I[k_ch]
        if ci not in partial_x or ki not in partial_x:
            out.append("?")
            continue
        cv, kv = partial_x[ci], partial_x[ki]
        pv = (cv - kv) % 26 if mode == "Vig" else ((kv - cv) % 26 if mode == "Beau" else (cv + kv) % 26)
        out.append(inv_x.get(pv, "?"))
    return "".join(out)


def get_k123_streams() -> list[tuple[str, str]]:
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k3_pt = decrypt_k3_steps()["plaintext"]
    k1_ct = K1_CIPHERTEXT
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k3_ct = K3_CIPHERTEXT_RAW.replace("?", "")
    pt_all = k1_pt + k2_pt + k3_pt
    ct_all = k1_ct + k2_ct + k3_ct
    return [
        ("K123_PT_fwd", pt_all),
        ("K123_PT_rev", pt_all[::-1]),
        ("K123_CT_fwd", ct_all),
        ("K123_CT_rev", ct_all[::-1]),
    ]


def main() -> None:
    rng = random.Random(20261207)
    base_pt = list("BETWEENSHADINGANDTHEAEASTNORTHEASTOFTHESECRETUNDERGROUNDPASSAGETOBERLINCLOCKINTHECENTEROFTHESQUARE"[:97])
    for idx, ch in CRIB_CHARS.items():
        base_pt[idx] = ch
    pt_true = "".join(base_pt)

    # 1. Blind synthetic positive controls for C1 (Progressive Q3 with random 26! alphabet)
    print("=== 1. BLIND POSITIVE CONTROLS (Wave C1: 26! Progressive Q3) ===")
    for ci, (p, delta, mode) in enumerate([(4, 7, "Vig"), (5, 11, "Beau"), (6, 3, "Vig")], 1):
        true_x = list(range(26))
        rng.shuffle(true_x)
        kv = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_q3_progressive(pt_true, true_x, kv, delta, mode)
        res = solve_progressive_exact(ct, CRIB_CHARS, p, mode)
        assert res["status"] == "SAT", f"C1 control {ci} failed: {res}"
        best_m, best_k = 0, 0
        for det in res["details"]:
            for pb in det["bijs"]:
                dec = decrypt_q3_progressive_partial(ct, CRIB_CHARS, pb, p, det["delta_canon"], mode)
                m = sum(1 for i in range(97) if dec[i] == pt_true[i])
                k = sum(1 for ch in dec if ch != "?")
                if m > best_m:
                    best_m, best_k = m, k
        print(f"[PASS] C1 Control {ci} (p={p}, delta={delta}, {mode}): recovered={best_m}/{best_k} (of 97)")
        assert best_m == best_k and best_m >= 55

    # 2. Blind synthetic positive control for C2 (K123 Running Key with random 26! alphabet)
    print("\n=== 2. BLIND POSITIVE CONTROL (Wave C2: 26! K123 Running Key) ===")
    streams = get_k123_streams()
    rk_win = streams[0][1][150:150 + 97]
    true_x = list(range(26))
    rng.shuffle(true_x)
    ct_rk = encrypt_q3_rk(pt_true, rk_win, true_x, "Vig")
    rows, rhs = build_rk_eqs(ct_rk, CRIB_CHARS, rk_win, "Vig")
    res_rk = solve_system_z26(rows, rhs, homogeneous=True)
    assert res_rk["status"] == "SAT"
    dec_rk = decrypt_q3_rk_partial(ct_rk, rk_win, res_rk["bijections"][0], "Vig")
    m_rk = sum(1 for i in range(97) if dec_rk[i] == pt_true[i])
    k_rk = sum(1 for ch in dec_rk if ch != "?")
    print(f"[PASS] C2 Control (K123_PT_fwd[150:247], Vig, unknown 26! alpha): recovered={m_rk}/{k_rk} (of 97)")
    assert m_rk == k_rk and m_rk >= 65

    # 3. Real K4 Part C1: Progressive Q3 p = 1..8 x {Vig, Beau} x ALL delta=0..25 x ALL 26! alphabets
    print("\n=== 3. REAL K4 PART C1: 26! PROGRESSIVE QUAGMIRE III (p=1..8) ===")
    t0 = time.perf_counter()
    c1_results = []
    for p in range(1, 9):
        for mode in ("Vig", "Beau"):
            r = solve_progressive_exact(K4_CIPHERTEXT, CRIB_CHARS, p, mode)
            print(f"  p={p}, {mode}: {r['status']} (sat_groups={len(r['details'])})")
            c1_results.append({"period": p, "mode": mode, "status": r["status"], "sat_groups": len(r["details"])})
    c1_s = round(time.perf_counter() - t0, 3)

    # 4. Real K4 Part C2: K1/K2/K3 PT & CT Running Keys (all 2,688 windows x 3 modes = 8,064 settings x 26!)
    print("\n=== 4. REAL K4 PART C2: 26! K1/K2/K3 RUNNING KEYS (8,064 settings) ===")
    t1 = time.perf_counter()
    c2_counts: dict[str, int] = {}
    c2_sat = []
    total_wins = 0
    for sname, text in streams:
        for off in range(len(text) - 97 + 1):
            win = text[off:off + 97]
            total_wins += 1
            for mode in ("Vig", "Beau", "VarBeau"):
                rows, rhs = build_rk_eqs(K4_CIPHERTEXT, CRIB_CHARS, win, mode)
                r = solve_system_z26(rows, rhs, homogeneous=True)
                st = r["status"]
                c2_counts[st] = c2_counts.get(st, 0) + 1
                if st == "SAT":
                    c2_sat.append({"stream": sname, "offset": off, "mode": mode, "bijs": len(r["bijections"])})
    c2_s = round(time.perf_counter() - t1, 3)
    print(f"K4 C2 DONE: windows={total_wins}, settings={total_wins*3}, wall={c2_s}s, counts={c2_counts}, sat={len(c2_sat)}")

    out = {
        "part_c1_progressive": {"elapsed_s": c1_s, "results": c1_results},
        "part_c2_k123_rk": {"elapsed_s": c2_s, "windows": total_wins, "settings": total_wins * 3, "counts": c2_counts, "sat": c2_sat},
    }
    (HERE / "wave_c_results.json").write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[OK] Saved {HERE / 'wave_c_results.json'}")


if __name__ == "__main__":
    main()
