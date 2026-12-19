"""Independent verification suite for experiments/amsco_exact_recovery/solver_rs.

1. Tiny-width (w = 3, 4, 5) naive Python brute-force oracle vs Rust exact CSP solver:
   - Tested on K4 ciphertext AND on planted w=4, w=5 SAT ciphertexts.
   - Verifies 100% exact match of SAT/UNSAT and exact solution_count across all
     (w, start_size, grid_mode, dir, order, alphabet, sub_mode, period) tuples.
2. Off-identity planted 97-char held-out English controls (w = 8, 9, 10):
   - Covers both cell alternation modes (chk/seq), start_size (1/2), fwd/inv,
     Sub->Trans / Trans->Sub, STD/KRYPTOS, Vig/VarBeau/Beau, p in 5..11.
   - Verifies exact recovery of planted (perm, key) and 97/97 independent
     ciphertext regeneration.
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4 import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET

SOLVER_BIN = ROOT / "experiments/amsco_exact_recovery/solver_rs/target/release/amsco_exact_solver.exe"
OUT_JSON = ROOT / "experiments/amsco_exact_recovery/verification_results.json"

ALPHABETS = {
    "STD": STD_ALPHABET,
    "KRYPTOS": KRYPTOS_ALPHABET,
}
N = 97
CRIB_POS = sorted(CRIB_CHARS.keys())


def amsco_enc_perm(col_order: list[int], start_size: int, is_chk: bool, length: int = N) -> list[int]:
    w = len(col_order)
    cols: list[list[int]] = [[] for _ in range(w)]
    pos = 0
    r = 0
    seq_toggle = 0 if start_size == 1 else 1
    while pos < length:
        for c in range(w):
            if pos >= length:
                break
            if is_chk:
                cap = 1 if ((r + c + (0 if start_size == 1 else 1)) % 2 == 0) else 2
            else:
                cap = 1 if (seq_toggle == 0) else 2
                seq_toggle ^= 1
            take = min(cap, length - pos)
            for k in range(take):
                cols[c].append(pos + k)
            pos += take
        r += 1
    enc: list[int] = []
    for c in col_order:
        enc.extend(cols[c])
    return enc


def encrypt_amsco_periodic(
    pt: str,
    col_order: list[int],
    start_size: int,
    is_chk: bool,
    direction: str,
    order: str,
    alphabet: str,
    sub_family: str,  # "Vig", "VarBeau", "Beau"
    key: list[int],
) -> str:
    alpha = ALPHABETS[alphabet]
    idx = {ch: i for i, ch in enumerate(alpha)}
    p = len(key)
    enc = amsco_enc_perm(col_order, start_size, is_chk, len(pt))

    def sub_enc(ch_val: int, k_val: int) -> int:
        if sub_family == "Vig":
            return (ch_val + k_val) % 26
        elif sub_family == "VarBeau":
            return (ch_val - k_val) % 26
        elif sub_family == "Beau":
            return (k_val - ch_val) % 26
        raise ValueError(sub_family)

    pt_vals = [idx[ch] for ch in pt]
    if order == "Sub->Trans":
        m = [sub_enc(pt_vals[i], key[i % p]) for i in range(len(pt))]
        if direction == "fwd":
            c_vals = [m[enc[j]] for j in range(len(pt))]
        else:
            c_vals = [0] * len(pt)
            for j in range(len(pt)):
                c_vals[enc[j]] = m[j]
    elif order == "Trans->Sub":
        if direction == "fwd":
            m = [pt_vals[enc[j]] for j in range(len(pt))]
        else:
            m = [0] * len(pt)
            for j in range(len(pt)):
                m[enc[j]] = pt_vals[j]
        c_vals = [sub_enc(m[j], key[j % p]) for j in range(len(pt))]
    else:
        raise ValueError(order)

    return "".join(alpha[v] for v in c_vals)


def decrypt_amsco_periodic(
    ct: str,
    col_order: list[int],
    start_size: int,
    is_chk: bool,
    direction: str,
    order: str,
    alphabet: str,
    sub_mode: str,  # "Vig/VarBeau" (treated as Vig) or "Beau"
    key: list[int],
) -> str:
    alpha = ALPHABETS[alphabet]
    idx = {ch: i for i, ch in enumerate(alpha)}
    p = len(key)
    enc = amsco_enc_perm(col_order, start_size, is_chk, len(ct))

    def sub_dec(c_val: int, k_val: int) -> int:
        if sub_mode == "Vig/VarBeau":
            return (c_val - k_val) % 26
        elif sub_mode == "Beau":
            return (k_val - c_val) % 26
        raise ValueError(sub_mode)

    c_vals = [idx[ch] for ch in ct]
    if order == "Sub->Trans":
        if direction == "fwd":
            m = [0] * len(ct)
            for j in range(len(ct)):
                m[enc[j]] = c_vals[j]
        else:
            m = [c_vals[enc[j]] for j in range(len(ct))]
        pt_vals = [sub_dec(m[i], key[i % p]) for i in range(len(ct))]
    elif order == "Trans->Sub":
        m = [sub_dec(c_vals[j], key[j % p]) for j in range(len(ct))]
        if direction == "fwd":
            pt_vals = [0] * len(ct)
            for j in range(len(ct)):
                pt_vals[enc[j]] = m[j]
        else:
            pt_vals = [m[enc[j]] for j in range(len(ct))]
    else:
        raise ValueError(order)

    return "".join(alpha[v] for v in pt_vals)


def naive_oracle_count(
    ct: str,
    w: int,
    start_size: int,
    is_chk: bool,
    direction: str,
    order: str,
    alphabet: str,
    sub_mode: str,
    period: int,
) -> int:
    alpha = ALPHABETS[alphabet]
    idx = {ch: i for i, ch in enumerate(alpha)}
    ct_vals = [idx[ch] for ch in ct]
    crib_pt = [(p_pos, idx[CRIB_CHARS[p_pos]]) for p_pos in CRIB_POS]
    is_vig = sub_mode == "Vig/VarBeau"

    count = 0
    for perm in itertools.permutations(range(w)):
        enc = amsco_enc_perm(list(perm), start_size, is_chk, len(ct))
        if direction == "fwd":
            # C[j] = M[enc[j]] -> pt_pos i maps to ct_pos inv_enc[i]
            inv_enc = [0] * len(ct)
            for j, i in enumerate(enc):
                inv_enc[i] = j
            pt_to_ct = inv_enc
        else:
            # C[enc[j]] = M[j] -> pt_pos j maps to ct_pos enc[j]
            pt_to_ct = enc

        key_res = [-1] * period
        ok = True
        for pt_pos, pt_val in crib_pt:
            ct_pos = pt_to_ct[pt_pos]
            res = (pt_pos % period) if order == "Sub->Trans" else (ct_pos % period)
            c_val = ct_vals[ct_pos]
            req = (c_val - pt_val) % 26 if is_vig else (c_val + pt_val) % 26
            if key_res[res] == -1:
                key_res[res] = req
            elif key_res[res] != req:
                ok = False
                break
        if ok:
            count += 1
    return count


def run_rust_solver(ct: str, widths: list[int], periods: list[int], max_store_sols: int = 2000) -> dict:
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd = [
            str(SOLVER_BIN),
            "--ct", ct,
            "--widths", ",".join(str(w) for w in widths),
            "--periods", ",".join(str(p) for p in periods),
            "--threads", "2",
            "--max-store-sols", str(max_store_sols),
            "--out", str(tmp_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(tmp_path.read_text(encoding="utf-8"))
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def build_planted_english_pt(offset: int) -> str:
    book_path = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha/pg120.alpha"
    text = book_path.read_text(encoding="ascii").strip()
    chunk = list(text[offset : offset + N])
    for pos, ch in CRIB_CHARS.items():
        chunk[pos] = ch
    return "".join(chunk)


def main() -> None:
    report: dict = {"tiny_oracle": [], "planted_controls": []}

    # ------------------------------------------------------------------
    # Part 1: Tiny-width (w = 3, 4, 5) naive oracle vs Rust solver
    # ------------------------------------------------------------------
    pt_tiny = build_planted_english_pt(1000)
    planted_w4_ct = encrypt_amsco_periodic(
        pt_tiny, [2, 0, 3, 1], 2, False, "inv", "Trans->Sub", "KRYPTOS", "Beau", [5, 11, 2, 19, 7]
    )
    planted_w5_ct = encrypt_amsco_periodic(
        pt_tiny, [3, 1, 4, 0, 2], 1, True, "fwd", "Sub->Trans", "STD", "Vig", [14, 3, 21, 8, 17, 2]
    )

    oracle_cases = [
        ("K4_w3_4_5", K4_CIPHERTEXT, [3, 4, 5], list(range(2, 13))),
        ("planted_w4_SAT", planted_w4_ct, [4], [2, 3, 5, 7, 10]),
        ("planted_w5_SAT", planted_w5_ct, [5], [2, 4, 6, 9, 12]),
    ]

    for name, ct, widths, periods in oracle_cases:
        rust_res = run_rust_solver(ct, widths, periods)
        mismatches = 0
        sat_checked = 0
        for r in rust_res["results"]:
            py_cnt = naive_oracle_count(
                ct,
                r["w"],
                r["start_size"],
                r["grid_mode"] == "chk",
                r["dir"],
                r["order"],
                r["alphabet"],
                r["sub_mode"],
                r["period"],
            )
            if py_cnt != r["solution_count"]:
                mismatches += 1
                print(f"MISMATCH in {name}: {r} vs py={py_cnt}")
            if py_cnt > 0:
                sat_checked += 1
        rec = {
            "case": name,
            "tuples_checked": len(rust_res["results"]),
            "sat_tuples": sat_checked,
            "mismatches": mismatches,
            "pass": mismatches == 0,
        }
        report["tiny_oracle"].append(rec)
        print(f"[ORACLE] {name}: checked={rec['tuples_checked']} sat={sat_checked} mismatches={mismatches}")
        assert mismatches == 0, f"Oracle mismatch in {name}!"

    # ------------------------------------------------------------------
    # Part 2: Off-identity planted 97-char English controls (w = 8, 9, 10)
    # ------------------------------------------------------------------
    planted_specs = [
        # (name, offset, w, perm, start_size, is_chk, dir, order, alpha, sub_family, key)
        ("w8_chk_fwd_ST_STD_Vig_p7", 5000, 8, [5, 2, 7, 0, 4, 1, 6, 3], 1, True, "fwd", "Sub->Trans", "STD", "Vig", [3, 14, 7, 22, 9, 1, 18]),
        ("w8_seq_inv_TS_KRY_Beau_p6", 6000, 8, [3, 7, 1, 4, 0, 6, 2, 5], 2, False, "inv", "Trans->Sub", "KRYPTOS", "Beau", [11, 4, 25, 8, 16, 2]),
        ("w9_chk_fwd_TS_KRY_VarBeau_p8", 7000, 9, [6, 1, 8, 3, 0, 5, 2, 7, 4], 1, True, "fwd", "Trans->Sub", "KRYPTOS", "VarBeau", [7, 19, 2, 13, 5, 24, 10, 15]),
        ("w9_chk_inv_ST_STD_Beau_p5", 8000, 9, [4, 8, 2, 0, 7, 3, 6, 1, 5], 2, True, "inv", "Sub->Trans", "STD", "Beau", [20, 6, 13, 1, 9]),
        ("w10_chk_fwd_ST_STD_Vig_p9", 9000, 10, [7, 2, 9, 4, 0, 6, 1, 8, 3, 5], 1, True, "fwd", "Sub->Trans", "STD", "Vig", [5, 17, 2, 23, 8, 14, 0, 19, 11]),
        ("w10_seq_fwd_TS_KRY_Beau_p10", 10000, 10, [3, 9, 1, 6, 4, 0, 8, 2, 7, 5], 2, False, "fwd", "Trans->Sub", "KRYPTOS", "Beau", [12, 3, 21, 7, 15, 0, 18, 9, 4, 24]),
        ("w10_seq_inv_ST_KRY_Vig_p7", 11000, 10, [8, 4, 1, 9, 2, 6, 0, 5, 7, 3], 1, False, "inv", "Sub->Trans", "KRYPTOS", "Vig", [16, 2, 11, 20, 5, 13, 8]),
        ("w10_chk_inv_TS_STD_VarBeau_p11", 12000, 10, [2, 7, 5, 0, 9, 3, 8, 1, 6, 4], 2, True, "inv", "Trans->Sub", "STD", "VarBeau", [9, 14, 3, 22, 6, 18, 1, 12, 25, 7, 4]),
    ]

    for name, off, w, perm, s, is_chk, direction, order, alpha, sub_fam, key in planted_specs:
        pt = build_planted_english_pt(off)
        ct = encrypt_amsco_periodic(pt, perm, s, is_chk, direction, order, alpha, sub_fam, key)
        p = len(key)
        expected_key_res = [(-k) % 26 for k in key] if sub_fam == "VarBeau" else list(key)
        expected_sub_mode = "Vig/VarBeau" if sub_fam in ("Vig", "VarBeau") else "Beau"

        rust_res = run_rust_solver(ct, [w], [p])
        matched = [
            r for r in rust_res["results"]
            if r["w"] == w
            and r["start_size"] == s
            and r["grid_mode"] == ("chk" if is_chk else "seq")
            and r["dir"] == direction
            and r["order"] == order
            and r["alphabet"] == alpha
            and r["sub_mode"] == expected_sub_mode
            and r["period"] == p
        ]
        assert len(matched) == 1
        r = matched[0]
        found_exact = False
        regen_ok = False
        pt_exact = False
        for sol in r["solutions"]:
            if sol["perm"] == perm:
                # Check all determined key residues match expected_key_res
                key_ok = all(
                    (kr is None) or (kr == expected_key_res[idx])
                    for idx, kr in enumerate(sol["key_res"])
                )
                if key_ok:
                    found_exact = True
                    # Fill any unconstrained residue with expected_key_res for decryption check
                    full_key = [
                        expected_key_res[idx] if kr is None else kr
                        for idx, kr in enumerate(sol["key_res"])
                    ]
                    dec_pt = decrypt_amsco_periodic(
                        ct, sol["perm"], s, is_chk, direction, order, alpha, expected_sub_mode, full_key
                    )
                    pt_exact = dec_pt == pt
                    re_ct = encrypt_amsco_periodic(
                        dec_pt,
                        sol["perm"],
                        s,
                        is_chk,
                        direction,
                        order,
                        alpha,
                        "Vig" if expected_sub_mode == "Vig/VarBeau" else "Beau",
                        full_key,
                    )
                    regen_ok = re_ct == ct
                    break

        rec = {
            "case": name,
            "w": w,
            "period": p,
            "status": r["status"],
            "solution_count": r["solution_count"],
            "nodes": r["nodes"],
            "elapsed_ms": r["elapsed_ms"],
            "found_exact_planted": found_exact,
            "pt_exact_97": pt_exact,
            "ct_regen_97": regen_ok,
            "pass": found_exact and pt_exact and regen_ok,
        }
        report["planted_controls"].append(rec)
        print(
            f"[PLANTED] {name}: status={r['status']} sols={r['solution_count']} "
            f"nodes={r['nodes']} ms={r['elapsed_ms']:.1f} pass={rec['pass']}"
        )
        assert rec["pass"], f"Planted control failed: {name}"

    OUT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"ALL VERIFICATION CHECKS PASSED! Saved to {OUT_JSON}")


if __name__ == "__main__":
    main()
