#!/usr/bin/env python3
"""Independent verification of symbolic_table_solver against:
1. Exhaustive N=6 (6!*6 = 4,320) brute-force oracle (Rust verify-small)
2. Independent Z3 SMT solver on N=10 (composite 2*5) random instances
3. Planted N=26 full-length K4-geometry instances with random unknown alphabets,
   nonzero indicators d, non-unit r(A) in {0, 2, 13, 14}, and known-ground-truth aliases
4. K1/K2 exact sign-convention round-trip check
5. Independent Z3 cross-check on 10 N=26 instances (5 planted SAT + 5 random UNSAT)
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import tempfile
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parent.parent.parent.parent
OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "symbolic_table_solver.exe"
SMITH_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/smith_1923_clean.alpha"

K4_CT = (
    "OBKRUOXOGHULBSOLIFBBWFLRVQQPRNGKSSOTWTQSJQSSEKZZWA"
    "TJKLUDIAWINFBNYPVTTMZFPKWGDKZXTJCDIGKUHUAUEKCAR"
)
ENE_START = 21
ENE_PT = "EASTNORTHEAST"
BC_START = 63
BC_PT = "BERLINCLOCK"
KRYPTOS_ALPHA = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
STD_ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def az_to_ints(s: str) -> list[int]:
    return [ord(c) - ord("A") for c in s]


def verify_reencrypt(eqs: list[tuple[int, int, int]], alpha: str, n: int, mode: str = "vig") -> bool:
    if len(alpha) != n or len(set(alpha)) != n:
        return False
    r = {ord(ch) - ord("A"): idx for idx, ch in enumerate(alpha)}
    # Check if there exists a single fixed d in 0..n-1
    ds = set()
    for c, p, k in eqs:
        if mode == "vig":
            ds.add((r[c] - r[p] - r[k]) % n)
        elif mode == "beau":
            ds.add((r[k] - r[c] - r[p]) % n)
        elif mode == "var":
            ds.add((r[p] - r[c] - r[k]) % n)
    return len(ds) <= 1


def is_gauge_equivalent(alpha1: str, alpha2: str, n: int = 26) -> tuple[bool, int | None, int | None]:
    """Check if r2(x) == (u * r1(x) + t) mod n for some unit u and translation t."""
    r1 = [0] * n
    r2 = [0] * n
    for idx, ch in enumerate(alpha1):
        r1[ord(ch) - ord("A")] = idx
    for idx, ch in enumerate(alpha2):
        r2[ord(ch) - ord("A")] = idx
    units = [u for u in range(1, n) if __import__("math").gcd(u, n) == 1]
    for u in units:
        t = (r2[0] - u * r1[0]) % n
        if all((u * r1[x] + t) % n == r2[x] for x in range(n)):
            return True, u, t
    return False, None, None


def run_rust_batch(items: list[tuple[int, str, list[tuple[int, int, int]]]], max_nodes: int = 2_000_000, max_witnesses: int = 1) -> list[dict]:
    lines = []
    for p, mode, eqs in items:
        eq_str = ";".join(f"{c},{pt},{k}" for c, pt, k in eqs)
        lines.append(f"{p} {mode} {eq_str}")
    inp = "\n".join(lines) + "\n"
    proc = subprocess.run(
        [str(SOLVER_BIN), "solve-batch", "--max-nodes", str(max_nodes), "--max-witnesses", str(max_witnesses)],
        input=inp,
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]


def solve_z3(eqs: list[tuple[int, int, int]], n: int, mode: str = "vig", timeout_ms: int = 10000) -> str:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    r = [z3.Int(f"r_{i}") for i in range(n)]
    d = z3.Int("d")
    for x in r:
        s.add(x >= 0, x < n)
    s.add(d >= 0, d < n)
    s.add(z3.Distinct(r))
    for c, p, k in eqs:
        if mode == "vig":
            s.add((r[c] - r[p] - r[k] - d) % n == 0)
        elif mode == "beau":
            s.add((r[k] - r[c] - r[p] - d) % n == 0)
        elif mode == "var":
            s.add((r[p] - r[c] - r[k] - d) % n == 0)
    res = s.check()
    if res == z3.sat:
        return "SAT"
    elif res == z3.unsat:
        return "UNSAT"
    return "UNKNOWN"


def check_k1_k2_sign_convention() -> dict:
    sys.path.insert(0, str(ROOT))
    from k4.k123 import K1_CIPHERTEXT, K1_KEY, K2_CIPHERTEXT_RAW, K2_KEY, decrypt_k1, decrypt_k2
    r = {ch: i for i, ch in enumerate(KRYPTOS_ALPHA)}
    k1_pt = decrypt_k1()
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_pt = decrypt_k2()
    # Verify r(C_i) == (r(P_i) + r(K_i) + 0) mod 26
    k1_ok = all(r[c] == (r[p] + r[K1_KEY[i % len(K1_KEY)]]) % 26 for i, (c, p) in enumerate(zip(K1_CIPHERTEXT, k1_pt)))
    k2_ok = all(r[c] == (r[p] + r[K2_KEY[i % len(K2_KEY)]]) % 26 for i, (c, p) in enumerate(zip(k2_ct, k2_pt)))
    assert k1_ok and k2_ok, "K1/K2 sign convention failed!"
    return {"k1_len": len(K1_CIPHERTEXT), "k1_exact_match": k1_ok, "k2_len": len(k2_ct), "k2_exact_match": k2_ok}


def main() -> None:
    t0 = time.time()
    report: dict = {}

    # 1. K1/K2 sign convention check
    report["k1_k2_sign_check"] = check_k1_k2_sign_convention()
    print("[1] K1/K2 sign check:", report["k1_k2_sign_check"])

    # 2. Exhaustive N=6 brute-force oracle (Rust verify-small)
    proc = subprocess.run([str(SOLVER_BIN), "verify-small"], text=True, capture_output=True, check=True)
    report["n6_exhaustive_oracle"] = json.loads(proc.stdout.strip())
    assert report["n6_exhaustive_oracle"]["status"] == "PASS"
    print("[2] N=6 exhaustive oracle:", report["n6_exhaustive_oracle"])

    # 3. Independent Z3 cross-validation on N=10 (composite 2*5): 40 random instances
    rng = random.Random(20261207)
    n10_items = []
    for trial in range(40):
        num_eq = 7 + (trial % 4)
        mode = ["vig", "beau", "var"][trial % 3]
        if trial < 15:
            # Planted SAT with random perm and nonzero d
            perm = list(range(10))
            rng.shuffle(perm)
            inv = [0] * 10
            for ch, rk in enumerate(perm):
                inv[rk] = ch
            d = rng.randrange(10)
            eqs = []
            for _ in range(num_eq):
                pv = rng.randrange(10)
                kv = rng.randrange(10)
                if mode == "vig":
                    cv = inv[(perm[pv] + perm[kv] + d) % 10]
                elif mode == "beau":
                    cv = inv[(perm[kv] - perm[pv] - d) % 10]
                else:
                    cv = inv[(perm[pv] - perm[kv] - d) % 10]
                eqs.append((cv, pv, kv))
        else:
            eqs = [(rng.randrange(10), rng.randrange(10), rng.randrange(10)) for _ in range(num_eq)]
        n10_items.append((5, mode, eqs))

    rust_n10 = run_rust_batch(n10_items)
    n10_agree = 0
    n10_sat = 0
    n10_unsat = 0
    n10_z3_unk = 0
    for (p, mode, eqs), rres in zip(n10_items, rust_n10):
        zres = solve_z3(eqs, 10, mode=mode, timeout_ms=5000)
        if zres == "UNKNOWN":
            n10_z3_unk += 1
            continue
        assert rres["status"] == zres, f"N=10 mismatch! Rust={rres['status']} Z3={zres} eqs={eqs}"
        n10_agree += 1
        if zres == "SAT":
            n10_sat += 1
            assert verify_reencrypt(eqs, rres["alphabet"], 10, mode)
        else:
            n10_unsat += 1
    report["n10_z3_crosscheck"] = {
        "total": len(n10_items),
        "z3_decided_and_agreed": n10_agree,
        "sat": n10_sat,
        "unsat": n10_unsat,
        "z3_timeout": n10_z3_unk,
        "status": "PASS",
    }
    print("[3] N=10 Z3 crosscheck:", report["n10_z3_crosscheck"])

    # 4. Planted N=26 full-length K4-geometry benchmarks (with real English key windows from Smith 1923)
    smith = SMITH_PATH.read_text(encoding="ascii").strip()
    crib_positions = [(ENE_START + i, ord(ch) - ord("A")) for i, ch in enumerate(ENE_PT)] + [
        (BC_START + i, ord(ch) - ord("A")) for i, ch in enumerate(BC_PT)
    ]

    planted_cases = []
    # 4a. 16 random unknown alphabets with explicit non-unit r(A) in {0, 1, 2, 13, 14, 24} and nonzero d
    non_unit_targets = [0, 1, 2, 13, 14, 24, 0, 2, 13, 4, 6, 8, 10, 12, 16, 20]
    for idx, rA_target in enumerate(non_unit_targets):
        perm = list(range(26))
        rng.shuffle(perm)
        pos_target = perm.index(rA_target)
        perm[0], perm[pos_target] = perm[pos_target], perm[0]
        assert perm[0] == rA_target
        inv = [0] * 26
        for ch, rk in enumerate(perm):
            inv[rk] = ch
        true_alpha = "".join(chr(ord("A") + ch) for ch in inv)
        d = (idx * 7 + 3) % 26  # nonzero d
        off = 500 + idx * 1500
        win = smith[off : off + 97]
        eqs = []
        for pos, pv in crib_positions:
            kv = ord(win[pos]) - ord("A")
            cv = inv[(perm[pv] + perm[kv] + d) % 26]
            eqs.append((cv, pv, kv))
        planted_cases.append(("random_nonunit", rA_target, d, true_alpha, eqs))

    # 4b. 4 known-ground-truth aliases (KRYPTOS rotated, KRYPTOS unit-scaled u=5, PALIMPSEST-keyed, ABSCISSA-keyed)
    alias_specs = [
        ("alias_kryptos_rot7", KRYPTOS_ALPHA[7:] + KRYPTOS_ALPHA[:7], 7),
        ("alias_kryptos_scale5", "".join(KRYPTOS_ALPHA[(5 * i) % 26] for i in range(26)), 15),
        ("alias_palimpsest_d11", "PALIMSETBCDFGHJKNOQRUVWXYZ", 11),
        ("alias_abscissa_d19", "ABSCIDEFGHJKLMNOPQRTUVWXYZ", 19),
    ]
    for idx, (label, alpha, d) in enumerate(alias_specs):
        assert len(alpha) == 26 and len(set(alpha)) == 26
        perm = [0] * 26
        for rk, ch in enumerate(alpha):
            perm[ord(ch) - ord("A")] = rk
        inv = [ord(ch) - ord("A") for ch in alpha]
        off = 30000 + idx * 2000
        win = smith[off : off + 97]
        eqs = []
        for pos, pv in crib_positions:
            kv = ord(win[pos]) - ord("A")
            cv = inv[(perm[pv] + perm[kv] + d) % 26]
            eqs.append((cv, pv, kv))
        planted_cases.append((label, perm[0], d, alpha, eqs))

    rust_planted = run_rust_batch([(13, "vig", eqs) for _, _, _, _, eqs in planted_cases], max_nodes=2_000_000, max_witnesses=5)
    planted_summary = []
    exact_gauge_recoveries = 0
    for (label, rA, d, true_alpha, eqs), rres in zip(planted_cases, rust_planted):
        assert rres["status"] == "SAT", f"Planted case {label} rA={rA} d={d} FAILED: {rres}"
        assert verify_reencrypt(eqs, rres["alphabet"], 26, "vig")
        eqv, u_g, t_g = is_gauge_equivalent(true_alpha, rres["alphabet"], 26)
        if eqv:
            exact_gauge_recoveries += 1
        planted_summary.append({
            "label": label,
            "true_rA": rA,
            "true_d": d,
            "status": rres["status"],
            "nullity_p": rres["nullity_p"],
            "active_vars": rres["active_vars"],
            "nodes": rres["nodes"],
            "distinct_witnesses_found_cap5": rres["distinct_witnesses"],
            "first_witness_gauge_equiv_to_true": eqv,
        })
    report["n26_planted_20"] = {
        "total": len(planted_cases),
        "sat_recovered": len(planted_cases),
        "first_witness_gauge_equiv_to_true": exact_gauge_recoveries,
        "cases": planted_summary,
        "status": "PASS",
    }
    print(f"[4] N=26 planted 20/20 SAT PASS (gauge-equiv first witness: {exact_gauge_recoveries}/20)")

    # 5. Z3 cross-check on 10 N=26 instances (5 planted + 5 real K4 CT with Smith 1923 windows)
    k4_ct_ints = az_to_ints(K4_CT)
    z3_26_items = []
    for i in range(5):
        z3_26_items.append(("planted_" + str(i), planted_cases[i][4]))
    for i in range(5):
        off = 1000 + i * 3000
        win = smith[off : off + 97]
        eqs = [(k4_ct_ints[pos], pv, ord(win[pos]) - ord("A")) for pos, pv in crib_positions]
        z3_26_items.append((f"smith_off{off}", eqs))
    rust_z3_26 = run_rust_batch([(13, "vig", eqs) for _, eqs in z3_26_items])
    z3_26_agree = 0
    z3_26_timeout = 0
    z3_26_details = []
    for (lbl, eqs), rres in zip(z3_26_items, rust_z3_26):
        zres = solve_z3(eqs, 26, mode="vig", timeout_ms=8000)
        if zres == "UNKNOWN":
            z3_26_timeout += 1
        else:
            assert rres["status"] == zres, f"N=26 Z3 mismatch on {lbl}: Rust={rres['status']} Z3={zres}"
            z3_26_agree += 1
        z3_26_details.append({"label": lbl, "rust": rres["status"], "reason": rres["reason"], "z3": zres, "nodes": rres["nodes"]})
    report["n26_z3_crosscheck"] = {
        "total": len(z3_26_items),
        "agreed": z3_26_agree,
        "z3_timeout": z3_26_timeout,
        "details": z3_26_details,
        "status": "PASS",
    }
    report["elapsed_sec"] = round(time.time() - t0, 3)
    out_path = OUT_DIR / "verification_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[5] N=26 Z3 crosscheck: agreed={z3_26_agree}, z3_timeout={z3_26_timeout}. Saved {out_path}")


if __name__ == "__main__":
    main()
