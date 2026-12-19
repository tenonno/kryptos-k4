#!/usr/bin/env python3
"""Stage 0 Verification + Stage 1 Identifiability & Reserved 13-Char Holdout Benchmark for split_table.

Tests BOTH:
  - Primary model `split_ct_out`: r_out(C_i) = r_in(P_i) + r_in(K_i) + d (mod 26)
  - Sourced historic ACA Quagmire IV `aca_quag4_pt_out`: r_P(P_i) = r_C(C_i) - r_C(K_i) - d (mod 26)

Prioritizes identifiability BEFORE any Carter scan!
"""

from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import z3

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "split_table_solver.exe"
SMITH_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/smith_1923_clean.alpha"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_split_table_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

ENE_START = 21
ENE_PT = "EASTNORTHEAST"
BC_START = 63
BC_PT = "BERLINCLOCK"
CRIB_POSITIONS = list(range(21, 34)) + list(range(63, 74))


def az(ch: str) -> int:
    return ord(ch) - ord("A")


def run_rust_batch(items: list[tuple[int, str, list[tuple[int, int, int]]]], max_nodes: int = 50_000, seed: int = 12345) -> list[dict]:
    lines = []
    for p, model, eqs in items:
        eq_str = ";".join(f"{c},{pt},{k}" for c, pt, k in eqs)
        lines.append(f"{p} {model} {eq_str}")
    proc = subprocess.run(
        [str(SOLVER_BIN), "solve-batch", "--max-nodes", str(max_nodes), "--seed", str(seed)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]


def verify_reencrypt_split(eqs: list[tuple[int, int, int]], alpha_in: str, alpha_out: str, n: int, model: str) -> bool:
    if len(alpha_in) != n or len(set(alpha_in)) != n or len(alpha_out) != n or len(set(alpha_out)) != n:
        return False
    rin = {ord(ch) - ord("A"): i for i, ch in enumerate(alpha_in)}
    rout = {ord(ch) - ord("A"): i for i, ch in enumerate(alpha_out)}
    ds = set()
    for c, p, k in eqs:
        if model == "split_ct_out":
            ds.add((rout[c] - rin[p] - rin[k]) % n)
        elif model == "aca_quag4_pt_out":
            ds.add((rin[c] - rin[k] - rout[p]) % n)
    return len(ds) <= 1


def solve_z3_split(eqs: list[tuple[int, int, int]], n: int, model: str, timeout_ms: int = 8000) -> str:
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    rin = [z3.Int(f"ri_{i}") for i in range(n)]
    rout = [z3.Int(f"ro_{i}") for i in range(n)]
    d = z3.Int("d")
    for x in rin + rout:
        s.add(x >= 0, x < n)
    s.add(d >= 0, d < n)
    s.add(z3.Distinct(rin))
    s.add(z3.Distinct(rout))
    for c, p, k in eqs:
        if model == "split_ct_out":
            s.add((rout[c] - rin[p] - rin[k] - d) % n == 0)
        else:
            s.add((rin[c] - rin[k] - rout[p] - d) % n == 0)
    res = s.check()
    return "SAT" if res == z3.sat else ("UNSAT" if res == z3.unsat else "UNKNOWN")


def run_scan_windows(text_path: Path, model: str, start: int = 0, end: int = 5000, max_nodes: int = 50_000, shuffle_seed: int | None = None) -> dict:
    cmd = [
        str(SOLVER_BIN), "scan-windows",
        "--text", str(text_path),
        "--model", model,
        "--start", str(start),
        "--end", str(end),
        "--max-nodes", str(max_nodes),
        "--threads", "2",
    ]
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def evaluate_bc_to_ene_holdout(cases: list[tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]], model: str, max_nodes: int = 10_000) -> dict:
    """Genuine reserved 13-char ENE holdout diagnostic conditioned strictly on 11-char BC.
    Each case is (bc_eqs_11, ene_triples_13) where ene_triples_13 = [(c_j, true_p_j, k_j)].
    ENE true_p_j is NEVER fed to the solver; evaluated strictly post-hoc.
    """
    tot_slots = 0
    tot_feas = 0
    tot_excl = 0
    tot_unk = 0
    forced_slots = 0
    forced_correct = 0
    true_feas = 0
    true_excl = 0
    true_unk = 0
    per_pos_feas = [0] * 13

    for bc_eqs, ene_triples in cases:
        queries = []
        for c_j, _, k_j in ene_triples:
            for p_cand in range(26):
                queries.append((13, model, bc_eqs + [(c_j, p_cand, k_j)]))
        qres = run_rust_batch(queries, max_nodes=max_nodes, seed=777)
        for j, (c_j, true_p, k_j) in enumerate(ene_triples):
            tot_slots += 1
            feas = []
            excl = []
            unk = []
            for p_cand in range(26):
                st = qres[j * 26 + p_cand]["status"]
                if st == "SAT":
                    feas.append(p_cand)
                elif st == "UNSAT":
                    excl.append(p_cand)
                else:
                    unk.append(p_cand)
            tot_feas += len(feas)
            tot_excl += len(excl)
            tot_unk += len(unk)
            per_pos_feas[j] += len(feas)
            if true_p in feas:
                true_feas += 1
            elif true_p in excl:
                true_excl += 1
            else:
                true_unk += 1
            if len(feas) == 1 and len(unk) == 0:
                forced_slots += 1
                if feas[0] == true_p:
                    forced_correct += 1

    n_cases = max(1, len(cases))
    return {
        "cases": len(cases),
        "total_ene_slots": tot_slots,
        "mean_feasible_domain": round(tot_feas / max(1, tot_slots), 4),
        "mean_excluded_domain": round(tot_excl / max(1, tot_slots), 4),
        "mean_unknown_domain": round(tot_unk / max(1, tot_slots), 4),
        "forced_slots": forced_slots,
        "forced_correct": forced_correct,
        "true_ene_feasible": true_feas,
        "true_ene_excluded": true_excl,
        "true_ene_unknown": true_unk,
        "mean_feasible_by_ene_pos": [round(x / n_cases, 2) for x in per_pos_feas],
    }


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261207)
    out: dict = {}

    # === STAGE 0: Verification ===
    # 0a. N=6 brute-force oracle
    proc = subprocess.run([str(SOLVER_BIN), "verify-small"], text=True, capture_output=True, check=True)
    out["n6_oracle"] = json.loads(proc.stdout.strip())
    assert out["n6_oracle"]["status"] == "PASS"
    print("[0a] N=6 brute-force oracle:", out["n6_oracle"], flush=True)

    # 0b. N=10 Z3 cross-validation (30 instances: 15 split_ct_out + 15 aca_quag4_pt_out)
    z3_items = []
    for model in ("split_ct_out", "aca_quag4_pt_out"):
        for trial in range(15):
            if trial < 7:
                # Planted SAT
                p_in = list(range(10)); rng.shuffle(p_in)
                p_out = list(range(10)); rng.shuffle(p_out)
                inv_out = [0] * 10
                for ch, rk in enumerate(p_out): inv_out[rk] = ch
                inv_in = [0] * 10
                for ch, rk in enumerate(p_in): inv_in[rk] = ch
                d = rng.randrange(10)
                eqs = []
                for _ in range(9):
                    if model == "split_ct_out":
                        pv, kv = rng.randrange(10), rng.randrange(10)
                        cv = inv_out[(p_in[pv] + p_in[kv] + d) % 10]
                    else:
                        cv, kv = rng.randrange(10), rng.randrange(10)
                        pv = inv_out[(p_in[cv] - p_in[kv] - d) % 10]
                    eqs.append((cv, pv, kv))
            else:
                eqs = [(rng.randrange(10), rng.randrange(10), rng.randrange(10)) for _ in range(11)]
            z3_items.append((5, model, eqs))

    rust_n10 = run_rust_batch(z3_items, max_nodes=200_000, seed=111)
    n10_agree = 0
    n10_z3_unk = 0
    for (_, model, eqs), rres in zip(z3_items, rust_n10):
        zres = solve_z3_split(eqs, 10, model, timeout_ms=5000)
        if zres == "UNKNOWN":
            n10_z3_unk += 1
            continue
        assert rres["status"] == zres, f"N=10 Z3 mismatch on {model}: Rust={rres['status']} Z3={zres}"
        if zres == "SAT":
            assert verify_reencrypt_split(eqs, rres["alpha_in"], rres["alpha_out"], 10, model)
        n10_agree += 1
    out["n10_z3_crosscheck"] = {"total": len(z3_items), "agreed": n10_agree, "z3_timeout": n10_z3_unk, "status": "PASS"}
    print("[0b] N=10 Z3 crosscheck:", out["n10_z3_crosscheck"], flush=True)

    # 0c. Planted N=26 controls (disjoint English windows from pg84) + BC->ENE holdout benchmark
    pg84_text = (PG_DIR / "pg84.alpha").read_text(encoding="ascii").strip()
    smith_text = SMITH_PATH.read_text(encoding="ascii").strip()
    pg120_path = PG_DIR / "pg120.alpha"
    pg36_path = PG_DIR / "pg36.alpha"
    pg120_text = pg120_path.read_text(encoding="ascii").strip()

    out["planted_n26"] = {}
    out["bc_ene_holdout"] = {}

    for model in ("split_ct_out", "aca_quag4_pt_out"):
        planted_items = []
        planted_bc_ene = []
        for idx in range(20):
            p_in = list(range(26)); rng.shuffle(p_in)
            p_out = list(range(26)); rng.shuffle(p_out)
            inv_in = [0] * 26
            inv_out = [0] * 26
            for ch, rk in enumerate(p_in): inv_in[rk] = ch
            for ch, rk in enumerate(p_out): inv_out[rk] = ch
            d = (idx * 7 + 3) % 26
            off = 1000 + idx * 3000
            win = pg84_text[off : off + 97]
            eqs = []
            bc_eqs = []
            ene_triples = []
            for pos in CRIB_POSITIONS:
                pv = az(CRIB_CHARS[pos])
                kv = az(win[pos])
                if model == "split_ct_out":
                    cv = inv_out[(p_in[pv] + p_in[kv] + d) % 26]
                else:
                    # r_P(P) = r_C(C) - r_C(K) - d => r_C(C) = r_P(P) + r_C(K) + d
                    cv = inv_in[(p_out[pv] + p_in[kv] + d) % 26]
                eqs.append((cv, pv, kv))
                if pos >= BC_START:
                    bc_eqs.append((cv, pv, kv))
                else:
                    ene_triples.append((cv, pv, kv))
            planted_items.append((13, model, eqs))
            planted_bc_ene.append((bc_eqs, ene_triples))

        r_pl = run_rust_batch(planted_items, max_nodes=200_000, seed=222)
        sat_cnt = 0
        for (_, _, eqs), res in zip(planted_items, r_pl):
            if res["status"] == "SAT":
                assert verify_reencrypt_split(eqs, res["alpha_in"], res["alpha_out"], 26, model)
                sat_cnt += 1
        out["planted_n26"][model] = {
            "total": len(planted_items),
            "sat_recovered": sat_cnt,
            "unknown": sum(1 for r in r_pl if r["status"] == "UNKNOWN"),
            "unsat": sum(1 for r in r_pl if r["status"] == "UNSAT"),
            "mean_nullity_p": round(sum(r["nullity_p"] for r in r_pl) / len(r_pl), 2),
            "mean_nodes": round(sum(r["nodes"] for r in r_pl) / len(r_pl), 1),
        }
        print(f"[0c] Planted N=26 [{model}]: {out['planted_n26'][model]}", flush=True)

        # Reserved 13-char ENE holdout on planted 20 cases
        out["bc_ene_holdout"][f"planted_{model}"] = evaluate_bc_to_ene_holdout(planted_bc_ene, model, max_nodes=5_000)
        print(f"[1a] Planted BC->ENE holdout [{model}]: {out['bc_ene_holdout'][f'planted_{model}']}", flush=True)

    # === STAGE 1: Identifiability on Unrelated Books & K4 Ciphertext Shuffles (BEFORE Carter!) ===
    print("\n=== STAGE 1: Unrelated Books (5,000 windows each) & K4 Shuffles (5x 5,000 windows) ===", flush=True)
    out["stage1_unrelated_5k"] = {}
    out["stage1_shuffles_5x5k"] = {}

    for model in ("split_ct_out", "aca_quag4_pt_out"):
        out["stage1_unrelated_5k"][model] = {}
        for name, path, txt in [
            ("smith_1923_5k", SMITH_PATH, smith_text),
            ("pg120_5k", pg120_path, pg120_text),
            ("pg36_5k", pg36_path, pg36_path.read_text(encoding="ascii").strip()),
        ]:
            res = run_scan_windows(path, model, start=0, end=5000, max_nodes=50_000)
            # Independently verify every sampled SAT witness in Python!
            verified_samples = []
            for hit in res["sat_sample"]:
                off = hit["offset"]
                win = txt[off : off + 97]
                eqs = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in CRIB_POSITIONS]
                assert verify_reencrypt_split(eqs, hit["alpha_in"], hit["alpha_out"], 26, model)
                h2 = dict(hit)
                h2["verified_python_reencrypt"] = True
                h2["key_ene"] = win[21:34]
                h2["key_bc"] = win[63:74]
                verified_samples.append(h2)
            res["sat_sample"] = verified_samples
            out["stage1_unrelated_5k"][model][name] = res
            print(
                f"  [{model:16s}] {name:14s}: win=5000 SAT={res['sat']:4d} ({res['sat']/50:.2f}%) UNSAT={res['unsat']:4d} UNK={res['unknown']:3d} ({res['elapsed_sec']:.2f}s)",
                flush=True,
            )

        # 5 K4 composition-preserving shuffles on pg120 (5,000 windows each)
        shufs = []
        for seed in range(1, 6):
            rs = run_scan_windows(pg120_path, model, start=0, end=5000, max_nodes=50_000, shuffle_seed=seed)
            shufs.append({"seed": seed, "sat": rs["sat"], "unsat": rs["unsat"], "unknown": rs["unknown"], "reasons": rs["reasons"], "elapsed_sec": rs["elapsed_sec"]})
        out["stage1_shuffles_5x5k"][model] = shufs
        print(f"  [{model:16s}] 5 shuffles (5k each) SAT counts: {[x['sat'] for x in shufs]}", flush=True)

        # Also evaluate reserved 13-char ENE holdout on 20 unrelated pg120 windows (real K4 CT)
        unrel_bc_ene = []
        for idx in range(20):
            off = 100 + idx * 200
            win = pg120_text[off : off + 97]
            bc_eqs = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(BC_START, BC_START + 11)]
            ene_triples = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(ENE_START, ENE_START + 13)]
            unrel_bc_ene.append((bc_eqs, ene_triples))
        out["bc_ene_holdout"][f"unrelated_pg120_{model}"] = evaluate_bc_to_ene_holdout(unrel_bc_ene, model, max_nodes=5_000)
        print(f"  [{model:16s}] Unrelated pg120 BC->ENE holdout: {out['bc_ene_holdout'][f'unrelated_pg120_{model}']}", flush=True)

    # === STAGE 1 IDENTIFIABILITY GATE ===
    split_unrel_sat = sum(out["stage1_unrelated_5k"]["split_ct_out"][k]["sat"] for k in out["stage1_unrelated_5k"]["split_ct_out"])
    quag4_unrel_sat = sum(out["stage1_unrelated_5k"]["aca_quag4_pt_out"][k]["sat"] for k in out["stage1_unrelated_5k"]["aca_quag4_pt_out"])
    out["identifiability_gate"] = {
        "split_ct_out_unrelated_sat_out_of_15000": split_unrel_sat,
        "split_ct_out_rate_pct": round(100.0 * split_unrel_sat / 15000.0, 3),
        "aca_quag4_pt_out_unrelated_sat_out_of_15000": quag4_unrel_sat,
        "aca_quag4_pt_out_rate_pct": round(100.0 * quag4_unrel_sat / 15000.0, 3),
        "gate_passed_for_carter_scan": (split_unrel_sat < 75 and quag4_unrel_sat < 75),
    }
    print("\n=== IDENTIFIABILITY GATE ===", out["identifiability_gate"], flush=True)

    out["elapsed_sec"] = round(time.time() - t0, 3)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved results.json in {out['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
