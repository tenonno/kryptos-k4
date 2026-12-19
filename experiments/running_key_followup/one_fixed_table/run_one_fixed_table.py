#!/usr/bin/env python3
"""Run Stage 0 verification, Stage 1 full Carter fwd+rev scan (8 models),
Stage 2 matched negative controls & shuffles, and Stage 3 BC-only ENE forced-domain diagnostic
for experiments/running_key_followup/one_fixed_table/.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(ROOT))

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import K1_CIPHERTEXT, K1_KEY, K2_CIPHERTEXT_RAW, K2_KEY, decrypt_k1, decrypt_k2

OUT_DIR = Path(__file__).resolve().parent
SOLVER_BIN = OUT_DIR / "solver_rs" / "target" / "release" / "one_fixed_table_solver.exe"
CARTER_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/carter_vol1_clean.alpha"
SMITH_PATH = Path(tempfile.gettempdir()) / "carter_volume_rk_cache/smith_1923_clean.alpha"
PG_DIR = Path(tempfile.gettempdir()) / "running_key_followup_corpus/alpha"
TMP_DIR = Path(tempfile.gettempdir()) / "k4_one_fixed_tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

ENE_START = 21
BC_START = 63
CRIB_POSITIONS = list(range(21, 34)) + list(range(63, 74))

MODEL_SPECS = [
    ("RoleA_in_STD", "RoleA_in_fixed", "STD", STD_ALPHABET),
    ("RoleA_in_KRY", "RoleA_in_fixed", "KRY", KRYPTOS_ALPHABET),
    ("RoleA_out_STD", "RoleA_out_fixed", "STD", STD_ALPHABET),
    ("RoleA_out_KRY", "RoleA_out_fixed", "KRY", KRYPTOS_ALPHABET),
    ("RoleB_in_STD", "RoleB_in_fixed", "STD", STD_ALPHABET),
    ("RoleB_in_KRY", "RoleB_in_fixed", "KRY", KRYPTOS_ALPHABET),
    ("RoleB_out_STD", "RoleB_out_fixed", "STD", STD_ALPHABET),
    ("RoleB_out_KRY", "RoleB_out_fixed", "KRY", KRYPTOS_ALPHABET),
]


def az(ch: str) -> int:
    return ord(ch) - ord("A")


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def check_std_kry_not_affine() -> bool:
    r1 = [STD_ALPHABET.index(ch) for ch in STD_ALPHABET]
    r2 = [KRYPTOS_ALPHABET.index(ch) for ch in STD_ALPHABET]
    units = [u for u in range(1, 26) if math.gcd(u, 26) == 1]
    for u in units:
        t = (r2[0] - u * r1[0]) % 26
        if all((u * r1[x] + t) % 26 == r2[x] for x in range(26)):
            return False
    return True


def enc_whole_one_fixed(pt: str, key: str, kind: str, alpha_fix: str, alpha_free: str, d: int) -> str:
    r_fix = {ch: i for i, ch in enumerate(alpha_fix)}
    r_free = {ch: i for i, ch in enumerate(alpha_free)}
    out = []
    for p, k in zip(pt, key):
        if kind == "RoleA_in_fixed":
            out.append(alpha_free[(r_fix[p] + r_fix[k] + d) % 26])
        elif kind == "RoleA_out_fixed":
            out.append(alpha_fix[(r_free[p] + r_free[k] + d) % 26])
        elif kind == "RoleB_in_fixed":
            # r_P(P) = r_C_fix(C) - r_C_fix(K) - d => r_C_fix(C) = r_P(P) + r_C_fix(K) + d
            out.append(alpha_fix[(r_free[p] + r_fix[k] + d) % 26])
        elif kind == "RoleB_out_fixed":
            # r_C(C) - r_C(K) - d = r_P_fix(P) => r_C(C) = r_P_fix(P) + r_C(K) + d
            out.append(alpha_free[(r_fix[p] + r_free[k] + d) % 26])
        else:
            raise ValueError(kind)
    return "".join(out)


def verify_reencrypt_cribs(ct: str, key_win: str, kind: str, alpha_fix: str, alpha_free: str, d: int, positions: list[int] = CRIB_POSITIONS) -> bool:
    r_fix = {ch: i for i, ch in enumerate(alpha_fix)}
    r_free = {ch: i for i, ch in enumerate(alpha_free)}
    for pos in positions:
        c, p, k = ct[pos], CRIB_CHARS[pos], key_win[pos]
        if kind == "RoleA_in_fixed":
            if alpha_free[(r_fix[p] + r_fix[k] + d) % 26] != c: return False
        elif kind == "RoleA_out_fixed":
            if alpha_fix[(r_free[p] + r_free[k] + d) % 26] != c: return False
        elif kind == "RoleB_in_fixed":
            if alpha_free[(r_fix[c] - r_fix[k] - d) % 26] != p: return False
        elif kind == "RoleB_out_fixed":
            if alpha_fix[(r_free[c] - r_free[k] - d) % 26] != p: return False
    return True


def run_batch(items: list[tuple[str, str, list[tuple[int, int, int]]]], max_nodes: int = 100_000) -> list[dict]:
    lines = []
    for kind, fix_name, eqs in items:
        eq_s = ";".join(f"{c},{p},{k}" for c, p, k in eqs)
        lines.append(f"{kind} {fix_name} {eq_s}")
    proc = subprocess.run(
        [str(SOLVER_BIN), "solve-batch", "--max-nodes", str(max_nodes)],
        input="\n".join(lines) + "\n",
        text=True,
        capture_output=True,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]


def run_scan_all(text_path: Path, reverse: bool = False, shuffle_seed: int | None = None, ct_override: str | None = None, max_nodes: int = 1_000_000) -> dict:
    cmd = [str(SOLVER_BIN), "scan-all", "--text", str(text_path), "--max-nodes", str(max_nodes), "--threads", "2"]
    if reverse:
        cmd.append("--reverse")
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    if ct_override is not None:
        cmd += ["--ct-override", ct_override]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=True)
    return json.loads(proc.stdout)


def main() -> None:
    t0 = time.time()
    rng = random.Random(20261207)
    carter = CARTER_PATH.read_text(encoding="ascii").strip()
    out: dict = {}

    # === STAGE 0: Verification ===
    # 0a. Algebraic duplicate audit
    assert check_std_kry_not_affine(), "STD and KRYPTOS should not be affine-equivalent!"
    out["algebraic_duplicate_audit"] = {"std_kry_affine_distinct": True, "unique_models": 8}

    # 0b. N=6 brute-force oracle
    proc = subprocess.run([str(SOLVER_BIN), "verify-small"], text=True, capture_output=True, check=True)
    out["n6_oracle"] = json.loads(proc.stdout.strip())
    assert out["n6_oracle"]["status"] == "PASS"
    print("[0b] N=6 brute-force oracle:", out["n6_oracle"], flush=True)

    # 0c. K1/K2 documented worked examples under all 4 KRYPTOS-fixed models
    k1_pt = decrypt_k1()
    k2_ct = K2_CIPHERTEXT_RAW.replace("?", "")
    k2_pt = decrypt_k2()
    k1_eqs = [(az(c), az(p), az(K1_KEY[i % len(K1_KEY)])) for i, (c, p) in enumerate(zip(K1_CIPHERTEXT, k1_pt))]
    k2_eqs = [(az(c), az(p), az(K2_KEY[i % len(K2_KEY)])) for i, (c, p) in enumerate(zip(k2_ct, k2_pt))]
    k12_items = []
    for name, kind, fix_name, _ in MODEL_SPECS:
        if fix_name == "KRY":
            k12_items.append((kind, "KRY", k1_eqs))
            k12_items.append((kind, "KRY", k2_eqs))
    k12_res = run_batch(k12_items)
    assert all(r["status"] == "SAT" for r in k12_res), f"K1/K2 check failed: {k12_res}"
    out["k1_k2_worked_example"] = {"checked_kry_models": len(k12_res), "all_sat": True, "status": "PASS"}
    print("[0c] K1/K2 documented worked examples (4 KRY models x K1,K2): 8/8 SAT PASS", flush=True)

    # 0d. Independent synthetic entire-message positives (16 cases: 2 per each of the 8 models) across full Carter 261,584 windows!
    planted_summary = []
    planted_bc_cases: dict[str, list] = {m[0]: [] for m in MODEL_SPECS}
    for m_idx, (m_name, kind, fix_name, alpha_fix) in enumerate(MODEL_SPECS):
        for rep in range(2):
            pt_chars = [rng.choice(STD_ALPHABET) for _ in range(97)]
            for pos, ch in CRIB_CHARS.items():
                pt_chars[pos] = ch
            pt_full = "".join(pt_chars)
            af_list = list(STD_ALPHABET); rng.shuffle(af_list)
            alpha_free = "".join(af_list)
            d = (m_idx * 3 + rep * 7 + 5) % 26
            if d == 0: d = 9
            off = 5000 + (m_idx * 2 + rep) * 14000
            win = carter[off : off + 97]
            ct_full = enc_whole_one_fixed(pt_full, win, kind, alpha_fix, alpha_free, d)
            assert verify_reencrypt_cribs(ct_full, win, kind, alpha_fix, alpha_free, d)

            sres = run_scan_all(CARTER_PATH, ct_override=ct_full, max_nodes=200_000)
            m_out = next(x for x in sres["models"] if x["name"] == m_name)
            hit_offs = [h["offset"] for h in m_out["sat_hits"]]
            assert off in hit_offs, f"Planted {m_name} rep={rep} off={off} not recovered! got {m_out}"
            hit = next(h for h in m_out["sat_hits"] if h["offset"] == off)
            assert verify_reencrypt_cribs(ct_full, win, kind, alpha_fix, hit["alpha_free"], hit["d"])
            planted_summary.append({
                "model": m_name, "rep": rep, "true_offset": off, "true_d": d,
                "total_sat_in_261k": m_out["sat"], "spurious_sat": m_out["sat"] - 1,
                "recovered": True, "reencrypt_ok": True,
            })
            # Save BC-only / ENE pairs for Stage 3 positive control
            bc_eqs = [(az(ct_full[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(BC_START, BC_START + 11)]
            ene_tr = [(az(ct_full[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(ENE_START, ENE_START + 13)]
            planted_bc_cases[m_name].append((bc_eqs, ene_tr))

    out["planted_16_whole_message"] = {
        "total": len(planted_summary),
        "recovered": len(planted_summary),
        "total_spurious_sat_across_16x261k": sum(x["spurious_sat"] for x in planted_summary),
        "cases": planted_summary,
        "status": "PASS",
    }
    print(f"[0d] Planted 16/16 whole-message recovered across 261,584 Carter windows! Spurious SAT: {out['planted_16_whole_message']['total_spurious_sat_across_16x261k']}", flush=True)

    # Freeze manifest before K4 runs
    frozen = {
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "carter_sha256": sha256_str(carter),
        "carter_windows": len(carter) - 96,
        "k4_sha256": sha256_str(K4_CIPHERTEXT),
        "models": [m[0] for m in MODEL_SPECS],
        "orientations": ["fwd", "rev"],
        "total_carter_evals": 8 * 2 * (len(carter) - 96),
        "max_threads": 2,
    }
    (OUT_DIR / "protocol_frozen.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")

    # === STAGE 1: Full Carter Vol. I (forward + reversed) x 8 models ===
    print("\n=== STAGE 1: Full Carter Vol. I (fwd + rev) x 8 models ===", flush=True)
    carter_fwd = run_scan_all(CARTER_PATH, reverse=False)
    carter_rev = run_scan_all(CARTER_PATH, reverse=True)
    out["stage1_carter_fwd"] = carter_fwd
    out["stage1_carter_rev"] = carter_rev
    for orient, res in [("fwd", carter_fwd), ("rev", carter_rev)]:
        for m in res["models"]:
            print(f"  carter_{orient} {m['name']:14s}: SAT={m['sat']:3d} UNSAT={m['unsat']:6d} UNK={m['unknown']:3d} nodes={m['nodes']:6d} ({m['elapsed_sec']:.3f}s)", flush=True)

    # === STAGE 2: Matched Negative Controls (3 unrelated books + 5 K4 shuffles) ===
    print("\n=== STAGE 2: Matched Negative Controls (3 unrelated books + 5 shuffles) ===", flush=True)
    out["stage2_unrelated_books"] = {}
    for bname, bpath in [
        ("smith_1923", SMITH_PATH),
        ("pg120_261k", PG_DIR / "pg120.alpha"),
        ("pg36_261k", PG_DIR / "pg36.alpha"),
    ]:
        txt = bpath.read_text(encoding="ascii").strip()[: len(carter)]
        tp = TMP_DIR / f"{bname}.alpha"
        tp.write_text(txt, encoding="ascii")
        bres = run_scan_all(tp, reverse=False)
        out["stage2_unrelated_books"][bname] = bres
        tot_sat = sum(m["sat"] for m in bres["models"])
        tot_unk = sum(m["unknown"] for m in bres["models"])
        print(f"  {bname:12s} (8 models, {bres['windows']*8:,} evals): total_SAT={tot_sat} total_UNK={tot_unk} ({bres['elapsed_sec']:.2f}s)", flush=True)

    out["stage2_shuffles_5"] = []
    for seed in range(1, 6):
        sres = run_scan_all(CARTER_PATH, reverse=False, shuffle_seed=seed)
        tot_sat = sum(m["sat"] for m in sres["models"])
        tot_unk = sum(m["unknown"] for m in sres["models"])
        out["stage2_shuffles_5"].append({
            "seed": seed, "total_sat": tot_sat, "total_unknown": tot_unk,
            "per_model_sat": {m["name"]: m["sat"] for m in sres["models"]},
            "elapsed_sec": sres["elapsed_sec"],
        })
        print(f"  shuffle seed={seed} (8 models, {sres['windows']*8:,} evals): total_SAT={tot_sat} total_UNK={tot_unk} ({sres['elapsed_sec']:.2f}s)", flush=True)

    # === STAGE 3: BC-only Forced ENE Domain Diagnostic (k3_breach 200 windows + planted 16) ===
    print("\n=== STAGE 3: BC-only Forced ENE Domain Diagnostic (Carter K3 breach 200 win vs Planted 16) ===", flush=True)
    bc_diag = {}
    for m_name, kind, fix_name, _ in MODEL_SPECS:
        # K4 on Carter K3 breach [131500..131700] (200 windows)
        bc_items = []
        win_offsets = list(range(131500, 131700))
        for off in win_offsets:
            win = carter[off : off + 97]
            eqs = [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(win[pos])) for pos in range(BC_START, BC_START + 11)]
            bc_items.append((kind, fix_name, eqs))
        bc_res = run_batch(bc_items, max_nodes=50_000)
        surv_offs = [off for off, r in zip(win_offsets, bc_res) if r["status"] == "SAT"]
        k4_unk = sum(1 for r in bc_res if r["status"] == "UNKNOWN")

        # Evaluate ENE domains on up to 25 surviving K4 windows
        def eval_domains(pairs: list) -> dict:
            tot_slots = 0; tot_feas = 0; tot_excl = 0; tot_unk = 0
            forced = 0; forced_ok = 0; true_feas = 0; true_excl = 0; all13_feas = 0
            for bc_eqs, ene_tr in pairs:
                qs = [(kind, fix_name, bc_eqs + [(c, p, k)]) for c, _, k in ene_tr for p in range(26)]
                qr = run_batch(qs, max_nodes=20_000)
                w_all = True
                for j, (_, tp, _) in enumerate(ene_tr):
                    tot_slots += 1
                    f_list = [p for p in range(26) if qr[j * 26 + p]["status"] == "SAT"]
                    e_list = [p for p in range(26) if qr[j * 26 + p]["status"] == "UNSAT"]
                    u_list = [p for p in range(26) if qr[j * 26 + p]["status"] == "UNKNOWN"]
                    tot_feas += len(f_list); tot_excl += len(e_list); tot_unk += len(u_list)
                    if tp in f_list: true_feas += 1
                    elif tp in e_list: true_excl += 1; w_all = False
                    else: w_all = False
                    if len(f_list) == 1 and len(u_list) == 0:
                        forced += 1
                        if f_list[0] == tp: forced_ok += 1
                if w_all: all13_feas += 1
            return {
                "evaluated_windows": len(pairs),
                "mean_feasible": round(tot_feas / max(1, tot_slots), 2),
                "mean_excluded": round(tot_excl / max(1, tot_slots), 2),
                "mean_unknown": round(tot_unk / max(1, tot_slots), 2),
                "forced_slots": forced, "forced_correct": forced_ok,
                "true_ene_feasible": true_feas, "true_ene_excluded": true_excl,
                "all13_true_ene_feasible": all13_feas,
            }

        k4_pairs = [
            (
                [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(carter[off + pos])) for pos in range(BC_START, BC_START + 11)],
                [(az(K4_CIPHERTEXT[pos]), az(CRIB_CHARS[pos]), az(carter[off + pos])) for pos in range(ENE_START, ENE_START + 13)],
            )
            for off in surv_offs[:25]
        ]
        k4_dom = eval_domains(k4_pairs)
        pl_dom = eval_domains(planted_bc_cases[m_name])
        bc_diag[m_name] = {
            "k4_200win_bc_sat": len(surv_offs),
            "k4_200win_bc_unknown": k4_unk,
            "k4_ene_domains": k4_dom,
            "planted_2win_ene_domains": pl_dom,
        }
        print(
            f"  {m_name:14s}: K4 bc_sat={len(surv_offs):3d}/200 (mean_feas={k4_dom['mean_feasible']:5.2f}, forced={k4_dom['forced_slots']:3d}/{k4_dom['forced_correct']:2d}, all13={k4_dom['all13_true_ene_feasible']}) "
            f"| Planted (mean_feas={pl_dom['mean_feasible']:5.2f}, forced={pl_dom['forced_slots']:2d}/{pl_dom['forced_correct']:2d}, true_excl={pl_dom['true_ene_excluded']})",
            flush=True,
        )
    out["stage3_bc_ene_domains"] = bc_diag
    out["total_elapsed_sec"] = round(time.time() - t0, 3)
    (OUT_DIR / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nALL DONE in {out['total_elapsed_sec']:.2f}s. Saved results.json", flush=True)


if __name__ == "__main__":
    main()
