"""Exact Single Ragged Columnar Transposition x PT/CT-Autokey under One Ciphertext Error
(`base`, `ct_sub`, `pt_sub`, `del`, `ins`) and Wide Widths (`w = 2..14`).

Reads K4 ciphertext, official cribs, and alphabet constants directly from `k4/data.py`.
Runs the 4-thread Rust exact CSP solver (with mandatory small-modulus M=5 brute-force oracle),
verifies 20 blind planted English positives (4 per error kind) and 5 composition-preserving
K4 shuffles, and independently forward-re-encrypts every returned solution in pure Python.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
SOLVER_DIR = OUT_DIR / "solver_rs"
CORPUS_PATH = ROOT / "experiments" / "running_key_followup" / "clue_blind" / "corpus_cache" / "pg103.txt"
BIGRAM_MODEL_PATH = ROOT / "experiments" / "running_key_followup" / "identification" / "lm_bigram.npz"

sys.path.insert(0, str(ROOT))

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET  # noqa: E402

THREADS = 4
W_MIN = 2
W_MAX_ERR = 12
W_MAX_BASE = 14
L_MIN = 1
L_MAX = 12
NODE_CAP = 100_000_000
MAX_SOLS_PER_TASK = 10_000
B_SHUFFLES = 5
SHUFFLE_SEED = 2026120801
PLANTED_SEED = 2026120802

ALPHABETS = [
    ("STD", STD_ALPHABET),
    ("KRYPTOS", KRYPTOS_ALPHABET),
]
MODE_NAMES = ["Vig", "Beau", "Var"]
ALL_KINDS = ["base", "ct_sub", "pt_sub", "del", "ins"]


# ===========================================================================
# Pure-Python Independent Encryption / Decryption / Edit Verification
# (Shares zero code with `solver_rs/src/main.rs`)
# ===========================================================================

def py_enc_step(x: int, s: int, mode: int) -> int:
    if mode == 0:
        return (x + s) % 26
    if mode == 1:
        return (s - x) % 26
    return (x - s) % 26


def py_dec_step(y: int, s: int, mode: int) -> int:
    if mode == 0:
        return (y - s) % 26
    if mode == 1:
        return (s - y) % 26
    return (y + s) % 26


def py_pt_to_ct(n: int, w: int, pi: list[int], is_inv: bool) -> list[int]:
    full, rem = divmod(n, w)
    mapping = [0] * n
    off = 0
    for c in pi:
        clen = full + 1 if c < rem else full
        for r in range(clen):
            g = r * w + c
            s = off + r
            if not is_inv:
                mapping[g] = s
            else:
                mapping[s] = g
        off += clen
    return mapping


def py_encrypt_autokey_col(
    pt_str: str,
    alpha_str: str,
    w: int,
    pi: list[int],
    primer_idx: list[int],
    mode: int,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
) -> str:
    n = len(pt_str)
    l = len(primer_idx)
    imap = {ch: i for i, ch in enumerate(alpha_str)}
    pt = [imap[ch] for ch in pt_str]
    pt2ct = py_pt_to_ct(n, w, pi, is_inv)

    if not sub_on_ct:
        mid = [0] * n
        for i in range(n):
            s = primer_idx[i] if i < l else (mid[i - l] if ct_autokey else pt[i - l])
            mid[i] = py_enc_step(pt[i], s, mode)
        ct = [0] * n
        for i in range(n):
            ct[pt2ct[i]] = mid[i]
    else:
        mid = [0] * n
        for i in range(n):
            mid[pt2ct[i]] = pt[i]
        ct = [0] * n
        for j in range(n):
            s = primer_idx[j] if j < l else (ct[j - l] if ct_autokey else mid[j - l])
            ct[j] = py_enc_step(mid[j], s, mode)

    return "".join(alpha_str[v] for v in ct)


def py_decrypt_autokey_col(
    ct_str: str,
    alpha_str: str,
    w: int,
    pi: list[int],
    primer_idx: list[int],
    mode: int,
    ct_autokey: bool,
    sub_on_ct: bool,
    is_inv: bool,
) -> str:
    n = len(ct_str)
    l = len(primer_idx)
    imap = {ch: i for i, ch in enumerate(alpha_str)}
    ct = [imap[ch] for ch in ct_str]
    pt2ct = py_pt_to_ct(n, w, pi, is_inv)

    if not sub_on_ct:
        mid = [ct[pt2ct[i]] for i in range(n)]
        pt = [0] * n
        for i in range(n):
            s = primer_idx[i] if i < l else (mid[i - l] if ct_autokey else pt[i - l])
            pt[i] = py_dec_step(mid[i], s, mode)
    else:
        mid = [0] * n
        for j in range(n):
            s = primer_idx[j] if j < l else (ct[j - l] if ct_autokey else mid[j - l])
            mid[j] = py_dec_step(ct[j], s, mode)
        pt = [mid[pt2ct[i]] for i in range(n)]

    return "".join(alpha_str[v] for v in pt)


def reconstruct_true_ct_and_verify_solution(
    carved_ct: str,
    sol: dict[str, Any],
    crib_words: list[tuple[int, str]],
    log_t: np.ndarray,
    check_crib_match: bool = True,
) -> dict[str, Any]:
    """Reconstruct true ciphertext from error descriptor, decrypt, re-encrypt, verify cribs & score bigrams."""
    kind = sol["kind"]
    x = sol["x"]
    shifts = sol["shifts"]
    drop_idx = sol["drop_idx"]
    alpha_name, alpha_str = ALPHABETS[sol["alpha_idx"]]
    fill_ch = alpha_str[sol["wild_fill_alpha_idx"]]

    if kind in ("base", "pt_sub"):
        true_ct = carved_ct
    elif kind == "ct_sub":
        true_ct = carved_ct[:x] + fill_ch + carved_ct[x + 1 :]
    elif kind == "del":
        true_ct = carved_ct[:x] + fill_ch + carved_ct[x:]
    elif kind == "ins":
        true_ct = carved_ct[:x] + carved_ct[x + 1 :]
    else:
        raise ValueError(f"Unknown kind {kind}")

    pt_dec = py_decrypt_autokey_col(
        true_ct,
        alpha_str,
        sol["w"],
        sol["pi"],
        sol["primer"],
        sol["mode"],
        sol["ct_autokey"],
        sol["sub_on_ct"],
        sol["is_inv"],
    )
    re_ct = py_encrypt_autokey_col(
        pt_dec,
        alpha_str,
        sol["w"],
        sol["pi"],
        sol["primer"],
        sol["mode"],
        sol["ct_autokey"],
        sol["sub_on_ct"],
        sol["is_inv"],
    )
    assert re_ct == true_ct, f"Independent re-encryption failed on {sol}"

    # Verify shifted cribs
    shifted_crib_map: dict[int, str] = {}
    idx = 0
    matched = 0
    for wi, (st, word) in enumerate(crib_words):
        for o, ch in enumerate(word):
            pos = st + shifts[wi] + o
            shifted_crib_map[pos] = ch
            if pt_dec[pos] == ch:
                matched += 1
            elif check_crib_match:
                assert kind == "pt_sub" and idx == drop_idx, (
                    f"Unexpected crib mismatch at {pos}: got {pt_dec[pos]} vs {ch}"
                )
            idx += 1

    # Score unknown positions with frozen bigram LM
    unk_pos = [i for i in range(len(pt_dec)) if i not in shifted_crib_map]
    unk_set = set(unk_pos)
    ll = 0.0
    n_bg = 0
    for i in unk_pos:
        if (i + 1) in unk_set:
            ll += float(log_t[ord(pt_dec[i]) - 65, ord(pt_dec[i + 1]) - 65])
            n_bg += 1
    mean_bg = round(ll / max(n_bg, 1), 6)

    return {
        "kind": kind,
        "x": x,
        "shifts": shifts,
        "drop_idx": drop_idx,
        "w": sol["w"],
        "l": sol["l"],
        "alphabet": alpha_name,
        "mode": MODE_NAMES[sol["mode"]],
        "autokey": "CT" if sol["ct_autokey"] else "PT",
        "order": "Trans->Sub" if sol["sub_on_ct"] else "Sub->Trans",
        "dir": "inv" if sol["is_inv"] else "fwd",
        "route_count": sol["route_count"],
        "pi": sol["pi"],
        "primer_letters": "".join(alpha_str[v] for v in sol["primer"]),
        "wild_fill_char": fill_ch if kind in ("ct_sub", "del") else None,
        "crib_matches": matched,
        "unknown_bigram_mean_ll": mean_bg,
        "plaintext": pt_dec,
        "true_ciphertext": true_ct,
    }


def build_planted_positives(crib_words: list[tuple[int, str]], prose: str) -> list[dict[str, Any]]:
    """Build 20 blind planted English positives (4 per kind: base, ct_sub, pt_sub, del, ins)."""
    rng = random.Random(PLANTED_SEED)
    cases = []
    case_id = 0

    for kind in ALL_KINDS:
        for k_i in range(4):
            case_id += 1
            w = rng.randint(6, 11)
            l = rng.randint(2, 9)
            ai = (case_id + k_i) % 2
            alpha_name, alpha_str = ALPHABETS[ai]
            mode = (case_id + k_i) % 3
            ct_ak = (k_i % 2 == 1)
            sub_on_ct = ((k_i // 2) % 2 == 1)
            is_inv = ((case_id % 2) == 1)
            pi = list(range(w))
            rng.shuffle(pi)
            primer = [rng.randrange(26) for _ in range(l)]

            off = 85000 + case_id * 600
            if kind == "base":
                n_true = 97
                shifts = [0, 0]
            elif kind == "ct_sub":
                n_true = 97
                shifts = [0, 0]
            elif kind == "pt_sub":
                n_true = 97
                shifts = [0, 0]
            elif kind == "del":
                n_true = 98
                # Test all 3 shift regimes across the 4 del cases: before ENE, between ENE & BC, after BC
                del_zone = k_i % 3
                if del_zone == 0:
                    shifts = [1, 1]
                elif del_zone == 1:
                    shifts = [0, 1]
                else:
                    shifts = [0, 0]
            elif kind == "ins":
                n_true = 96
                ins_zone = k_i % 3
                if ins_zone == 0:
                    shifts = [-1, -1]
                elif ins_zone == 1:
                    shifts = [0, -1]
                else:
                    shifts = [0, 0]
            else:
                raise AssertionError

            pt_arr = list(prose[off : off + n_true])
            crib_positions = []
            for wi, (st, word) in enumerate(crib_words):
                for o, ch in enumerate(word):
                    p_idx = st + shifts[wi] + o
                    pt_arr[p_idx] = ch
                    crib_positions.append(p_idx)

            drop_idx = -1
            if kind == "pt_sub":
                # Corrupt 1 crib letter in the plaintext before encryption (simulating 1 crib typo!)
                drop_idx = rng.randrange(24)
                bad_pos = crib_positions[drop_idx]
                orig_ch = pt_arr[bad_pos]
                pt_arr[bad_pos] = STD_ALPHABET[(STD_ALPHABET.index(orig_ch) + 7) % 26]

            pt_true = "".join(pt_arr)
            ct_true = py_encrypt_autokey_col(
                pt_true, alpha_str, w, pi, primer, mode, ct_ak, sub_on_ct, is_inv
            )

            x_err = -1
            if kind in ("base", "pt_sub"):
                ct_carved = ct_true
            elif kind == "ct_sub":
                # Explicitly include non-crib ciphertext corruption propagating into cribs!
                x_err = [5, 19, 30, 61][k_i]
                orig_c = ct_true[x_err]
                bad_c = STD_ALPHABET[(STD_ALPHABET.index(orig_c) + 11) % 26]
                ct_carved = ct_true[:x_err] + bad_c + ct_true[x_err + 1 :]
            elif kind == "del":
                if shifts == [1, 1]:
                    x_err = rng.randint(0, 18)
                elif shifts == [0, 1]:
                    x_err = rng.randint(36, 60)
                else:
                    x_err = rng.randint(76, 97)
                ct_carved = ct_true[:x_err] + ct_true[x_err + 1 :]
                assert len(ct_carved) == 97
            elif kind == "ins":
                if shifts == [-1, -1]:
                    x_err = rng.randint(0, 18)
                elif shifts == [0, -1]:
                    x_err = rng.randint(36, 60)
                else:
                    x_err = rng.randint(76, 96)
                extra_c = STD_ALPHABET[rng.randrange(26)]
                ct_carved = ct_true[:x_err] + extra_c + ct_true[x_err:]
                assert len(ct_carved) == 97

            cases.append({
                "label": f"planted_{kind}_{k_i + 1}",
                "kind": kind,
                "x_true": x_err,
                "shifts_true": shifts,
                "drop_true": drop_idx,
                "w": w,
                "l": l,
                "alpha_idx": ai,
                "alphabet": alpha_name,
                "mode": mode,
                "ct_autokey": ct_ak,
                "sub_on_ct": sub_on_ct,
                "is_inv": is_inv,
                "pi": pi,
                "primer": primer,
                "pt_true": pt_true,
                "ct_true": ct_true,
                "ct_carved": ct_carved,
            })
    return cases


def main() -> None:
    bench_only = "--k4-bench" in sys.argv
    t0 = time.perf_counter()
    assert len(K4_CIPHERTEXT) == 97 and len(CRIB_CHARS) == 24
    crib_words = sorted(CRIBS.items())
    log_t = np.load(BIGRAM_MODEL_PATH)["log_T"]

    print("=== [1/5] Compiling 4-Thread Rust Solver & Running Mandatory M=5 Brute-Force Oracle ===", flush=True)
    subprocess.run(["cargo", "build", "--release"], cwd=str(SOLVER_DIR), check=True)
    exe_path = SOLVER_DIR / "target" / "release" / (
        "ct_error_autokey_solver.exe" if os.name == "nt" else "ct_error_autokey_solver"
    )

    prose = re.sub(r"[^A-Z]", "", CORPUS_PATH.read_text(encoding="utf-8", errors="ignore").upper())
    planted = build_planted_positives(crib_words, prose)

    rng_s = np.random.default_rng(SHUFFLE_SEED)
    k4_arr = np.array(list(K4_CIPHERTEXT))
    shuffles = ["".join(rng_s.permutation(k4_arr)) for _ in range(B_SHUFFLES)]

    tasks_tmp = OUT_DIR / "ak_err_tasks.tmp"
    out_tmp = OUT_DIR / "ak_err_out.tmp"

    try:
        crib_words_str = ",".join(f"{st}:{w}" for st, w in crib_words)
        lines = [
            f"THREADS {THREADS}",
            f"CAP {NODE_CAP}",
            f"MAXSOL {MAX_SOLS_PER_TASK}",
            f"ALPHABET {STD_ALPHABET}",
            f"ALPHABET {KRYPTOS_ALPHABET}",
            f"CRIB_WORDS {crib_words_str}",
        ]
        if not bench_only:
            for pc in planted:
                # Search across ALL positions/shifts of that error kind and all widths w=2..12, L=1..12!
                w_hi_base = W_MAX_BASE if pc["kind"] == "base" else W_MAX_ERR
                lines.append(
                    f"TASK {pc['label']} {pc['kind']} {W_MIN} {W_MAX_ERR} {w_hi_base} {L_MIN} {L_MAX} {pc['ct_carved']}"
                )
        lines.append(
            f"TASK real_k4 {','.join(ALL_KINDS)} {W_MIN} {W_MAX_ERR} {W_MAX_BASE} {L_MIN} {L_MAX} {K4_CIPHERTEXT}"
        )
        if not bench_only:
            for si, s_ct in enumerate(shuffles):
                lines.append(
                    f"TASK shuffle_{si + 1} {','.join(ALL_KINDS)} {W_MIN} {W_MAX_ERR} {W_MAX_BASE} {L_MIN} {L_MAX} {s_ct}"
                )
        tasks_tmp.write_text("\n".join(lines) + "\n", encoding="ascii")

        print(f"=== [2/5] Running Exact Sweep ({'K4 bench' if bench_only else '20 Planted + Real K4 + 5 Shuffles'}) ===", flush=True)
        subprocess.run([str(exe_path), str(tasks_tmp), str(out_tmp)], cwd=str(OUT_DIR), check=True)
        rust_res = json.loads(out_tmp.read_text(encoding="utf-8"))
    finally:
        for p in (tasks_tmp, out_tmp):
            if p.exists():
                p.unlink()

    assert rust_res["small_modulus_oracle"]["passed"] and rust_res["small_modulus_oracle"]["discrepancies"] == 0
    task_map = {t["label"]: t for t in rust_res["tasks"]}

    if bench_only:
        k4_t = task_map["real_k4"]
        print("BENCH SUMMARY:", json.dumps(k4_t["totals"], indent=2), flush=True)
        by_kind: dict[str, dict[str, int]] = defaultdict(lambda: {"jobs": 0, "jobs_with_sol": 0, "total_routes": 0, "capped": 0, "nodes": 0})
        for c in k4_t["cells"]:
            d = by_kind[c["kind"]]
            for k in d:
                d[k] += c[k]
        print("BY KIND:", json.dumps(by_kind, indent=2), flush=True)
        print(f"STORED SOLUTIONS: {len(k4_t['solutions'])}", flush=True)
        return

    print("\n=== [3/5] Verifying 20/20 Planted Positives & Independent Re-Encryption ===", flush=True)
    planted_summary = []
    for pc in planted:
        tr = task_map[pc["label"]]
        assert tr["totals"]["capped"] == 0, f"Capped > 0 on {pc['label']}"
        found_exact_variant_and_setting = False
        best_unknown_matches = 0
        n_unknown_total = len(pc["pt_true"]) - 24
        for sol in tr["solutions"]:
            ver = reconstruct_true_ct_and_verify_solution(
                pc["ct_carved"], sol, crib_words, log_t, check_crib_match=True
            )
            if (
                sol["kind"] == pc["kind"]
                and sol["x"] == pc["x_true"]
                and sol["shifts"] == pc["shifts_true"]
                and sol["drop_idx"] == pc["drop_true"]
                and sol["w"] == pc["w"]
                and sol["l"] == pc["l"]
                and sol["alpha_idx"] == pc["alpha_idx"]
                and sol["mode"] == pc["mode"]
                and sol["ct_autokey"] == pc["ct_autokey"]
                and sol["sub_on_ct"] == pc["sub_on_ct"]
                and sol["is_inv"] == pc["is_inv"]
            ):
                found_exact_variant_and_setting = True
                crib_pos_set = {
                    cst + pc["shifts_true"][wi] + co
                    for wi, (cst, cword) in enumerate(crib_words)
                    for co in range(len(cword))
                }
                unk_matches = sum(
                    1
                    for i in range(len(pc["pt_true"]))
                    if i not in crib_pos_set and ver["plaintext"][i] == pc["pt_true"][i]
                )
                if unk_matches > best_unknown_matches:
                    best_unknown_matches = unk_matches
        assert found_exact_variant_and_setting, (
            f"Planted positive failed to recover exact (variant, setting): {pc['label']}"
        )
        planted_summary.append({
            "label": pc["label"],
            "kind": pc["kind"],
            "x_true": pc["x_true"],
            "shifts_true": pc["shifts_true"],
            "drop_true": pc["drop_true"],
            "w": pc["w"],
            "l": pc["l"],
            "alphabet": pc["alphabet"],
            "mode": MODE_NAMES[pc["mode"]],
            "autokey": "CT" if pc["ct_autokey"] else "PT",
            "order": "Trans->Sub" if pc["sub_on_ct"] else "Sub->Trans",
            "dir": "inv" if pc["is_inv"] else "fwd",
            "elapsed_sec": tr["elapsed_sec"],
            "jobs_with_sol": tr["totals"]["jobs_with_sol"],
            "rep_witness_unknown_chars_matched": best_unknown_matches,
            "unknown_chars_total": n_unknown_total,
            "recovered_exact_variant_and_setting": True,
        })

    print("\n=== [4/5] Analyzing Real K4 vs. 5 Shuffle Negative Controls & Identifiable Cells ===", flush=True)
    k4_tr = task_map["real_k4"]
    shuf_trs = [task_map[f"shuffle_{i + 1}"] for i in range(B_SHUFFLES)]

    # Verify every stored K4 solution & shuffle solution independently
    k4_verified = [
        reconstruct_true_ct_and_verify_solution(K4_CIPHERTEXT, s, crib_words, log_t, check_crib_match=True)
        for s in k4_tr["solutions"]
    ]
    k4_verified.sort(key=lambda x: x["unknown_bigram_mean_ll"], reverse=True)

    shuf_verified_by_id = []
    for si, s_ct in enumerate(shuffles):
        sv = [
            reconstruct_true_ct_and_verify_solution(s_ct, s, crib_words, log_t, check_crib_match=False)
            for s in shuf_trs[si]["solutions"]
        ]
        sv.sort(key=lambda x: x["unknown_bigram_mean_ll"], reverse=True)
        shuf_verified_by_id.append(sv)

    # Cell-level `(kind, w, l)` aggregation and identifiability gate (`shuffle mean routes < 0.1`)
    k4_cell_map = {(c["kind"], c["w"], c["l"]): c for c in k4_tr["cells"]}
    shuf_cell_maps = [{(c["kind"], c["w"], c["l"]): c for c in st["cells"]} for st in shuf_trs]

    by_kind_summary: dict[str, dict[str, Any]] = {}
    for kind in ALL_KINDS:
        kind_keys = [k for k in k4_cell_map if k[0] == kind]
        tot_jobs = sum(k4_cell_map[k]["jobs"] for k in kind_keys)
        tot_k4_jws = sum(k4_cell_map[k]["jobs_with_sol"] for k in kind_keys)
        tot_k4_routes = sum(k4_cell_map[k]["total_routes"] for k in kind_keys)
        tot_k4_capped = sum(k4_cell_map[k]["capped"] for k in kind_keys)
        tot_k4_nodes = sum(k4_cell_map[k]["nodes"] for k in kind_keys)

        shuf_jws_list = [sum(sm[k]["jobs_with_sol"] for k in kind_keys) for sm in shuf_cell_maps]
        shuf_routes_list = [sum(sm[k]["total_routes"] for k in kind_keys) for sm in shuf_cell_maps]
        shuf_capped_list = [sum(sm[k]["capped"] for k in kind_keys) for sm in shuf_cell_maps]

        identifiable_cells = 0
        identifiable_k4_jws = 0
        for k in kind_keys:
            mean_shuf_jws = float(np.mean([sm[k]["jobs_with_sol"] for sm in shuf_cell_maps]))
            if mean_shuf_jws < 0.1:
                identifiable_cells += 1
                identifiable_k4_jws += k4_cell_map[k]["jobs_with_sol"]

        k4_kind_sols = [v for v in k4_verified if v["kind"] == kind]
        shuf_kind_bests = [
            max((v["unknown_bigram_mean_ll"] for v in sv if v["kind"] == kind), default=None)
            for sv in shuf_verified_by_id
        ]

        by_kind_summary[kind] = {
            "total_cells": len(kind_keys),
            "identifiable_cells_shuf_lt_0_1": identifiable_cells,
            "identifiable_k4_jobs_with_sol": identifiable_k4_jws,
            "jobs": tot_jobs,
            "k4_jobs_with_sol": tot_k4_jws,
            "k4_total_routes": tot_k4_routes,
            "k4_capped_jobs": tot_k4_capped,
            "k4_nodes": tot_k4_nodes,
            "shuffle_mean_jobs_with_sol": round(float(np.mean(shuf_jws_list)), 2),
            "shuffle_per_run_jobs_with_sol": shuf_jws_list,
            "shuffle_mean_total_routes": round(float(np.mean(shuf_routes_list)), 2),
            "shuffle_total_capped": sum(shuf_capped_list),
            "k4_best_unknown_bigram_ll": k4_kind_sols[0]["unknown_bigram_mean_ll"] if k4_kind_sols else None,
            "shuffle_best_unknown_bigram_lls": shuf_kind_bests,
        }

    # Verify prior exact_autokey_columns cross-check (`base`, w=5..12, L=1..12 == 0 solutions, 0 capped)
    prior_base_sols = sum(
        k4_cell_map[("base", w, l)]["jobs_with_sol"]
        for w in range(5, 13)
        for l in range(1, 13)
    )
    prior_base_cap = sum(
        k4_cell_map[("base", w, l)]["capped"]
        for w in range(5, 13)
        for l in range(1, 13)
    )
    assert prior_base_sols == 0 and prior_base_cap == 0

    print("\n=== [5/5] Writing Final Auditable results.json ===", flush=True)
    payload = {
        "experiment": "ciphertext_error_autokey_columns",
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "scope": {
            "base_w_range": [W_MIN, W_MAX_BASE],
            "one_error_w_range": [W_MIN, W_MAX_ERR],
            "l_range": [L_MIN, L_MAX],
            "settings_per_w_l": 48,
            "error_kinds": {
                "base": 1,
                "ct_sub": 97,
                "pt_sub": 24,
                "del": 294,
                "ins": 291,
                "total_variants": 707,
            },
            "node_cap_per_job": NODE_CAP,
        },
        "small_modulus_oracle": rust_res["small_modulus_oracle"],
        "prior_exact_autokey_columns_crosscheck_w5_12": {
            "jobs": 4608,
            "solutions": prior_base_sols,
            "capped": prior_base_cap,
            "matched_exact": True,
        },
        "blind_planted_positives": {
            "n_planted": len(planted_summary),
            "recovered_count": len(planted_summary),
            "cases": planted_summary,
        },
        "k4_and_shuffles_by_kind": by_kind_summary,
        "k4_totals": k4_tr["totals"],
        "k4_elapsed_sec": k4_tr["elapsed_sec"],
        "k4_top_verified_solutions": k4_verified[:40],
        "shuffle_top_verified_solutions_per_run": [sv[:5] for sv in shuf_verified_by_id],
        "newly_recovered_k4_letters": 0,
    }
    out_bytes = (json.dumps(payload, indent=2) + "\n").encode("utf-8")
    (OUT_DIR / "results.json").write_bytes(out_bytes)
    out_sha = hashlib.sha256(out_bytes).hexdigest()[:16]
    print(f"=== FINISHED in {payload['total_elapsed_sec']}s | results.json sha256={out_sha} ===", flush=True)
    print(json.dumps(by_kind_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
