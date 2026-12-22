"""H289: Exact global maximum English log-likelihood verification over ALL 24-crib survivors in:
  - Part A: All 7 surviving configurations of Single Ragged Columnar Transposition x Periodic Sub
            from `exact_column_frontier` (w=19 p=12, w=15 p=16 x4, w=16 p=15, w=16 p=16 Trans->Sub).
  - Part B: Non-commuting Double Polyalphabetic Substitution (`STD(p1) <-> KRYPTOS(p2)`, no trans)
            across all period pairs `p1, p2 in 2..=26` with `23 <= p1 + p2 <= 28` (1,080 canonical
            = 2,430 H70-mode settings) using exact Viterbi Max-Sum Admissible Branch-and-Bound.

Includes runtime brute-force BnB optimality oracle, 10 blinded pure-English positive controls
(4 Part A + 6 Part B), 20 composition-preserving K4 shuffles, and independent pure-Python 97-char
forward re-encryption verification.
"""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
    single_layer_enc_char,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122282
N_SHUFFLES = 20

FRONTIER_7_META = {
    "w19_p12_KRY_Vig_SubTrans_fwd": (19, 12, KRYPTOS_ALPHABET, "Vig", False),
    "w15_p16_STD_Vig_SubTrans_fwd": (15, 16, STD_ALPHABET, "Vig", False),
    "w15_p16_STD_Beau_SubTrans_fwd": (15, 16, STD_ALPHABET, "Beau", False),
    "w15_p16_KRY_Vig_SubTrans_fwd": (15, 16, KRYPTOS_ALPHABET, "Vig", False),
    "w15_p16_KRY_Beau_SubTrans_fwd": (15, 16, KRYPTOS_ALPHABET, "Beau", False),
    "w16_p15_STD_Vig_SubTrans_fwd": (16, 15, STD_ALPHABET, "Vig", False),
    "w16_p16_STD_Vig_TransSub_fwd": (16, 16, STD_ALPHABET, "Vig", True),
}

NONCOMM_8_META = [
    ("STD(Vig)->KRY(Vig)", STD_ALPHABET, "Vig", KRYPTOS_ALPHABET, "Vig"),
    ("STD(Vig)->KRY(Beau)", STD_ALPHABET, "Vig", KRYPTOS_ALPHABET, "Beau"),
    ("STD(Beau)->KRY(Vig)", STD_ALPHABET, "Beau", KRYPTOS_ALPHABET, "Vig"),
    ("STD(Beau)->KRY(Beau)", STD_ALPHABET, "Beau", KRYPTOS_ALPHABET, "Beau"),
    ("KRY(Vig)->STD(Vig)", KRYPTOS_ALPHABET, "Vig", STD_ALPHABET, "Vig"),
    ("KRY(Vig)->STD(Beau)", KRYPTOS_ALPHABET, "Vig", STD_ALPHABET, "Beau"),
    ("KRY(Beau)->STD(Vig)", KRYPTOS_ALPHABET, "Beau", STD_ALPHABET, "Vig"),
    ("KRY(Beau)->STD(Beau)", KRYPTOS_ALPHABET, "Beau", STD_ALPHABET, "Beau"),
]


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h282_frontier_exact_bound_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


# ── Independent Pure-Python Forward Encryption for Part A & Part B ──

def encrypt_single_col_fwd_py(
    pt: str,
    w: int,
    pi: list[int],
    alpha_str: str,
    mode: str,
    key_indices: list[int],
    sub_on_ct: bool,
) -> str:
    n = len(pt)
    p = len(key_indices)
    q, rem = divmod(n, w)
    pt_to_ct = [0] * n
    off = 0
    for c in pi:
        clen = q + 1 if c < rem else q
        for r in range(clen):
            pt_to_ct[r * w + c] = off + r
        off += clen
    assert off == n

    ct = [""] * n
    for u in range(n):
        z = pt_to_ct[u]
        res = (z % p) if sub_on_ct else (u % p)
        ct[z] = single_layer_enc_char(pt[u], key_indices[res], alpha_str, mode)
    return "".join(ct)


def encrypt_double_poly_py(
    pt: str,
    a1: str,
    m1: str,
    k1: list[int],
    a2: str,
    m2: str,
    k2: list[int],
) -> str:
    p1, p2 = len(k1), len(k2)
    out = []
    for u, ch in enumerate(pt):
        mid = single_layer_enc_char(ch, k1[u % p1], a1, m1)
        out.append(single_layer_enc_char(mid, k2[u % p2], a2, m2))
    return "".join(out)


def build_positives(eng_streams: list[str], log_pi: tuple, log_t: tuple) -> list[dict]:
    rng = random.Random(SEED + 33)
    positives: list[dict] = []

    def calc_unk_ll(pt: str) -> float:
        s = 0.0
        for st, en in ((0, 21), (34, 63), (74, 97)):
            prv = ord(pt[st]) - 65
            s += log_pi[prv]
            for u in range(st + 1, en):
                cur = ord(pt[u]) - 65
                s += log_t[prv][cur]
                prv = cur
        return s

    # 4 Part A positives matching the Frontier 7 specs
    a_specs = [
        ("pos_A1_w19_p12", "w19_p12_KRY_Vig_SubTrans_fwd", "Vig"),
        ("pos_A2_w15_p16", "w15_p16_STD_Beau_SubTrans_fwd", "Beau"),
        ("pos_A3_w16_p15", "w16_p15_STD_Vig_SubTrans_fwd", "Var"),
        ("pos_A4_w16_p16_ts", "w16_p16_STD_Vig_TransSub_fwd", "Vig"),
    ]
    for idx, (pid, spec_name, planted_mode) in enumerate(a_specs):
        w, p, al, _, sub_on_ct = FRONTIER_7_META[spec_name]
        pt = make_cribbed_english_97(eng_streams, idx)
        pi = list(range(w))
        rng.shuffle(pi)
        key = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_single_col_fwd_py(pt, w, pi, al, planted_mode, key, sub_on_ct)
        positives.append({
            "id": pid, "part": "A", "spec": spec_name,
            "true_pt": pt, "true_unk_ll": round(calc_unk_ll(pt), 6), "ct": ct,
        })

    # 6 Part B positives across p_sum in 23..28 (including Var, multi-component gcd>1, and 13x14 / 14x14)
    b_specs = [
        ("pos_B1_10x13_s23", STD_ALPHABET, "Vig", 10, KRYPTOS_ALPHABET, "Var", 13),
        ("pos_B2_11x13_s24", KRYPTOS_ALPHABET, "Beau", 11, STD_ALPHABET, "Vig", 13),
        ("pos_B3_12x13_s25", STD_ALPHABET, "Beau", 12, KRYPTOS_ALPHABET, "Beau", 13),
        ("pos_B4_13x13_s26", KRYPTOS_ALPHABET, "Vig", 13, STD_ALPHABET, "Beau", 13),
        ("pos_B5_13x14_s27", STD_ALPHABET, "Var", 13, KRYPTOS_ALPHABET, "Vig", 14),
        ("pos_B6_14x14_s28", KRYPTOS_ALPHABET, "Beau", 14, STD_ALPHABET, "Var", 14),
    ]
    for idx, (pid, a1, m1, p1, a2, m2, p2) in enumerate(b_specs):
        pt = make_cribbed_english_97(eng_streams, 4 + idx)
        k1 = [rng.randrange(26) for _ in range(p1)]
        k2 = [rng.randrange(26) for _ in range(p2)]
        ct = encrypt_double_poly_py(pt, a1, m1, k1, a2, m2, k2)
        positives.append({
            "id": pid, "part": "B", "true_periods": [p1, p2], "p_sum": p1 + p2,
            "true_pt": pt, "true_unk_ll": round(calc_unk_ll(pt), 6), "ct": ct,
        })

    return positives


def main() -> None:
    t0 = time.time()
    work_dir = find_temp_dir()
    print("[1/5] Loading frozen bigram LM & disjoint test plaintexts...", flush=True)
    lm_txt, _, log_pi, log_t = load_frozen_lm_and_texts(work_dir)
    eng_streams = load_disjoint_english_windows()

    print(f"[2/5] Compiling Rust exact-bound solver in temp dir ({work_dir})...", flush=True)
    exe_path = work_dir / ("h282_frontier_bound.exe" if os.name == "nt" else "h282_frontier_bound")
    subprocess.run(
        [
            "rustc",
            "-C", "opt-level=3",
            "-C", "target-cpu=native",
            str(HERE / "solver.rs"),
            "-o", str(exe_path),
        ],
        check=True,
    )

    print(f"[3/5] Building jobs: real K4, 10 blinded positive controls, and {N_SHUFFLES} K4 shuffles...", flush=True)
    positives = build_positives(eng_streams, log_pi, log_t)
    rng_shuf = random.Random(SEED + 800)
    k4_list = list(K4_CIPHERTEXT)
    shuffles: list[tuple[str, str]] = []
    for i in range(N_SHUFFLES):
        arr = k4_list[:]
        rng_shuf.shuffle(arr)
        shuffles.append((f"shuffle_{i:02d}", "".join(arr)))

    jobs_tsv = work_dir / "jobs.tsv"
    ct_lookup: dict[str, str] = {"K4": K4_CIPHERTEXT}
    lines = [f"K4\t{K4_CIPHERTEXT}\t1\t1"]
    for p in positives:
        da = "1" if p["part"] == "A" else "0"
        db = "1" if p["part"] == "B" else "0"
        lines.append(f"{p['id']}\t{p['ct']}\t{da}\t{db}")
        ct_lookup[p["id"]] = p["ct"]
    for sid, sct in shuffles:
        lines.append(f"{sid}\t{sct}\t1\t1")
        ct_lookup[sid] = sct
    jobs_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_out = work_dir / "raw_out.json"
    print("[4/5] Running Rust exact Viterbi-BnB & complete frontier enumeration...", flush=True)
    subprocess.run(
        [
            str(exe_path),
            "--lm", str(lm_txt),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ],
        check=True,
    )

    print("[5/5] Performing independent pure-Python 97-char re-encryption & statistical comparison...", flush=True)
    raw = json.loads(raw_out.read_text(encoding="utf-8"))
    job_map = {j["id"]: j for j in raw["jobs"]}

    verified_reenc = 0
    for jid, jd in job_map.items():
        ect = ct_lookup[jid]
        for r in jd["part_a"]:
            if r["active_assignments"] > 0:
                w, p, al, mode, sub_on_ct = FRONTIER_7_META[r["spec"]]
                re_ct = encrypt_single_col_fwd_py(r["best_pt"], w, r["best_pi"], al, mode, r["best_key"], sub_on_ct)
                assert re_ct == ect, f"Part A re-encryption mismatch on {jid} {r['spec']}"
                assert check_cribs(r["best_pt"]) == (24, 24)
                r["full_ioc"] = round(index_of_coincidence(r["best_pt"]), 6)
                verified_reenc += 1
        for c in jd["part_b_top"]:
            _, a1, m1, a2, m2 = NONCOMM_8_META[c["cfg_idx"]]
            re_ct = encrypt_double_poly_py(c["pt"], a1, m1, c["k1"], a2, m2, c["k2"])
            assert re_ct == ect, f"Part B re-encryption mismatch on {jid}"
            assert check_cribs(c["pt"]) == (24, 24)
            c["full_ioc"] = round(index_of_coincidence(c["pt"]), 6)
            verified_reenc += 1

    # Audit positive controls
    pos_audit = []
    for p in positives:
        jr = job_map[p["id"]]
        if p["part"] == "A":
            row = [r for r in jr["part_a"] if r["spec"] == p["spec"]][0]
            assert row["active_assignments"] > 0 and row["best_unk_ll"] >= p["true_unk_ll"] - 1e-6
            unk_m = sum(
                1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
                if row["best_pt"][u] == p["true_pt"][u]
            )
            pos_audit.append({
                "id": p["id"],
                "part": "A",
                "spec": p["spec"],
                "active_assignments": row["active_assignments"],
                "total_pi_key_solutions": row["total_pi_key_solutions"],
                "true_unk_ll": p["true_unk_ll"],
                "found_max_unk_ll": row["best_unk_ll"],
                "exact_bound_ge_truth": row["best_unk_ll"] >= p["true_unk_ll"] - 1e-6,
                "unk_73_matched": unk_m,
            })
        else:
            top1 = jr["part_b_top"][0]
            assert top1["unk_ll"] >= p["true_unk_ll"] - 1e-6
            unk_m = sum(
                1 for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en)
                if top1["pt"][u] == p["true_pt"][u]
            )
            pos_audit.append({
                "id": p["id"],
                "part": "B",
                "true_periods": p["true_periods"],
                "rank1_periods": [top1["p1"], top1["p2"]],
                "true_unk_ll": p["true_unk_ll"],
                "found_max_unk_ll": top1["unk_ll"],
                "exact_bound_ge_truth": top1["unk_ll"] >= p["true_unk_ll"] - 1e-6,
                "unk_73_matched": unk_m,
            })

    k4 = job_map["K4"]
    shufs = [job_map[f"shuffle_{i:02d}"] for i in range(N_SHUFFLES)]

    def best_part_a_ll(j: dict) -> float:
        vals = [r["best_unk_ll"] for r in j["part_a"] if r["best_unk_ll"] is not None]
        return max(vals) if vals else float("-inf")

    k4_a_max = best_part_a_ll(k4)
    shuf_a_maxs = [best_part_a_ll(s) for s in shufs]

    part_b_psum_comp = {}
    for ps_str in ("23", "24", "25", "26", "27", "28"):
        kv = k4["part_b_best_ll_by_psum"][ps_str]
        svs = [s["part_b_best_ll_by_psum"][ps_str] for s in shufs if s["part_b_best_ll_by_psum"][ps_str] is not None]
        part_b_psum_comp[ps_str] = {
            "k4_sat_can": k4["part_b_sat_by_psum"][ps_str],
            "shuf_mean_sat_can": round(sum(s["part_b_sat_by_psum"][ps_str] for s in shufs) / N_SHUFFLES, 2),
            "k4_exact_max_unk_ll": kv,
            "shuffles_ge_k4": sum(1 for v in svs if kv is not None and v >= kv) if kv is not None else len(svs),
            "shuf_median_max_ll": round(sorted(svs)[len(svs) // 2], 4) if svs else None,
            "shuf_best_max_ll": round(max(svs), 4) if svs else None,
        }

    summary = {
        "experiment": "H282_frontier_survivors_exact_bound",
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t0, 3),
        "viterbi_bnb_oracle": {
            "exhaustive_key_pairs": raw["oracle_key_pairs"],
            "bnb_nodes_used": raw["oracle_bnb_nodes"],
            "status": "PASS",
        },
        "independent_python_reencryptions_verified": verified_reenc,
        "positive_controls_10": {
            "all_bounds_ge_planted_truth": all(x["exact_bound_ge_truth"] for x in pos_audit),
            "details": pos_audit,
        },
        "k4_part_a_frontier_7": k4["part_a"],
        "part_a_shuffle_comparison_20": {
            "k4_global_max_unk_ll": round(k4_a_max, 6) if math.isfinite(k4_a_max) else None,
            "shuffles_with_any_survivor": sum(1 for v in shuf_a_maxs if math.isfinite(v)),
            "shuffles_ge_k4_max_ll": sum(1 for v in shuf_a_maxs if v >= k4_a_max),
            "shuf_max_unk_ll": round(max(shuf_a_maxs), 6) if any(math.isfinite(v) for v in shuf_a_maxs) else None,
        },
        "k4_part_b_top_15": k4["part_b_top"],
        "part_b_by_psum_comparison_20": part_b_psum_comp,
    }

    out_path = HERE / "results.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"DONE in {summary['total_wall_sec']}s! Wrote {out_path}", flush=True)
    print("Part A K4 max_unk_ll:", summary["part_a_shuffle_comparison_20"])
    print("Part B by p_sum:", json.dumps(part_b_psum_comp, indent=2))


if __name__ == "__main__":
    main()
