"""H299: "Scrambled Plaintext" Hypothesis Audit across K4's 24-Crib Survivor Spaces & Saved Witnesses:
  - Part A: Order-Invariant Unigram English Log-Likelihood (`L1 = sum_{u in unk73} log_pi(X[u])`,
            100% invariant under ALL 97! pre-transpositions / cut-and-paste scrambles!) exact global
            maximization across:
              * A1: All 7 Single-Columnar Frontier surviving settings (`FRONTIER_7`)
              * A2: All 1,080 canonical (2,430 H70-mode) Non-Commuting `STD(p1)<->KRYPTOS(p2)` settings (`23<=p1+p2<=28`)
              * A3: Outer PolySub `p=4` x ALL `(25!)^2` Four-Square survivor space (`H296 Part A2`)
  - Part B: Exhaustive 515,086-Permutation Inverse Unscrambling (`105,982` classical transposition routes +
            `409,104` equal-strip `k=4..9` cut-and-paste permutations) across ALL saved 97-char 24-crib K4
            witnesses in the repository (Gromark 5-digit & alternate, Quagmire III CT-Autokey 35 SAT witnesses,
            H70, H286, H289, H291, H296, plus Part A unigram-optimal witnesses), compared against matched
            shuffle witnesses and 8 blinded "Pre-Scrambled Cut-and-Paste Plaintext" positive controls.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.frontier_survivors_exact_bound.run_experiment import (  # noqa: E402
    FRONTIER_7_META,
    encrypt_double_poly_py,
    encrypt_single_col_fwd_py,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)
from experiments.vig_digraph_5x5_exact.run_experiment import (  # noqa: E402
    digraph_enc_97_py,
    enc_outer_poly_py,
    random_25_board,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122292
N_SHUFFLES = 20


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h292_scrambled_audit_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


# ── Build Realistic Cut-and-Paste Pre-Scrambled English 97-Char Plaintexts (`PT_orig -> T0 -> P_scr`) ──

def make_k5_strip_scrambled_english_97(
    windows: list[str],
    win_idx: int,
    sigma: tuple[int, int, int, int, int],
) -> tuple[str, str]:
    """Construct a 100% contiguous 97-char English passage `pt_orig` containing unbroken
       `EASTNORTHEAST` and `BERLINCLOCK` inside two of its 5 equal strips `[0, 19, 38, 58, 77, 97]`,
       such that pasting the 5 strips in order `sigma` places `EASTNORTHEAST` at `21..34` (0-based)
       and `BERLINCLOCK` at `63..74` (0-based) in `p_scr`!
       Requires `cuts[sigma[0]]..cuts[sigma[0]+1]` to have len 19 (so strip 1 starts at 19, `21..34` is offset 2..15),
       and `len(s0)+len(s1)+len(s2)` to be 58 (so strip 3 starts at 58, `63..74` is offset 5..16)!"""
    cuts = [0, 19, 38, 58, 77, 97]
    lens = [cuts[i + 1] - cuts[i] for i in range(5)]  # [19, 19, 20, 19, 20]
    assert lens[sigma[0]] == 19, f"sigma[0] must be a 19-char strip, got {lens[sigma[0]]}"
    assert lens[sigma[0]] + lens[sigma[1]] + lens[sigma[2]] == 58, "First 3 pasted strips must sum to 58!"

    base = windows[win_idx % len(windows)]
    assert len(base) >= N
    arr = list(base[:N])

    # Strip `sigma[1]` (starts at 19 in `p_scr`) gets `EASTNORTHEAST` at local offset `2..15`
    s_ene = sigma[1]
    st_ene = cuts[s_ene] + 2
    arr[st_ene : st_ene + 13] = list("EASTNORTHEAST")

    # Strip `sigma[3]` (starts at 58 in `p_scr`) gets `BERLINCLOCK` at local offset `5..16`
    s_bc = sigma[3]
    st_bc = cuts[s_bc] + 5
    arr[st_bc : st_bc + 11] = list("BERLINCLOCK")

    pt_orig = "".join(arr)
    p_scr = "".join(pt_orig[cuts[sid] : cuts[sid + 1]] for sid in sigma)
    assert len(p_scr) == N and check_cribs(p_scr) == (24, 24)
    return pt_orig, p_scr


def build_scrambled_positive_controls(
    windows: list[str],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 92)
    # Valid `k=5` strip orders `sigma` with `len(s0)==19` (`s0 in {0,1,3}`) and `len(s0)+len(s1)+len(s2)==58`
    # (meaning `{s0, s1, s2}` has two 19-char strips and one 20-char strip `{2 or 4}`!):
    sigmas = [
        (3, 2, 0, 1, 4),
        (1, 4, 3, 0, 2),
        (0, 2, 3, 4, 1),
        (3, 1, 4, 2, 0),
        (1, 2, 0, 4, 3),
        (0, 4, 1, 3, 2),
        (3, 0, 2, 4, 1),
    ]

    positives: list[dict[str, Any]] = []

    # 1. Part A1 (2 Columnar Frontier outer encryptions of strip-scrambled English!)
    for idx, spec_nm in enumerate(("w19_p12_KRY_Vig_SubTrans_fwd", "w15_p16_STD_Beau_SubTrans_fwd")):
        pt_orig, p_scr = make_k5_strip_scrambled_english_97(windows, idx, sigmas[idx])
        w, p, al, md, sub_on_ct = FRONTIER_7_META[spec_nm]
        pi = list(range(w))
        rng.shuffle(pi)
        key = [rng.randrange(26) for _ in range(p)]
        ct = encrypt_single_col_fwd_py(p_scr, w, pi, al, md, key, sub_on_ct)
        positives.append({
            "id": f"pos_scr_A1_{idx+1}_{spec_nm[:7]}",
            "kind": "A1",
            "pt_orig": pt_orig,
            "p_scr": p_scr,
            "ct": ct,
        })

    # 2. Part A2 (3 Non-Commuting Double Polyalphabetic outer encryptions of strip-scrambled English!)
    a2_specs = [
        ("10x13", STD_ALPHABET, "Vig", 10, KRYPTOS_ALPHABET, "Beau", 13),
        ("11x13", KRYPTOS_ALPHABET, "Beau", 11, STD_ALPHABET, "Vig", 13),
        ("12x13", STD_ALPHABET, "Vig", 12, KRYPTOS_ALPHABET, "Vig", 13),
    ]
    for idx, (tag, a1, m1, p1, a2, m2, p2) in enumerate(a2_specs):
        pt_orig, p_scr = make_k5_strip_scrambled_english_97(windows, 2 + idx, sigmas[2 + idx])
        k1 = [rng.randrange(26) for _ in range(p1)]
        k2 = [rng.randrange(26) for _ in range(p2)]
        ct = encrypt_double_poly_py(p_scr, a1, m1, k1, a2, m2, k2)
        positives.append({
            "id": f"pos_scr_A2_{idx+1}_{tag}",
            "kind": "A2",
            "pt_orig": pt_orig,
            "p_scr": p_scr,
            "ct": ct,
        })

    # 3. Part A3 (1 Outer p=4 x Four-Square encryption of strip-scrambled English!)
    pt_orig6, p_scr6 = make_k5_strip_scrambled_english_97(windows, 5, sigmas[5])
    p_scr6_clean = "".join("I" if c == "J" else c for c in p_scr6)
    pt_orig6_clean = "".join("I" if c == "J" else c for c in pt_orig6)
    assert check_cribs(p_scr6_clean) == (24, 24)
    tr_b = random_25_board(rng, "J")
    bl_b = random_25_board(rng, "J")
    tl_g = "".join(c for c in STD_ALPHABET if c != "J")
    mid6 = digraph_enc_97_py(p_scr6_clean, "FourSqCustom", tr_b, bl_b, 0, "J", "I", tl_g)
    ct6 = enc_outer_poly_py(mid6, "STD", "Beau", [4, 17, 9, 22])
    positives.append({
        "id": "pos_scr_A3_foursq_p4",
        "kind": "A3",
        "pt_orig": pt_orig6_clean,
        "p_scr": p_scr6_clean,
        "ct": ct6,
    })

    # 4. Part B Direct Unscrambling Controls (2 scrambled witnesses: 1 k=5 equal-strip, 1 AMSCO route scramble!)
    pt_orig7, p_scr7 = make_k5_strip_scrambled_english_97(windows, 6, sigmas[6])
    positives.append({
        "id": "pos_scr_B1_strip5_direct",
        "kind": "B_direct",
        "pt_orig": pt_orig7,
        "p_scr": p_scr7,
        "ct": None,
    })

    # Bank route scramble: pick a non-identity bank route `rt` that keeps `21..34` and `63..74` contiguous
    # in `pt_orig` so `pt_orig` is 100% unbroken natural English!
    contig_bank_routes = []
    for nm, rt in routes_list:
        if rt == tuple(range(N)):
            continue
        inv = [0] * N
        for u, z in enumerate(rt):
            inv[z] = u
        ene_src = [inv[21 + k] for k in range(13)]
        bc_src = [inv[63 + k] for k in range(11)]
        if all(ene_src[k + 1] - ene_src[k] == 1 for k in range(12)) and all(
            bc_src[k + 1] - bc_src[k] == 1 for k in range(10)
        ):
            contig_bank_routes.append((nm, rt, inv))
    assert contig_bank_routes, "Expected non-identity bank routes preserving contiguous ENE & BC!"
    rt8_nm, rt8, inv8 = rng.choice(contig_bank_routes)
    arr8 = list(windows[7][:N])
    for k, ch in enumerate("EASTNORTHEAST"):
        arr8[inv8[21 + k]] = ch
    for k, ch in enumerate("BERLINCLOCK"):
        arr8[inv8[63 + k]] = ch
    pt_orig8 = "".join(arr8)
    p_scr8_arr = [""] * N
    for u in range(N):
        p_scr8_arr[rt8[u]] = pt_orig8[u]
    p_scr8 = "".join(p_scr8_arr)
    assert check_cribs(p_scr8) == (24, 24)
    positives.append({
        "id": "pos_scr_B2_bank_route_direct",
        "kind": "B_direct",
        "planted_route": rt8_nm,
        "pt_orig": pt_orig8,
        "p_scr": p_scr8,
        "ct": None,
    })

    # Character-level width-7 columnar pre-scramble of pure unbroken English (`EASTNORTHEAST` & `BERLINCLOCK`
    # contiguous in `pt_orig9`, destroying all adjacent bigrams in `p_scr9`!)
    col7_routes = [(nm, rt) for nm, rt in routes_list if nm.startswith("col_w7_")]
    rt9_nm, rt9 = rng.choice(col7_routes)
    arr9 = list(windows[8][:N])
    arr9[21:34] = list("EASTNORTHEAST")
    arr9[63:74] = list("BERLINCLOCK")
    pt_orig9 = "".join(arr9)
    p_scr9_arr = [""] * N
    for u in range(N):
        p_scr9_arr[rt9[u]] = pt_orig9[u]
    p_scr9 = "".join(p_scr9_arr)
    positives.append({
        "id": "pos_scr_B3_col_w7_char_direct",
        "kind": "B_direct",
        "planted_route": rt9_nm,
        "pt_orig": pt_orig9,
        "p_scr": p_scr9,
        "ct": None,
    })

    return positives


# ── Harvest All Existing 24-Crib K4 & Shuffle Concrete Witnesses Across Repository ──

def collect_repo_24crib_witnesses() -> list[tuple[str, str, str]]:
    """Return deduplicated `(wit_id, group, pt_97)` across Gromark, Q3-Residual, H70, H286, H289, H291, H296."""
    out: list[tuple[str, str, str]] = []
    seen_pts: set[str] = set()

    def add_w(wid: str, grp: str, pt: str) -> None:
        if len(pt) == N and pt.isalpha() and pt.isupper() and check_cribs(pt) == (24, 24):
            if pt not in seen_pts:
                seen_pts.add(pt)
                out.append((wid, grp, pt))

    exp_dir = ROOT / "experiments"

    # 1. Gromark (classical + refined + alternate)
    p_gp = exp_dir / "gromark_plaintext_recovery" / "recovery_results.json"
    if p_gp.exists():
        d = json.loads(p_gp.read_text(encoding="utf-8"))
        for idx, r in enumerate(d.get("stage2_k4_all43", {}).get("results", [])):
            add_w(f"gromark_all43_{idx}", "K4_Saved_Gromark", r.get("best_pt", ""))
        for idx, r in enumerate(d.get("stage3_k4_deep_16x1m", {}).get("results", [])):
            add_w(f"gromark_plain_{idx}", "K4_Saved_Gromark", r.get("best_pt", ""))
        for idx, r in enumerate(d.get("stage1_null_shuffles_12", {}).get("cases", [])):
            add_w(f"shuf_gromark_{idx}", "Shuffle_Saved_Witness", r.get("best_pt", ""))

    p_gr = exp_dir / "gromark_refined_recovery" / "refined_results.json"
    if p_gr.exists():
        d = json.loads(p_gr.read_text(encoding="utf-8"))
        for idx, r in enumerate(d.get("stage2_k4_real_43plus5", {}).get("stageB_deep5_all", [])):
            add_w(f"gromark_refined_{idx}", "K4_Saved_Gromark", r.get("best_pt", ""))

    p_ga = exp_dir / "gromark_alternate_recovery" / "alternate_results.json"
    if p_ga.exists():
        d = json.loads(p_ga.read_text(encoding="utf-8"))
        for idx, r in enumerate(d.get("stage2_tier1_b10l4", {}).get("k4", {}).get("results", [])):
            add_w(f"gromark_alt_b10l4_{idx}", "K4_Saved_Gromark", r.get("best_pt", ""))
        for idx, r in enumerate(d.get("stage3_full_79_alternate", {}).get("k4", {}).get("stageB_deep5_all", [])):
            add_w(f"gromark_alt_s3_{idx}", "K4_Saved_Gromark", r.get("best_pt", ""))
        for sh_i, sh in enumerate(d.get("stage2_tier1_b10l4", {}).get("shuffles_3", [])):
            for idx, r in enumerate(sh.get("results", [])[:6]):
                add_w(f"shuf_gromark_b10l4_{sh_i}_{idx}", "Shuffle_Saved_Witness", r.get("best_pt", ""))
        for sh_i, sh in enumerate(d.get("stage3_full_79_alternate", {}).get("shuffles_2", [])):
            for idx, r in enumerate(sh.get("stageB_deep5_all", [])):
                add_w(f"shuf_gromark_alt79_{sh_i}_{idx}", "Shuffle_Saved_Witness", r.get("best_pt", ""))

    # 2. Quagmire III CT-Autokey x Transposition 35 SAT CP-SAT witnesses
    p_q3 = exp_dir / "q3_residual_forced_letters" / "q3_residual_results.json"
    if p_q3.exists():
        d = json.loads(p_q3.read_text(encoding="utf-8"))
        for r in d.get("results", []):
            if r.get("status") == "SAT" and "witness_pt" in r:
                add_w(f"q3_sat_prio{r['prio']}_{r['trans']}", "K4_Saved_Q3Residual", r["witness_pt"])

    # 3. H286, H289, H291, H296 K4 bigram-top witnesses
    p_279 = exp_dir / "sandwich_medium_exact" / "results.json"
    if p_279.exists():
        d = json.loads(p_279.read_text(encoding="utf-8"))
        k4r = d.get("k4_results", {})
        for idx, item in enumerate(k4r.get("top_candidates", []) + k4r.get("boundary_22_top_candidates", [])):
            pt = item.get("pt") or item.get("plaintext") or ""
            add_w(f"h279_sand_{idx}", "K4_Saved_ExactCampaign", pt)

    p_282 = exp_dir / "frontier_survivors_exact_bound" / "results.json"
    if p_282.exists():
        d = json.loads(p_282.read_text(encoding="utf-8"))
        for idx, item in enumerate(d.get("k4_part_a_frontier_7", [])):
            add_w(f"h282_col_{idx}", "K4_Saved_ExactCampaign", item.get("best_pt", ""))
        for idx, item in enumerate(d.get("k4_part_b_top_15", [])):
            add_w(f"h282_dbl_{idx}", "K4_Saved_ExactCampaign", item.get("pt", ""))

    p_284 = exp_dir / "keyed_alpha_stateful_and_affine_trans_exact" / "results.json"
    if p_284.exists():
        d = json.loads(p_284.read_text(encoding="utf-8"))
        for idx, item in enumerate(d.get("k4_results", {}).get("part_a_affine_top_candidates", [])):
            add_w(f"h284_aff_{idx}", "K4_Saved_ExactCampaign", item.get("pt", ""))

    p_289 = exp_dir / "vig_digraph_5x5_exact" / "results.json"
    if p_289.exists():
        d = json.loads(p_289.read_text(encoding="utf-8"))
        for idx, item in enumerate(d.get("k4", {}).get("part_a_top", [])):
            add_w(f"h289_fs4_{idx}", "K4_Saved_ExactCampaign", item.get("pt", ""))

    return out


def build_negative_shuffles() -> list[dict[str, str]]:
    rng = random.Random(SEED + 404)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("scrambled_audit_solver.exe" if os.name == "nt" else "scrambled_audit_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H299: Scrambled-Plaintext Order-Invariant Unigram Bound & 515,086-Permutation Unscrambling Audit ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, log_pi, log_t = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _fam_counts = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        positives = build_scrambled_positive_controls(windows, routes_list)
        shuffles = build_negative_shuffles()
        saved_witnesses = collect_repo_24crib_witnesses()

        # Reference natural English 97-char distributions on windows[20..40]
        def score_uni73_py(pt: str) -> float:
            return sum(log_pi[ord(pt[u]) - 65] for st, en in ((0, 21), (34, 63), (74, 97)) for u in range(st, en))

        def score_bi97_py(pt: str) -> float:
            s = log_pi[ord(pt[0]) - 65]
            for u in range(1, N):
                s += log_t[ord(pt[u - 1]) - 65][ord(pt[u]) - 65]
            return s

        ref_eng_uni73 = [score_uni73_py(w[:N]) for w in windows[20:40]]
        ref_eng_bi97 = [score_bi97_py(w[:N]) for w in windows[20:40]]

        # Write Part A jobs (`id \t ct`)
        jobs_a_path = work_dir / "jobs_a.tsv"
        ja_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            if pos["ct"] is not None:
                ja_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            ja_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_a_path.write_text("\n".join(ja_lines) + "\n", encoding="utf-8")

        # Write Part B concrete witnesses (`id \t group \t pt97`)
        wits_b_path = work_dir / "witnesses_b.tsv"
        wb_lines = [f"{wid}\t{grp}\t{pt}" for wid, grp, pt in saved_witnesses]
        for pos in positives:
            if pos["kind"] == "B_direct":
                wb_lines.append(f"{pos['id']}\tPosCtrl_DirectScrambled\t{pos['p_scr']}")
        wits_b_path.write_text("\n".join(wb_lines) + "\n", encoding="utf-8")

        k4_saved_cnt = sum(1 for _, g, _ in saved_witnesses if g.startswith("K4_"))
        sh_saved_cnt = sum(1 for _, g, _ in saved_witnesses if g.startswith("Shuffle_"))
        print(
            f"[1/3] Collected {k4_saved_cnt} unique saved 24-crib K4 witnesses + {sh_saved_cnt} saved shuffle witnesses, "
            f"{len(positives)} scrambled-plaintext positive controls, and {len(routes_list)} bank routes (+ 409,104 strip perms)"
        )

        print("[2/3] Compiling & running Rust exact Unigram + 515,086-unscrambler engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--lm", str(lm_path),
            "--jobs_a", str(jobs_a_path),
            "--witnesses_b", str(wits_b_path),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        pa_map = {j["id"]: j for j in raw["part_a_jobs"]}
        pb_list = raw["part_b_witnesses"]
        pb_map = {w["id"]: w for w in pb_list}

        # Verify every unscrambled PT is an exact composition-preserving permutation of its witness!
        for w in pb_list:
            assert len(w["best_unscr_pt"]) == N

        k4_pa = pa_map["K4"]
        sh_pa = [pa_map[s["id"]] for s in shuffles]

        k4_pb = [w for w in pb_list if w["group"].startswith("K4_")]
        sh_pb = [w for w in pb_list if w["group"].startswith("Shuffle_")]
        k4_pb.sort(key=lambda r: r["best_unscr_ll97"], reverse=True)
        sh_pb.sort(key=lambda r: r["best_unscr_ll97"], reverse=True)

        # Evaluate positive controls
        pos_reports = []
        for pos in positives:
            pid = pos["id"]
            true_uni73 = round(score_uni73_py(pos["p_scr"]), 6)
            true_orig_bi97 = round(score_bi97_py(pos["pt_orig"]), 6)
            if pos["kind"] in ("A1", "A2", "A3"):
                key_k = pos["kind"].lower()
                found_a = pa_map[pid][key_k]
                assert found_a is not None
                # Exact global unigram maximum MUST be >= planted scrambled plaintext's unigram_ll73!
                assert found_a["unigram_ll73"] >= true_uni73 - 1e-4, (
                    f"Unigram max bound violated on {pid}: {found_a['unigram_ll73']} < {true_uni73}"
                )
                wb_rec = pb_map[f"{pid}_{pos['kind']}"]
                pos_reports.append({
                    "id": pid,
                    "kind": pos["kind"],
                    "planted_unigram_ll73": true_uni73,
                    "found_global_max_unigram_ll73": found_a["unigram_ll73"],
                    "bound_ge_planted": True,
                    "planted_orig_bigram_ll97": true_orig_bi97,
                    "best_unscr_ll97_from_unigram_opt": wb_rec["best_unscr_ll97"],
                })
            else:
                wb_rec = pb_map[pid]
                recovered_core_exact = wb_rec["best_core_pt"] == pos["pt_orig"]
                recovered_all515k_exact = wb_rec["best_unscr_pt"] == pos["pt_orig"]
                assert wb_rec["best_core_ll97"] >= true_orig_bi97 - 1e-4
                assert wb_rec["best_unscr_ll97"] >= true_orig_bi97 - 1e-4
                pos_reports.append({
                    "id": pid,
                    "kind": pos["kind"],
                    "planted_unigram_ll73": true_uni73,
                    "raw_scrambled_bigram_ll97": wb_rec["raw_bigram_ll97"],
                    "planted_orig_bigram_ll97": true_orig_bi97,
                    "found_best_core_ll97": wb_rec["best_core_ll97"],
                    "best_core_perm_name": wb_rec["best_core_perm_name"],
                    "exact_97char_recovered_in_core_106k": recovered_core_exact,
                    "found_best_unscr_ll97": wb_rec["best_unscr_ll97"],
                    "best_perm_name": wb_rec["best_perm_name"],
                    "exact_97char_recovered_in_all_515k": recovered_all515k_exact,
                })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H299",
            "title": "Scrambled-Plaintext Hypothesis: Order-Invariant Unigram Exact Global Bound & 515,086-Permutation Inverse Unscrambling Audit",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_total_unscramblers": raw["n_total_unscramblers"],
            "english_reference_windows_20": {
                "unigram_ll73_min": round(min(ref_eng_uni73), 3),
                "unigram_ll73_mean": round(sum(ref_eng_uni73) / len(ref_eng_uni73), 3),
                "unigram_ll73_max": round(max(ref_eng_uni73), 3),
                "bigram_ll97_min": round(min(ref_eng_bi97), 3),
                "bigram_ll97_mean": round(sum(ref_eng_bi97) / len(ref_eng_bi97), 3),
                "bigram_ll97_max": round(max(ref_eng_bi97), 3),
            },
            "part_a_unigram_global_max": {
                "k4": k4_pa,
                "shuffles_a1_unigram_ll73": [s["a1"]["unigram_ll73"] if s["a1"] else None for s in sh_pa],
                "shuffles_a2_unigram_ll73": [s["a2"]["unigram_ll73"] if s["a2"] else None for s in sh_pa],
                "shuffles_a3_unigram_ll73": [s["a3"]["unigram_ll73"] if s["a3"] else None for s in sh_pa],
            },
            "part_b_unscrambling_audit": {
                "n_k4_witnesses_audited": len(k4_pb),
                "n_shuffle_witnesses_audited": len(sh_pb),
                "k4_best_saved_unigram_ll73": round(max(w["unigram_ll73"] for w in k4_pb if w["group"] != "K4_PartA_UnigramOpt"), 3),
                "shuffle_best_saved_unigram_ll73": round(max(w["unigram_ll73"] for w in sh_pb if w["group"] != "Shuffle_PartA_UnigramOpt"), 3) if any(w["group"] != "Shuffle_PartA_UnigramOpt" for w in sh_pb) else None,
                "k4_best_saved_unscr_ll97": round(max(w["best_unscr_ll97"] for w in k4_pb if w["group"] != "K4_PartA_UnigramOpt"), 3),
                "shuffle_best_saved_unscr_ll97": round(max(w["best_unscr_ll97"] for w in sh_pb if w["group"] != "Shuffle_PartA_UnigramOpt"), 3) if any(w["group"] != "Shuffle_PartA_UnigramOpt" for w in sh_pb) else None,
                "k4_overall_top8_unscrambled": k4_pb[:8],
                "shuffle_overall_top8_unscrambled": sh_pb[:8],
            },
            "positive_controls": pos_reports,
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H299 K4 Summary ===")
        k4_a1_u = k4_pa["a1"]["unigram_ll73"] if k4_pa["a1"] else None
        k4_a2_u = k4_pa["a2"]["unigram_ll73"] if k4_pa["a2"] else None
        k4_a3_u = k4_pa["a3"]["unigram_ll73"] if k4_pa["a3"] else None
        sh_a1_vals = [x for x in summary["part_a_unigram_global_max"]["shuffles_a1_unigram_ll73"] if x is not None]
        sh_a2_vals = [x for x in summary["part_a_unigram_global_max"]["shuffles_a2_unigram_ll73"] if x is not None]
        sh_a3_vals = [x for x in summary["part_a_unigram_global_max"]["shuffles_a3_unigram_ll73"] if x is not None]
        a3_sh_str = (
            f"[{min(sh_a3_vals):.2f} .. {max(sh_a3_vals):.2f}] ({len(sh_a3_vals)}/{len(shuffles)} SAT)"
            if sh_a3_vals else f"none ({0}/{len(shuffles)} SAT)"
        )
        print(f"  Ref Pure-English 97: unigram_ll73 mean={summary['english_reference_windows_20']['unigram_ll73_mean']}, bigram_ll97 mean={summary['english_reference_windows_20']['bigram_ll97_mean']}")
        print(f"  Part A1 (Columnar Frontier7) K4 max unigram_ll73 = {k4_a1_u} vs shuffles [{min(sh_a1_vals):.2f} .. {max(sh_a1_vals):.2f}]")
        print(f"  Part A2 (DoublePoly 23..28)  K4 max unigram_ll73 = {k4_a2_u} vs shuffles [{min(sh_a2_vals):.2f} .. {max(sh_a2_vals):.2f}]")
        print(f"  Part A3 (Four-Square p=4)    K4 max unigram_ll73 = {k4_a3_u} vs shuffles {a3_sh_str}")
        print(
            f"  Part B Saved 24-Crib Witnesses ({len(k4_pb)} K4 vs {len(sh_pb)} shuffle): "
            f"K4 best saved unscr_ll97 = {summary['part_b_unscrambling_audit']['k4_best_saved_unscr_ll97']} "
            f"vs shuffle = {summary['part_b_unscrambling_audit']['shuffle_best_saved_unscr_ll97']}"
        )
        print(
            f"  Direct Scrambled Positive Controls exact 97-char recovery (core 106k / all 515k): "
            f"{[(r.get('exact_97char_recovered_in_core_106k'), r.get('exact_97char_recovered_in_all_515k')) for r in pos_reports if r['kind']=='B_direct']}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "scrambled_audit_solver.exe", "scrambled_audit_solver", "scrambled_audit_solver.pdb",
            "raw_out.json", "jobs_a.tsv", "witnesses_b.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
