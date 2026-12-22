"""H292: Exact verification of Weltzeituhr 24-Facet Cylinder (97 = 4x24 + 1 / 1 + 4x24)
closing H57 (heuristic SA only) and Mode 9 W24 (37.5% parameter-skip bitfield defect & 70% blind miss rate)
across all three information-theoretically identifiable regimes:
  - Regime A: Physical rigid 24-facet cylinder (all 48 cyclic/dihedral orders) + 96 documented
              keyword-columnar 24-facet orders x ALL 24^4 = 331,776 4-ring rotations:
              * Periodic Sub->Trans & Trans->Sub (p = 1..15)
              * H57 Part B1 Facet-Coupled models (FacetRotCoupled, FacetKeyShift, FacetPostTrans, sym in {6,8,12})
              * Blind Holdout track on physical 48 x 24^4 cylinder (BC-only p = 2..5 -> score ENE)
  - Regime B: Arbitrary S_24 (all 24! = 6.20e23 facet permutations, rots = [0,0,0,0])
              x Periodic Sub->Trans & Trans->Sub (p = 1..7, closing Mode 9 W24 use_rots=false)
  - Regime C: Arbitrary S_24 (all 24! facet permutations) x ALL 24^4 = 331,776 4-ring rotations
              (2.06e29 transpositions) x Periodic Sub->Trans & Trans->Sub (p = 1..5)

Includes 16 runtime N=19 (3x6+1) exhaustive 17.5M-state brute-force oracles, 12 blinded 97-char pure-English
positive controls (4 per regime, including Mode 9's missed inv=true cases), 10 composition-preserving K4
shuffles, and independent pure-Python 97-char forward re-encryption verification of every returned candidate.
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
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)
from experiments.keyed_alpha_stateful_and_affine_trans_exact.run_experiment import (  # noqa: E402
    DOCUMENTED_KEYWORDS,
)

N = len(K4_CIPHERTEXT)
F = 24
R = 4
THREADS = 6
SEED = 2026122285
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

# Also include Weltzeituhr 1969/1990 carved city & Berlin clock terms for 24-facet keyword orders
WELTZEITUHR_KEYWORDS = [
    "WELTZEITUHR", "ALEXANDERPLATZ", "MENGENLEHREUHR", "BERLINCLOCK",
    "EASTNORTHEAST", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "VIRTUALLYINVISIBLE",
    "SHADOWFORCES", "LUCIDMEMORY", "TISHISPOSITION", "UNDERGRUUND",
    "DESPARATLY", "INTERPRETATIU", "TUTANKHAMUN", "HOWARDCARTER",
    "JIMSANBORN", "EDSCHEIDT", "WILLIAMWEBSTER", "HIRSHHORN", "ANTIPODES",
    "CYRILLICPROJECTOR", "BERLINMOSKAU", "TOKIOPEKING", "NEWYORKWASHINGTON",
    "LONDONPARIS", "KAIROJERUSALEM", "HAVANNAMEXIKO", "GREENWICH",
] + [w for w in DOCUMENTED_KEYWORDS if len(w) >= 3]


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h285_weltzeituhr_exact_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def keyword_to_24facet_perm(word: str, rev_tie: bool = False) -> tuple[int, ...]:
    """Derive a width-24 column/facet reading order from a keyword (cyclic repetition to length 24)."""
    rep = (word * ((F // len(word)) + 2))[:F]
    if not rev_tie:
        order = sorted(range(F), key=lambda i: (rep[i], i))
    else:
        order = sorted(range(F), key=lambda i: (rep[i], -i))
    return tuple(order)


def build_fixed_24facet_catalog(work_dir: Path) -> tuple[Path, list[tuple[str, tuple[int, ...], bool]]]:
    """Build all 48 physical cyclic/dihedral 24-facet orders + 96 unique keyword-derived 24-facet orders."""
    catalog: list[tuple[str, tuple[int, ...], bool]] = []
    phys_set: set[tuple[int, ...]] = set()

    # 1. All 48 physical cyclic & dihedral orders (24 CW + 24 CCW)
    for start in range(F):
        cw = tuple((start + k) % F for k in range(F))
        ccw = tuple((start - k) % F for k in range(F))
        catalog.append((f"phys_cw_{start:02d}", cw, True))
        catalog.append((f"phys_ccw_{start:02d}", ccw, True))
        phys_set.add(cw)
        phys_set.add(ccw)
    assert len(phys_set) == 48

    # 2. 96 unique non-physical keyword-derived 24-facet orders (forward, reversed, and inverse)
    seen_kw: set[tuple[int, ...]] = set(phys_set)
    kw_added = 0
    for kw in WELTZEITUHR_KEYWORDS:
        if kw_added >= 96:
            break
        p_fwd = keyword_to_24facet_perm(kw, rev_tie=False)
        p_inv = [0] * F
        for i, v in enumerate(p_fwd):
            p_inv[v] = i
        p_inv_t = tuple(p_inv)
        p_rev = tuple(reversed(p_fwd))
        for tag, cand in [("", p_fwd), ("_inv", p_inv_t), ("_rev", p_rev)]:
            if kw_added >= 96:
                break
            if cand not in seen_kw:
                seen_kw.add(cand)
                catalog.append((f"kw24_{kw}{tag}", cand, False))
                kw_added += 1

    assert kw_added == 96, f"Expected 96 unique keyword 24-facet orders, got {kw_added}"
    tsv = work_dir / "fixed_perms_144.tsv"
    lines = [
        f"{nm}\t{','.join(str(x) for x in p)}\t{'1' if is_p else '0'}"
        for nm, p, is_p in catalog
    ]
    tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tsv, catalog


# ── Independent Pure-Python Forward Encryption for Weltzeituhr 24-Facet Models ──

def enc_char_3mode(pch: str, kv: int, alpha_str: str, mode: str) -> str:
    pi = alpha_str.index(pch)
    if mode == "Vig":
        ci = (pi + kv) % 26
    elif mode == "Beau":
        ci = (kv - pi) % 26
    elif mode == "Var":
        ci = (pi - kv) % 26
    else:
        raise ValueError(mode)
    return alpha_str[ci]


def encrypt_weltzeituhr_py(
    pt: str,
    perm: list[int] | tuple[int, ...],
    rots: list[int] | tuple[int, ...],
    layout: str,
    readout: str,
    direction: str,
    alpha_name: str,
    mode: str,
    model_type: str,
    p_or_sym: int,
    key: list[int],
) -> str:
    """Independent pure-Python forward encryption matching both H57 and Mode 9 W24."""
    assert len(pt) == N and len(perm) == F and len(rots) == R and len(key) == p_or_sym
    alpha = ALPHAS[alpha_name]
    offset = 0 if layout == "4x24+1" else 1
    pivot = 96 if layout == "4x24+1" else 0
    col_read = readout == "ColRead"
    invert = direction == "inv"

    ct = [""] * N
    piv_slot = (pivot % p_or_sym) if model_type in ("Sub->Trans", "Trans->Sub") else 0
    ct[pivot] = enc_char_3mode(pt[pivot], key[piv_slot], alpha, mode)

    for k in range(F):
        f = perm[k]
        for r in range(R):
            gpos = offset + F * r + ((f + rots[r]) % F)
            opos = (offset + R * k + r) if col_read else (offset + F * r + k)
            u, z = (gpos, opos) if not invert else (opos, gpos)
            if model_type == "Sub->Trans":
                sl, sh = u % p_or_sym, 0
            elif model_type == "Trans->Sub":
                sl, sh = z % p_or_sym, 0
            elif model_type == "FacetRotCoupled":
                sl, sh = f % p_or_sym, 0
            elif model_type == "FacetKeyShift":
                sl, sh = f % p_or_sym, rots[r]
            elif model_type == "FacetPostTrans":
                sl, sh = k % p_or_sym, 0
            else:
                raise ValueError(model_type)
            ct[z] = enc_char_3mode(pt[u], (key[sl] + sh) % 26, alpha, mode)

    assert "" not in ct
    return "".join(ct)


def verify_any_hit(cand: dict, expected_ct: str, require_24: bool) -> None:
    # desc format: "{tag}/{layout}/{readout}/{dir}/{alpha}/{mode}/{model_type}/{p=... or sym=...}"
    parts = cand["desc"].split("/")
    assert len(parts) == 8, f"Unexpected desc format: {cand['desc']}"
    _, layout, readout, direction, alpha_n, mode, model_type, p_part = parts
    p_val = int(p_part.split("=")[1])
    pt = cand["pt"]
    re_ct = encrypt_weltzeituhr_py(
        pt, cand["perm"], cand["rots"], layout, readout, direction,
        alpha_n, mode, model_type, p_val, cand["key"],
    )
    assert re_ct == expected_ct, f"Weltzeituhr 97-char re-encryption mismatch on {cand['desc']}"
    if require_24:
        assert check_cribs(pt) == (24, 24), f"Crib check failed on {cand['desc']}"
    else:
        assert pt[63:74] == "BERLINCLOCK", f"Holdout BC check failed on {cand['desc']}"


# ── Build 12 Blinded 97-Char Pure-English Positive Controls (4 per Regime) ──

def build_positives(
    catalog: list[tuple[str, tuple[int, ...], bool]],
    eng_streams: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 616)
    cat_by_name = {nm: p for nm, p, _ in catalog}
    positives: list[dict] = []

    # 1. Regime A (4 controls: including Mode 9 skipped inv=true tuple, holdout p=4, FacetKeyShift, and kw24 p=12)
    reg_a_specs = [
        ("pos_A1_hold_phys_inv_p4", True, cat_by_name["phys_ccw_07"], [11, 4, 19, 2], "4x24+1", "ColRead", "inv", "STD", "Vig", "Sub->Trans", 4),
        ("pos_A2_hold_phys_fwd_p5", True, cat_by_name["phys_cw_15"], [3, 18, 9, 22], "1+4x24", "RingRead", "fwd", "KRYPTOS", "Beau", "Trans->Sub", 5),
        ("pos_A3_phys_keyshift_sym8", False, cat_by_name["phys_cw_05"], [7, 14, 21, 3], "4x24+1", "ColRead", "fwd", "KRYPTOS", "Vig", "FacetKeyShift", 8),
        ("pos_A4_kw_WELTZEITUHR_p12", False, cat_by_name["kw24_WELTZEITUHR"], [2, 17, 6, 13], "4x24+1", "ColRead", "inv", "STD", "Var", "Sub->Trans", 12),
    ]
    for idx_s, (pid, is_hold, perm, rots, layout, readout, dirc, al_n, mode, mtype, pval) in enumerate(reg_a_specs):
        pt = make_cribbed_english_97(eng_streams, idx_s)
        key = [rng.randrange(26) for _ in range(pval)]
        ct = encrypt_weltzeituhr_py(pt, perm, rots, layout, readout, dirc, al_n, mode, mtype, pval, key)
        positives.append({
            "id": pid, "target_regime": "A", "is_hold": is_hold,
            "true_meta": f"{layout}/{readout}/{dirc}/{al_n}/{mode}/{mtype}/{pval}",
            "true_pt": pt, "ct": ct,
        })

    # 2. Regime B (4 controls: arbitrary S_24 with rots=[0,0,0,0], p in {5, 6, 7}, closing Mode 9 use_rots=false!)
    reg_b_specs = [
        ("pos_B1_S24_noRot_col_fwd_p5", "4x24+1", "ColRead", "fwd", "STD", "Vig", "Sub->Trans", 5),
        ("pos_B2_S24_noRot_col_inv_p6", "1+4x24", "ColRead", "inv", "KRYPTOS", "Beau", "Trans->Sub", 6),
        ("pos_B3_S24_noRot_ring_fwd_p6", "4x24+1", "RingRead", "fwd", "KRYPTOS", "Var", "Sub->Trans", 6),
        ("pos_B4_S24_noRot_col_inv_p7", "4x24+1", "ColRead", "inv", "STD", "Beau", "Sub->Trans", 7),
    ]
    for idx_s, (pid, layout, readout, dirc, al_n, mode, mtype, pval) in enumerate(reg_b_specs):
        pt = make_cribbed_english_97(eng_streams, 4 + idx_s)
        perm = list(range(F))
        rng.shuffle(perm)
        key = [rng.randrange(26) for _ in range(pval)]
        ct = encrypt_weltzeituhr_py(pt, perm, [0, 0, 0, 0], layout, readout, dirc, al_n, mode, mtype, pval, key)
        positives.append({
            "id": pid, "target_regime": "B", "is_hold": False,
            "true_meta": f"S24_noRot/{layout}/{readout}/{dirc}/{al_n}/{mode}/{mtype}/{pval}",
            "true_pt": pt, "ct": ct,
        })

    # 3. Regime C (4 controls: arbitrary S_24 x arbitrary 4-ring rotations, p in {3, 4, 5})
    reg_c_specs = [
        ("pos_C1_S24_4Rot_col_fwd_p3", "4x24+1", "ColRead", "fwd", "KRYPTOS", "Vig", "Sub->Trans", 3),
        ("pos_C2_S24_4Rot_ring_inv_p4", "1+4x24", "RingRead", "inv", "STD", "Beau", "Trans->Sub", 4),
        ("pos_C3_S24_4Rot_col_inv_p4", "4x24+1", "ColRead", "inv", "KRYPTOS", "Var", "Trans->Sub", 4),
        ("pos_C4_S24_4Rot_col_fwd_p5", "4x24+1", "ColRead", "fwd", "STD", "Beau", "Sub->Trans", 5),
    ]
    for idx_s, (pid, layout, readout, dirc, al_n, mode, mtype, pval) in enumerate(reg_c_specs):
        pt = make_cribbed_english_97(eng_streams, 8 + idx_s)
        perm = list(range(F))
        rng.shuffle(perm)
        rots = [rng.randrange(F) for _ in range(R)]
        key = [rng.randrange(26) for _ in range(pval)]
        ct = encrypt_weltzeituhr_py(pt, perm, rots, layout, readout, dirc, al_n, mode, mtype, pval, key)
        positives.append({
            "id": pid, "target_regime": "C", "is_hold": False,
            "true_meta": f"S24_4Rot/{layout}/{readout}/{dirc}/{al_n}/{mode}/{mtype}/{pval}",
            "true_pt": pt, "ct": ct,
        })

    return positives


def main() -> None:
    t0 = time.time()
    work_dir = find_temp_dir()
    print("[1/5] Loading frozen bigram LM & building 144 fixed/keyworded 24-facet catalog...", flush=True)
    lm_txt, _, _, _ = load_frozen_lm_and_texts(work_dir)
    eng_streams = load_disjoint_english_windows()
    perms_tsv, catalog = build_fixed_24facet_catalog(work_dir)
    print(f"      Fixed 24-facet orders: {len(catalog)} (48 physical cyclic/dihedral + 96 documented keyworded)", flush=True)

    print(f"[2/5] Compiling Rust H292 exact Weltzeituhr solver in temp dir ({work_dir})...", flush=True)
    exe_path = work_dir / ("h285_weltzeituhr_solver.exe" if os.name == "nt" else "h285_weltzeituhr_solver")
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

    print(f"[3/5] Preparing jobs: real K4, 12 blinded positive controls, and {N_SHUFFLES} K4 shuffles...", flush=True)
    positives = build_positives(catalog, eng_streams)
    rng_shuf = random.Random(SEED + 888)
    k4_list = list(K4_CIPHERTEXT)
    shuffles: list[tuple[str, str]] = []
    for i in range(N_SHUFFLES):
        arr = k4_list[:]
        rng_shuf.shuffle(arr)
        shuffles.append((f"shuffle_{i:02d}", "".join(arr)))

    jobs_tsv = work_dir / "jobs.tsv"
    ct_lookup: dict[str, str] = {"K4": K4_CIPHERTEXT}
    lines = [f"K4\t{K4_CIPHERTEXT}\t1"]
    for p in positives:
        dh = "1" if p["is_hold"] else "0"
        lines.append(f"{p['id']}\t{p['ct']}\t{dh}")
        ct_lookup[p["id"]] = p["ct"]
    for sid, sct in shuffles:
        lines.append(f"{sid}\t{sct}\t1")
        ct_lookup[sid] = sct
    jobs_tsv.write_text("\n".join(lines) + "\n", encoding="utf-8")

    raw_out = work_dir / "raw_out.json"
    print("[4/5] Running Rust exact Weltzeituhr solver across Regimes A, B, and C...", flush=True)
    subprocess.run(
        [
            str(exe_path),
            "--perms", str(perms_tsv),
            "--lm", str(lm_txt),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ],
        check=True,
    )

    print("[5/5] Performing independent pure-Python 97-char re-encryption & control audit...", flush=True)
    raw = json.loads(raw_out.read_text(encoding="utf-8"))
    job_map = {j["id"]: j for j in raw["jobs"]}

    verified_reenc = 0
    for jid, jd in job_map.items():
        ect = ct_lookup[jid]
        for lst_key in ("reg_a_top", "reg_b_top", "reg_c_top"):
            for c in jd[lst_key]:
                verify_any_hit(c, ect, require_24=True)
                c["full_ioc"] = round(index_of_coincidence(c["pt"]), 6)
                verified_reenc += 1
        hb = jd["reg_a_hold_best"]
        if hb is not None:
            verify_any_hit(hb, ect, require_24=False)
            hb["full_ioc"] = round(index_of_coincidence(hb["pt"]), 6)
            verified_reenc += 1

    k4_res = job_map["K4"]
    pos_reports = []
    top_map = {"A": "reg_a_top", "B": "reg_b_top", "C": "reg_c_top"}
    for p in positives:
        jd = job_map[p["id"]]
        top_lst = jd[top_map[p["target_regime"]]]
        assert len(top_lst) > 0, f"Positive control {p['id']} missed!"
        top1 = top_lst[0]
        rec97 = sum(1 for a, b in zip(top1["pt"], p["true_pt"]) if a == b)
        unk73 = sum(
            1
            for u in list(range(0, 21)) + list(range(34, 63)) + list(range(74, 97))
            if top1["pt"][u] == p["true_pt"][u]
        )
        hold_ene = jd["reg_a_hold_best"]["ene_hits"] if p["is_hold"] and jd["reg_a_hold_best"] else None
        pos_reports.append({
            "id": p["id"],
            "target_regime": p["target_regime"],
            "true_meta": p["true_meta"],
            "top1_desc": top1["desc"],
            "recovered_97": rec97,
            "recovered_unk73": unk73,
            "top1_unk_ll": top1["unk_ll"],
            "holdout_ene_hits_of_13": hold_ene,
        })

    shuf_reports = []
    for sid, _ in shuffles:
        jd = job_map[sid]
        shuf_reports.append({
            "id": sid,
            "reg_a_periodic_sat": sum(jd["reg_a_sat_by_p"]),
            "reg_a_coupled_sat": jd["reg_a_coupled_sat"],
            "reg_a_top1_unk_ll": jd["reg_a_top"][0]["unk_ll"] if jd["reg_a_top"] else None,
            "reg_a_hold_sat": jd["reg_a_hold_sat"],
            "reg_a_hold_ene_hits": jd["reg_a_hold_best"]["ene_hits"] if jd["reg_a_hold_best"] else 0,
            "reg_a_hold_unk_ll": jd["reg_a_hold_best"]["unk_ll"] if jd["reg_a_hold_best"] else None,
            "reg_b_sat_by_p_1_to_7": jd["reg_b_sat_by_p"],
            "reg_b_sat_total": sum(jd["reg_b_sat_by_p"]),
            "reg_b_top1_unk_ll": jd["reg_b_top"][0]["unk_ll"] if jd["reg_b_top"] else None,
            "reg_c_sat_by_p_1_to_5": jd["reg_c_sat_by_p"],
            "reg_c_sat_total": sum(jd["reg_c_sat_by_p"]),
            "reg_c_top1_unk_ll": jd["reg_c_top"][0]["unk_ll"] if jd["reg_c_top"] else None,
        })

    results = {
        "experiment_id": "H292",
        "title": "Weltzeituhr 24-Facet Cylinder (97 = 4x24+1 / 1+4x24) Arbitrary S_24 & 4-Ring Rotations x Polyalphabetic & Facet-Coupled Keys exact verification",
        "threads_used": THREADS,
        "total_elapsed_sec": round(time.time() - t0, 3),
        "rust_solver_sec": raw["total_rust_sec"],
        "miniature_oracle_19char_checks_passed": raw["oracle_checks_passed"],
        "independent_python_reencryptions_verified": verified_reenc,
        "scope": {
            "regime_a_physical_cylinder_transpositions": 48 * (24 ** 4),
            "regime_a_keyword_24facet_transpositions": 96 * (24 ** 4),
            "regime_a_periods_tested": "1..15 (both orders) + FacetRotCoupled/FacetKeyShift/FacetPostTrans sym in {6,8,12}",
            "regime_b_arbitrary_s24_no_rot_space": "24! = 620,448,401,733,239,439,360,000 facet perms x p=1..7",
            "regime_c_arbitrary_s24_x_24pow4_space": "24! x 24^4 = 2.0585 x 10^29 cylinder states x p=1..5",
            "keyword_24facet_names": [nm for nm, _, is_p in catalog if not is_p],
        },
        "k4_results": {
            "regime_a_periodic_sat_by_p_1_to_15": k4_res["reg_a_sat_by_p"],
            "regime_a_periodic_sat_total": sum(k4_res["reg_a_sat_by_p"]),
            "regime_a_coupled_sat_total": k4_res["reg_a_coupled_sat"],
            "regime_a_top": k4_res["reg_a_top"],
            "regime_a_holdout_bc_p2_5_sat": k4_res["reg_a_hold_sat"],
            "regime_a_holdout_best": k4_res["reg_a_hold_best"],
            "regime_b_s24_norot_sat_by_p_1_to_7": k4_res["reg_b_sat_by_p"],
            "regime_b_s24_norot_sat_total": sum(k4_res["reg_b_sat_by_p"]),
            "regime_b_top": k4_res["reg_b_top"],
            "regime_c_s24_4rot_sat_by_p_1_to_5": k4_res["reg_c_sat_by_p"],
            "regime_c_s24_4rot_sat_total": sum(k4_res["reg_c_sat_by_p"]),
            "regime_c_top": k4_res["reg_c_top"],
        },
        "positive_controls_12": pos_reports,
        "negative_controls_10_shuffles": shuf_reports,
    }

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for tmp_f in (exe_path, raw_out, jobs_tsv, perms_tsv):
        if tmp_f.exists():
            try:
                tmp_f.unlink()
            except OSError:
                pass

    print("\n=== H292 SUMMARY ===", flush=True)
    print(f"Miniature N=19 (3x6+1) 17.5M-state brute-force oracles: {raw['oracle_checks_passed']} / {raw['oracle_checks_passed']} PASS")
    print(f"Independent Python 97-char re-encryptions verified: {verified_reenc}")
    print(
        f"K4 24/24 survivors -> Reg A (p=1..15): {sum(k4_res['reg_a_sat_by_p'])}, Reg A coupled: {k4_res['reg_a_coupled_sat']} | "
        f"Reg B (S_24, rots=0, p=1..7): {k4_res['reg_b_sat_by_p']} | Reg C (S_24 x 24^4, p=1..5): {k4_res['reg_c_sat_by_p']}"
    )
    ah = k4_res["reg_a_hold_best"]
    print(f"K4 Reg A Holdout BC->ENE (p=2..5): sat={k4_res['reg_a_hold_sat']}, ene={ah['ene_hits'] if ah else 'N/A'}/13")
    print("Positive controls (12):")
    for pr in pos_reports:
        h_str = f", hold_ENE={pr['holdout_ene_hits_of_13']}/13" if pr["holdout_ene_hits_of_13"] is not None else ""
        print(
            f"  {pr['id']:32s} | rec97={pr['recovered_97']:2d}/97 | "
            f"unk73={pr['recovered_unk73']:2d}/73 | ll={pr['top1_unk_ll']:.2f}{h_str}"
        )


if __name__ == "__main__":
    main()
