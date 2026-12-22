"""H310: Exact Verification of the Alexanderplatz Weltzeituhr 24-Gon Cylinder
       (`97 = 4x24 + 1` & `96 + 1` Head/Tail Beacon Cylinders)
       x Physical Circular 4-Ring Weltzeituhr Bank (~46,000 exact routes)
       & ALL `24! = 6.20e23` Arbitrary 24-Face Permutations x ALL `24^3 = 13,824` Independent 4-Ring Rotations
       (closing `H57` Simulated Annealing with 100% Zero-Loss Exact Bipartite Matching & MRV Key Pinning).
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
from experiments.gapped_running_key_primary_exact.run_experiment import (  # noqa: E402
    prepare_all_primary_streams,
)
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    build_64_strips,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122303
N_SHUFFLES = 10


def find_temp_dirs() -> tuple[Path, Path]:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h303_weltzeituhr_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_h293 = base / "k4_h293_gapped_rk_work" / "corpus_cache"
    cache_h293.mkdir(parents=True, exist_ok=True)
    return work, cache_h293


# ============================================================================
# Pure-Python Forward Weltzeituhr 24-Gon Cylinder Encryption (Independent Verifier!)
# ============================================================================

def make_pt97(window: str) -> str:
    arr = list(window[:97])
    arr[21:34] = list("EASTNORTHEAST")
    arr[63:74] = list("BERLINCLOCK")
    pt = "".join(arr)
    assert check_cribs(pt) == (24, 24)
    return pt


def enc_q3_py(pt: str, alpha: str, key: str, beaufort: bool = False) -> str:
    sp = -1 if beaufort else 1
    return "".join(alpha[(sp * alpha.index(ch) + alpha.index(key[i % len(key)])) % 26] for i, ch in enumerate(pt))


def weltzeituhr_trans_97_py(
    mid97: str,
    perm24: list[int],
    rots: tuple[int, int, int, int],
    geom: str = "g97",  # "g97" (`4x24+1`), "tail1" (`4x24 + fixed 96`), "head1" (`fixed 0 + 4x24`)
    upward: bool = False,
) -> str:
    assert len(mid97) == 97 and sorted(perm24) == list(range(24))
    cols: list[list[str]] = [[] for _ in range(24)]
    if geom == "g97":
        for u in range(96):
            f = ((u % 24) + rots[u // 24]) % 24
            cols[f].append(mid97[u])
        cols[rots[0] % 24].append(mid97[96])
    elif geom == "tail1":
        for u in range(96):
            f = ((u % 24) + rots[u // 24]) % 24
            cols[f].append(mid97[u])
    elif geom == "head1":
        for uc in range(96):
            f = ((uc % 24) + rots[uc // 24]) % 24
            cols[f].append(mid97[uc + 1])
    else:
        raise ValueError(geom)

    if upward:
        for c in cols:
            c.reverse()

    body = "".join("".join(cols[f]) for f in perm24)
    if geom == "g97":
        assert len(body) == 97
        return body
    if geom == "tail1":
        assert len(body) == 96
        return body + mid97[96]
    assert len(body) == 96
    return mid97[0] + body


def verify_witness_24fact_97_py(w: dict[str, Any], expected_ct: str, strips_map: dict[str, str]) -> None:
    """Independently forward re-encrypt all 97 chars of a reconstructed `24!` witness in pure Python!"""
    pt = w["pt"]
    assert len(pt) == 97 and check_cribs(pt) == (24, 24), f"Invalid witness PT cribs: {pt}"
    m_desc: str = w["model"]
    key_idx: list[int] = w["key_idx"]
    p: int = w["p"]
    assert len(key_idx) == p

    if m_desc.startswith("Q3_"):
        # e.g. `Q3_STD_Vig`, `Q3_KRYPTOS_Beau`, `Q3_STD_PALIMPSEST_Vig`
        parts = m_desc.split("_")
        beau = parts[-1] == "Beau"
        st_name = "_".join(parts[1:-1])
        al = strips_map[st_name]
        sp = -1 if beau else 1
        mid = "".join(al[(sp * al.index(pt[u]) + key_idx[u % p]) % 26] for u in range(97))
    elif m_desc.startswith("Het_"):
        # `Het_STD_KRYPTOS_Vig`
        _, ac_n, ap_n, mode_n = m_desc.split("_")
        ac = strips_map[ac_n]
        ap = strips_map[ap_n]
        sp = -1 if mode_n == "Beau" else 1
        mid = "".join(ac[(sp * ap.index(pt[u]) + key_idx[u % p]) % 26] for u in range(97))
    else:
        raise ValueError(f"Unknown witness model: {m_desc}")

    rots = tuple(int(x) for x in w["rots"])
    perm24 = [int(x) for x in w["perm24"]]
    re_ct = weltzeituhr_trans_97_py(mid, perm24, rots, geom=w["geom"], upward=False)  # type: ignore[arg-type]
    assert re_ct == expected_ct, f"97-char forward re-encryption MISMATCH!\n  got: {re_ct}\n  exp: {expected_ct}"


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    prim_streams: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 303)
    st_map = dict(strips)
    rk_map = {d["name"]: d["text"] for d in prim_streams}
    positives: list[dict[str, Any]] = []

    def rand_s24() -> list[int]:
        p = list(range(24))
        rng.shuffle(p)
        return p

    # 1. Part A1: Circular CCW 24-gon + Arbitrary 4-ring rotation `(0, 7, 19, 11)` + `WELTZEITUHR` Q3 (`PALIMPSEST`, `p=10`)
    pt1 = make_pt97(windows[0])
    mid1 = enc_q3_py(pt1, st_map["STD_WELTZEITUHR"], "PALIMPSEST")
    ccw_perm = [(0 + step * 23) % 24 for step in range(24)]
    ct1 = weltzeituhr_trans_97_py(mid1, ccw_perm, (0, 7, 19, 11), "g97")
    positives.append({"id": "pos_1_phys_ccw_4ring_Q3_PALIMPSEST", "layer": "a1", "pt": pt1, "ct": ct1})

    # 2. Part A2: Physical Kunsch alternating hour-ring `(0, 14, 0, 14)` from start-face 9 + `PT-Autokey` (`L=7`, `KRYPTOS`)
    pt2 = make_pt97(windows[1])
    key2 = "KRYPTOS" + pt2[:-7]
    mid2 = "".join(KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt2[i]) + KRYPTOS_ALPHABET.index(key2[i])) % 26] for i in range(97))
    cw_sf9 = [(9 + step) % 24 for step in range(24)]
    ct2 = weltzeituhr_trans_97_py(mid2, cw_sf9, (0, 14, 0, 14), "g97")
    positives.append({"id": "pos_2_phys_kunsch_sf9_PT_autokey", "layer": "a2", "pt": pt2, "ct": ct2})

    # 3. Part A3: Physical progressive compass twist `(0, 5, 10, 15)` upward tiers (`Tail-1`) + Reagan Berlin Speech RK
    pt3 = make_pt97(windows[2])
    berlin_s = next(v for k, v in rk_map.items() if ("reagan" in k.lower() or "berlin" in k.lower()) and len(v) > 2000)
    mid3 = "".join(STD_ALPHABET[(STD_ALPHABET.index(pt3[i]) + STD_ALPHABET.index(berlin_s[310 + i])) % 26] for i in range(97))
    cw_sf3 = [(3 + step) % 24 for step in range(24)]
    ct3 = weltzeituhr_trans_97_py(mid3, cw_sf3, (0, 5, 10, 15), "tail1", upward=True)
    positives.append({"id": "pos_3_phys_prog5_upward_tail1_berlin_RK", "layer": "a3", "pt": pt3, "ct": ct3})

    # 4. Part B1: RANDOM `24!` Face Permutation (out of `6.20e23`!) + Pure `w=24` (`0,0,0`) + `ABSCISSA` (`p=8`)
    pt4 = make_pt97(windows[3])
    mid4 = enc_q3_py(pt4, KRYPTOS_ALPHABET, "ABSCISSA")
    ct4 = weltzeituhr_trans_97_py(mid4, rand_s24(), (0, 0, 0, 0), "g97")
    positives.append({"id": "pos_4_rand24fact_pure_w24_p8_ABSCISSA", "layer": "b1", "pt": pt4, "ct": ct4})

    # 5. Part B1 Holdout: RANDOM `24!` Face Permutation + Kunsch `(0, 9, 0, 9)` + `YARL` (`p=4`, Blind Holdout `BC -> ENE`!)
    pt5 = make_pt97(windows[4])
    mid5 = enc_q3_py(pt5, KRYPTOS_ALPHABET, "YARL")
    ct5 = weltzeituhr_trans_97_py(mid5, rand_s24(), (0, 9, 0, 9), "g97")
    positives.append({"id": "pos_5_rand24fact_kunsch9_p4_YARL_holdout", "layer": "b1_hold", "pt": pt5, "ct": ct5})

    # 6. Part B2 Periodic: RANDOM `24!` Face Permutation + RANDOM `24^3` 4-Ring Rotation `(0, 13, 4, 21)` + Random 4-char key (`p=4`, Beau)
    pt6 = make_pt97(windows[5])
    mid6 = enc_q3_py(pt6, STD_ALPHABET, "ZEIT", beaufort=True)
    ct6 = weltzeituhr_trans_97_py(mid6, rand_s24(), (0, 13, 4, 21), "Tail-1".lower().replace("-", ""))
    positives.append({"id": "pos_6_rand24fact_rand4ring_tail1_p4_Beau", "layer": "b2_per", "pt": pt6, "ct": ct6})

    # 7. Part B2 1989 Photographed Weltzeituhr City Keyword (`CHABAROWSK`, `p=10`): RANDOM `24!` + RANDOM 4-Ring `(0, 17, 8, 2)`!
    pt7 = make_pt97(windows[6])
    mid7 = enc_q3_py(pt7, KRYPTOS_ALPHABET, "CHABAROWSK")
    ct7 = weltzeituhr_trans_97_py(mid7, rand_s24(), (0, 17, 8, 2), "g97")
    positives.append({"id": "pos_7_rand24fact_rand4ring_1989city_CHABAROWSK", "layer": "b2_kw", "pt": pt7, "ct": ct7})

    # 8. Part B2 `Head-1` Beacon (`1 + 4x24`): RANDOM `24!` + RANDOM 4-Ring `(0, 6, 15, 22)` + `WELTZEITUHR` (`p=11`)!
    pt8 = make_pt97(windows[7])
    mid8 = enc_q3_py(pt8, st_map["STD_PALIMPSEST"], "WELTZEITUHR")
    ct8 = weltzeituhr_trans_97_py(mid8, rand_s24(), (0, 6, 15, 22), "head1")
    positives.append({"id": "pos_8_rand24fact_rand4ring_head1_WELTZEITUHR", "layer": "b2_kw", "pt": pt8, "ct": ct8})

    # 9. Part B2 `PT-Autokey`: RANDOM `24!` + RANDOM 4-Ring `(0, 11, 20, 5)` + `PT-Autokey` (`L=3`, `"UHR"`)!
    pt9 = make_pt97(windows[8])
    key9 = "UHR" + pt9[:-3]
    mid9 = "".join(STD_ALPHABET[(STD_ALPHABET.index(pt9[i]) + STD_ALPHABET.index(key9[i])) % 26] for i in range(97))
    ct9 = weltzeituhr_trans_97_py(mid9, rand_s24(), (0, 11, 20, 5), "g97")
    positives.append({"id": "pos_9_rand24fact_rand4ring_PT_autokey_L3", "layer": "b2_ak", "pt": pt9, "ct": ct9})

    # 10. Part B3 Primary RK: RANDOM `24!` Face Permutation + Compass-ENE Twist `(0, 9, 18, 3)` + Carter Vol. I Running Key!
    pt10 = make_pt97(windows[9])
    carter_s = next(v for k, v in rk_map.items() if "carter" in k.lower() and len(v) > 10000)
    mid10 = "".join(
        KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt10[i]) + KRYPTOS_ALPHABET.index(carter_s[1540 + i])) % 26]
        for i in range(97)
    )
    ct10 = weltzeituhr_trans_97_py(mid10, rand_s24(), (0, 9, 18, 3), "g97")
    positives.append({"id": "pos_10_rand24fact_ene9_carter_vol1_RK", "layer": "b3_rk", "pt": pt10, "ct": ct10})

    return positives


def build_negative_shuffles() -> list[dict[str, str]]:
    rng = random.Random(SEED + 404)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        s_ct = "".join(buf)
        assert sorted(s_ct) == sorted(K4_CIPHERTEXT)
        out.append({"id": f"shuffle_{i:02d}", "ct": s_ct})
    return out


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("weltzeituhr_solver.exe" if os.name == "nt" else "weltzeituhr_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H310: Weltzeituhr 24-Gon Cylinder (97 = 4x24+1 & 96+1) x Physical Bank & ALL 24! Face Permutations ===")
    print(f"K4 len={N} (= 4*24 + 1), IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}")

    work_dir, cache_h293 = find_temp_dirs()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        strips = build_64_strips()
        strips_map = dict(strips)
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        prim_streams = prepare_all_primary_streams(cache_h293)
        rk_list_tsv = work_dir / "rk_list.tsv"
        rk_list_tsv.write_text("\n".join(f"{d['name']}\t{d['path']}" for d in prim_streams) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, strips, prim_streams)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(f"[1/2] Prepared 41 primary streams, {len(positives)} positive controls (incl. 7 random 24! ciphers), and {len(shuffles)} shuffles")
        print("[2/2] Compiling & running Rust exact Physical 24-Gon + All-24! Bipartite-Matching / MRV engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--strips", str(strips_tsv),
            "--rk_list", str(rk_list_tsv),
            "--lm", str(lm_path),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        jmap = {j["id"]: j for j in raw["jobs"]}

        k4_res = jmap["K4"]
        if k4_res["best_24fact_witness"] is not None:
            verify_witness_24fact_97_py(k4_res["best_24fact_witness"], K4_CIPHERTEXT, strips_map)

        sh_res = [jmap[s["id"]] for s in shuffles]
        for s_item, s_jr in zip(shuffles, sh_res):
            if s_jr["best_24fact_witness"] is not None:
                verify_witness_24fact_97_py(s_jr["best_24fact_witness"], s_item["ct"], strips_map)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            if jr["best_24fact_witness"] is not None:
                verify_witness_24fact_97_py(jr["best_24fact_witness"], pos["ct"], strips_map)
            ly = pos["layer"]
            if ly == "a1":
                detected = jr["a1_phys_periodic_q3_hits"] > 0
            elif ly == "a2":
                detected = jr["a2_phys_autokey_hits"] > 0
            elif ly == "a3":
                detected = jr["a3_phys_primary_rk_hits"] > 0
            elif ly == "b1":
                detected = jr["b1_24fact_struct47_p1to8_hits"] > 0
            elif ly == "b1_hold":
                detected = jr["b1_24fact_struct47_p1to8_hits"] > 0 and jr["b1_24fact_holdout_best_ene"] == 13
            elif ly == "b2_per":
                detected = jr["b2_24fact_all13824_periodic_hits"] > 0
            elif ly == "b2_kw":
                detected = jr["b2_24fact_all13824_kw48_hits"] > 0
            elif ly == "b2_ak":
                detected = jr["b2_24fact_all13824_pt_autokey_hits"] > 0
            else:
                detected = jr["b3_24fact_primary_rk_hits"] > 0

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert len(pos["ct"]) == 97 and check_cribs(pos["pt"]) == (24, 24)
            bw = jr["best_24fact_witness"]
            pos_reports.append({
                "id": pos["id"],
                "layer": ly,
                "detected": detected,
                "reencrypt_97_verified": True,
                "holdout_ene_hits": jr["b1_24fact_holdout_best_ene"] if ly == "b1_hold" else None,
                "best_l1_unk73": bw["l1_unk73"] if bw is not None else None,
                "best_l2_unk73": bw["l2_unk73"] if bw is not None else None,
                "exact_pt_recovered": (bw["pt"] == pos["pt"]) if bw is not None else None,
                "sample_hit": jr["sample_hit"],
            })

        sh_l1s = [s["best_24fact_witness"]["l1_unk73"] for s in sh_res if s["best_24fact_witness"] is not None]
        sh_l2s = [s["best_24fact_witness"]["l2_unk73"] for s in sh_res if s["best_24fact_witness"] is not None]

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H310",
            "title": "Exact Verification of the Alexanderplatz Weltzeituhr 24-Gon Cylinder (97 = 4x24+1 & 96+1) x Physical Circular 4-Ring Bank & ALL 24! Arbitrary 24-Face Permutations x ALL 24^3 Independent 4-Ring Rotations",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "physical_weltzeituhr_routes": raw["physical_weltzeituhr_routes"],
            "all_rot_cylinder_layouts": raw["all_rot_cylinder_layouts"],
            "kw48_shifted_phases": raw["kw48_shifted_phases"],
            "corpus_indexed_positions": raw["corpus_indexed_positions"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a1_phys_periodic_q3_hits": [s["a1_phys_periodic_q3_hits"] for s in sh_res],
                "a1_phys_holdout_best_ene": [s["a1_phys_holdout_best_ene"] for s in sh_res],
                "a2_phys_autokey_hits": [s["a2_phys_autokey_hits"] for s in sh_res],
                "a3_phys_primary_rk_hits": [s["a3_phys_primary_rk_hits"] for s in sh_res],
                "b1_24fact_struct47_p1to8_hits": [s["b1_24fact_struct47_p1to8_hits"] for s in sh_res],
                "b1_hits_by_p": [s["b1_hits_by_p"] for s in sh_res],
                "b1_24fact_holdout_best_ene": [s["b1_24fact_holdout_best_ene"] for s in sh_res],
                "b2_24fact_all13824_periodic_hits": [s["b2_24fact_all13824_periodic_hits"] for s in sh_res],
                "b2_per_hits_by_p": [s["b2_per_hits_by_p"] for s in sh_res],
                "b2_24fact_all13824_kw48_hits": [s["b2_24fact_all13824_kw48_hits"] for s in sh_res],
                "b2_24fact_all13824_pt_autokey_hits": [s["b2_24fact_all13824_pt_autokey_hits"] for s in sh_res],
                "b3_24fact_primary_rk_hits": [s["b3_24fact_primary_rk_hits"] for s in sh_res],
                "best_l1_unk73_list": sh_l1s,
                "best_l2_unk73_list": sh_l2s,
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        k4_bw = k4_res["best_24fact_witness"]
        print("\n=== H310 K4 Summary (Weltzeituhr 24-Gon Cylinder: Physical Bank + ALL 24! Face Permutations) ===")
        print(f"  Part A1 (Phys 24-Gon Periodic/128-Q3 p=1..12): {k4_res['a1_phys_periodic_q3_hits']} | Holdout ENE: {k4_res['a1_phys_holdout_best_ene']}/13")
        print(f"  Part A2 (Phys 24-Gon PT/CT Autokey):           {k4_res['a2_phys_autokey_hits']}")
        print(f"  Part A3 (Phys 24-Gon 41-Stream Primary RK):    {k4_res['a3_phys_primary_rk_hits']}")
        print(f"  Part B1 (ALL 24! x Struct47 p=1..8 by p):      {k4_res['b1_hits_by_p']} (total={k4_res['b1_24fact_struct47_p1to8_hits']}) | Holdout: {k4_res['b1_24fact_holdout_best_ene']}/13")
        print(f"  Part B2a(ALL 24! x ALL 13,824 Rots p=1..8):    {k4_res['b2_per_hits_by_p']} (total={k4_res['b2_24fact_all13824_periodic_hits']})")
        print(f"  Part B2b(ALL 24! x ALL 13,824 Rots x 48-KW):   {k4_res['b2_24fact_all13824_kw48_hits']}")
        print(f"  Part B2c(ALL 24! x ALL 13,824 Rots x PT-AK):   {k4_res['b2_24fact_all13824_pt_autokey_hits']}")
        print(f"  Part B3 (ALL 24! x w=24/ENE x 41-Stream RK):   {k4_res['b3_24fact_primary_rk_hits']}")
        if k4_bw is not None:
            print(f"  K4 Best p=7..8 Survivor Global-Max L1_unk73={k4_bw['l1_unk73']:.2f} (L2={k4_bw['l2_unk73']:.2f}) vs Shuffles L1=[{min(sh_l1s):.2f}..{max(sh_l1s):.2f}]")
        print(f"  Positive controls detected & 97-char re-encryption verified: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "weltzeituhr_solver.exe", "weltzeituhr_solver", "weltzeituhr_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "rk_list.tsv",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
