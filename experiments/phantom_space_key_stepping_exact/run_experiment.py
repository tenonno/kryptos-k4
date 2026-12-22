"""H307: Exact Verification of Phantom Word-Space Key-Stepping
       ("Invisible Word Spaces Consume Key Letters Before Stripping")
       x Periodic / 64-Keyword Quagmire III / 41-Stream Primary Running Keys / PT & CT Autokey
       x 105,982-Route Transposition Bank.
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
    apply_route_py,
    build_64_strips,
    make_cribbed_english_97,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122300
N_SHUFFLES = 10


def find_temp_dirs() -> tuple[Path, Path]:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h300_phantom_space_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_h293 = base / "k4_h293_gapped_rk_work" / "corpus_cache"
    cache_h293.mkdir(parents=True, exist_ok=True)
    return work, cache_h293


def make_spaced_english_from_97(pt97: str, two_ene_spaces: bool = False, bc_space: bool = True) -> str:
    """Insert natural word spaces into a 97-char cribbed English plaintext (`0..21`, `21..34`, `34..63`, `63..74`, `74..97`)."""
    assert check_cribs(pt97) == (24, 24)
    # Prefix `0..21` (21 letters -> 4 spaces)
    pre = f"{pt97[0:4]} {pt97[4:9]} {pt97[9:13]} {pt97[13:17]} {pt97[17:21]} "
    # ENE `21..34`
    if two_ene_spaces:
        ene = "EAST NORTH EAST "
    else:
        ene = "EAST NORTHEAST "
    # Middle `34..63` (29 letters -> 5 internal spaces + trailing space = 7 total spaces between ENE and BC!)
    m = pt97[34:63]
    mid = f"{m[0:5]} {m[5:9]} {m[9:15]} {m[15:20]} {m[20:24]} {m[24:29]} "
    # BC `63..74`
    bc = "BERLIN CLOCK " if bc_space else "BERLINCLOCK "
    # Tail `74..97` (23 letters)
    t = pt97[74:97]
    tail = f"{t[0:4]} {t[4:10]} {t[10:15]} {t[15:19]} {t[19:23]}"
    spaced = pre + ene + mid + bc + tail
    stripped = spaced.replace(" ", "")
    assert stripped == pt97, f"Stripped mismatch: {len(stripped)} vs 97"
    return spaced


def encrypt_spaced_q3_then_strip_py(spaced_pt: str, alpha: str, keyword: str, beaufort: bool = False) -> str:
    """Write repeating `keyword` under EVERY character of `spaced_pt` (including spaces!),
       encrypt non-space letters via Quagmire III on `alpha`, and strip spaces to yield 97 letters!"""
    out: list[str] = []
    sp = -1 if beaufort else 1
    for idx, ch in enumerate(spaced_pt):
        kv = alpha.index(keyword[idx % len(keyword)])
        if ch != " ":
            pv = alpha.index(ch)
            out.append(alpha[(sp * pv + kv) % 26])
    res = "".join(out)
    assert len(res) == N
    return res


def encrypt_spaced_rk_then_strip_py(
    spaced_pt: str,
    rk_stream: str,
    rk_offset: int,
    ac: str,
    ap: str,
    ak: str,
    sp: int,
    sk: int,
    d: int,
) -> str:
    """Write running key `rk_stream[rk_offset:]` under EVERY character of `spaced_pt` (including spaces!),
       encrypt letters, and strip spaces!"""
    out: list[str] = []
    for idx, ch in enumerate(spaced_pt):
        kv = ak.index(rk_stream[rk_offset + idx])
        if ch != " ":
            pv = ap.index(ch)
            out.append(ac[(sp * pv + sk * kv + d) % 26])
    res = "".join(out)
    assert len(res) == N
    return res


def encrypt_spaced_autokey_then_strip_py(
    spaced_pt: str,
    primer: str,
    sep_ch: str,
    ct_autokey: bool,
    ac: str,
    ap: str,
    ak: str,
    beaufort: bool,
) -> str:
    """Replace spaces with `sep_ch`, run PT-Autokey or CT-Autokey across the full string,
       and strip the separator output positions to yield 97 letters!"""
    l = len(primer)
    sp = -1 if beaufort else 1
    full_in = [sep_ch if ch == " " else ch for ch in spaced_pt]
    full_ct: list[str] = []
    kept: list[str] = []
    for q, p_ch in enumerate(full_in):
        if q < l:
            k_ch = primer[q]
        else:
            k_ch = full_ct[q - l] if ct_autokey else full_in[q - l]
        c_ch = ac[(sp * ap.index(p_ch) + ak.index(k_ch)) % 26]
        full_ct.append(c_ch)
        if spaced_pt[q] != " ":
            kept.append(c_ch)
    res = "".join(kept)
    assert len(res) == N
    return res


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    prim_streams: list[dict[str, Any]],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 300)
    positives: list[dict[str, Any]] = []
    st_map = dict(strips)
    rk_map = {d["name"]: d["text"] for d in prim_streams}

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. Part A Holdout (`p = 4`, keyword `YARL`, `EAST NORTHEAST` + `BERLIN CLOCK`, `KRYPTOS` Q3 + `col_w7_`)
    pt1 = make_cribbed_english_97(windows, 0)
    sp1 = make_spaced_english_from_97(pt1, two_ene_spaces=False, bc_space=True)
    r1_nm, r1 = pick_route("col_w7_")
    mid1 = encrypt_spaced_q3_then_strip_py(sp1, KRYPTOS_ALPHABET, "YARL", beaufort=False)
    ct1 = apply_route_py(mid1, r1)
    assert apply_route_py(encrypt_spaced_q3_then_strip_py(sp1, KRYPTOS_ALPHABET, "YARL", False), r1) == ct1
    positives.append({"id": "pos_A1_spaced_Q3_YARL_p4_holdout", "kind": "A_hold", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. Part A (`p = 10`, K1 keyword `PALIMPSEST`!! `EAST NORTH EAST` + `BERLIN CLOCK`, `KRYPTOS` Q3 + `amsco_w5_`)
    pt2 = make_cribbed_english_97(windows, 1)
    sp2 = make_spaced_english_from_97(pt2, two_ene_spaces=True, bc_space=True)
    r2_nm, r2 = pick_route("amsco_w5_")
    mid2 = encrypt_spaced_q3_then_strip_py(sp2, KRYPTOS_ALPHABET, "PALIMPSEST", beaufort=False)
    ct2 = apply_route_py(mid2, r2)
    positives.append({"id": "pos_A2_spaced_Q3_PALIMPSEST_p10", "kind": "A_core", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. Part A (`p = 8`, K2 keyword `ABSCISSA`!! `EAST NORTHEAST` + `BERLIN CLOCK`, Keyed `STD_WELTZEITUHR` Q3 + `kwcol_`)
    pt3 = make_cribbed_english_97(windows, 2)
    sp3 = make_spaced_english_from_97(pt3, two_ene_spaces=False, bc_space=True)
    r3_nm, r3 = pick_route("kwcol_")
    mid3 = encrypt_spaced_q3_then_strip_py(sp3, st_map["STD_WELTZEITUHR"], "ABSCISSA", beaufort=True)
    ct3 = apply_route_py(mid3, r3)
    positives.append({"id": "pos_A3_spaced_keyedQ3_ABSCISSA_p8", "kind": "A_q3", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. Part A (`p = 12`, `ALEXANDERPLA` 12-char key on `STD` Vig + `spiral_`)
    pt4 = make_cribbed_english_97(windows, 3)
    sp4 = make_spaced_english_from_97(pt4, two_ene_spaces=True, bc_space=True)
    r4_nm, r4 = pick_route("spiral_")
    mid4 = encrypt_spaced_q3_then_strip_py(sp4, STD_ALPHABET, "BERLINWORLDX", beaufort=False)
    ct4 = apply_route_py(mid4, r4)
    positives.append({"id": "pos_A4_spaced_Vig_p12", "kind": "A_p12", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. Part B: Spaced Carter Vol. I Ch. V Running Key (`EAST NORTHEAST` + `BERLIN CLOCK` + `col_w8_`)
    pt5 = make_cribbed_english_97(windows, 4)
    sp5 = make_spaced_english_from_97(pt5, two_ene_spaces=False, bc_space=True)
    r5_nm, r5 = pick_route("col_w8_")
    carter_s = next(v for k, v in rk_map.items() if "carter" in k.lower() and len(v) > 5000)
    mid5 = encrypt_spaced_rk_then_strip_py(sp5, carter_s, 1234, KRYPTOS_ALPHABET, KRYPTOS_ALPHABET, KRYPTOS_ALPHABET, 1, -1, 0)
    ct5 = apply_route_py(mid5, r5)
    positives.append({"id": "pos_B1_spaced_RK_carter_vol1", "kind": "B", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. Part B: Spaced Berlin Speech Running Key (`EAST NORTH EAST` + `BERLIN CLOCK` + `rail_`)
    pt6 = make_cribbed_english_97(windows, 5)
    sp6 = make_spaced_english_from_97(pt6, two_ene_spaces=True, bc_space=True)
    r6_nm, r6 = pick_route("rail_")
    berlin_s = next(v for k, v in rk_map.items() if "reagan" in k.lower() or "berlin" in k.lower())
    mid6 = encrypt_spaced_rk_then_strip_py(sp6, berlin_s, 500, STD_ALPHABET, STD_ALPHABET, STD_ALPHABET, 1, 1, 7)
    ct6 = apply_route_py(mid6, r6)
    positives.append({"id": "pos_B2_spaced_RK_berlin_speech", "kind": "B", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. Part B: Spaced K1-K3 Decrypted Plaintext Running Key (`EAST NORTHEAST` + `BERLIN CLOCK` + `mysz_`)
    pt7 = make_cribbed_english_97(windows, 6)
    sp7 = make_spaced_english_from_97(pt7, two_ene_spaces=False, bc_space=True)
    r7_nm, r7 = pick_route("mysz_")
    sculp_s = rk_map["sculp_left_rows"]
    mid7 = encrypt_spaced_rk_then_strip_py(sp7, sculp_s, 45, KRYPTOS_ALPHABET, STD_ALPHABET, KRYPTOS_ALPHABET, -1, 1, 13)
    ct7 = apply_route_py(mid7, r7)
    positives.append({"id": "pos_B3_spaced_RK_sculpture_panel", "kind": "B", "pt": pt7, "ct": ct7, "route": r7_nm})

    # 8. Part B: Spaced Carter Journal Running Key (`EAST NORTHEAST` + `BERLINCLOCK` no BC space! + `col_w6_`)
    pt8 = make_cribbed_english_97(windows, 7)
    sp8 = make_spaced_english_from_97(pt8, two_ene_spaces=False, bc_space=False)
    r8_nm, r8 = pick_route("col_w6_")
    journ_s = next(v for k, v in rk_map.items() if "journal" in k.lower() or "diary" in k.lower() or len(v) > 20000)
    mid8 = encrypt_spaced_rk_then_strip_py(sp8, journ_s, 320, KRYPTOS_ALPHABET, KRYPTOS_ALPHABET, STD_ALPHABET, 1, 1, 0)
    ct8 = apply_route_py(mid8, r8)
    positives.append({"id": "pos_B4_spaced_RK_carter_journal", "kind": "B", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9. Part C: Spaced PT-Autokey (`primer="KRYPTOS"` `L=7`, space encoded as `'X'` then stripped + `col_w7_`)
    pt9 = make_cribbed_english_97(windows, 8)
    sp9 = make_spaced_english_from_97(pt9, two_ene_spaces=False, bc_space=True)
    r9_nm, r9 = pick_route("col_w7_")
    mid9 = encrypt_spaced_autokey_then_strip_py(
        sp9, "KRYPTOS", "X", False, KRYPTOS_ALPHABET, KRYPTOS_ALPHABET, KRYPTOS_ALPHABET, False
    )
    ct9 = apply_route_py(mid9, r9)
    positives.append({"id": "pos_C1_spaced_PT_autokey_L7_sepX", "kind": "C_pt", "pt": pt9, "ct": ct9, "route": r9_nm})

    # 10. Part C: Spaced CT-Autokey (`primer="YARL"` `L=4`, space encoded as `'E'` [K0 filler!] then stripped + `row_`)
    pt10 = make_cribbed_english_97(windows, 9)
    sp10 = make_spaced_english_from_97(pt10, two_ene_spaces=True, bc_space=True)
    r10_nm, r10 = pick_route("row_")
    mid10 = encrypt_spaced_autokey_then_strip_py(
        sp10, "YARL", "E", True, STD_ALPHABET, KRYPTOS_ALPHABET, STD_ALPHABET, True
    )
    ct10 = apply_route_py(mid10, r10)
    positives.append({"id": "pos_C2_spaced_CT_autokey_L4_sepE", "kind": "C_ct", "pt": pt10, "ct": ct10, "route": r10_nm})

    return positives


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
    exe = work_dir / ("phantom_space_solver.exe" if os.name == "nt" else "phantom_space_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H307: Phantom Word-Space Key-Stepping x Periodic/64-Q3, 41-Stream Primary RK & Autokey x 105,982 Routes ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir, cache_h293 = find_temp_dirs()
    try:
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        strips = build_64_strips()
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        prim_streams = prepare_all_primary_streams(cache_h293)
        rk_list_tsv = work_dir / "rk_list.tsv"
        rk_list_tsv.write_text(
            "\n".join(f"{d['name']}\t{d['path']}" for d in prim_streams) + "\n",
            encoding="utf-8",
        )

        positives = build_positive_controls(windows, strips, prim_streams, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(
            f"[1/2] Loaded {len(prim_streams)} primary streams ({sum(len(d['text']) for d in prim_streams):,} chars), "
            f"64 Q3 strips, {len(positives)} spaced-English positive controls, and {len(routes_list):,} routes"
        )
        print("[2/2] Compiling & running Rust exact Phantom-Space engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--strips", str(strips_tsv),
            "--rk_list", str(rk_list_tsv),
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
        sh_res = [jmap[s["id"]] for s in shuffles]

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "A_hold":
                detected = jr["a_periodic_p2_11_hits"] > 0 and jr["a_holdout_p2_5_best_ene"] == 13
            elif kd == "A_core":
                detected = jr["a_periodic_p2_11_hits"] > 0
            elif kd == "A_q3":
                detected = jr["a_q3_64strips_p2_10_hits"] > 0
            elif kd == "A_p12":
                detected = jr["a_periodic_p12_hits"] > 0
            elif kd == "B":
                detected = jr["b_primary_rk_41streams_hits"] > 0
            elif kd == "C_pt":
                detected = jr["c_pt_autokey_L1_8_hits"] > 0
            else:
                detected = jr["c_ct_autokey_L1_7_hits"] > 0

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "holdout_ene_hits": jr["a_holdout_p2_5_best_ene"] if kd == "A_hold" else None,
                "sample_hit": jr["sample_hit"],
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H307",
            "title": "Exact Verification of Phantom Word-Space Key-Stepping x Periodic/64-Q3, 41-Stream Primary RK & Autokey x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_primary_streams": raw["n_primary_streams"],
            "total_primary_chars": raw["total_primary_chars"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a_periodic_p2_11_hits": [s["a_periodic_p2_11_hits"] for s in sh_res],
                "a_periodic_p12_hits": [s["a_periodic_p12_hits"] for s in sh_res],
                "a_periodic_p13_hits": [s["a_periodic_p13_hits"] for s in sh_res],
                "a_q3_64strips_p2_10_hits": [s["a_q3_64strips_p2_10_hits"] for s in sh_res],
                "a_holdout_p2_5_best_ene": [s["a_holdout_p2_5_best_ene"] for s in sh_res],
                "b_primary_rk_41streams_hits": [s["b_primary_rk_41streams_hits"] for s in sh_res],
                "c_pt_autokey_L1_8_hits": [s["c_pt_autokey_L1_8_hits"] for s in sh_res],
                "c_ct_autokey_L1_7_hits": [s["c_ct_autokey_L1_7_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H307 K4 Summary ===")
        print(
            f"  Part A (Phantom-Space Periodic/Q3 x 105,982 Routes): p2..11={k4_res['a_periodic_p2_11_hits']}, "
            f"p12={k4_res['a_periodic_p12_hits']}, p13={k4_res['a_periodic_p13_hits']}, "
            f"64Strip-Q3(p2..10)={k4_res['a_q3_64strips_p2_10_hits']} | Holdout(p2..5) ENE={k4_res['a_holdout_p2_5_best_ene']}/13"
        )
        print(
            f"  Part B (Phantom-Space 41-Stream Primary RK 2.21M chars x 832 models x 105,982 Routes): "
            f"hits={k4_res['b_primary_rk_41streams_hits']}"
        )
        print(
            f"  Part C (Phantom-Space Autokey x 26 Sep Letters x 105,982 Routes): "
            f"PT-Autokey(L=1..8)={k4_res['c_pt_autokey_L1_8_hits']}, CT-Autokey(L=1..7)={k4_res['c_ct_autokey_L1_7_hits']}"
        )
        print(f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "phantom_space_solver.exe", "phantom_space_solver", "phantom_space_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "rk_list.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
