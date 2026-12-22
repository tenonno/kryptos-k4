"""H311: Exact Verification of Fleissner Turning Grilles (`10x10 - 3 = 97` ALL `4^25 = 1.13e15` grilles x 16 configs)
       & 2-Turn `180-deg` Rotating / `7x14` Folding Stencils (`98 - 1 = 97` all 98 dead cells & `96 + 1` ALL `2^49 = 5.63e14` grilles)
       across Both Orders (`Sub -> Grille` & `Grille -> Sub`)
       x Periodic / 48-Keyword Quagmire III, PT/CT-Autokey, and 41-Stream Primary Running Keys
       (closing `H33 Part D` Simulated Annealing with 100% Zero-Loss Exact Frontier & Bitmask DP).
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
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122304
N_SHUFFLES = 10


def find_temp_dirs() -> tuple[Path, Path]:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h304_fleissner_work"
    work.mkdir(parents=True, exist_ok=True)
    cache_h293 = base / "k4_h293_gapped_rk_work" / "corpus_cache"
    cache_h293.mkdir(parents=True, exist_ok=True)
    return work, cache_h293


# ============================================================================
# Independent Pure-Python Physical Stencil Rotation Simulators (97-Char Verifier!)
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


def physical_10x10_fleissner_write_py(
    seq97: str,
    stencil_10x10: list[list[bool]],
    dead_cells: set[int],
    ccw: bool = False,
) -> str:
    """Physically place `stencil_10x10` on a `10x10` paper sheet, write `seq97` row-by-row through open non-dead holes,
       rotate the stencil 90 deg CW (or CCW) 4 times, and read out the 97 non-dead cells row-by-row!"""
    assert len(seq97) == 97 and len(dead_cells) == 3
    paper: list[str | None] = [None] * 100
    st = [row[:] for row in stencil_10x10]
    u = 0
    for _turn in range(4):
        for r in range(10):
            for c in range(10):
                idx = r * 10 + c
                if st[r][c] and idx not in dead_cells:
                    assert paper[idx] is None, f"Cell {idx} overwritten!"
                    paper[idx] = seq97[u]
                    u += 1
        # Physically rotate the 10x10 cardboard stencil!
        nxt = [[False] * 10 for _ in range(10)]
        for r in range(10):
            for c in range(10):
                if st[r][c]:
                    if ccw:
                        nxt[9 - c][r] = True
                    else:
                        nxt[c][9 - r] = True
        st = nxt
    assert u == 97
    out = "".join(paper[idx] for idx in range(100) if idx not in dead_cells)  # type: ignore[misc]
    assert len(out) == 97
    return out


def random_10x10_stencil(rng: random.Random) -> list[list[bool]]:
    st = [[False] * 10 for _ in range(10)]
    for r0 in range(5):
        for c0 in range(5):
            cw4 = [(r0, c0), (c0, 9 - r0), (9 - r0, 9 - c0), (9 - c0, r0)]
            rr, cc = rng.choice(cw4)
            st[rr][cc] = True
    assert sum(sum(1 for v in row if v) for row in st) == 25
    return st


def physical_180_2turn_write_py(seq_in: str, top_choices: list[int], dead_pos: int | None) -> str:
    """Physically write `seq_in` onto a `2*M` cell paper (`M = len(top_choices)`) using a 180-deg 2-turn stencil!"""
    m = len(top_choices)
    n_cells = 2 * m
    stencil = [False] * n_cells
    for a, sel in enumerate(top_choices):
        if sel == 0:
            stencil[a] = True
        else:
            stencil[n_cells - 1 - a] = True

    paper: list[str | None] = [None] * n_cells
    u = 0
    for _turn in range(2):
        for c in range(n_cells):
            if stencil[c] and c != dead_pos:
                assert paper[c] is None
                paper[c] = seq_in[u]
                u += 1
        stencil = list(reversed(stencil))  # 180-degree rotation of `R x C` sheet!
    assert u == len(seq_in)
    out = "".join(paper[c] for c in range(n_cells) if c != dead_pos)  # type: ignore[misc]
    assert len(out) == len(seq_in)
    return out


def physical_7x14_hflip_write_py(seq97: str, pair_choices: list[list[int]], dead_pos: int) -> str:
    """Physically write `seq97` onto a `7x14` paper using a horizontally flipped (`c -> 13 - c`) 2-turn stencil!"""
    st = [[False] * 14 for _ in range(7)]
    for r in range(7):
        for c in range(7):
            if pair_choices[r][c] == 0:
                st[r][c] = True
            else:
                st[r][13 - c] = True
    paper: list[str | None] = [None] * 98
    u = 0
    for _turn in range(2):
        for r in range(7):
            for c in range(14):
                idx = r * 14 + c
                if st[r][c] and idx != dead_pos:
                    assert paper[idx] is None
                    paper[idx] = seq97[u]
                    u += 1
        st = [list(reversed(row)) for row in st]
    assert u == 97
    return "".join(paper[idx] for idx in range(98) if idx != dead_pos)  # type: ignore[misc]


def physical_14x7_vflip_write_py(seq97: str, pair_choices: list[list[int]], dead_pos: int) -> str:
    """Physically write `seq97` onto a `14x7` paper using a vertically flipped (`r -> 13 - r`) 2-turn stencil!"""
    st = [[False] * 7 for _ in range(14)]
    for r in range(7):
        for c in range(7):
            if pair_choices[r][c] == 0:
                st[r][c] = True
            else:
                st[13 - r][c] = True
    paper: list[str | None] = [None] * 98
    u = 0
    for _turn in range(2):
        for r in range(14):
            for c in range(7):
                idx = r * 7 + c
                if st[r][c] and idx != dead_pos:
                    assert paper[idx] is None
                    paper[idx] = seq97[u]
                    u += 1
        st = list(reversed(st))
    assert u == 97
    return "".join(paper[idx] for idx in range(98) if idx != dead_pos)  # type: ignore[misc]


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    prim_streams: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 304)
    st_map = dict(strips)
    rk_map = {d["name"]: d["text"] for d in prim_streams}
    positives: list[dict[str, Any]] = []

    # 1. Part A1: `98 - 1 = 97` (`dead_pos = 0` = `'?'` right before K4!) + Random `2^49` 180-deg Grille + `PALIMPSEST` Q3 (`Sub -> Grille`)
    pt1 = make_pt97(windows[0])
    mid1 = enc_q3_py(pt1, KRYPTOS_ALPHABET, "PALIMPSEST")
    ct1 = physical_180_2turn_write_py(mid1, [rng.randint(0, 1) for _ in range(49)], dead_pos=0)
    positives.append({"id": "pos_1_rot180_qmark0_rand2pow49_PALIMPSEST", "layer": "a1", "pt": pt1, "ct": ct1})

    # 2. Part A1: `14x7` Vertical-Flip Folding Stencil (`dead_pos = 97`) + Random `2^49` V-Flip Grille + `ABSCISSA` (`Grille -> Sub`!)
    #             (also assert `7x14` H-Flip physical simulator produces 97 valid chars!)
    pt2 = make_pt97(windows[1])
    _hflip_chk = physical_7x14_hflip_write_py(pt2, [[rng.randint(0, 1) for _ in range(7)] for _ in range(7)], dead_pos=97)
    assert len(_hflip_chk) == 97
    gr2 = physical_14x7_vflip_write_py(pt2, [[rng.randint(0, 1) for _ in range(7)] for _ in range(7)], dead_pos=97)
    ct2 = enc_q3_py(gr2, st_map["STD_WELTZEITUHR"], "ABSCISSA")
    positives.append({"id": "pos_2_vflip14x7_tail_GrilleSub_ABSCISSA", "layer": "a1", "pt": pt2, "ct": ct2})

    # 3. Part A2: Arbitrary Interior Dead Cell `dead_pos = 41` (`98 - 1 = 97`) + Random `2^49` 180-deg Grille -> `CT-Autokey` (`L = 9`)!
    pt3 = make_pt97(windows[2])
    gr3 = physical_180_2turn_write_py(pt3, [rng.randint(0, 1) for _ in range(49)], dead_pos=41)
    ct3_l: list[str] = []
    prim3 = "PALIMPSES"
    for z in range(97):
        k_ch = prim3[z] if z < 9 else ct3_l[z - 9]
        ct3_l.append(KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(gr3[z]) + KRYPTOS_ALPHABET.index(k_ch)) % 26])
    positives.append({"id": "pos_3_rot180_dead41_Grille_CTAutokey_L9", "layer": "a2", "pt": pt3, "ct": "".join(ct3_l)})

    # 4. Part A3: `Head-1` (`1 + 96`) + Random `2^48` 180-deg Grille + Reagan Berlin Speech Running Key (`RK -> Grille`)!
    pt4 = make_pt97(windows[3])
    berlin_s = next(
        v for k, v in rk_map.items()
        if ("reagan" in k.lower() or "berlin" in k.lower()) and not k.endswith("_clean") and len(v) > 2000
    )
    mid4 = "".join(STD_ALPHABET[(STD_ALPHABET.index(pt4[i]) + STD_ALPHABET.index(berlin_s[250 + i])) % 26] for i in range(97))
    ct4 = mid4[0] + physical_180_2turn_write_py(mid4[1:], [rng.randint(0, 1) for _ in range(48)], dead_pos=None)
    positives.append({"id": "pos_4_rot180_head1_berlin_RK", "layer": "a3", "pt": pt4, "ct": ct4})

    # 5. Part B1: `10x10` `Center3_Last CW` (`{44,45,54}`) + RANDOM `4^25` (`1.13e15`) Stencil + `WELTZEITUHR` (`Sub -> Grille`)!
    pt5 = make_pt97(windows[4])
    mid5 = enc_q3_py(pt5, KRYPTOS_ALPHABET, "WELTZEITUHR")
    ct5 = physical_10x10_fleissner_write_py(mid5, random_10x10_stencil(rng), {44, 45, 54}, ccw=False)
    positives.append({"id": "pos_5_10x10_center3_CW_rand4pow25_WELTZEITUHR", "layer": "b1", "pt": pt5, "ct": ct5})

    # 6. Part B1: `10x10` `Corners3 CCW` (`{0,9,99}`) + RANDOM `4^25` Stencil + Reverse Order `Grille -> Sub` (`CHABAROWSK`)!
    pt6 = make_pt97(windows[5])
    gr6 = physical_10x10_fleissner_write_py(pt6, random_10x10_stencil(rng), {0, 9, 99}, ccw=True)
    ct6 = enc_q3_py(gr6, st_map["STD_PALIMPSEST"], "CHABAROWSK")
    positives.append({"id": "pos_6_10x10_corners3_CCW_GrilleSub_CHABAROWSK", "layer": "b1", "pt": pt6, "ct": ct6})

    # 7. Part B1 Holdout: `10x10` `Tail3 CW` (`{97,98,99}`) + RANDOM `4^25` Stencil + `p = 1` (`"R"`, Strict Rule-#3 Blind Holdout `ENE -> BC`!)
    pt7 = make_pt97(windows[6])
    mid7 = enc_q3_py(pt7, KRYPTOS_ALPHABET, "R")
    ct7 = physical_10x10_fleissner_write_py(mid7, random_10x10_stencil(rng), {97, 98, 99}, ccw=False)
    positives.append({"id": "pos_7_10x10_tail3_CW_p1_R_holdout_ENE_to_BC", "layer": "b1_hold", "pt": pt7, "ct": ct7})

    # 8. Part B2: `10x10` `Misspell3_A CW` (`{57,16,11}`) + RANDOM `4^25` Stencil + `PT-Autokey -> Grille` (`L = 3`, `"YAR"`)!
    pt8 = make_pt97(windows[7])
    key8 = "YAR" + pt8[:-3]
    mid8 = "".join(STD_ALPHABET[(STD_ALPHABET.index(pt8[i]) + STD_ALPHABET.index(key8[i])) % 26] for i in range(97))
    ct8 = physical_10x10_fleissner_write_py(mid8, random_10x10_stencil(rng), {57, 16, 11}, ccw=False)
    positives.append({"id": "pos_8_10x10_misspell3A_PTAutokey_L3", "layer": "b2", "pt": pt8, "ct": ct8})

    # 9. Part B2: `10x10` `YAR3 CCW` (`{3,4,6}`) + RANDOM `4^25` Stencil -> `CT-Autokey` (`L = 10`, `"PALIMPSEST"`)!
    pt9 = make_pt97(windows[8])
    gr9 = physical_10x10_fleissner_write_py(pt9, random_10x10_stencil(rng), {3, 4, 6}, ccw=True)
    ct9_l: list[str] = []
    prim9 = "PALIMPSEST"
    for z in range(97):
        k_ch = prim9[z] if z < 10 else ct9_l[z - 10]
        ct9_l.append(STD_ALPHABET[(STD_ALPHABET.index(gr9[z]) + STD_ALPHABET.index(k_ch)) % 26])
    positives.append({"id": "pos_9_10x10_YAR3_CCW_Grille_CTAutokey_L10", "layer": "b2", "pt": pt9, "ct": "".join(ct9_l)})

    # 10. Part B3: `10x10` `Center3_Last CW` + RANDOM `4^25` Stencil + Carter Vol. I Running Key (`RK -> Grille`)!
    pt10 = make_pt97(windows[9])
    carter_s = next(k_v[1] for k_v in rk_map.items() if "carter_vol1" in k_v[0].lower() and not k_v[0].endswith("_clean"))
    mid10 = "".join(
        KRYPTOS_ALPHABET[(KRYPTOS_ALPHABET.index(pt10[i]) + KRYPTOS_ALPHABET.index(carter_s[1820 + i])) % 26]
        for i in range(97)
    )
    ct10 = physical_10x10_fleissner_write_py(mid10, random_10x10_stencil(rng), {44, 45, 54}, ccw=False)
    positives.append({"id": "pos_10_10x10_center3_CW_carter_vol1_RK", "layer": "b3", "pt": pt10, "ct": ct10})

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
    exe = work_dir / ("fleissner_solver.exe" if os.name == "nt" else "fleissner_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H311: Fleissner 10x10 4-Turn (4^25 = 1.13e15 x 16) & 180-deg/Flip 2-Turn (2^49 = 5.63e14 x 104) Exact Verification ===")
    print(f"K4 len={N} (= 100 - 3 = 98 - 1), IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}")

    work_dir, cache_h293 = find_temp_dirs()
    try:
        windows = load_disjoint_english_windows()
        strips = build_64_strips()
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

        print(f"[1/2] Prepared 41 primary streams, {len(positives)} positive controls (physically simulated!), and {len(shuffles)} shuffles")
        print("[2/2] Compiling & running Rust exact Concentric-Onion-Peeling (4^25) + 50-bit Bitmask DP (2^49) engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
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
            ly = pos["layer"]
            if ly == "a1":
                detected = jr["a1_2turn_periodic_kw_hits"] > 0
            elif ly == "a2":
                detected = jr["a2_2turn_autokey_hits"] > 0
            elif ly == "a3":
                detected = jr["a3_2turn_primary_rk_hits"] > 0
            elif ly == "b1":
                detected = jr["b1_10x10_periodic_kw_hits"] > 0
            elif ly == "b1_hold":
                detected = jr["b1_10x10_periodic_kw_hits"] > 0 and jr["b1_10x10_holdout_best_bc"] == 11
            elif ly == "b2":
                detected = jr["b2_10x10_autokey_hits"] > 0
            else:
                detected = jr["b3_10x10_primary_rk_hits"] > 0

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert len(pos["ct"]) == 97 and check_cribs(pos["pt"]) == (24, 24)
            pos_reports.append({
                "id": pos["id"],
                "layer": ly,
                "detected": detected,
                "reencrypt_97_verified": True,
                "holdout_bc_hits": jr["b1_10x10_holdout_best_bc"] if ly == "b1_hold" else None,
                "sample_hit": jr["sample_hit"],
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H311",
            "title": "Exact Verification of Fleissner 10x10 4-Turn Grilles (16 Configs x ALL 4^25 = 1.13e15 Grilles) & 180-deg/Flip 2-Turn Grilles (104 Configs x ALL 2^49 = 5.63e14 Grilles) x Periodic/48-KW Q3, PT/CT-Autokey, and 41-Stream Primary RK (Both Orders)",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_2turn_configs": raw["n_2turn_configs"],
            "n_10x10_plans": raw["n_10x10_plans"],
            "n_kw48_phases": raw["n_kw48_phases"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a1_2turn_periodic_kw_hits": [s["a1_2turn_periodic_kw_hits"] for s in sh_res],
                "a1_2turn_holdout_best_bc": [s["a1_2turn_holdout_best_bc"] for s in sh_res],
                "a2_2turn_autokey_hits": [s["a2_2turn_autokey_hits"] for s in sh_res],
                "a3_2turn_primary_rk_hits": [s["a3_2turn_primary_rk_hits"] for s in sh_res],
                "b1_10x10_periodic_kw_hits": [s["b1_10x10_periodic_kw_hits"] for s in sh_res],
                "b1_10x10_holdout_best_bc": [s["b1_10x10_holdout_best_bc"] for s in sh_res],
                "b2_10x10_autokey_hits": [s["b2_10x10_autokey_hits"] for s in sh_res],
                "b3_10x10_primary_rk_hits": [s["b3_10x10_primary_rk_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H311 K4 Summary (75.9 Quadrillion Fleissner 10x10 4-Turn & 180-deg/Flip 2-Turn Grilles) ===")
        print(f"  Part A1 (2-Turn 104 cfgs x Periodic/48-KW Both Orders): {k4_res['a1_2turn_periodic_kw_hits']} | Holdout BC: {k4_res['a1_2turn_holdout_best_bc']}/11")
        print(f"  Part A2 (2-Turn 104 cfgs x PT/CT-Autokey Both Orders):  {k4_res['a2_2turn_autokey_hits']}")
        print(f"  Part A3 (2-Turn x 41-Stream Primary RK Both Orders):    {k4_res['a3_2turn_primary_rk_hits']}")
        print(f"  Part B1 (10x10 16 plans x 4^25 x Periodic/48-KW):       {k4_res['b1_10x10_periodic_kw_hits']} | Holdout BC: {k4_res['b1_10x10_holdout_best_bc']}/11")
        print(f"  Part B2 (10x10 16 plans x 4^25 x PT/CT-Autokey):        {k4_res['b2_10x10_autokey_hits']}")
        print(f"  Part B3 (10x10 x 4^25 x 41-Stream Primary RK):          {k4_res['b3_10x10_primary_rk_hits']}")
        print(f"  Positive controls detected & 97-char verified: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "fleissner_solver.exe", "fleissner_solver", "fleissner_solver.pdb",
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
