"""H301: Exact Verification of Paper-Strip Frame Ciphers (M-138-A / M-94 / Bazeries),
       Alberti Sliding Disks / Strips (Periodic, CT-Triggered, PT-Triggered, & All 26! Inner Wheels),
       and Non-Reflector Hebern 1-Rotor (All 26! Wirings) x 105,982-Route Transposition Bank.
"""

from __future__ import annotations

import json
import os
import random
import string
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from k4 import make_keyed_alphabet  # noqa: E402
from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122294
N_SHUFFLES = 10
M138_WIDTHS = [10, 12, 15, 20, 24, 25, 26, 28, 30]

KEYWORDS_30 = [
    "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST", "SANBORN", "SCHEIDT",
    "WELTZEITUHR", "MENGENLEHREUHR", "ALEXANDERPLATZ", "SHADOW", "FORCES", "LUCID",
    "MEMORY", "VIRTUALLY", "INVISIBLE", "TUTANKHAMUN", "HOWARDCARTER", "LANGLEY",
    "LAYERTWO", "IQLUSION", "UNDERGRUUND", "DESPARATLY", "COMPASS", "LODESTONE",
    "MAGNETIC", "ANTIPODES", "HIRSHHORN", "WEBSTER", "XKLE", "CHBR",
]


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h294_m138_alberti_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def make_kry_keyed(kw: str) -> str:
    seen: set[str] = set()
    out: list[str] = []
    for ch in kw + KRYPTOS_ALPHABET:
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    assert len(out) == 26
    return "".join(out)


def build_64_strips() -> list[tuple[str, str]]:
    """Build 64 distinct 26-letter paper strips (first 8 are the core disk alphabets!)."""
    out: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add(nm: str, al: str) -> None:
        assert len(al) == 26 and len(set(al)) == 26
        if al not in seen and len(out) < 64:
            seen.add(al)
            out.append((nm, al))

    # First 8 core alphabets (`0=STD, 1=KRYPTOS, 2=PALIMPSEST, 3=ABSCISSA, 4..7=...`)
    add("STD", STD_ALPHABET)
    add("KRYPTOS", KRYPTOS_ALPHABET)
    for kw in KEYWORDS_30[:6]:
        add(f"STD_{kw}", make_keyed_alphabet(kw))
    add("STD_REV", STD_ALPHABET[::-1])
    add("KRYPTOS_REV", KRYPTOS_ALPHABET[::-1])
    for kw in KEYWORDS_30[6:]:
        add(f"STD_{kw}", make_keyed_alphabet(kw))
    for kw in KEYWORDS_30:
        add(f"KRY_{kw}", make_kry_keyed(kw))

    # Pad deterministically with shifted/decimated STD strips if any duplicate collapsed
    step_cands = [3, 5, 7, 9, 11, 15, 17, 19, 21, 23]
    for st in step_cands:
        al = "".join(STD_ALPHABET[(i * st) % 26] for i in range(26))
        add(f"DECIM_STD_{st}", al)
        al2 = "".join(KRYPTOS_ALPHABET[(i * st) % 26] for i in range(26))
        add(f"DECIM_KRY_{st}", al2)

    assert len(out) == 64
    return out


def build_64_m138_strip_loading_orders() -> list[tuple[str, list[list[int]]]]:
    """Build 64 canonical M-138-A / M-94 strip-loading sequences across widths `[10,12,15,20,24,25,26,28,30]`.
       Uses a canonical 32-strip numbered set (`strips[0..32]`) and loads `B` strips according to:
         - cyclic starts, and
         - standard US Army keyword-numbering column rank of `KEYWORDS_30` (both forward & reverse)!"""
    orders: list[tuple[str, list[list[int]]]] = []

    # 1. 4 Sequential / reversed block loadings from the numbered strip box
    for start in (0, 2, 16, 32):
        per_w = [[(start + r) % 64 for r in range(w)] for w in M138_WIDTHS]
        orders.append((f"seq_start_{start}", per_w))

    # 2. 30 Keyword-transposed strip orders from STD-box (`0..32`) + 30 from KRY-box (`32..64`)
    for box_tag, box_base in (("stdbox", 0), ("krybox", 32)):
        for kw in KEYWORDS_30:
            per_w = []
            for w in M138_WIDTHS:
                # Repeat keyword to length `w` and rank `(char, idx)` to permute strips `box_base .. box_base + w`
                rep_kw = (kw * ((w // len(kw)) + 2))[:w]
                ranked = sorted(range(w), key=lambda idx: (rep_kw[idx], idx))
                per_w.append([box_base + ranked[r] for r in range(w)])
            orders.append((f"{box_tag}_{kw}", per_w))

    assert len(orders) == 64
    return orders


def make_cribbed_english_97(windows: list[str], idx: int) -> str:
    arr = list(windows[idx % len(windows)][:N])
    arr[21:34] = list("EASTNORTHEAST")
    arr[63:74] = list("BERLINCLOCK")
    s = "".join(arr)
    assert check_cribs(s) == (24, 24)
    return s


def apply_route_py(s: str, rt: tuple[int, ...]) -> str:
    out = [""] * N
    for u, z in enumerate(rt):
        out[z] = s[u]
    return "".join(out)


def apply_inv_route_py(s: str, rt: tuple[int, ...]) -> str:
    return "".join(s[rt[u]] for u in range(N))


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    m138_orders: list[tuple[str, list[list[int]]]],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 94)
    positives: list[dict[str, Any]] = []

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. Part A1 (Fixed-Offset M-138-A, B=5, Strip -> Trans, also tests BC->ENE holdout!)
    pt1 = make_cribbed_english_97(windows, 0)
    r1_nm, r1 = pick_route("col_w7_")
    chosen5 = [2, 11, 19, 35, 48]
    d1 = 9
    mid1 = "".join(
        strips[chosen5[u % 5]][1][(strips[chosen5[u % 5]][1].index(pt1[u]) + d1) % 26]
        for u in range(N)
    )
    ct1 = apply_route_py(mid1, r1)
    positives.append({"id": "pos_A1_m138_fixed_b5_holdout", "kind": "A1_hold", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. Part A1 (Fixed-Offset M-138-A, B=8, Trans -> Strip)
    pt2 = make_cribbed_english_97(windows, 1)
    r2_nm, r2 = pick_route("amsco_w5_")
    chosen8 = [1, 4, 9, 15, 22, 33, 41, 57]
    d2 = 17
    tr2 = apply_route_py(pt2, r2)
    ct2 = "".join(
        strips[chosen8[z % 8]][1][(strips[chosen8[z % 8]][1].index(tr2[z]) + d2) % 26]
        for z in range(N)
    )
    positives.append({"id": "pos_A1_m138_fixed_b8_trans_sub", "kind": "A1", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. Part A2 (True US Army M-138-A B=25 Per-Block Independent Offsets `[7, 19, 4, 13]` x Strip -> Trans!)
    pt3 = make_cribbed_english_97(windows, 2)
    r3_nm, r3 = pick_route("kwcol_")
    wi_25 = M138_WIDTHS.index(25)
    seq25 = m138_orders[12][1][wi_25]
    blk_ds3 = [7, 19, 4, 13]
    mid3 = "".join(
        strips[seq25[u % 25]][1][(strips[seq25[u % 25]][1].index(pt3[u]) + blk_ds3[u // 25]) % 26]
        for u in range(N)
    )
    ct3 = apply_route_py(mid3, r3)
    positives.append({"id": "pos_A2_m138_b25_realigned_sub_trans", "kind": "A2", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. Part A2 (US Army M-138-A B=30 Per-Block Independent Offsets `[11, 22, 5, 16]` x Trans -> Strip!)
    pt4 = make_cribbed_english_97(windows, 3)
    r4_nm, r4 = pick_route("spiral_")
    wi_30 = M138_WIDTHS.index(30)
    seq30 = m138_orders[40][1][wi_30]
    blk_ds4 = [11, 22, 5, 16]
    tr4 = apply_route_py(pt4, r4)
    ct4 = "".join(
        strips[seq30[z % 30]][1][(strips[seq30[z % 30]][1].index(tr4[z]) + blk_ds4[z // 30]) % 26]
        for z in range(N)
    )
    positives.append({"id": "pos_A2_m138_b30_realigned_trans_sub", "kind": "A2", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. Part B1a (Periodic Alberti with Random 26! Unknown Inner Wheel, Outer=KRYPTOS, k=6, step=5, Trans -> Alberti!)
    pt5 = make_cribbed_english_97(windows, 4)
    r5_nm, r5 = pick_route("col_w6_")
    inner_rand5 = list(string.ascii_uppercase)
    rng.shuffle(inner_rand5)
    in5 = "".join(inner_rand5)
    tr5 = apply_route_py(pt5, r5)
    ct5 = "".join(
        in5[(KRYPTOS_ALPHABET.index(tr5[z]) + 11 + (z // 6) * 5) % 26]
        for z in range(N)
    )
    positives.append({"id": "pos_B1a_alberti_per_26fact_inner", "kind": "B1a", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. Part B1b (Periodic Alberti with Non-Zero Phase ph=3, Outer=PALIMPSEST, Inner=ABSCISSA, k=7, step=9, Sub -> Trans!)
    pt6 = make_cribbed_english_97(windows, 5)
    r6_nm, r6 = pick_route("rail_")
    out6 = strips[2][1]
    in6 = strips[3][1]
    mid6 = "".join(
        in6[(out6.index(pt6[u]) + 14 + ((u + 3) // 7) * 9) % 26]
        for u in range(N)
    )
    ct6 = apply_route_py(mid6, r6)
    positives.append({"id": "pos_B1b_alberti_per_nonzero_phase", "kind": "B1b", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. Part B2a (`Trans -> Alberti` CT-Triggered on `AEIOU` with Random 26! Inner Wheel, post-step, step=7!)
    pt7 = make_cribbed_english_97(windows, 6)
    r7_nm, r7 = pick_route("col_w7_")
    inner_rand7 = list(string.ascii_uppercase)
    rng.shuffle(inner_rand7)
    in7 = "".join(inner_rand7)
    tr7 = apply_route_py(pt7, r7)
    s_cur = 5
    ct7_arr: list[str] = []
    for z in range(N):
        c_ch = in7[(STD_ALPHABET.index(tr7[z]) + s_cur) % 26]
        ct7_arr.append(c_ch)
        if c_ch in "AEIOU":
            s_cur = (s_cur + 7) % 26
    positives.append({"id": "pos_B2a_alberti_ct_trig_26fact", "kind": "B2a", "pt": pt7, "ct": "".join(ct7_arr), "route": r7_nm})

    # 8. Part B2b (`Alberti -> Trans` PT-Triggered on `YARL` markers, post-step, step=3, Outer=KRYPTOS, Inner=PALIMPSEST!)
    pt8 = make_cribbed_english_97(windows, 7)
    r8_nm, r8 = pick_route("mysz_")
    out8 = strips[1][1]
    in8 = strips[2][1]
    s_cur8 = 12
    mid8_arr: list[str] = []
    for u in range(N):
        c_ch = in8[(out8.index(pt8[u]) + s_cur8) % 26]
        mid8_arr.append(c_ch)
        if pt8[u] in "YARL":
            s_cur8 = (s_cur8 + 3) % 26
    ct8 = apply_route_py("".join(mid8_arr), r8)
    positives.append({"id": "pos_B2b_alberti_pt_trig_yarl", "kind": "B2b", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9 & 10. Part C (Non-Reflector Hebern 1-Rotor with Random 26! Wiring x Both Orders!)
    for idx_c, (ord_m, pref) in enumerate(((0, "col_w8_"), (1, "row_"))):
        ptc = make_cribbed_english_97(windows, 8 + idx_c)
        rc_nm, rc = pick_route(pref)
        w_perm = list(range(26))
        rng.shuffle(w_perm)
        st_al = KRYPTOS_ALPHABET if idx_c == 0 else STD_ALPHABET
        step_c = 19 if idx_c == 0 else 7
        if ord_m == 0:
            mid_c = []
            for u in range(N):
                sh = (u * step_c) % 26
                x = (st_al.index(ptc[u]) + sh) % 26
                y = w_perm[x]
                mid_c.append(st_al[(y - sh) % 26])
            ctc = apply_route_py("".join(mid_c), rc)
        else:
            tr_c = apply_route_py(ptc, rc)
            ct_c_arr = []
            for z in range(N):
                sh = (z * step_c) % 26
                x = (st_al.index(tr_c[z]) + sh) % 26
                y = w_perm[x]
                ct_c_arr.append(st_al[(y - sh) % 26])
            ctc = "".join(ct_c_arr)
        positives.append({"id": f"pos_C{idx_c+1}_hebern_1rotor_ord{ord_m}", "kind": "C", "pt": ptc, "ct": ctc, "route": rc_nm})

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
    exe = work_dir / ("m138_alberti_solver.exe" if os.name == "nt" else "m138_alberti_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H301: Paper-Strip Frame (M-138-A/Bazeries), Alberti Sliding Strip/Disk & 1-Rotor x 105,982 Routes ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        strips = build_64_strips()
        strips_tsv = work_dir / "strips_64.tsv"
        strips_tsv.write_text("\n".join(f"{nm}\t{al}" for nm, al in strips) + "\n", encoding="utf-8")

        m138_orders = build_64_m138_strip_loading_orders()
        m138_tsv = work_dir / "m138_orders.tsv"
        m138_lines = []
        for nm, per_w in m138_orders:
            cols = [",".join(str(x) for x in w_seq) for w_seq in per_w]
            m138_lines.append(f"{nm}\t" + "\t".join(cols))
        m138_tsv.write_text("\n".join(m138_lines) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, strips, m138_orders, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(
            f"[1/2] Built 64 paper strips, 64 M-138-A keyword loading orders across widths {M138_WIDTHS}, "
            f"{len(positives)} blinded positive controls, and {len(routes_list):,} routes"
        )
        print("[2/2] Compiling & running Rust exact M-138-A / Alberti / 1-Rotor engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--strips", str(strips_tsv),
            "--m138_orders", str(m138_tsv),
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
        sh_res = [jmap[s["id"]] for s in shuffles]

        # Verify all 10 positive controls!
        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "A1_hold":
                detected = sum(jr["a1_fixed_m138_b2_12"]) > 0 and jr["a1_holdout_b2_6_best_ene"] >= 10
                best_w = jr["best_a"]
            elif kd == "A1":
                detected = sum(jr["a1_fixed_m138_b2_12"]) > 0
                best_w = jr["best_a"]
            elif kd == "A2":
                detected = sum(jr["a2_realigned_m138_9widths"]) > 0
                best_w = jr["best_a"]
            elif kd == "B1a":
                detected = jr["b1_alberti_per_26fact_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "B1b":
                detected = jr["b1_alberti_per_64pair_ph_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "B2a":
                detected = jr["b2_alberti_ct_trig_26fact_hits"] > 0
                best_w = jr["best_b"]
            elif kd == "B2b":
                detected = jr["b2_alberti_pt_trig_hits"] > 0
                best_w = jr["best_b"]
            else:
                detected = jr["c_hebern_1rotor_26fact_hits"] > 0
                best_w = jr["best_c"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            exact_97 = best_w is not None and best_w["pt"] == pos["pt"]
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "exact_97_recovered": exact_97,
                "holdout_ene_hits": jr["a1_holdout_b2_6_best_ene"] if kd == "A1_hold" else None,
                "best_witness": best_w,
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H301",
            "title": "Exact Verification of Paper-Strip Frame (M-138-A/Bazeries), Alberti Sliding Strip/Disk & Hebern 1-Rotor x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_strips_in_box": raw["n_strips"],
            "m138_realigned_widths": M138_WIDTHS,
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a1_fixed_b2_8_totals": [sum(s["a1_fixed_m138_b2_12"][:7]) for s in sh_res],
                "a1_fixed_b2_12_per_shuffle": [s["a1_fixed_m138_b2_12"] for s in sh_res],
                "a1_holdout_best_ene": [s["a1_holdout_b2_6_best_ene"] for s in sh_res],
                "a2_realigned_totals": [sum(s["a2_realigned_m138_9widths"]) for s in sh_res],
                "b1_per_26fact_hits": [s["b1_alberti_per_26fact_hits"] for s in sh_res],
                "b1_per_64pair_ph_hits": [s["b1_alberti_per_64pair_ph_hits"] for s in sh_res],
                "b2_ct_trig_26fact_hits": [s["b2_alberti_ct_trig_26fact_hits"] for s in sh_res],
                "b2_pt_trig_hits": [s["b2_alberti_pt_trig_hits"] for s in sh_res],
                "c_hebern_1rotor_26fact_hits": [s["c_hebern_1rotor_26fact_hits"] for s in sh_res],
                "best_a_unk_lls": [s["best_a"]["unk_ll"] if s["best_a"] else None for s in sh_res],
                "best_b_unk_lls": [s["best_b"]["unk_ll"] if s["best_b"] else None for s in sh_res],
                "best_c_unk_lls": [s["best_c"]["unk_ll"] if s["best_c"] else None for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H301 K4 Summary ===")
        print(f"  Part A1 (64-Strip Fixed Offset B=2..12): K4={k4_res['a1_fixed_m138_b2_12']} | Holdout(B=2..6) ENE={k4_res['a1_holdout_b2_6_best_ene']}/13")
        print(f"  Part A2 (M-138-A Per-Block Realigned {M138_WIDTHS}): K4={k4_res['a2_realigned_m138_9widths']}")
        print(
            f"  Part B1 (Periodic Alberti): 26!-Inner={k4_res['b1_alberti_per_26fact_hits']}, "
            f"64Pair-AllPhases={k4_res['b1_alberti_per_64pair_ph_hits']}"
        )
        print(
            f"  Part B2 (Triggered Alberti 31 sets): CT-Trig(26!-Inner)={k4_res['b2_alberti_ct_trig_26fact_hits']}, "
            f"PT-Trig(All 26^73 PTs)={k4_res['b2_alberti_pt_trig_hits']}"
        )
        print(f"  Part C  (Hebern 1-Rotor All 26! Wirings): K4={k4_res['c_hebern_1rotor_26fact_hits']}")
        print(
            f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}, "
            f"exact 97/97 PT recovered: {sum(1 for r in pos_reports if r['exact_97_recovered'])}/{len(pos_reports)}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "m138_alberti_solver.exe", "m138_alberti_solver", "m138_alberti_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "m138_orders.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
