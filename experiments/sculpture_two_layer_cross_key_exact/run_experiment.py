"""H305: Exact Verification of Sculpture Two-Layer Cross-Tableau Keys
       (`434=434` Lower-Half `YAR <-> Extra-L` Alignment, K1-K3 CT x PT Dual Stream,
        Self-Lag Anomaly Crossings, & S-Curve Screen Overlays: `K_t = F(A_{s1+t}, B_{s2+t})`)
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
from k4.k123 import (  # noqa: E402
    K1_CIPHERTEXT,
    K2_CIPHERTEXT_RAW,
    K3_CIPHERTEXT_RAW,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import (  # noqa: E402
    TABLEAU_ROWS,
    by_columns,
    k2_intended,
    letters,
)
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    apply_route_py,
    make_cribbed_english_97,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122298
N_SHUFFLES = 10

# Verified K0 Morse Copper-Slab letters (Wilson / CIA transcript, cyclic-repeated to >= 240 chars)
K0_MORSE_CLEAN = "VIRTUALLYINVISIBLEDIGETALINTERPRETATIU" "SHADOWFORCESLUCIDMEMORY" "TISYOURPOSITION" "SOS" "RQ"


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h298_two_layer_cross_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def build_sculpture_streams_and_pairs() -> tuple[list[tuple[str, str]], list[tuple[str, int, int, str]]]:
    """Build verified physical sculpture streams (confirming the exact `434 == 434` Lower-Half
       cutout/letter equality enabled by Row-15's Extra-L!) and 2-layer cross pairs."""
    # Verify Lower-Half `434 == 434` physical count!
    left_lower_raw = "".join(CIPHER_PANEL_ROWS[14:28])
    right_lower_letters = letters("".join(TABLEAU_ROWS[14:28]))
    assert len(left_lower_raw) == 434, f"Expected 434 left lower cutouts, got {len(left_lower_raw)}"
    assert len(right_lower_letters) == 434, f"Expected 434 right lower letters (with Extra-L), got {len(right_lower_letters)}"

    k3_ct = letters(K3_CIPHERTEXT_RAW)
    assert len(k3_ct) == 336

    ct_123 = letters(K1_CIPHERTEXT + K2_CIPHERTEXT_RAW + K3_CIPHERTEXT_RAW)
    pt_123_carved = decrypt_k1() + decrypt_k2() + decrypt_k3_steps()["plaintext"]
    pt_123_intended = decrypt_k1() + k2_intended() + decrypt_k3_steps()["plaintext"]
    assert len(ct_123) == 768 and len(pt_123_carved) == 768 and len(pt_123_intended) == 769

    left_upper = letters("".join(CIPHER_PANEL_ROWS[0:14]))
    assert len(left_upper) == 432

    # Left columns excluding K4 rows 26..28 (`rows 0..24` + `row 25[:26]` = K1-K3 25 rows!)
    k123_panel_rows = CIPHER_PANEL_ROWS[:24] + [CIPHER_PANEL_ROWS[24][:26]]
    left_k123_cols = letters(by_columns(k123_panel_rows))
    right_lower_cols = letters(by_columns(TABLEAU_ROWS[14:28]))
    k0_cyc = (K0_MORSE_CLEAN * 4)[:260]

    streams: list[tuple[str, str]] = [
        ("left_lower_k3_336", k3_ct),                 # 0
        ("right_lower_extral_434", right_lower_letters),  # 1
        ("right_lower_extral_rev_434", right_lower_letters[::-1]),  # 2 (S-curve mirror fold!)
        ("ct_k123_768", ct_123),                      # 3
        ("pt_k123_carved_768", pt_123_carved),        # 4
        ("pt_k123_intended_769", pt_123_intended),    # 5
        ("left_upper_432", left_upper),               # 6
        ("left_k123_cols_768", left_k123_cols),       # 7
        ("right_lower_cols_434", right_lower_cols),   # 8
        ("k0_morse_cyc_260", k0_cyc),                 # 9
    ]

    pairs: list[tuple[str, int, int, str]] = [
        # Pair Family 1: Lower-Half `434 = 434` (`YAR` Row-15 Left x `Extra-L` Row-15 Right, fwd & S-curve mirror!)
        ("Lower434_K3xRightExtraL", 0, 1, "all"),
        ("Lower434_K3xRightExtraLMirror", 0, 2, "all"),
        # Pair Family 2: K1-K3 Ciphertext x K1-K3 Plaintext (all `(s1, s2)` pairs + intended synced!)
        ("K123_CTxPT_Carved", 3, 4, "all"),
        ("K123_CTxPT_IntendedSync", 3, 5, "synced"),
        # Pair Family 3: Self-Cross at ALL positive lags (covering `[57, 59, 115, 116]` & `YAR` lags!)
        ("K123_PT_SelfLag", 4, 4, "self_pos_lags"),
        ("K123_CT_SelfLag", 3, 3, "self_pos_lags"),
        # Pair Family 4: S-Curve Upper x Lower, Columnar Left x Right, & K0 Morse x K3 PT
        ("Upper432_x_RightLower434", 6, 1, "all"),
        ("LeftCols_x_RightLowerCols", 7, 8, "synced"),
        ("K0Morse_x_LeftLowerK3", 9, 0, "all"),
    ]
    return streams, pairs


def cross_op_py(a_ch: str, b_ch: str, op_nm: str) -> str:
    a = ord(a_ch) - 65
    b = ord(b_ch) - 65
    if op_nm == "RowSTD_ColSTD_BodyKRY":
        return KRYPTOS_ALPHABET[(a + b) % 26]
    if op_nm == "RowSTD_ScanBodyKRY_ColSTD":
        return STD_ALPHABET[(KRYPTOS_ALPHABET.index(b_ch) - a) % 26]
    if op_nm == "RowKRY_ColKRY_BodySTD":
        return STD_ALPHABET[(KRYPTOS_ALPHABET.index(a_ch) + KRYPTOS_ALPHABET.index(b_ch)) % 26]
    if op_nm == "ExtraL_RightEdge_Body":
        sh = 5 if a == 13 else 4
        return KRYPTOS_ALPHABET[(a + sh + b) % 26]
    raise ValueError(op_nm)


def make_cross_key97_py(sa: str, sb: str, s1: int, s2: int, op_nm: str) -> str:
    return "".join(cross_op_py(sa[s1 + t], sb[s2 + t], op_nm) for t in range(N))


def enc_shift_model_py(text: str, k97: str, ac_nm: str, ap_nm: str, ak_nm: str, sp: int, sk: int, d: int) -> str:
    ac = KRYPTOS_ALPHABET if ac_nm == "KRY" else STD_ALPHABET
    ap = KRYPTOS_ALPHABET if ap_nm == "KRY" else STD_ALPHABET
    ak = KRYPTOS_ALPHABET if ak_nm == "KRY" else STD_ALPHABET
    return "".join(
        ac[(sp * ap.index(text[i]) + sk * ak.index(k97[i]) + d) % 26]
        for i in range(N)
    )


def verify_witness_97_py(
    w: dict[str, Any],
    ct_expected: str,
    routes_map: dict[str, tuple[int, ...]],
) -> None:
    """Independent pure-Python 97-char forward re-encryption check for H305 witnesses."""
    pt = w["pt"]
    assert check_cribs(pt) == (24, 24), f"Witness crib mismatch: {pt}"
    rt_nm = w["desc"].rsplit("/rt=", 1)[1]
    rt = routes_map[rt_nm]
    kv = dict(seg.split("=", 1) for seg in w["key_spec"].split(";"))
    k97 = kv["k97"]
    ac_nm, ap_nm, ak_nm = kv["ac"], kv["ap"], kv["ak"]
    sp, sk, d = int(kv["sp"]), int(kv["sk"]), int(kv["d"])
    order = kv["order"]

    if order == "SubTrans":
        re_ct = apply_route_py(enc_shift_model_py(pt, k97, ac_nm, ap_nm, ak_nm, sp, sk, d), rt)
    else:
        re_ct = enc_shift_model_py(apply_route_py(pt, rt), k97, ac_nm, ap_nm, ak_nm, sp, sk, d)
    assert re_ct == ct_expected, f"97-char re-encryption mismatch for {w['family']} ({w['desc']})"


def build_positive_controls(
    windows: list[str],
    streams: list[tuple[str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 98)
    positives: list[dict[str, Any]] = []

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. `434=434` Synced (`s1=0, s2=0`: `ENDYAHR...` x `NGHIJ...IJL`) with `ExtraL_RightEdge_Body`, `SubTrans` + Holdout!
    pt1 = make_cribbed_english_97(windows, 0)
    r1_nm, r1 = pick_route("col_w7_")
    k1 = make_cross_key97_py(streams[0][1], streams[1][1], 0, 0, "ExtraL_RightEdge_Body")
    ct1 = apply_route_py(enc_shift_model_py(pt1, k1, "KRY", "KRY", "STD", 1, 1, 7), r1)
    positives.append({"id": "pos_1_lower434_sync_extral_sub_trans_holdout", "kind": "A_hold", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. `434=434` Non-zero Arbitrary Offset (`s1=119, s2=203`) with `RowSTD_ScanBodyKRY_ColSTD`, `SubTrans`
    pt2 = make_cribbed_english_97(windows, 1)
    r2_nm, r2 = pick_route("amsco_w5_")
    k2 = make_cross_key97_py(streams[0][1], streams[1][1], 119, 203, "RowSTD_ScanBodyKRY_ColSTD")
    ct2 = apply_route_py(enc_shift_model_py(pt2, k2, "STD", "KRY", "KRY", -1, 1, 19), r2)
    positives.append({"id": "pos_2_lower434_offset_119_203_sub_trans", "kind": "A", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. `K123_CT x K123_PT` Synced (`s1=56, s2=56`, starting right at `IQLUSION`!) in `SubTrans`
    pt3 = make_cribbed_english_97(windows, 2)
    r3_nm, r3 = pick_route("kwcol_")
    k3 = make_cross_key97_py(streams[3][1], streams[4][1], 56, 56, "RowSTD_ColSTD_BodyKRY")
    ct3 = apply_route_py(enc_shift_model_py(pt3, k3, "KRY", "KRY", "KRY", 1, -1, 11), r3)
    positives.append({"id": "pos_3_k123_ctxpt_sync56_sub_trans", "kind": "A", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. `K123_CT x K123_PT` Arbitrary Offset (`s1=310, s2=512`), `SubTrans`
    pt4 = make_cribbed_english_97(windows, 3)
    r4_nm, r4 = pick_route("spiral_")
    k4 = make_cross_key97_py(streams[3][1], streams[4][1], 310, 512, "RowKRY_ColKRY_BodySTD")
    ct4 = apply_route_py(enc_shift_model_py(pt4, k4, "KRY", "STD", "STD", 1, 1, 3), r4)
    positives.append({"id": "pos_4_k123_ctxpt_off_310_512_sub_trans", "kind": "A", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. `K123_PT` Self-Cross at Misspelling Gap `lag = 59` (`116 - 57`), `s1=56, s2=115`, `SubTrans`
    pt5 = make_cribbed_english_97(windows, 4)
    r5_nm, r5 = pick_route("col_w8_")
    k5 = make_cross_key97_py(streams[4][1], streams[4][1], 56, 115, "RowSTD_ColSTD_BodyKRY")
    ct5 = apply_route_py(enc_shift_model_py(pt5, k5, "STD", "STD", "KRY", -1, -1, 22), r5)
    positives.append({"id": "pos_5_k123_pt_selflag59_sub_trans", "kind": "A", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. `Upper432 x RightLower434` S-Curve Overlay (`s1=44, s2=180`), `SubTrans`
    pt6 = make_cribbed_english_97(windows, 5)
    r6_nm, r6 = pick_route("rail_")
    k6 = make_cross_key97_py(streams[6][1], streams[1][1], 44, 180, "ExtraL_RightEdge_Body")
    ct6 = apply_route_py(enc_shift_model_py(pt6, k6, "KRY", "KRY", "STD", 1, 1, 14), r6)
    positives.append({"id": "pos_6_upper_x_rightlower_sub_trans", "kind": "A", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. `K0_Morse x LeftLowerK3` (`s1=17, s2=88`), `SubTrans`
    pt7 = make_cribbed_english_97(windows, 6)
    r7_nm, r7 = pick_route("mysz_")
    k7 = make_cross_key97_py(streams[9][1], streams[0][1], 17, 88, "RowSTD_ScanBodyKRY_ColSTD")
    ct7 = apply_route_py(enc_shift_model_py(pt7, k7, "KRY", "STD", "KRY", -1, 1, 5), r7)
    positives.append({"id": "pos_7_k0morse_x_k3_sub_trans", "kind": "A", "pt": pt7, "ct": ct7, "route": r7_nm})

    # 8. `Trans -> CrossKey` (`Part B`): `434=434` Synced (`w=0`) with `ExtraL_RightEdge_Body`
    pt8 = make_cribbed_english_97(windows, 7)
    r8_nm, r8 = pick_route("col_w6_")
    k8 = make_cross_key97_py(streams[0][1], streams[1][1], 0, 0, "ExtraL_RightEdge_Body")
    ct8 = enc_shift_model_py(apply_route_py(pt8, r8), k8, "KRY", "KRY", "KRY", 1, -1, 0)
    positives.append({"id": "pos_8_trans_sub_lower434_sync0", "kind": "B", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9. `Trans -> CrossKey` (`Part B`): `K123_CT x K123_PT` Synced (`w=115`, `UNDERGRUUND`!)
    pt9 = make_cribbed_english_97(windows, 8)
    r9_nm, r9 = pick_route("col_w7_")
    k9 = make_cross_key97_py(streams[3][1], streams[4][1], 115, 115, "RowSTD_ColSTD_BodyKRY")
    ct9 = enc_shift_model_py(apply_route_py(pt9, r9), k9, "STD", "KRY", "STD", -1, 1, 0)
    positives.append({"id": "pos_9_trans_sub_k123_ctxpt_sync115", "kind": "B", "pt": pt9, "ct": ct9, "route": r9_nm})

    # 10. `Trans -> CrossKey` (`Part B`): `K123_PT` Self-Cross at `lag=59`, `s1=56, s2=115`
    pt10 = make_cribbed_english_97(windows, 9)
    r10_nm, r10 = pick_route("row_")
    k10 = make_cross_key97_py(streams[4][1], streams[4][1], 56, 115, "RowSTD_ScanBodyKRY_ColSTD")
    ct10 = enc_shift_model_py(apply_route_py(pt10, r10), k10, "KRY", "KRY", "STD", 1, 1, 0)
    positives.append({"id": "pos_10_trans_sub_pt_selflag59", "kind": "B", "pt": pt10, "ct": ct10, "route": r10_nm})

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
    exe = work_dir / ("two_layer_cross_solver.exe" if os.name == "nt" else "two_layer_cross_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "--edition=2021", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H305: Sculpture Two-Layer Cross-Tableau Keys (434=434 Extra-L & K1-K3 Dual-Stream) x 105,982 Routes ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    streams, pairs = build_sculpture_streams_and_pairs()

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        routes_bin, routes_list, _ = build_transposition_bank(work_dir)
        r_names_path = work_dir / "route_names.txt"
        r_names_path.write_text("\n".join(nm for nm, _ in routes_list) + "\n", encoding="utf-8")

        st_tsv = work_dir / "streams.tsv"
        st_tsv.write_text("\n".join(f"{nm}\t{s}" for nm, s in streams) + "\n", encoding="utf-8")
        pr_tsv = work_dir / "pairs.tsv"
        pr_tsv.write_text("\n".join(f"{nm}\t{a}\t{b}\t{m}" for nm, a, b, m in pairs) + "\n", encoding="utf-8")

        positives = build_positive_controls(windows, streams, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(
            f"[1/2] Verified Lower-Half 434==434 alignment, built {len(streams)} streams, "
            f"{len(pairs)} 2-layer cross families, {len(positives)} positive controls, and {len(routes_list):,} routes"
        )
        print("[2/2] Compiling & running Rust exact 60-bit rolling hash-join + 5-crib CSR engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--streams", str(st_tsv),
            "--pairs", str(pr_tsv),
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

        routes_map = dict(routes_list)
        for wk in ("best_a", "best_b"):
            if k4_res[wk] is not None:
                verify_witness_97_py(k4_res[wk], K4_CIPHERTEXT, routes_map)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "A_hold":
                detected = jr["a_cross_key_sub_trans_hits"] > 0 and jr["a_holdout_best_ene"] == 13
                best_w = jr["best_a"]
            elif kd == "A":
                detected = jr["a_cross_key_sub_trans_hits"] > 0
                best_w = jr["best_a"]
            else:
                detected = jr["b_cross_key_trans_sub_hits"] > 0
                best_w = jr["best_b"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            assert best_w is not None
            verify_witness_97_py(best_w, pos["ct"], routes_map)
            exact_97 = best_w["pt"] == pos["pt"]
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "exact_97_recovered": exact_97,
                "holdout_ene_hits": jr["a_holdout_best_ene"] if kd == "A_hold" else None,
                "best_witness": best_w,
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H305",
            "title": "Exact Verification of Sculpture Two-Layer Cross-Tableau Keys (434=434 Lower-Half Extra-L & K1-K3 Dual-Stream) x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_diagonals": raw["n_diagonals"],
            "n_part_a_cross_key_windows": raw["n_part_a_cross_key_windows"],
            "n_part_b_primary_windows": raw["n_part_b_primary_windows"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a_cross_key_sub_trans_hits": [s["a_cross_key_sub_trans_hits"] for s in sh_res],
                "a_holdout_best_ene": [s["a_holdout_best_ene"] for s in sh_res],
                "b_cross_key_trans_sub_hits": [s["b_cross_key_trans_sub_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H305 K4 Summary ===")
        print(
            f"  Part A (CrossKey -> Trans {raw['n_part_a_cross_key_windows']:,} windows x 832 models x 105,982 routes): "
            f"hits={k4_res['a_cross_key_sub_trans_hits']} | Holdout ENE={k4_res['a_holdout_best_ene']}/13"
        )
        print(
            f"  Part B (Trans -> CrossKey {raw['n_part_b_primary_windows']:,} primary/anomaly windows x 32 models x 105,982 routes): "
            f"hits={k4_res['b_cross_key_trans_sub_hits']}"
        )
        print(
            f"  Positive controls detected & 97-char re-encrypted: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}, "
            f"exact 97/97 PT recovered: {sum(1 for r in pos_reports if r['exact_97_recovered'])}/{len(pos_reports)}"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "two_layer_cross_solver.exe", "two_layer_cross_solver", "two_layer_cross_solver.pdb",
            "raw_out.json", "jobs.tsv", "streams.tsv", "pairs.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
