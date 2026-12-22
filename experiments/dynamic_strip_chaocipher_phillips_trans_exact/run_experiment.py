"""H302: Exact Verification of Self-Updating Paper Strips (Byrne Chaocipher, Move-to-Front/Back,
       Swap, State-Dependent Rotation), ACA Phillips 8-Square Progression, and British Wheatstone
       27:26 Clockwork Disk x 105,982-Route Transposition Bank.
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

from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.h13_chaocipher_dynamic import chaocipher_encrypt  # noqa: E402
from experiments.h18_wheatstone_state import wheatstone_encrypt_ref  # noqa: E402
from experiments.paper_strip_m138_alberti_trans_exact.run_experiment import (  # noqa: E402
    apply_route_py,
    build_64_strips,
    make_cribbed_english_97,
)
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122295
N_SHUFFLES = 10


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h295_dynamic_phillips_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def enc_dynamic_strip_py(pt: str, p_init: str, c_init: str, rule: str) -> str:
    pl = list(p_init)
    cl = list(c_init)
    out: list[str] = []
    for ch in pt:
        idx = pl.index(ch)
        c_ch = cl[idx]
        out.append(c_ch)
        if rule == "mtf_c":
            if idx > 0:
                cl = [cl[idx]] + cl[:idx] + cl[idx + 1 :]
        elif rule == "mtb_c":
            if idx < 25:
                cl = cl[:idx] + cl[idx + 1 :] + [cl[idx]]
        elif rule == "mtf_c_mtb_p":
            if idx > 0:
                cl = [cl[idx]] + cl[:idx] + cl[idx + 1 :]
            if idx < 25:
                pl = pl[:idx] + pl[idx + 1 :] + [pl[idx]]
        elif rule == "mtf_c_rot1_p":
            if idx > 0:
                cl = [cl[idx]] + cl[:idx] + cl[idx + 1 :]
            pl = pl[1:] + pl[:1]
        elif rule == "swap_front_c":
            cl[0], cl[idx] = cl[idx], cl[0]
        elif rule == "swap_back_c":
            cl[25], cl[idx] = cl[idx], cl[25]
        elif rule == "swap_adj_c":
            nxt = (idx + 1) % 26
            cl[idx], cl[nxt] = cl[nxt], cl[idx]
        elif rule == "swap_adj_p":
            nxt = (idx + 1) % 26
            pl[idx], pl[nxt] = pl[nxt], pl[idx]
        elif rule == "mtf_p":
            if idx > 0:
                pl = [pl[idx]] + pl[:idx] + pl[idx + 1 :]
        else:
            raise ValueError(rule)
    return "".join(out)


def enc_state_rot_pos_py(pt: str, p_init: str, c_init: str, dir_s: int, offset: int) -> str:
    shift = 0
    out: list[str] = []
    for ch in pt:
        idx = p_init.index(ch)
        out.append(c_init[(idx + shift) % 26])
        shift = (shift + dir_s * (idx + offset)) % 26
    return "".join(out)


def enc_phillips_2x13_py(pt: str, alpha26: str, block_b: int, shift_rc: bool, dr_dc: int) -> str:
    # Build 8 progressive 2x13 squares matching `build_phillips_1024`
    r_ords = [[0, 1] if (q % 2 == 0) else [1, 0] for q in range(8)] if shift_rc else [[0, 1]] * 8
    c_cur = list(range(13))
    c_ords = [c_cur[:]]
    for q in range(1, 8):
        st = (q - 1) % 12
        c_cur[st], c_cur[st + 1] = c_cur[st + 1], c_cur[st]
        c_ords.append(c_cur[:])
    tbls: list[dict[str, str]] = []
    for q in range(8):
        sq = [alpha26[r_ords[q][r] * 13 + c_ords[q][c]] for r in range(2) for c in range(13)]
        mp: dict[str, str] = {}
        for r in range(2):
            for c in range(13):
                nr = (r + dr_dc) % 2
                nc = (c + dr_dc) % 13
                mp[sq[r * 13 + c]] = sq[nr * 13 + nc]
        tbls.append(mp)
    return "".join(tbls[(i // block_b) % 8][ch] for i, ch in enumerate(pt))


def make_no_adj_repeat_cribbed_97(windows: list[str], idx: int, rt: tuple[int, ...]) -> str:
    """For Wheatstone `cw_26`, transposed stream `tr[z] = pt[inv_rt[z]]` must have no `tr[z] == tr[z-1]`!"""
    pt_arr = list(make_cribbed_english_97(windows, idx))
    crib_set = set(range(21, 34)) | set(range(63, 74))
    inv = [0] * N
    for u, z in enumerate(rt):
        inv[z] = u
    for z in range(1, N):
        u_prev = inv[z - 1]
        u_cur = inv[z]
        if pt_arr[u_cur] == pt_arr[u_prev]:
            target_u = u_cur if u_cur not in crib_set else u_prev
            assert target_u not in crib_set, "Picked route has adjacent identical crib letters; choose non-adjacent route"
            for alt in "ETAOINSRHLDCUMFPGWYBVKXJQZ":
                ok = True
                z_t = rt[target_u]
                if z_t > 0 and pt_arr[inv[z_t - 1]] == alt:
                    ok = False
                if z_t + 1 < N and pt_arr[inv[z_t + 1]] == alt:
                    ok = False
                if ok:
                    pt_arr[target_u] = alt
                    break
    s = "".join(pt_arr)
    assert check_cribs(s) == (24, 24)
    tr = apply_route_py(s, rt)
    assert all(tr[z] != tr[z - 1] for z in range(1, N))
    return s


def build_positive_controls(
    windows: list[str],
    strips: list[tuple[str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED + 95)
    positives: list[dict[str, Any]] = []

    def pick_route(prefix: str) -> tuple[str, tuple[int, ...]]:
        cands = [(nm, rt) for nm, rt in routes_list if nm.startswith(prefix)]
        return rng.choice(cands)

    # 1. Chaocipher (`Trans -> Chaocipher`) with rotated KRYPTOS Left wheel & RANDOM 26! Right wheel!
    pt1 = make_cribbed_english_97(windows, 0)
    r1_nm, r1 = pick_route("col_w7_")
    l1 = KRYPTOS_ALPHABET[7:] + KRYPTOS_ALPHABET[:7]
    r_rand1 = list(string.ascii_uppercase)
    rng.shuffle(r_rand1)
    ct1 = chaocipher_encrypt(apply_route_py(pt1, r1), l1, "".join(r_rand1))
    positives.append({"id": "pos_A1_1_trans_chaocipher_rand26factR", "kind": "A1_chao", "pt": pt1, "ct": ct1, "route": r1_nm})

    # 2. Chaocipher (`Trans -> Chaocipher`) with PALIMPSEST Left wheel & ABSCISSA Right wheel!
    pt2 = make_cribbed_english_97(windows, 1)
    r2_nm, r2 = pick_route("amsco_w5_")
    l2 = strips[2][1][13:] + strips[2][1][:13]
    ct2 = chaocipher_encrypt(apply_route_py(pt2, r2), l2, strips[3][1])
    positives.append({"id": "pos_A1_2_trans_chaocipher_kw", "kind": "A1_chao", "pt": pt2, "ct": ct2, "route": r2_nm})

    # 3. `Trans -> mtf_c_mtb_p` with RANDOM 26! Plaintext Strip!
    pt3 = make_cribbed_english_97(windows, 2)
    r3_nm, r3 = pick_route("kwcol_")
    p_rand3 = list(string.ascii_uppercase)
    rng.shuffle(p_rand3)
    ct3 = enc_dynamic_strip_py(apply_route_py(pt3, r3), "".join(p_rand3), strips[5][1], "mtf_c_mtb_p")
    positives.append({"id": "pos_A1_3_trans_mtfc_mtbp_rand26factP", "kind": "A1_mtf", "pt": pt3, "ct": ct3, "route": r3_nm})

    # 4. `Trans -> swap_adj_p` with RANDOM 26! Plaintext Strip!
    pt4 = make_cribbed_english_97(windows, 3)
    r4_nm, r4 = pick_route("spiral_")
    p_rand4 = list(string.ascii_uppercase)
    rng.shuffle(p_rand4)
    ct4 = enc_dynamic_strip_py(apply_route_py(pt4, r4), "".join(p_rand4), strips[1][1], "swap_adj_p")
    positives.append({"id": "pos_A1_4_trans_swap_adjp_rand26factP", "kind": "A1_mtf", "pt": pt4, "ct": ct4, "route": r4_nm})

    # 5. `Trans -> rot_pos` state-dependent strip rotation with RANDOM 26! Plaintext Strip!
    pt5 = make_cribbed_english_97(windows, 4)
    r5_nm, r5 = pick_route("rail_")
    p_rand5 = list(string.ascii_uppercase)
    rng.shuffle(p_rand5)
    ct5 = enc_state_rot_pos_py(apply_route_py(pt5, r5), "".join(p_rand5), strips[4][1], 1, 1)
    positives.append({"id": "pos_A2_trans_state_rot_pos_rand26factP", "kind": "A2", "pt": pt5, "ct": ct5, "route": r5_nm})

    # 6. `mtf_p -> Trans` with BOTH P_init AND C_init RANDOM 26! Strips!
    pt6 = make_cribbed_english_97(windows, 5)
    r6_nm, r6 = pick_route("col_w8_")
    p_rand6 = list(string.ascii_uppercase)
    c_rand6 = list(string.ascii_uppercase)
    rng.shuffle(p_rand6)
    rng.shuffle(c_rand6)
    mid6 = enc_dynamic_strip_py(pt6, "".join(p_rand6), "".join(c_rand6), "mtf_p")
    ct6 = apply_route_py(mid6, r6)
    positives.append({"id": "pos_A3_mtfp_sub_trans_both_rand26fact", "kind": "A3", "pt": pt6, "ct": ct6, "route": r6_nm})

    # 7. ACA Phillips 8-Square (`Phillips -> Trans`, 2x13, b=5, also tests BC->ENE holdout!)
    pt7 = make_cribbed_english_97(windows, 6)
    r7_nm, r7 = pick_route("col_w7_")
    mid7 = enc_phillips_2x13_py(pt7, strips[2][1], 5, False, 1)
    ct7 = apply_route_py(mid7, r7)
    positives.append({"id": "pos_B1_phillips8_sub_trans_holdout", "kind": "B_hold", "pt": pt7, "ct": ct7, "route": r7_nm})

    # 8. ACA Phillips 8-Square (`Trans -> Phillips`, 2x13 RC, b=7)
    pt8 = make_cribbed_english_97(windows, 7)
    r8_nm, r8 = pick_route("mysz_")
    ct8 = enc_phillips_2x13_py(apply_route_py(pt8, r8), strips[1][1], 7, True, -1)
    positives.append({"id": "pos_B2_phillips8_trans_sub", "kind": "B", "pt": pt8, "ct": ct8, "route": r8_nm})

    # 9 & 10. British Wheatstone 27:26 Clockwork Disk (`Trans -> Wheatstone`) with RANDOM 27! Outer Dial & arbitrary `(p0, c0)`!
    # Pick `col_w5_` / `col_w6_` routes (stride >= 5 separates adjacent `'QQ'`/`'SS'`/`'TT'`? Wait: `'EASTNORTHEAST'` and `'BERLINCLOCK'`
    # have ZERO adjacent double letters in PT! And any `col_w6_` separates every letter by >= 6!)
    for idx_w, pref in enumerate(("col_w6_", "col_w7_")):
        rw_nm, rw = pick_route(pref)
        ptw = make_no_adj_repeat_cribbed_97(windows, 8 + idx_w, rw)
        outer_27_l = list("+" + STD_ALPHABET)
        rng.shuffle(outer_27_l)
        outer_27 = "".join(outer_27_l)
        in_w = strips[1 + idx_w][1]
        ctw = wheatstone_encrypt_ref(apply_route_py(ptw, rw), outer_27, in_w, p0=17, c0=9 + idx_w * 5)
        positives.append({"id": f"pos_C{idx_w+1}_trans_wheatstone_rand27fact", "kind": "C", "pt": ptw, "ct": ctw, "route": rw_nm})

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


def verify_witness_97_py(
    w: dict[str, Any],
    ct_expected: str,
    strips_map: dict[str, str],
    routes_map: dict[str, tuple[int, ...]],
) -> None:
    """Independent pure-Python 97-char forward re-encryption verifier for H302 witnesses."""
    fam = w["family"]
    desc = w["desc"]
    ks = w["key_spec"]
    pt = w["pt"]
    assert check_cribs(pt) == (24, 24), f"Witness crib mismatch: {pt}"
    parts = desc.split("/")
    rt_nm = parts[-1].split("=", 1)[1]
    rt = routes_map[rt_nm]

    if fam == "PartA1_Trans_Chaocipher_26FactR":
        p_init = ks.split("=", 1)[1]
        l_spec = parts[2].split("=", 1)[1]
        l_nm, rot_s = l_spec.rsplit("_rot", 1)
        rot = int(rot_s)
        l_init = strips_map[l_nm][rot:] + strips_map[l_nm][:rot]
        re_ct = chaocipher_encrypt(apply_route_py(pt, rt), l_init, p_init)
    elif fam == "PartA1_Trans_DynamicStrip_26FactP":
        p_init = ks.split("=", 1)[1]
        rule = parts[1]
        c_nm = parts[2].split("=", 1)[1]
        re_ct = enc_dynamic_strip_py(apply_route_py(pt, rt), p_init, strips_map[c_nm], rule)
    elif fam == "PartA2_Trans_StateRotated_26FactP":
        p_init = ks.split("=", 1)[1]
        kind = parts[1]
        c_spec = parts[2].split("=", 1)[1]
        if "_sh" in c_spec:
            c_nm, sh_s = c_spec.rsplit("_sh", 1)
            sh = int(sh_s)
        else:
            c_nm, sh = c_spec, 0
        c_init = strips_map[c_nm]
        dir_s = 1 if parts[3].split("=", 1)[1] == "+" else -1
        off = int(parts[4].split("=", 1)[1])
        tr = apply_route_py(pt, rt)
        out_c = []
        for ch in tr:
            idx = p_init.index(ch)
            c_ch = c_init[(idx + sh) % 26]
            out_c.append(c_ch)
            if kind == "rot_pos":
                delta = idx + off
            elif kind == "rot_ct_STD":
                delta = (ord(c_ch) - 65) + off
            else:
                delta = KRYPTOS_ALPHABET.index(c_ch) + off
            sh = (sh + dir_s * delta) % 26
        re_ct = "".join(out_c)
    elif fam in ("PartB_Phillips8_SubTrans", "PartB_Phillips8_TransSub"):
        ord_tag = parts[1]
        st_nm, g_nm, p_nm, d_nm = parts[2], parts[3], parts[4], parts[5]
        b = int(parts[6].split("=", 1)[1])
        alpha = strips_map[st_nm]
        rows, cols = {"2x13": (2, 13), "13x2": (13, 2), "6x6": (6, 6), "5x5plusJ": (5, 5)}[g_nm]
        base = [None] * 36
        if g_nm in ("2x13", "13x2", "6x6"):
            for i in range(26):
                base[i] = alpha[i]
        else:
            k = 0
            for ch in alpha:
                if ch != "J":
                    base[k] = ch
                    k += 1
        def prog8(sz: int) -> list[list[int]]:
            cur = list(range(sz))
            res = [cur[:]]
            for q in range(1, 8):
                if sz >= 2:
                    s0 = (q - 1) % (sz - 1)
                    cur[s0], cur[s0 + 1] = cur[s0 + 1], cur[s0]
                res.append(cur[:])
            return res
        sh_r = p_nm in ("R", "RC")
        sh_c = p_nm in ("C", "RC")
        r_ords = prog8(rows) if sh_r else [list(range(rows))] * 8
        c_ords = prog8(cols) if sh_c else [list(range(cols))] * 8
        dr = 1 if d_nm == "+1+1" else -1
        tbls = []
        for q in range(8):
            mp = {ch: ch for ch in STD_ALPHABET}
            sq = [base[r_ords[q][r] * cols + c_ords[q][c]] for r in range(rows) for c in range(cols)]
            for r in range(rows):
                for c in range(cols):
                    ch = sq[r * cols + c]
                    if ch is None:
                        continue
                    nr, nc = (r + dr) % rows, (c + dr) % cols
                    while sq[nr * cols + nc] is None:
                        nr, nc = (nr + dr) % rows, (nc + dr) % cols
                    mp[ch] = sq[nr * cols + nc]
            tbls.append(mp)
        if ord_tag == "SubTrans":
            mid = "".join(tbls[(i // b) % 8][ch] for i, ch in enumerate(pt))
            re_ct = apply_route_py(mid, rt)
        else:
            tr = apply_route_py(pt, rt)
            re_ct = "".join(tbls[(i // b) % 8][ch] for i, ch in enumerate(tr))
    elif fam == "PartC_Trans_Wheatstone_27FactOuter":
        kv = dict(seg.split("=", 1) for seg in ks.split(";"))
        outer27 = kv["outer27"]
        pt27 = kv["pt27"]
        in_nm = parts[2].split("=", 1)[1]
        mode = parts[3]
        inner26 = strips_map[in_nm]
        tr27 = apply_route_py(pt27, rt)
        # Verify forward Wheatstone stepping from step 0 (`cur_p = 0`, `cur_c = inner26.index(ct_expected[0])`):
        # For `cw_26`: choose `(p0=26, c0=(c_first - 1)%26)` if `tr27[0] == outer27[0]` (`d_0 = 1 -> cur_p_0 = 0`, `cur_c_0 = c_first`)!
        assert tr27[0] == outer27[0], "Normalized step-0 outer origin mismatch"
        c_first = inner26.index(ct_expected[0])
        cur_p = 0
        cur_c = c_first
        out_c = [inner26[cur_c]]
        for ch in tr27[1:]:
            tgt_p = outer27.index(ch)
            if mode == "cw_26":
                d = (tgt_p - cur_p) % 27
                if d == 0:
                    d = 27
                assert d <= 26, "Invalid cw_26 adjacent repeat in witness"
                cur_p = tgt_p
                cur_c = (cur_c + d) % 26
            elif mode == "ccw_26":
                d = (cur_p - tgt_p) % 27
                if d == 0:
                    d = 27
                assert d <= 26, "Invalid ccw_26 adjacent repeat in witness"
                cur_p = tgt_p
                cur_c = (cur_c - d) % 26
            else:
                d = (tgt_p - cur_p) % 27
                assert d <= 25, "Invalid cw_0 26-step jump in witness"
                cur_p = tgt_p
                cur_c = (cur_c + d) % 26
            out_c.append(inner26[cur_c])
        re_ct = "".join(out_c)
    else:
        raise ValueError(f"Unknown witness family: {fam}")

    assert re_ct == ct_expected, f"97-char re-encryption mismatch for {fam} ({desc})"


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("dynamic_phillips_solver.exe" if os.name == "nt" else "dynamic_phillips_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H302: Self-Updating Paper Strips (Chaocipher/MTF/State-Rot), ACA Phillips-8 & Wheatstone x 105,982 Routes ===")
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

        positives = build_positive_controls(windows, strips, routes_list)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        j_lines = [f"K4\t{K4_CIPHERTEXT}"]
        for pos in positives:
            j_lines.append(f"{pos['id']}\t{pos['ct']}")
        for sh in shuffles:
            j_lines.append(f"{sh['id']}\t{sh['ct']}")
        jobs_tsv.write_text("\n".join(j_lines) + "\n", encoding="utf-8")

        print(f"[1/2] Built 64 strips, 1,024 ACA Phillips-8 progressions, {len(positives)} positive controls, and {len(routes_list):,} routes")
        print("[2/2] Compiling & running Rust exact Chaocipher / MTF / Phillips-8 / Wheatstone engine...")
        exe_path = compile_rust_solver(work_dir)
        raw_out = work_dir / "raw_out.json"
        cmd = [
            str(exe_path),
            "--routes", str(routes_bin),
            "--route_names", str(r_names_path),
            "--strips", str(strips_tsv),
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

        strips_map = dict(strips)
        routes_map = dict(routes_list)
        for wk in ("best_a", "best_b", "best_c"):
            if k4_res[wk] is not None:
                verify_witness_97_py(k4_res[wk], K4_CIPHERTEXT, strips_map, routes_map)

        pos_reports = []
        for pos in positives:
            jr = jmap[pos["id"]]
            kd = pos["kind"]
            if kd == "A1_chao":
                detected = jr["a1_chaocipher_26fact_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "A1_mtf":
                detected = jr["a1_mtf_swap_8rules_26fact_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "A2":
                detected = jr["a2_state_rot_26fact_hits"] > 0
                best_w = jr["best_a"]
            elif kd == "A3":
                detected = jr["a3_mtfp_mtbp_sub_trans_hits"] > 0
                best_w = None
            elif kd == "B_hold":
                detected = jr["b_phillips_1024_hits"] > 0 and jr["b_phillips_holdout_best_ene"] >= 10
                best_w = jr["best_b"]
            elif kd == "B":
                detected = jr["b_phillips_1024_hits"] > 0
                best_w = jr["best_b"]
            else:
                detected = jr["c_wheatstone_27fact_hits"] > 0
                best_w = jr["best_c"]

            assert detected, f"Positive control {pos['id']} NOT detected! jr={jr}"
            if best_w is not None:
                verify_witness_97_py(best_w, pos["ct"], strips_map, routes_map)
            exact_97 = best_w is not None and best_w["pt"] == pos["pt"]
            pos_reports.append({
                "id": pos["id"],
                "kind": kd,
                "detected": detected,
                "exact_97_recovered": exact_97,
                "holdout_ene_hits": jr["b_phillips_holdout_best_ene"] if kd == "B_hold" else None,
                "best_witness": best_w,
            })

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H302",
            "title": "Exact Verification of Self-Updating Paper Strips (Chaocipher/MTF/State-Rot), ACA Phillips-8 & Wheatstone 27:26 x 105,982 Routes",
            "elapsed_sec": round(elapsed, 3),
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "n_routes": raw["n_routes"],
            "n_phillips_progressions": raw["n_phillips_progressions"],
            "k4": k4_res,
            "positive_controls": pos_reports,
            "negative_shuffles": {
                "count": len(shuffles),
                "a1_chaocipher_26fact_hits": [s["a1_chaocipher_26fact_hits"] for s in sh_res],
                "a1_mtf_swap_8rules_26fact_hits": [s["a1_mtf_swap_8rules_26fact_hits"] for s in sh_res],
                "a2_state_rot_26fact_hits": [s["a2_state_rot_26fact_hits"] for s in sh_res],
                "a3_mtfp_mtbp_sub_trans_hits": [s["a3_mtfp_mtbp_sub_trans_hits"] for s in sh_res],
                "b_phillips_1024_hits": [s["b_phillips_1024_hits"] for s in sh_res],
                "b_phillips_holdout_best_ene": [s["b_phillips_holdout_best_ene"] for s in sh_res],
                "c_wheatstone_27fact_hits": [s["c_wheatstone_27fact_hits"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H302 K4 Summary ===")
        print(
            f"  Part A1 (Trans -> Dynamic 26! P_init): Chaocipher={k4_res['a1_chaocipher_26fact_hits']}, "
            f"MTF/MTB/Swap(8 rules)={k4_res['a1_mtf_swap_8rules_26fact_hits']}"
        )
        print(f"  Part A2 (Trans -> State-Rot 26! P_init): hits={k4_res['a2_state_rot_26fact_hits']}")
        print(f"  Part A3 (mtf_p/mtb_p -> Trans All (26!)^2 & 26^73 PTs): surviving_routes={k4_res['a3_mtfp_mtbp_sub_trans_hits']} vs shuffles {[s['a3_mtfp_mtbp_sub_trans_hits'] for s in sh_res]}")
        print(
            f"  Part B  (ACA Phillips-8 1,024 progs x b=3..12 x Both Orders): hits={k4_res['b_phillips_1024_hits']} | "
            f"Holdout ENE={k4_res['b_phillips_holdout_best_ene']}/13"
        )
        print(f"  Part C  (Trans -> Wheatstone 27:26 All 27! Outer Dials): hits={k4_res['c_wheatstone_27fact_hits']}")
        print(f"  Positive controls detected: {sum(1 for r in pos_reports if r['detected'])}/{len(pos_reports)}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "dynamic_phillips_solver.exe", "dynamic_phillips_solver", "dynamic_phillips_solver.pdb",
            "raw_out.json", "jobs.tsv", "strips_64.tsv", "route_names.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
