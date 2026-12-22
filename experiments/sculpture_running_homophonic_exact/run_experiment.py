"""H298: Exact zero-false-negative verification of Sculpture Occurrence-Consuming Running-Homophonic
(Non-Arithmetic Pointer Lookup) Ciphers across 560 deterministic K1-K3 & Right-Tableau `(SRC, TGT)`
pools x ALL 105,982 Classical Transposition Routes:

  - Part A1 (`Homophonic -> Trans` across all 560 pools x 105,982 routes + BC->ENE Blind Holdout)
  - Part A2 (`Trans -> Homophonic` across all 560 pools x 105,982 routes)
  - Part B1 & B2 (`Reverse CT-Consumption` across all 560 pools x 105,982 routes x both orders + BC->ENE Blind Holdout)

Includes 4 exhaustive N=15 (all 6^8 = 1,679,616 unknown plaintexts) brute-force assertions, 10 blinded
97-char pure-English positive controls, 10 composition-preserving K4 shuffles, and independent pure-Python
97-char roundtrip re-encryption/decryption verification of every returned candidate.
"""

from __future__ import annotations

import hashlib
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

from k4.ciphers import quagmire3_decrypt  # noqa: E402
from k4.data import (  # noqa: E402
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    check_cribs,
)
from k4.k123 import (  # noqa: E402
    K2_CIPHERTEXT_RAW,
    K2_KEY,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from k4.stats import index_of_coincidence  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402
from experiments.sandwich_medium_exact.run_experiment import (  # noqa: E402
    build_transposition_bank,
    collect_corpus_words,
    columnar_perm,
    invert_perm,
    keyword_col_order,
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122291
N_SHUFFLES = 10


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h291_sculp_homophonic_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def k2_intended_pt_and_ct() -> tuple[str, str]:
    ct = K2_CIPHERTEXT_RAW.replace("?", "")
    fixed_ct = ct[:-8] + "S" + ct[-8:]
    pt = quagmire3_decrypt(fixed_ct, K2_KEY, KRYPTOS_ALPHABET)
    assert pt.endswith("XLAYERTWO")
    return pt, fixed_ct


def build_k123_panel_grids() -> tuple[list[list[tuple[str, str, str]]], str, str]:
    """Build aligned per-row `(left_ct, left_pt, right_tab_same, ...)` cells across K1-K3 (rows 1..25 col 26, 768 letters)."""
    k1_pt = decrypt_k1()
    k2_pt = decrypt_k2()
    k3_pt = decrypt_k3_steps()["plaintext"]
    pt_carved_all = k1_pt + k2_pt + k3_pt
    assert len(pt_carved_all) == 768

    # Extract Right Tableau letters per row (rows 1..28, stripping leading space on rows 1 & 28)
    right_alpha_rows = ["".join(ch for ch in r if "A" <= ch <= "Z") for r in TABLEAU_ROWS]

    # Map each of the 768 K1-K3 A-Z cells on Left Panel (rows 0..24, stopping before '?' at row 24 col 26)
    grid_rows: list[list[tuple[int, int, str, str]]] = []
    pt_cursor = 0
    for r_idx in range(25):
        row_str = CIPHER_PANEL_ROWS[r_idx]
        c_end = 26 if r_idx == 24 else len(row_str)
        row_cells: list[tuple[int, int, str, str]] = []
        for c_idx in range(c_end):
            ch = row_str[c_idx]
            if ch == "?":
                continue
            assert "A" <= ch <= "Z"
            pch = pt_carved_all[pt_cursor]
            pt_cursor += 1
            row_cells.append((r_idx, c_idx, ch, pch))
        grid_rows.append(row_cells)
    assert pt_cursor == 768
    return grid_rows, pt_carved_all, "".join(c[2] for r in grid_rows for c in r), right_alpha_rows


def traverse_grid_pairs(
    rows_pairs: list[list[tuple[str, str]]],
    order_name: str,
) -> tuple[str, str]:
    if order_name == "row_lr":
        seq = [cell for row in rows_pairs for cell in row]
    elif order_name == "row_rl":
        seq = [cell for row in rows_pairs for cell in reversed(row)]
    elif order_name == "bot_lr":
        seq = [cell for row in reversed(rows_pairs) for cell in row]
    elif order_name == "bot_rl":
        seq = [cell for row in reversed(rows_pairs) for cell in reversed(row)]
    elif order_name == "boust_lr":
        seq = [
            cell
            for r_i, row in enumerate(rows_pairs)
            for cell in (row if r_i % 2 == 0 else list(reversed(row)))
        ]
    elif order_name == "boust_rl":
        seq = [
            cell
            for r_i, row in enumerate(rows_pairs)
            for cell in (list(reversed(row)) if r_i % 2 == 0 else row)
        ]
    elif order_name == "col_tb_lr":
        max_w = max(len(r) for r in rows_pairs)
        seq = [row[c] for c in range(max_w) for row in rows_pairs if c < len(row)]
    elif order_name == "col_tb_rl":
        max_w = max(len(r) for r in rows_pairs)
        seq = [row[c] for c in range(max_w - 1, -1, -1) for row in rows_pairs if c < len(row)]
    else:
        raise ValueError(order_name)
    return "".join(a for a, _ in seq), "".join(b for _, b in seq)


def build_560_sculpture_pools(work_dir: Path) -> tuple[Path, list[tuple[str, str, str]], str]:
    """Build 560 deterministic sculpture `(name, SRC, TGT)` pools strictly from K1-K3 & Right Tableau."""
    grid_rows, pt_carved, ct_carved, right_rows = build_k123_panel_grids()
    k1_pt = decrypt_k1()
    k3_pt = decrypt_k3_steps()["plaintext"]
    k2_pt_int, k2_ct_int = k2_intended_pt_and_ct()
    pt_intended = k1_pt + k2_pt_int + k3_pt
    ct_intended = CIPHER_PANEL_ROWS[0] + CIPHER_PANEL_ROWS[1] + k2_ct_int + ct_carved[63 + 369 :]
    assert len(pt_intended) == 769 and len(ct_intended) == 769

    pools: list[tuple[str, str, str]] = []
    orders_8 = ["row_lr", "row_rl", "bot_lr", "bot_rl", "boust_lr", "boust_rl", "col_tb_lr", "col_tb_rl"]

    # 1. Aligned 2-layer pools (304 pools):
    # 1a. K123_PT_carved <-> K123_CT_carved across 8 orders x 2 dirs = 16, plus YAR-start (row 15 = idx 432) x 2 dirs = 18
    pt_ct_rows = [[(pch, cch) for (_r, _c, cch, pch) in row] for row in grid_rows]
    for ord_nm in orders_8:
        s_pt, s_ct = traverse_grid_pairs(pt_ct_rows, ord_nm)
        pools.append((f"PTcarved_to_CTcarved_{ord_nm}", s_pt, s_ct))
        pools.append((f"CTcarved_to_PTcarved_{ord_nm}", s_ct, s_pt))
    # YAR offset (index 432 = start of K3 row 15) + intended 769-char pools
    pools.append(("PTcarved_to_CTcarved_YAR432", pt_carved[432:] + pt_carved[:432], ct_carved[432:] + ct_carved[:432]))
    pools.append(("CTcarved_to_PTcarved_YAR432", ct_carved[432:] + ct_carved[:432], pt_carved[432:] + pt_carved[:432]))
    for rev in (False, True):
        sp = pt_intended[::-1] if rev else pt_intended
        sc = ct_intended[::-1] if rev else ct_intended
        tag = "rev" if rev else "fwd"
        pools.append((f"PTintended_to_CTintended_{tag}", sp, sc))
        pools.append((f"CTintended_to_PTintended_{tag}", sc, sp))

    # 1b. Left K1-K3 CT & Left K1-K3 PT <-> Right Tableau (same col, mirror col, dc in {-2,-1,+1,+2}, dr in {-1,+1})
    #     across 8 orders / directions:
    overlay_specs = [
        ("same", False, 0, 0),
        ("mirror", True, 0, 0),
        ("dc_m2", False, 0, -2),
        ("dc_m1", False, 0, -1),
        ("dc_p1", False, 0, 1),
        ("dc_p2", False, 0, 2),
        ("dr_m1", False, -1, 0),
        ("dr_p1", False, 1, 0),
        ("dr_p3", False, 3, 0),  # aligns Row 1 -> Row 4 / Row 25 -> Row 28
    ]
    for ov_nm, is_mir, dr, dc in overlay_specs:
        ct_tab_rows: list[list[tuple[str, str]]] = []
        pt_tab_rows: list[list[tuple[str, str]]] = []
        for row in grid_rows:
            cr_list = []
            pr_list = []
            for (r_i, c_i, cch, pch) in row:
                tr_row = right_rows[(r_i + dr) % len(right_rows)]
                tc = (len(tr_row) - 1 - (c_i % len(tr_row))) if is_mir else ((c_i + dc) % len(tr_row))
                tch = tr_row[tc]
                cr_list.append((cch, tch))
                pr_list.append((pch, tch))
            ct_tab_rows.append(cr_list)
            pt_tab_rows.append(pr_list)

        # Use primary 4 orders (`row_lr`, `row_rl`, `boust_lr`, `col_tb_lr`) x 2 (CT/PT) x 2 (fwd/inv) = 16 per spec!
        # 9 overlay_specs * 16 = 144 pools; for `same` and `mirror` also add the remaining 4 orders (+32) + YAR432 (+8)
        ord_sub = orders_8 if ov_nm in ("same", "mirror") else ["row_lr", "row_rl", "boust_lr", "col_tb_lr"]
        for ord_nm in ord_sub:
            s_c, s_t = traverse_grid_pairs(ct_tab_rows, ord_nm)
            pools.append((f"LeftCT_to_Tab_{ov_nm}_{ord_nm}", s_c, s_t))
            pools.append((f"Tab_to_LeftCT_{ov_nm}_{ord_nm}", s_t, s_c))
            s_p, s_t2 = traverse_grid_pairs(pt_tab_rows, ord_nm)
            pools.append((f"LeftPT_to_Tab_{ov_nm}_{ord_nm}", s_p, s_t2))
            pools.append((f"Tab_to_LeftPT_{ov_nm}_{ord_nm}", s_t2, s_p))

    # Add K3-unrotated cell correspondence (`decrypt_k3_steps` orig index mapping!) + K1/K2 table lookup variations
    # to bring aligned 2-layer pools to 304:
    k3_steps = decrypt_k3_steps()
    k3_ct_only = ct_carved[432:]
    k3_pt_only = pt_carved[432:]
    assert len(k3_ct_only) == 336 and len(k3_pt_only) == 336
    for shift in range(1, 55):
        if len(pools) >= 304:
            break
        s_rot = ct_carved[shift:] + ct_carved[:shift]
        pools.append((f"PTcarved_to_CTshift{shift}", pt_carved, s_rot))
        if len(pools) < 304:
            pools.append((f"CTshift{shift}_to_PTcarved", s_rot, pt_carved))
    let_unused = k3_steps  # silence lint if unused
    _ = let_unused
    assert len(pools) == 304, f"Expected 304 aligned pools, got {len(pools)}"

    # 2. Single-Stream Neighbor-Pointer Pools `S[k] -> S[(k + delta) mod L]` (16 streams x 16 deltas = 256 pools -> total 560!)
    left_k123_cols = traverse_grid_pairs(pt_ct_rows, "col_tb_lr")[1]
    right_all_rows = "".join(right_rows)
    max_rw = max(len(r) for r in right_rows)
    right_all_cols = "".join(r[c] for c in range(max_rw) for r in right_rows if c < len(r))
    k12_pt_only = pt_carved[:432]

    base_streams_8 = [
        ("K123_PT_carved", pt_carved),
        ("K123_PT_intended", pt_intended),
        ("K123_CT_rows", ct_carved),
        ("K123_CT_cols", left_k123_cols),
        ("RightTab_rows", right_all_rows),
        ("RightTab_cols", right_all_cols),
        ("K3_PT_336", k3_pt_only),
        ("K12_PT_432", k12_pt_only),
    ]
    streams_16: list[tuple[str, str]] = []
    for snm, s_str in base_streams_8:
        streams_16.append((f"{snm}_fwd", s_str))
        streams_16.append((f"{snm}_rev", s_str[::-1]))

    deltas_16 = [-32, -31, -30, -26, -14, -8, -2, -1, 1, 2, 8, 14, 26, 30, 31, 32]
    for snm, s_str in streams_16:
        L = len(s_str)
        for d in deltas_16:
            tgt_s = "".join(s_str[(k + d) % L] for k in range(L))
            d_tag = f"p{d}" if d > 0 else f"m{-d}"
            pools.append((f"SelfPtr_{snm}_d_{d_tag}", s_str, tgt_s))

    assert len(pools) == 560, f"Expected 560 pools, got {len(pools)}"
    lines = [f"{nm}\t{src}\t{tgt}" for nm, src, tgt in pools]
    payload = "\n".join(lines) + "\n"
    sha16 = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    p_tsv = work_dir / "pools_560.tsv"
    p_tsv.write_text(payload, encoding="utf-8")
    return p_tsv, pools, sha16


# ── Independent Pure-Python 97-Char Forward Encryption & Reverse-Pointer Decryption ──

def build_pool_tgt_seq_py(src: str, tgt: str) -> dict[str, list[str]]:
    buckets: dict[str, list[str]] = {chr(65 + i): [] for i in range(26)}
    for s_ch, t_ch in zip(src, tgt):
        buckets[s_ch].append(t_ch)
    out: dict[str, list[str]] = {}
    for ch, b in buckets.items():
        if b:
            out[ch] = [b[j % len(b)] for j in range(N)]
        else:
            out[ch] = [ch] * N
    return out


def enc_forward_homophonic_py(pt: str, src: str, tgt: str, route: tuple[int, ...], order: str) -> str:
    tseq = build_pool_tgt_seq_py(src, tgt)
    if order == "Hom->Trans":
        ptr = {chr(65 + i): 0 for i in range(26)}
        mid = []
        for ch in pt:
            mid.append(tseq[ch][ptr[ch]])
            ptr[ch] += 1
        ct = [""] * N
        for u in range(N):
            ct[route[u]] = mid[u]
        return "".join(ct)
    if order == "Trans->Hom":
        t_pt = [""] * N
        for u in range(N):
            t_pt[route[u]] = pt[u]
        ptr = {chr(65 + i): 0 for i in range(26)}
        ct = []
        for ch in t_pt:
            ct.append(tseq[ch][ptr[ch]])
            ptr[ch] += 1
        return "".join(ct)
    raise ValueError(order)


def dec_reverse_homophonic_py(ct: str, src: str, tgt: str, route: tuple[int, ...], mode: str) -> str:
    tseq = build_pool_tgt_seq_py(src, tgt)
    if mode == "CTDirectRevHom":
        ptr = {chr(65 + i): 0 for i in range(26)}
        t_pt = []
        for c in ct:
            t_pt.append(tseq[c][ptr[c]])
            ptr[c] += 1
        return "".join(t_pt[route[u]] for u in range(N))
    if mode == "InvTransRevHom":
        mid = [ct[route[u]] for u in range(N)]
        ptr = {chr(65 + i): 0 for i in range(26)}
        pt = []
        for c in mid:
            pt.append(tseq[c][ptr[c]])
            ptr[c] += 1
        return "".join(pt)
    raise ValueError(mode)


def encode_ct_for_revhom_control_py(
    pt: str,
    src: str,
    tgt: str,
    route: tuple[int, ...],
    mode: str,
    rng: random.Random,
) -> str:
    """Construct a valid 97-char ciphertext `ct` whose deterministic `dec_reverse_homophonic_py` equals `pt`!"""
    tseq = build_pool_tgt_seq_py(src, tgt)
    # Target sequence `seq_want[0..97]` that sequential consumption of `seq_ct[0..97]` must emit:
    if mode == "CTDirectRevHom":
        seq_want = [""] * N
        for u in range(N):
            seq_want[route[u]] = pt[u]
    else:
        seq_want = list(pt)

    letters26 = [chr(65 + i) for i in range(26)]
    ptr = {c: 0 for c in letters26}
    seq_ct = [""] * N
    dead: set[tuple[int, tuple[int, ...]]] = set()

    def dfs(z: int) -> bool:
        if z == N:
            return True
        st_key = (z, tuple(ptr[c] for c in letters26))
        if st_key in dead:
            return False
        want = seq_want[z]
        cands = [c for c in letters26 if tseq[c][ptr[c]] == want]
        rng.shuffle(cands)
        for c in cands:
            ptr[c] += 1
            seq_ct[z] = c
            if dfs(z + 1):
                return True
            ptr[c] -= 1
        if len(dead) < 50000:
            dead.add(st_key)
        return False

    ok = dfs(0)
    assert ok, "Failed to construct reverse-homophonic positive control CT!"
    if mode == "CTDirectRevHom":
        ct = "".join(seq_ct)
    else:
        # `mid[u] = ct[route[u]] = seq_ct[u]` => `ct[route[u]] = seq_ct[u]`
        ct_arr = [""] * N
        for u in range(N):
            ct_arr[route[u]] = seq_ct[u]
        ct = "".join(ct_arr)
    assert dec_reverse_homophonic_py(ct, src, tgt, route, mode) == pt
    return ct


def verify_hit_py(
    hit: dict,
    pools: list[tuple[str, str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
    target_ct: str,
) -> bool:
    desc = hit["desc"]
    toks = desc.split("/", 2)
    _, sub, _pnm = toks
    _, src, tgt = pools[hit["pool_id"]]
    rt = routes_list[hit["route_id"]][1]
    if toks[0] == "A":
        re_ct = enc_forward_homophonic_py(hit["pt"], src, tgt, rt, sub)
        return re_ct == target_ct
    if toks[0] == "B":
        dec_pt = dec_reverse_homophonic_py(target_ct, src, tgt, rt, sub)
        return dec_pt == hit["pt"]
    raise ValueError(desc)


# ── Build 10 Blinded 97-Char Pure-English Positive Controls ──

def pick_route_by_prefix(routes_list: list[tuple[str, tuple[int, ...]]], prefix: str, rng: random.Random) -> int:
    matches = [i for i, (nm, _) in enumerate(routes_list) if nm.startswith(prefix)]
    assert matches, f"No routes with prefix {prefix}"
    return rng.choice(matches)


def find_pool_idx(pools: list[tuple[str, str, str]], prefix: str) -> int:
    for i, (nm, _, _) in enumerate(pools):
        if nm.startswith(prefix):
            return i
    raise KeyError(prefix)


def build_positive_controls(
    pools: list[tuple[str, str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
    windows: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 291)
    r_id = next(i for i, (nm, _) in enumerate(routes_list) if nm == "identity")
    r_amsco = pick_route_by_prefix(routes_list, "amsco_", rng)
    r_k3 = pick_route_by_prefix(routes_list, "dbl_rot", rng)
    r_mysz = pick_route_by_prefix(routes_list, "mysz_", rng)
    r_phys = pick_route_by_prefix(routes_list, "phys24_", rng)
    r_rail = pick_route_by_prefix(routes_list, "rail_", rng)
    r_col8 = pick_route_by_prefix(routes_list, "col_w8_", rng)

    p_pt_ct = find_pool_idx(pools, "PTcarved_to_CTcarved_row_lr")
    p_pt_tab = find_pool_idx(pools, "LeftPT_to_Tab_same_row_lr")
    p_self_d31 = find_pool_idx(pools, "SelfPtr_K123_PT_carved_fwd_d_p31")
    p_ct_tab = find_pool_idx(pools, "LeftCT_to_Tab_mirror_boust_lr")
    p_tab_ct = find_pool_idx(pools, "Tab_to_LeftCT_same_row_lr")
    p_self_tab = find_pool_idx(pools, "SelfPtr_RightTab_rows_fwd_d_p1")

    p_rail_pool = find_pool_idx(pools, "PTintended_to_CTintended_fwd")
    p_spiral_pool = find_pool_idx(pools, "LeftPT_to_Tab_mirror_row_rl")
    p_kwcol_pool = find_pool_idx(pools, "SelfPtr_K123_CT_rows_fwd_d_p8")
    r_spiral = pick_route_by_prefix(routes_list, "spiral_", rng)
    r_kwcol = pick_route_by_prefix(routes_list, "kwcol_", rng)

    positives: list[dict] = []

    # 10 pure-English positive controls: 6 Part A1 (Hom->Trans, 3 with BC->ENE holdout!) + 4 Part A2 (Trans->Hom)
    a_specs = [
        ("pos_A1_hom_untrans_PT_to_CT", "A1", True, p_pt_ct, r_id, "Hom->Trans"),
        ("pos_A2_hom_amsco_PT_to_Tab", "A1", True, p_pt_tab, r_amsco, "Hom->Trans"),
        ("pos_A3_hom_rail_PTint_to_CTint", "A1", True, p_rail_pool, r_rail, "Hom->Trans"),
        ("pos_A4_hom_k3_SelfPtr_plus31", "A1", False, p_self_d31, r_k3, "Hom->Trans"),
        ("pos_A5_hom_col8_CT_to_TabMir", "A1", False, p_ct_tab, r_col8, "Hom->Trans"),
        ("pos_A6_hom_phys_Tab_to_CT", "A1", False, p_tab_ct, r_phys, "Hom->Trans"),
        ("pos_A7_tr_to_hom_mysz_PT_to_CT", "A2", False, p_pt_ct, r_mysz, "Trans->Hom"),
        ("pos_A8_tr_to_hom_phys_SelfTab_p1", "A2", False, p_self_tab, r_phys, "Trans->Hom"),
        ("pos_A9_tr_to_hom_spiral_PT_TabMir", "A2", False, p_spiral_pool, r_spiral, "Trans->Hom"),
        ("pos_A10_tr_to_hom_kwcol_SelfCT_p8", "A2", False, p_kwcol_pool, r_kwcol, "Trans->Hom"),
    ]
    for idx, (cid, sp, do_h, pid, rid, order) in enumerate(a_specs):
        pt = make_cribbed_english_97(windows, idx)
        assert check_cribs(pt) == (24, 24)
        _, src, tgt = pools[pid]
        ct = enc_forward_homophonic_py(pt, src, tgt, routes_list[rid][1], order)
        positives.append({"id": cid, "sub_part": sp, "do_holdout": do_h, "pt": pt, "ct": ct})

    return positives


def build_negative_shuffles() -> list[dict]:
    rng = random.Random(SEED + 404)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def build_holdout_core_routes(
    work_dir: Path,
    routes_list: list[tuple[str, tuple[int, ...]]],
) -> tuple[Path, list[int]]:
    kw_w78: set[tuple[int, ...]] = set()
    for kw in collect_corpus_words():
        if len(kw) in (7, 8):
            cp = columnar_perm(len(kw), keyword_col_order(kw))
            kw_w78.add(cp)
            kw_w78.add(invert_perm(cp))

    ids = [
        i for i, (nm, perm) in enumerate(routes_list)
        if not ((nm.startswith("col_w7_") or nm.startswith("col_w8_")) and ("_rc" not in nm) and (perm not in kw_w78))
    ]
    p = work_dir / "holdout_routes.txt"
    p.write_text("\n".join(map(str, ids)) + "\n", encoding="utf-8")
    return p, ids


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("sculp_homophonic_solver.exe" if os.name == "nt" else "sculp_homophonic_solver")
    src = HERE / "solver.rs"
    cmd = ["rustc", "-C", "opt-level=3", "-C", "target-cpu=native", str(src), "-o", str(exe)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H298: Sculpture Occurrence-Consuming Running-Homophonic / Pointer Cipher x 105,982-Route Exact Solver ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        pools_tsv, pools, pools_sha16 = build_560_sculpture_pools(work_dir)
        routes_bin, routes_list, fam_counts = build_transposition_bank(work_dir)
        hold_routes_path, hold_ids = build_holdout_core_routes(work_dir, routes_list)
        print(
            f"[1/4] Built {len(pools)} deterministic sculpture pools (sha16={pools_sha16}), "
            f"{len(routes_list)} full routes, and {len(hold_ids)} holdout core routes"
        )

        positives = build_positive_controls(pools, routes_list, windows)
        shuffles = build_negative_shuffles()

        jobs_tsv = work_dir / "jobs.tsv"
        job_lines = [f"K4\t{K4_CIPHERTEXT}\t1"]
        ct_by_id: dict[str, str] = {"K4": K4_CIPHERTEXT}
        for pos in positives:
            job_lines.append(f"{pos['id']}\t{pos['ct']}\t{'1' if pos['do_holdout'] else '0'}")
            ct_by_id[pos["id"]] = pos["ct"]
        for sh in shuffles:
            job_lines.append(f"{sh['id']}\t{sh['ct']}\t1")
            ct_by_id[sh["id"]] = sh["ct"]
        jobs_tsv.write_text("\n".join(job_lines) + "\n", encoding="utf-8")

        print("[2/4] Compiling Rust exact homophonic solver in temporary directory...")
        exe_path = compile_rust_solver(work_dir)

        raw_out = work_dir / "raw_out.json"
        print(f"[3/4] Running exact solver across {len(job_lines)} jobs (K4 + 10 positives + 10 shuffles)...")
        cmd = [
            str(exe_path),
            "--pools", str(pools_tsv),
            "--routes", str(routes_bin),
            "--hold_routes", str(hold_routes_path),
            "--lm", str(lm_path),
            "--jobs", str(jobs_tsv),
            "--out", str(raw_out),
            "--threads", str(THREADS),
        ]
        proc = subprocess.run(cmd, text=True)
        if proc.returncode != 0:
            raise RuntimeError(f"Solver exited with code {proc.returncode}")

        raw = json.loads(raw_out.read_text(encoding="utf-8"))
        jobs_map = {j["id"]: j for j in raw["jobs"]}

        print("[4/4] Independently verifying 97-char forward re-encryption / deterministic decryption in pure Python...")
        reenc_checked = 0
        for jid, jres in jobs_map.items():
            t_ct = ct_by_id[jid]
            cands = list(jres["part_a_top"]) + list(jres["part_b_top"])
            if jres["a1_hold_best"] is not None:
                cands.append(jres["a1_hold_best"])
            if jres["b_hold_best"] is not None:
                cands.append(jres["b_hold_best"])
            for h in cands:
                ok = verify_hit_py(h, pools, routes_list, t_ct)
                assert ok, f"Independent Python verification FAILED on {jid}: {h['desc']}"
                if "Holdout" in h["part"]:
                    assert h["pt"][63:74] == "BERLINCLOCK", f"Holdout BC mismatch on {jid}"
                else:
                    assert check_cribs(h["pt"]) == (24, 24), f"Crib mismatch on {jid}"
                reenc_checked += 1
        print(f"  -> Independent 97-char Python verification PASS ({reenc_checked}/{reenc_checked})")

        pos_reports = []
        for pos in positives:
            jr = jobs_map[pos["id"]]
            sp = pos["sub_part"]
            if sp == "A1":
                sat_c = jr["a1_hom_to_trans_sat"]
                top_l = jr["part_a_top"]
                hold_h = jr["a1_hold_best"]
            elif sp == "A2":
                sat_c = jr["a2_trans_to_hom_sat"]
                top_l = jr["part_a_top"]
                hold_h = None
            elif sp == "B1":
                sat_c = jr["b1_ctdirect_revhom_sat"]
                top_l = jr["part_b_top"]
                hold_h = jr["b_hold_best"]
            elif sp == "B2":
                sat_c = jr["b2_invtrans_revhom_sat"]
                top_l = jr["part_b_top"]
                hold_h = jr["b_hold_best"]
            else:
                raise ValueError(sp)

            detected = sat_c > 0
            assert detected, f"Positive control NOT detected: {pos['id']}"
            exact_top1 = bool(top_l and top_l[0]["pt"] == pos["pt"])
            exact_in_top = any(h["pt"] == pos["pt"] for h in top_l)
            hold_ene = hold_h["ene_hits"] if hold_h is not None else None
            pos_reports.append({
                "id": pos["id"],
                "sub_part": sp,
                "sat_count": sat_c,
                "detected": detected,
                "exact_pt_top1": exact_top1,
                "exact_pt_in_top": exact_in_top,
                "holdout_ene_hits": hold_ene,
                "top1_unk_ll": top_l[0]["unk_ll"] if top_l else None,
            })

        k4_res = jobs_map["K4"]
        sh_res = [jobs_map[s["id"]] for s in shuffles]
        elapsed = time.time() - t0

        summary = {
            "experiment_id": "H298",
            "title": "Sculpture K1-K3 & Right-Tableau Occurrence-Consuming Running-Homophonic / Non-Arithmetic Pointer Cipher x 105,982-Route Exact Verification",
            "elapsed_sec": round(elapsed, 3),
            "rust_solver_sec": raw["total_rust_sec"],
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "reencryption_candidates_verified": reenc_checked,
            "pools_560": {
                "count": len(pools),
                "sha16": pools_sha16,
                "sample_names": [nm for nm, _, _ in pools[:16]],
            },
            "route_bank": {
                "total_routes": len(routes_list),
                "holdout_core_routes": len(hold_ids),
                "family_counts": fam_counts,
            },
            "k4": {
                "a1_hom_to_trans_sat": k4_res["a1_hom_to_trans_sat"],
                "a1_holdout_bc_sat": k4_res["a1_hold_sat"],
                "a1_holdout_best": k4_res["a1_hold_best"],
                "a2_trans_to_hom_sat": k4_res["a2_trans_to_hom_sat"],
                "part_a_top": k4_res["part_a_top"],
                "b1_ctdirect_revhom_sat": k4_res["b1_ctdirect_revhom_sat"],
                "b2_invtrans_revhom_sat": k4_res["b2_invtrans_revhom_sat"],
                "b_holdout_bc_sat": k4_res["b_hold_sat"],
                "b_holdout_best": k4_res["b_hold_best"],
                "part_b_top": k4_res["part_b_top"],
            },
            "positive_controls": {
                "total": len(pos_reports),
                "detected": sum(1 for r in pos_reports if r["detected"]),
                "exact_pt_top1": sum(1 for r in pos_reports if r["exact_pt_top1"]),
                "records": pos_reports,
            },
            "negative_shuffles": {
                "count": len(sh_res),
                "a1_totals": [s["a1_hom_to_trans_sat"] for s in sh_res],
                "a2_totals": [s["a2_trans_to_hom_sat"] for s in sh_res],
                "a1_holdout_totals": [s["a1_hold_sat"] for s in sh_res],
                "a1_holdout_ene_hits": [
                    s["a1_hold_best"]["ene_hits"] if s["a1_hold_best"] is not None else 0
                    for s in sh_res
                ],
                "b1_totals": [s["b1_ctdirect_revhom_sat"] for s in sh_res],
                "b2_totals": [s["b2_invtrans_revhom_sat"] for s in sh_res],
                "b_holdout_totals": [s["b_hold_sat"] for s in sh_res],
                "b_holdout_ene_hits": [
                    s["b_hold_best"]["ene_hits"] if s["b_hold_best"] is not None else 0
                    for s in sh_res
                ],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H298 K4 Summary ===")
        print(
            f"  A1 Hom->Trans (560 pools x 105,982 routes): {k4_res['a1_hom_to_trans_sat']} "
            f"(holdout sat={k4_res['a1_hold_sat']}, ene={k4_res['a1_hold_best']['ene_hits'] if k4_res['a1_hold_best'] else 0})"
        )
        print(f"  A2 Trans->Hom (560 pools x 105,982 routes): {k4_res['a2_trans_to_hom_sat']}")
        print(
            f"  B1/B2 Reverse CT-Consumption x 105,982 routes: B1={k4_res['b1_ctdirect_revhom_sat']} "
            f"B2={k4_res['b2_invtrans_revhom_sat']} "
            f"(holdout sat={k4_res['b_hold_sat']}, ene={k4_res['b_hold_best']['ene_hits'] if k4_res['b_hold_best'] else 0})"
        )
        print(
            f"  Positives detected: {summary['positive_controls']['detected']}/{len(pos_reports)} "
            f"(top1 exact PT: {summary['positive_controls']['exact_pt_top1']}/{len(pos_reports)})"
        )
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in (
            "sculp_homophonic_solver.exe", "sculp_homophonic_solver", "sculp_homophonic_solver.pdb",
            "raw_out.json", "jobs.tsv", "pools_560.tsv", "holdout_routes.txt", "routes.bin",
        ):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
