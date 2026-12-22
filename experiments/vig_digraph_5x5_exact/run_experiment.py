"""H296: Exact verification of Short-Period Outer Polyalphabetic Substitution (p = 2..7) x ALL 25!
Arbitrary 5x5 Playfair Boards & Four-Square Boards (closing H61, where p=2..4 used 3,000-step SA +
top-256 truncation and p=5..7 was 100% heuristic SA), PLUS Documented Keyworded 5x5 Digraph Ciphers
(Playfair, Two-Square Horiz/Vert, Four-Square STD/KRY) x 105,982-Route Classical Transposition Bank:

  - Part A1: Inner 5x5 Playfair (ALL 25! = 1.551e25 arbitrary boards, solved via anchor-(0,0)
             symmetry-broken 5x5 Rook's-graph + unit-propagation CSP) -> Outer PolySub
             {STD, KRYPTOS} x {Vig, Beau, Var} x offset in {0, 1}:
               * p = 2..7 across all 13 non-crib omitted letters {D,F,G,J,M,P,Q,U,V,W,X,Y,Z}
               * p = 2..5 across all 13 crib-letter omissions (= all 26 omitted letters A..Z)
  - Part A2: Inner 5x5 Four-Square (TL=BR in {STD, KRYPTOS}, ALL 25! x 25! arbitrary TR x BL boards)
             -> Outer PolySub p = 2..5 across all 13 non-crib omitted letters
  - Part B:  96 keyworded 5x5 Playfair boards (+ BC->ENE holdout) + 1,024 x 2 Two-Square (Horiz/Vert)
             + 1,024 x 2 Four-Square (STD/KRY) x 105,982-route bank ({Digraph->Trans, Trans->Digraph},
             offset in {0, 1}, J->I merge; 1.777B configurations/job via Exact Double Hash-Join)

Includes 12 runtime 3x3 Playfair (9! = 362,880 boards & N=17 Outer p=2 36.29M-state) brute-force
oracles, 12 blinded 97-char pure-English positive controls, 10 composition-preserving K4 shuffles,
and independent pure-Python 97-char forward re-encryption verification of every returned candidate.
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
    make_cribbed_english_97,
)
from experiments.keyed_alpha_stateful_and_affine_trans_exact.run_experiment import (  # noqa: E402
    DOCUMENTED_KEYWORDS,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122289
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

# Ordered priority list so the top-32 squares cover the primary Kryptos, Berlin, Weltzeituhr & Carter terms!
PRIORITY_SQUARE_KEYWORDS = [
    "STD", "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "WELTZEITUHR", "MENGENLEHREUHR", "ALEXANDERPLATZ", "SHADOW", "FORCES",
    "LUCID", "MEMORY", "VIRTUALLY", "INVISIBLE", "TUTANKHAMUN", "CARTER",
    "HOWARDCARTER", "SANBORN", "JIMSANBORN", "SCHEIDT", "EDSCHEIDT",
    "WEBSTER", "LANGLEY", "COMPASS", "LODESTONE", "MAGNETIC", "QUARTZ",
    "HIRSHHORN", "ANTIPODES", "CYRILLIC", "ENIGMA", "FLEISSNER", "URANIA",
    "GREENWICH", "EGYPT", "LUXOR", "THEBES", "PHARAOH", "UNDERGRUUND",
    "DESPARATLY", "IQLUSION", "DIGETAL", "INTERPRETATIU", "TISHISPOSITION",
    "SHADOWFORCES", "LUCIDMEMORY", "VIRTUALLYINVISIBLE", "TURNINGGRILLE",
    "CARDANO", "MERIDIAN", "EQUINOX", "SOLSTICE", "PETRIFIED", "GRANITE",
    "COPPER", "COURTYARD", "SCULPTURE", "FERNSEHTURM", "BRANDENBURG",
    "CHECKPOINT", "CHARLIE", "TEUFELSBERG", "POTSDAM", "BERLIN", "CLOCK",
    "NORTHEAST", "NORTHWEST", "SOUTHEAST", "SOUTHWEST", "MIDNIGHT", "HORIZON",
] + DOCUMENTED_KEYWORDS


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h289_digraph_exact_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def make_5x5_grid_str(keyword: str, base_alpha: str = STD_ALPHABET, omit: str = "J", merge_to: str = "I") -> str:
    seen: set[str] = set()
    out: list[str] = []
    for raw in keyword.upper() + base_alpha:
        if not ("A" <= raw <= "Z"):
            continue
        ch = merge_to if raw == omit else raw
        if ch == omit:
            continue
        if ch not in seen:
            seen.add(ch)
            out.append(ch)
    assert len(out) == 25, f"Expected 25 chars, got {len(out)}"
    return "".join(out)


def build_squares_96_catalog(work_dir: Path) -> tuple[Path, list[tuple[str, str]], str]:
    """Build 96 unique documented 5x5 squares (J omitted -> I)."""
    catalog: list[tuple[str, str]] = []
    seen_grids: set[str] = set()

    for kw in PRIORITY_SQUARE_KEYWORDS:
        if len(catalog) >= 96:
            break
        if kw == "STD":
            g = make_5x5_grid_str("", STD_ALPHABET)
            nm = "STD"
        else:
            g = make_5x5_grid_str(kw, STD_ALPHABET)
            nm = kw
        if g not in seen_grids:
            seen_grids.add(g)
            catalog.append((nm, g))

    # If still < 96 due to duplicate letter sets, add KRYPTOS-base mixed variants
    for kw in PRIORITY_SQUARE_KEYWORDS:
        if len(catalog) >= 96:
            break
        if kw in ("STD", "KRYPTOS"):
            continue
        g = make_5x5_grid_str(kw, KRYPTOS_ALPHABET)
        if g not in seen_grids:
            seen_grids.add(g)
            catalog.append((f"KRY_{kw}", g))

    assert len(catalog) == 96, f"Expected 96 unique 5x5 squares, got {len(catalog)}"
    lines = [f"{nm}\t{g}" for nm, g in catalog]
    payload = "\n".join(lines) + "\n"
    sha16 = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    tsv = work_dir / "squares_96.tsv"
    tsv.write_text(payload, encoding="utf-8")
    return tsv, catalog, sha16


# ── Independent Pure-Python Forward Encryption for Playfair, Two-Square, Four-Square & Outer PolySub ──

def prepare_playfair_clean_pt(pt: str, offset: int, omit: str, merge_to: str) -> str:
    """Merge `omit -> merge_to` across 97 chars and break any non-crib same-pair doubled digrams with X/Q."""
    crib_idx = set(range(21, 34)) | set(range(63, 74))
    arr = [merge_to if ch == omit else ch for ch in pt]
    pad_a = "X" if omit != "X" else "V"
    pad_b = "Q" if omit != "Q" else "Z"
    i = offset
    while i + 1 < N:
        if arr[i] == arr[i + 1]:
            assert not (i in crib_idx and (i + 1) in crib_idx), f"Doubled crib pair at {i}!"
            rep_pos = i + 1 if (i + 1) not in crib_idx else i
            arr[rep_pos] = pad_b if arr[i] == pad_a else pad_a
        i += 2
    out = "".join(arr)
    if omit not in set("EASTNORTHEASTBERLINCLOCK"):
        assert check_cribs(out) == (24, 24)
    return out


def playfair_enc_pair_py(grid: str, omit: str, merge_to: str, a: str, b: str) -> tuple[str, str]:
    ca = merge_to if a == omit else a
    cb = merge_to if b == omit else b
    ia = grid.index(ca)
    ib = grid.index(cb)
    if ia == ib:
        r, c = divmod(ia, 5)
        out = grid[r * 5 + (c + 1) % 5]
        return out, out
    r0, c0 = divmod(ia, 5)
    r1, c1 = divmod(ib, 5)
    if r0 == r1:
        return grid[r0 * 5 + (c0 + 1) % 5], grid[r1 * 5 + (c1 + 1) % 5]
    if c0 == c1:
        return grid[((r0 + 1) % 5) * 5 + c0], grid[((r1 + 1) % 5) * 5 + c1]
    return grid[r0 * 5 + c1], grid[r1 * 5 + c0]


def digraph_enc_97_py(
    pt: str,
    kind: str,
    grid1: str,
    grid2: str,
    offset: int,
    omit: str = "J",
    merge_to: str = "I",
    tl_grid: str | None = None,
) -> str:
    assert len(pt) == N
    out = [""] * N
    unpaired = 0 if offset == 1 else N - 1
    out[unpaired] = merge_to if pt[unpaired] == omit else pt[unpaired]

    i = offset
    while i + 1 < N:
        a = merge_to if pt[i] == omit else pt[i]
        b = merge_to if pt[i + 1] == omit else pt[i + 1]
        if kind == "Playfair":
            c0, c1 = playfair_enc_pair_py(grid1, omit, merge_to, a, b)
        elif kind == "TwoSqH":
            r0, col0 = divmod(grid1.index(a), 5)
            r1, col1 = divmod(grid2.index(b), 5)
            c0, c1 = grid2[r0 * 5 + col1], grid1[r1 * 5 + col0]
        elif kind == "TwoSqV":
            r0, col0 = divmod(grid1.index(a), 5)
            r1, col1 = divmod(grid2.index(b), 5)
            c0, c1 = grid1[r0 * 5 + col1], grid2[r1 * 5 + col0]
        elif kind in ("FourSqSTD", "FourSqKRY", "FourSqCustom"):
            assert tl_grid is not None
            r0, col0 = divmod(tl_grid.index(a), 5)
            r1, col1 = divmod(tl_grid.index(b), 5)
            c0, c1 = grid1[r0 * 5 + col1], grid2[r1 * 5 + col0]
        else:
            raise ValueError(kind)
        out[i] = c0
        out[i + 1] = c1
        i += 2
    assert "" not in out
    return "".join(out)


def enc_outer_poly_py(mid: str, alpha_name: str, mode: str, key: list[int]) -> str:
    alpha = ALPHAS[alpha_name]
    p = len(key)
    out = []
    for z, ch in enumerate(mid):
        mi = alpha.index(ch)
        kv = key[z % p]
        if mode == "Vig":
            ci = (mi + kv) % 26
        elif mode == "Beau":
            ci = (kv - mi) % 26
        elif mode == "Var":
            ci = (mi - kv) % 26
        else:
            raise ValueError(mode)
        out.append(alpha[ci])
    return "".join(out)


def encrypt_digraph_trans_py(
    pt: str,
    route: tuple[int, ...] | list[int],
    order: str,
    kind: str,
    grid1: str,
    grid2: str,
    offset: int,
    tl_grid: str | None = None,
) -> str:
    if order == "Digraph->Trans":
        mid = digraph_enc_97_py(pt, kind, grid1, grid2, offset, "J", "I", tl_grid)
        ct = [""] * N
        for u in range(N):
            ct[route[u]] = mid[u]
        return "".join(ct)
    if order == "Trans->Digraph":
        t_pt = [""] * N
        for u in range(N):
            t_pt[route[u]] = pt[u]
        return digraph_enc_97_py("".join(t_pt), kind, grid1, grid2, offset, "J", "I", tl_grid)
    raise ValueError(order)


def verify_hit_reencryption_py(
    hit: dict,
    routes_list: list[tuple[str, tuple[int, ...]]],
    target_ct: str,
) -> bool:
    desc = hit["desc"]
    parts = desc.split("/")
    if parts[0] == "A1_PF":
        # A1_PF/{alpha}/{mode}/p={p}/off={off}/omit={om}/merge={mt}
        _, alpha_name, mode, _p_s, _off_s, omit_s, merge_s = parts
        om = omit_s.split("=")[1]
        mt = merge_s.split("=")[1]
        mid = digraph_enc_97_py(hit["pt"], "Playfair", hit["board1"], "", hit["offset"], om, mt)
        re_ct = enc_outer_poly_py(mid, alpha_name, mode, hit["outer_key"])
        return re_ct == target_ct
    if parts[0] == "A2_FS":
        _, alpha_name, mode, _p_s, _off_s, omit_s, merge_s = parts
        om = omit_s.split("=")[1]
        mt = merge_s.split("=")[1]
        base_a = ALPHAS[alpha_name]
        tl_g = "".join(c for c in base_a if c != om)
        mid = digraph_enc_97_py(hit["pt"], "FourSqCustom", hit["board1"], hit["board2"], hit["offset"], om, mt, tl_g)
        re_ct = enc_outer_poly_py(mid, alpha_name, mode, hit["outer_key"])
        return re_ct == target_ct
    if parts[0] == "B":
        # B/{Playfair|TwoSqH|TwoSqV|FourSqSTD|FourSqKRY}/{Digraph->Trans|Trans->Digraph}/off={off}/s1={s1}/s2={s2}
        _, kind, order, _off_s, _s1_s, _s2_s = parts
        route = routes_list[hit["route_id"]][1]
        tl_g = None
        if kind == "FourSqSTD":
            tl_g = make_5x5_grid_str("", STD_ALPHABET)
        elif kind == "FourSqKRY":
            tl_g = make_5x5_grid_str("", KRYPTOS_ALPHABET)
        re_ct = encrypt_digraph_trans_py(
            hit["pt"], route, order, kind, hit["board1"], hit["board2"], hit["offset"], tl_g,
        )
        return re_ct == target_ct
    raise ValueError(f"Unexpected desc: {desc}")


# ── Build 12 Blinded 97-Char Pure-English Positive Controls ──

def pick_route_by_prefix(routes_list: list[tuple[str, tuple[int, ...]]], prefix: str, rng: random.Random) -> int:
    matches = [i for i, (nm, _) in enumerate(routes_list) if nm.startswith(prefix)]
    assert matches, f"No routes with prefix {prefix}"
    return rng.choice(matches)


def random_25_board(rng: random.Random, omit: str) -> str:
    letters = [c for c in STD_ALPHABET if c != omit]
    rng.shuffle(letters)
    return "".join(letters)


def build_positive_controls(
    squares_catalog: list[tuple[str, str]],
    routes_list: list[tuple[str, tuple[int, ...]]],
    windows: list[str],
) -> list[dict]:
    rng = random.Random(SEED + 610)
    sq_by_name = dict(squares_catalog)
    tl_std_j = make_5x5_grid_str("", STD_ALPHABET)
    tl_kry_j = make_5x5_grid_str("", KRYPTOS_ALPHABET)

    r_amsco = pick_route_by_prefix(routes_list, "amsco_", rng)
    r_k3 = pick_route_by_prefix(routes_list, "dbl_rot", rng)
    r_mysz = pick_route_by_prefix(routes_list, "mysz_", rng)
    r_phys = pick_route_by_prefix(routes_list, "phys24_", rng)
    r_rail = pick_route_by_prefix(routes_list, "rail_", rng)
    r_col8 = pick_route_by_prefix(routes_list, "col_w8_", rng)

    positives: list[dict] = []

    # 1. Part A1: 4 arbitrary random 25! Playfair boards -> Outer PolySub p = 4, 5, 6, 7
    a1_specs = [
        ("pos_A1_pf_std_vig_p4_off0_omitJ", 4, 0, "J", "I", "STD", "Vig", [5, 18, 11, 23]),
        ("pos_A2_pf_kry_beau_p5_off1_omitQ", 5, 1, "Q", "K", "KRYPTOS", "Beau", [14, 3, 21, 9, 17]),
        ("pos_A3_pf_std_var_p6_off0_omitZ", 6, 0, "Z", "S", "STD", "Var", [7, 19, 2, 24, 12, 8]),
        ("pos_A4_pf_kry_vig_p7_off1_omitJ", 7, 1, "J", "I", "KRYPTOS", "Vig", [11, 4, 20, 6, 15, 25, 9]),
    ]
    for idx, (cid, p, off, om, mt, al_n, mode, okey) in enumerate(a1_specs):
        raw_pt = make_cribbed_english_97(windows, idx)
        pt = prepare_playfair_clean_pt(raw_pt, off, om, mt)
        board = random_25_board(rng, om)
        mid = digraph_enc_97_py(pt, "Playfair", board, "", off, om, mt)
        ct = enc_outer_poly_py(mid, al_n, mode, okey)
        positives.append({
            "id": cid, "sub_part": "A1", "p": p, "offset": off, "omit": om,
            "alpha": al_n, "mode": mode, "do_holdout": False, "pt": pt, "ct": ct,
        })

    # 2. Part A2: 2 arbitrary random 25!x25! Four-Square boards -> Outer PolySub p = 4, 5
    a2_specs = [
        ("pos_A5_fs_std_beau_p4_off0_omitJ", 4, 0, "J", "I", "STD", "Beau", [9, 22, 4, 16]),
        ("pos_A6_fs_kry_var_p5_off1_omitX", 5, 1, "X", "Z", "KRYPTOS", "Var", [3, 18, 7, 25, 12]),
    ]
    for idx, (cid, p, off, om, mt, al_n, mode, okey) in enumerate(a2_specs):
        raw_pt = make_cribbed_english_97(windows, 4 + idx)
        pt = "".join(mt if c == om else c for c in raw_pt)
        assert check_cribs(pt) == (24, 24)
        tr_b = random_25_board(rng, om)
        bl_b = random_25_board(rng, om)
        tl_g = "".join(c for c in ALPHAS[al_n] if c != om)
        mid = digraph_enc_97_py(pt, "FourSqCustom", tr_b, bl_b, off, om, mt, tl_g)
        ct = enc_outer_poly_py(mid, al_n, mode, okey)
        positives.append({
            "id": cid, "sub_part": "A2", "p": p, "offset": off, "omit": om,
            "alpha": al_n, "mode": mode, "do_holdout": False, "pt": pt, "ct": ct,
        })

    # 3. Part B: 6 keyworded Playfair / Two-Square / Four-Square x 105,982-route bank controls
    b_specs = [
        ("pos_B1_pf_dt_off0_PALIMPSEST", "B1", True, r_amsco, "Digraph->Trans", "Playfair", 0, "PALIMPSEST", "PALIMPSEST"),
        ("pos_B2_pf_td_off1_WELTZEITUHR", "B1", True, r_k3, "Trans->Digraph", "Playfair", 1, "WELTZEITUHR", "WELTZEITUHR"),
        ("pos_B3_twosqH_dt_off0_KRYPTOS_BERLINCLOCK", "B2", False, r_mysz, "Digraph->Trans", "TwoSqH", 0, "KRYPTOS", "BERLINCLOCK"),
        ("pos_B4_twosqV_td_off1_ABSCISSA_SHADOW", "B2", False, r_phys, "Trans->Digraph", "TwoSqV", 1, "ABSCISSA", "SHADOW"),
        ("pos_B5_foursqSTD_dt_off1_SANBORN_SCHEIDT", "B3", False, r_rail, "Digraph->Trans", "FourSqSTD", 1, "SANBORN", "SCHEIDT"),
        ("pos_B6_foursqKRY_td_off0_CARTER_TUTANKHAMUN", "B3", False, r_col8, "Trans->Digraph", "FourSqKRY", 0, "CARTER", "TUTANKHAMUN"),
    ]
    for idx, (cid, sp, do_h, r_id, order, kind, off, s1_nm, s2_nm) in enumerate(b_specs):
        raw_pt = make_cribbed_english_97(windows, 6 + idx)
        if kind == "Playfair" and order == "Digraph->Trans":
            pt = prepare_playfair_clean_pt(raw_pt, off, "J", "I")
        elif kind == "Playfair" and order == "Trans->Digraph":
            # Ensure no doubled pair AFTER transposition t_pt[route[u]] = pt[u]!
            rt = routes_list[r_id][1]
            crib_idx = set(range(21, 34)) | set(range(63, 74))
            inv_rt = [0] * N
            for u, z in enumerate(rt):
                inv_rt[z] = u
            arr = ["I" if c == "J" else c for c in raw_pt]
            i = off
            while i + 1 < N:
                u0, u1 = inv_rt[i], inv_rt[i + 1]
                if arr[u0] == arr[u1]:
                    rep_u = u1 if u1 not in crib_idx else u0
                    assert rep_u not in crib_idx
                    arr[rep_u] = "Q" if arr[u0] == "X" else "X"
                i += 2
            pt = "".join(arr)
        else:
            pt = "".join("I" if c == "J" else c for c in raw_pt)
        assert check_cribs(pt) == (24, 24)
        tl_g = tl_std_j if kind == "FourSqSTD" else (tl_kry_j if kind == "FourSqKRY" else None)
        ct = encrypt_digraph_trans_py(
            pt, routes_list[r_id][1], order, kind, sq_by_name[s1_nm], sq_by_name[s2_nm], off, tl_g,
        )
        positives.append({
            "id": cid, "sub_part": sp, "p": 0, "offset": off, "omit": "J",
            "alpha": kind, "mode": order, "do_holdout": do_h, "pt": pt, "ct": ct,
        })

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


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("digraph_exact_solver.exe" if os.name == "nt" else "digraph_exact_solver")
    src = HERE / "solver.rs"
    cmd = [
        "rustc",
        "-C", "opt-level=3",
        "-C", "target-cpu=native",
        str(src),
        "-o", str(exe),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"rustc failed:\n{res.stderr}")
    return exe


def main() -> None:
    t0 = time.time()
    print("=== H296: Outer PolySub (p=2..7) x ALL 25! Playfair/FourSq & Keyword Digraph x 105,982-Route Exact Solver ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        sq_tsv, sq_catalog, sq_sha16 = build_squares_96_catalog(work_dir)
        routes_bin, routes_list, fam_counts = build_transposition_bank(work_dir)
        print(f"[1/4] Built 96 documented 5x5 squares (sha16={sq_sha16}) & {len(routes_list)} transposition routes")

        positives = build_positive_controls(sq_catalog, routes_list, windows)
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

        print("[2/4] Compiling Rust exact digraph solver in temporary directory...")
        exe_path = compile_rust_solver(work_dir)

        raw_out = work_dir / "raw_out.json"
        print(f"[3/4] Running exact solver across {len(job_lines)} jobs (K4 + 12 positives + 10 shuffles)...")
        cmd = [
            str(exe_path),
            "--squares", str(sq_tsv),
            "--routes", str(routes_bin),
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

        print("[4/4] Independently re-encrypting every returned candidate in pure Python...")
        reenc_checked = 0
        for jid, jres in jobs_map.items():
            t_ct = ct_by_id[jid]
            cands = list(jres["part_a_top"]) + list(jres["part_b_top"])
            if jres["b1_hold_best"] is not None:
                cands.append(jres["b1_hold_best"])
            for h in cands:
                ok = verify_hit_reencryption_py(h, routes_list, t_ct)
                assert ok, f"Independent Python re-encryption FAILED on {jid}: {h['desc']}"
                if h["part"] == "PartB1_Holdout_BC_to_ENE":
                    assert h["pt"][63:74] == "BERLINCLOCK", f"Holdout BC mismatch on {jid}: {h}"
                elif h["omitted"] not in set("EASTNORTHEASTBERLINCLOCK"):
                    assert check_cribs(h["pt"]) == (24, 24), f"Crib mismatch on {jid}: {h}"
                reenc_checked += 1
        print(f"  -> Independent 97-char Python forward re-encryption PASS ({reenc_checked}/{reenc_checked})")

        pos_reports = []
        for pos in positives:
            jr = jobs_map[pos["id"]]
            sp = pos["sub_part"]
            if sp == "A1":
                sat_c = jr["a1_pf_noncrib_p2_7"][pos["p"] - 2]
                top_list = jr["part_a_top"]
            elif sp == "A2":
                sat_c = jr["a2_fs_noncrib_p2_5"][pos["p"] - 2]
                top_list = jr["part_a_top"]
            elif sp == "B1":
                sat_c = jr["b1_pf_trans_sat"]
                top_list = jr["part_b_top"]
            elif sp == "B2":
                sat_c = jr["b2_twosq_trans_sat"]
                top_list = jr["part_b_top"]
            elif sp == "B3":
                sat_c = jr["b3_foursq_trans_sat"]
                top_list = jr["part_b_top"]
            else:
                raise ValueError(sp)

            detected = sat_c > 0
            exact_pt_top1 = bool(top_list and top_list[0]["pt"] == pos["pt"])
            exact_pt_in_top = any(h["pt"] == pos["pt"] for h in top_list)
            hold_ene = jr["b1_hold_best"]["ene_hits"] if jr["b1_hold_best"] is not None else None
            assert detected, f"Positive control NOT detected: {pos['id']}"
            pos_reports.append({
                "id": pos["id"],
                "sub_part": sp,
                "p": pos["p"],
                "offset": pos["offset"],
                "omit": pos["omit"],
                "alpha": pos["alpha"],
                "mode": pos["mode"],
                "sat_count_at_planted_setting": sat_c,
                "detected": detected,
                "exact_pt_top1": exact_pt_top1,
                "exact_pt_in_top": exact_pt_in_top,
                "holdout_ene_hits": hold_ene,
                "top1_unk_ll": top_list[0]["unk_ll"] if top_list else None,
            })

        k4_res = jobs_map["K4"]
        sh_res = [jobs_map[s["id"]] for s in shuffles]

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H296",
            "title": "Outer PolySub (p=2..7) x ALL 25! Playfair/Four-Square & Keyworded Digraphs x 105,982-Route Bank Exact Verification",
            "elapsed_sec": round(elapsed, 3),
            "rust_solver_sec": raw["total_rust_sec"],
            "threads": THREADS,
            "oracle_checks_passed": raw["oracle_checks_passed"],
            "reencryption_candidates_verified": reenc_checked,
            "squares_96": {
                "count": len(sq_catalog),
                "top32_pair_names": [nm for nm, _ in sq_catalog[:32]],
                "sha16": sq_sha16,
            },
            "route_bank": {
                "total_routes": len(routes_list),
                "family_counts": fam_counts,
            },
            "k4": {
                "a1_playfair_25fact_noncrib_p2_to_7": k4_res["a1_pf_noncrib_p2_7"],
                "a1_playfair_25fact_noncrib_total": sum(k4_res["a1_pf_noncrib_p2_7"]),
                "a1_playfair_25fact_cribomit_p2_to_5": k4_res["a1_pf_cribomit_p2_5"],
                "a1_playfair_25fact_cribomit_total": sum(k4_res["a1_pf_cribomit_p2_5"]),
                "a2_foursquare_exact_noncrib_p2_to_5": k4_res["a2_fs_noncrib_p2_5"],
                "a2_foursquare_exact_noncrib_total": sum(k4_res["a2_fs_noncrib_p2_5"]),
                "part_a_top": k4_res["part_a_top"],
                "b1_playfair96_x_routes_sat": k4_res["b1_pf_trans_sat"],
                "b1_holdout_bc_sat": k4_res["b1_hold_sat"],
                "b1_holdout_best": k4_res["b1_hold_best"],
                "b2_twosquare2048_x_routes_sat": k4_res["b2_twosq_trans_sat"],
                "b3_foursquare2048_x_routes_sat": k4_res["b3_foursq_trans_sat"],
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
                "a1_pf_noncrib_p2_7_per_shuffle": [s["a1_pf_noncrib_p2_7"] for s in sh_res],
                "a1_pf_noncrib_totals": [sum(s["a1_pf_noncrib_p2_7"]) for s in sh_res],
                "a1_pf_cribomit_totals": [sum(s["a1_pf_cribomit_p2_5"]) for s in sh_res],
                "a2_fs_noncrib_p2_5_per_shuffle": [s["a2_fs_noncrib_p2_5"] for s in sh_res],
                "a2_fs_noncrib_totals": [sum(s["a2_fs_noncrib_p2_5"]) for s in sh_res],
                "part_a_best_unk_lls": [
                    s["part_a_top"][0]["unk_ll"] if s["part_a_top"] else None
                    for s in sh_res
                ],
                "b1_pf_totals": [s["b1_pf_trans_sat"] for s in sh_res],
                "b1_holdout_ene_hits": [
                    s["b1_hold_best"]["ene_hits"] if s["b1_hold_best"] is not None else 0
                    for s in sh_res
                ],
                "b2_twosq_totals": [s["b2_twosq_trans_sat"] for s in sh_res],
                "b3_foursq_totals": [s["b3_foursq_trans_sat"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H296 K4 Summary ===")
        print(f"  A1 Playfair 25! (13 non-crib omit, p=2..7): {k4_res['a1_pf_noncrib_p2_7']} (total={sum(k4_res['a1_pf_noncrib_p2_7'])})")
        print(f"  A1 Playfair 25! (13 crib omit, p=2..5):     {k4_res['a1_pf_cribomit_p2_5']} (total={sum(k4_res['a1_pf_cribomit_p2_5'])})")
        print(f"  A2 Four-Square (25!)^2 (p=2..5):            {k4_res['a2_fs_noncrib_p2_5']} (total={sum(k4_res['a2_fs_noncrib_p2_5'])})")
        if k4_res["part_a_top"]:
            print(f"    K4 Part A best unk_ll = {k4_res['part_a_top'][0]['unk_ll']:.3f} vs shuffles {summary['negative_shuffles']['part_a_best_unk_lls']}")
        print(f"  B1 Playfair96 x 105,982 routes:             {k4_res['b1_pf_trans_sat']} (holdout sat={k4_res['b1_hold_sat']})")
        print(f"  B2 TwoSquare2048 x 105,982 routes:          {k4_res['b2_twosq_trans_sat']}")
        print(f"  B3 FourSquare2048 x 105,982 routes:         {k4_res['b3_foursq_trans_sat']}")
        print(f"  Positives detected: {summary['positive_controls']['detected']}/{len(pos_reports)} (top1 exact PT: {summary['positive_controls']['exact_pt_top1']}/{len(pos_reports)})")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in ("digraph_exact_solver.exe", "digraph_exact_solver", "digraph_exact_solver.pdb",
                   "raw_out.json", "jobs.tsv", "squares_96.tsv", "routes.bin"):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
