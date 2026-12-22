"""H293: Exact verification of Fleissner 90-degree Turning Grilles x Polyalphabetic Substitution,
closing H33 Family D (which previously ran only 1,800 Python SA steps per run and skipped 11 of 12
(order, alphabet, mode) combinations per setting):
  - Part A: 7x7x2 Shared Physical Stencil (all 4^12 = 16,777,216 grilles)
            x {CW, CCW} x {center_first, center_last} x {fwd, inv} x {Sub->Trans, Trans->Sub}
            x {STD, KRYPTOS} x {Vig, Beau, Var} x p = 1..15 (all 26^p arbitrary keys)
            + Blind Holdout track (BC-only p = 2..5 -> rank by unknown-73 bigram LL -> score ENE)
  - Part B: 7x7x2 Independent Two-Stencil Grilles (all 4^24 = 2.815e14 grilles via exact
            Block-Factorization Hash-Join) x {CW, CCW} x {center_first, center_last} x {fwd, inv}
            x {Sub->Trans, Trans->Sub} x {STD, KRYPTOS} x {Vig, Beau, Var} x p = 1..10
  - Part C: 10x10 Turning Grille (3 nulls -> 97 chars, all 4^25 = 1.126e15 grilles)
            x {CW, CCW} x {pad_end, pad_start} x {fwd, inv} x {Sub->Trans, Trans->Sub}
            x {STD, KRYPTOS} x {Vig, Beau, Var}:
            * C1: All 26^p arbitrary keys for p = 1..4 (fwd & inv) + p = 5 (inv, via 539-profile
                  12-cold-orbit exact DP compression)
            * C2: All 96 documented Kryptos/Weltzeituhr/Berlin/Carter keywords (p = 3..20, fwd & inv)

Includes 16 runtime miniature 6x6 (33-char, 177.2M states/condition) exhaustive brute-force oracles,
12 blinded 97-char pure-English positive controls (4 per part), 10 composition-preserving K4 shuffles,
and independent pure-Python H33-reference 97-char forward re-encryption verification of all candidates.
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
    load_disjoint_english_windows,
    load_frozen_lm_and_texts,
    make_cribbed_english_97,
)
from experiments.keyed_alpha_stateful_and_affine_trans_exact.run_experiment import (  # noqa: E402
    DOCUMENTED_KEYWORDS,
)

N = len(K4_CIPHERTEXT)
THREADS = 6
SEED = 2026122286
N_SHUFFLES = 10

ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}

CANDIDATE_KEYWORDS = [
    "KRYPTOS", "PALIMPSEST", "ABSCISSA", "BERLINCLOCK", "EASTNORTHEAST",
    "WELTZEITUHR", "MENGENLEHREUHR", "ALEXANDERPLATZ", "VIRTUALLYINVISIBLE",
    "SHADOWFORCES", "LUCIDMEMORY", "TISHISPOSITION", "UNDERGRUUND",
    "DESPARATLY", "INTERPRETATIU", "IQLUSION", "DIGETAL",
    "TUTANKHAMUN", "HOWARDCARTER", "JIMSANBORN", "EDSCHEIDT",
    "WILLIAMWEBSTER", "HIRSHHORN", "ANTIPODES", "CYRILLICPROJECTOR",
    "SANBORN", "SCHEIDT", "WEBSTER", "CARTER", "LANGLEY", "VIRGINIA",
    "BERLIN", "CLOCK", "SHADOW", "FORCES", "LUCID", "MEMORY", "INVISIBLE",
    "FLEISSNER", "CARDANO", "GRILLE", "STENCIL", "TURNINGGRILLE",
    "ENIGMA", "COMPASS", "LODESTONE", "MAGNETIC", "MERIDIAN", "AZIMUTH",
    "BEARING", "LATITUDE", "LONGITUDE", "EQUINOX", "SOLSTICE",
    "QUARTZ", "PETRIFIED", "GRANITE", "COPPER", "COURTYARD", "SCULPTURE",
    "EGYPT", "LUXOR", "THEBES", "VALLEYOFTHEKINGS", "CAIRO", "PHARAOH",
    "CANOPIC", "SARCOPHAGUS", "WONDERFULTHINGS",
    "URANIA", "FERNSEHTURM", "BRANDENBURG", "CHECKPOINT", "CHARLIE",
    "CHECKPOINTCHARLIE", "TEUFELSBERG", "POTSDAM", "GREENWICH",
    "EAST", "NORTH", "SOUTH", "WEST", "NORTHEAST", "NORTHWEST",
    "SOUTHEAST", "SOUTHWEST", "MIDNIGHT", "HORIZON", "TWILIGHT",
] + DOCUMENTED_KEYWORDS


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h286_fleissner_exact_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def primitive_period_root(word: str) -> str:
    m = len(word)
    for d in range(1, m + 1):
        if m % d == 0 and word[:d] * (m // d) == word:
            return word[:d]
    return word


def build_documented_keywords_96(work_dir: Path) -> tuple[Path, list[str], str]:
    """Select 96 distinct documented uppercase keywords with primitive periodic lengths in 3..20."""
    words: list[str] = []
    seen_roots: set[str] = set()
    for raw in CANDIDATE_KEYWORDS:
        w = "".join(ch for ch in raw.upper() if "A" <= ch <= "Z")
        root = primitive_period_root(w)
        if not (3 <= len(root) <= 20):
            continue
        if root not in seen_roots:
            seen_roots.add(root)
            words.append(root)
            if len(words) == 96:
                break
    assert len(words) == 96, f"Expected 96 keywords, got {len(words)}"
    payload = "\n".join(words) + "\n"
    sha16 = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    kw_path = work_dir / "keywords_96.txt"
    kw_path.write_text(payload, encoding="utf-8")
    return kw_path, words, sha16


# ── Independent Pure-Python H33-Reference Fleissner Forward Encryption ──

def rotate_cw_py(r: int, c: int, m: int, steps: int) -> tuple[int, int]:
    for _ in range(steps % 4):
        r, c = c, m - 1 - r
    return r, c


def build_7x7_orbits_py() -> list[list[int]]:
    orbs: list[list[int]] = []
    for r in range(3):
        for c in range(4):
            orbs.append([
                rr * 7 + cc
                for s in range(4)
                for rr, cc in [rotate_cw_py(r, c, 7, s)]
            ])
    assert len(orbs) == 12
    return orbs


def build_10x10_orbits_py() -> list[list[int]]:
    orbs: list[list[int]] = []
    for r in range(5):
        for c in range(5):
            orbs.append([
                rr * 10 + cc
                for s in range(4)
                for rr, cc in [rotate_cw_py(r, c, 10, s)]
            ])
    assert len(orbs) == 25
    return orbs


ORBS_7X7 = build_7x7_orbits_py()
ORBS_10X10 = build_10x10_orbits_py()


def fleissner_7x7x2_enc_perm_py(
    choices: list[int] | tuple[int, ...],
    ccw: bool,
    center_first: bool,
) -> list[int]:
    """Reference H33 sort-and-grid construction of enc_perm (enc[row_idx] = step_idx) for 7x7x2."""
    if len(choices) == 12:
        ch1 = choices
        ch2 = choices
    elif len(choices) == 24:
        ch1 = choices[:12]
        ch2 = choices[12:]
    else:
        raise ValueError(f"Unexpected choices len {len(choices)}")

    rot_seq = (0, 3, 2, 1) if ccw else (0, 1, 2, 3)

    # Block 1: 49 cells (center cell 24 included)
    pos_seq_1: list[int] = []
    if center_first:
        pos_seq_1.append(24)
    for rot in rot_seq:
        cells = sorted(ORBS_7X7[k][(ch1[k] + rot) % 4] for k in range(12))
        pos_seq_1.extend(cells)
    if not center_first:
        pos_seq_1.append(24)
    assert len(pos_seq_1) == 49
    grid1 = [-1] * 49
    for pt_idx, cell in enumerate(pos_seq_1):
        grid1[cell] = pt_idx
    assert all(v >= 0 for v in grid1)

    # Block 2: 48 cells (center cell 24 excluded)
    pos_seq_2: list[int] = []
    for rot in rot_seq:
        cells = sorted(ORBS_7X7[k][(ch2[k] + rot) % 4] for k in range(12))
        pos_seq_2.extend(cells)
    assert len(pos_seq_2) == 48
    grid2: list[int | None] = [None] * 49
    for pt_idx, cell in enumerate(pos_seq_2):
        grid2[cell] = 49 + pt_idx
    enc2 = [v for v in grid2 if v is not None]
    assert len(enc2) == 48

    enc = grid1 + enc2
    assert len(enc) == N and sorted(enc) == list(range(N))
    return enc


def fleissner_10x10_enc_perm_py(
    choices: list[int] | tuple[int, ...],
    ccw: bool,
    pad_start: bool,
) -> list[int]:
    """Reference H33 sort-and-grid construction of enc_perm (enc[row_idx] = step_idx) for 10x10."""
    assert len(choices) == 25
    rot_seq = (0, 3, 2, 1) if ccw else (0, 1, 2, 3)
    pos_seq: list[int] = []
    for rot in rot_seq:
        cells = sorted(ORBS_10X10[k][(choices[k] + rot) % 4] for k in range(25))
        pos_seq.extend(cells)
    assert len(pos_seq) == 100
    active = pos_seq[3:100] if pad_start else pos_seq[0:97]
    assert len(active) == N
    grid: list[int | None] = [None] * 100
    for pt_idx, cell in enumerate(active):
        grid[cell] = pt_idx
    enc = [v for v in grid if v is not None]
    assert len(enc) == N and sorted(enc) == list(range(N))
    return enc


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


def encrypt_fleissner_py(
    pt: str,
    enc_perm: list[int],
    direction: str,
    order: str,
    alpha_name: str,
    mode: str,
    key: list[int],
) -> str:
    """Independent 97-char forward encryption for Fleissner Turning Grilles.
    In fwd: ciphertext grid pos z reads plaintext step u = enc_perm[z].
    In inv: plaintext step u writes directly to ciphertext grid pos z = enc_perm[u].
    """
    assert len(pt) == N and len(enc_perm) == N
    alpha_str = ALPHAS[alpha_name]
    p = len(key)
    out = [""] * N
    if direction == "fwd":
        for z in range(N):
            u = enc_perm[z]
            sl = (u % p) if order == "Sub->Trans" else (z % p)
            out[z] = enc_char_3mode(pt[u], key[sl], alpha_str, mode)
    elif direction == "inv":
        for u in range(N):
            z = enc_perm[u]
            sl = (u % p) if order == "Sub->Trans" else (z % p)
            out[z] = enc_char_3mode(pt[u], key[sl], alpha_str, mode)
    else:
        raise ValueError(direction)
    return "".join(out)


def verify_hit_reencryption_py(hit: dict, target_ct: str) -> bool:
    """Parse HitRecord.desc and re-encrypt hit['pt'] -> target_ct across all 97 chars in pure Python."""
    parts = hit["desc"].split("/")
    kind = parts[0]
    if kind in ("7x7x2_shr", "7x7x2_ind"):
        _, rtag, ctag, dtag, alpha_name, mode, order, _p_str = parts
        enc_perm = fleissner_7x7x2_enc_perm_py(
            hit["choices"],
            ccw=(rtag == "CCW"),
            center_first=(ctag == "cFirst"),
        )
    elif kind == "10x10":
        _, rtag, ptag, dtag, alpha_name, mode, order, _k_str = parts
        enc_perm = fleissner_10x10_enc_perm_py(
            hit["choices"],
            ccw=(rtag == "CCW"),
            pad_start=(ptag == "padStart"),
        )
    else:
        raise ValueError(f"Unknown hit desc: {hit['desc']}")

    re_ct = encrypt_fleissner_py(
        hit["pt"],
        enc_perm=enc_perm,
        direction=dtag,
        order=order,
        alpha_name=alpha_name,
        mode=mode,
        key=hit["key"],
    )
    return re_ct == target_ct


# ── Blinded Synthetic Positive Controls (12 Total: 4 per Part) ──

def build_positive_controls(windows: list[str]) -> list[dict]:
    rng = random.Random(SEED + 33)

    def rand_ch(k: int) -> list[int]:
        return [rng.randrange(4) for _ in range(k)]

    specs = [
        # Part A: 7x7x2 Shared Stencil (4 controls, first 2 have p <= 4 to test BC->ENE holdout too!)
        ("pos_A1_shr_cw_cF_fwd_st_p3", "A", rand_ch(12), False, True, "fwd", "Sub->Trans", "STD", "Vig", [4, 17, 9], None),
        ("pos_A2_shr_ccw_cL_inv_ts_p4", "A", rand_ch(12), True, False, "inv", "Trans->Sub", "KRYPTOS", "Beau", [11, 3, 22, 8], None),
        ("pos_A3_shr_cw_cL_inv_st_p11", "A", rand_ch(12), False, False, "inv", "Sub->Trans", "STD", "Var", [5, 19, 2, 14, 7, 23, 10, 1, 18, 6, 12], None),
        ("pos_A4_shr_ccw_cF_fwd_ts_p13", "A", rand_ch(12), True, True, "fwd", "Trans->Sub", "KRYPTOS", "Vig", [8, 21, 13, 4, 16, 0, 24, 9, 3, 17, 11, 20, 6], None),
        # Part B: 7x7x2 Independent Two-Stencil (4 controls, c1 != c2, p in {7, 8, 9, 10})
        ("pos_B1_ind_cw_cF_fwd_st_p7", "B", rand_ch(24), False, True, "fwd", "Sub->Trans", "KRYPTOS", "Beau", [3, 18, 9, 24, 11, 6, 15], None),
        ("pos_B2_ind_ccw_cL_inv_ts_p8", "B", rand_ch(24), True, False, "inv", "Trans->Sub", "STD", "Vig", [14, 2, 20, 7, 19, 1, 12, 23], None),
        ("pos_B3_ind_cw_cL_inv_st_p9", "B", rand_ch(24), False, False, "inv", "Sub->Trans", "KRYPTOS", "Var", [9, 22, 5, 17, 4, 13, 8, 25, 10], None),
        ("pos_B4_ind_ccw_cF_fwd_ts_p10", "B", rand_ch(24), True, True, "fwd", "Trans->Sub", "STD", "Beau", [6, 15, 21, 3, 18, 11, 0, 24, 7, 13], None),
        # Part C: 10x10 Turning Grille (4 controls: 2 arbitrary keys p=4,5 + 2 documented keywords PALIMPSEST & BERLINCLOCK)
        ("pos_C1_10x10_cw_pE_fwd_st_p4", "C1", rand_ch(25), False, False, "fwd", "Sub->Trans", "STD", "Vig", [19, 5, 12, 23], None),
        ("pos_C2_10x10_ccw_pS_inv_ts_p5", "C1", rand_ch(25), True, True, "inv", "Trans->Sub", "KRYPTOS", "Beau", [7, 16, 2, 21, 10], None),
        ("pos_C3_10x10_ccw_pE_fwd_var_PALIMPSEST", "C2", rand_ch(25), True, False, "fwd", "Sub->Trans", "KRYPTOS", "Var", None, "PALIMPSEST"),
        ("pos_C4_10x10_cw_pS_inv_beau_BERLINCLOCK", "C2", rand_ch(25), False, True, "inv", "Trans->Sub", "STD", "Beau", None, "BERLINCLOCK"),
    ]

    positives: list[dict] = []
    for idx, (cid, part, ch, ccw, flag2, dtag, order, alpha_name, mode, raw_key, kw) in enumerate(specs):
        pt = make_cribbed_english_97(windows, idx)
        assert check_cribs(pt) == (24, 24)
        alpha_str = ALPHAS[alpha_name]
        if kw is not None:
            key = [alpha_str.index(c) for c in kw]
        else:
            assert raw_key is not None
            key = list(raw_key)

        if part in ("A", "B"):
            if part == "B":
                assert ch[:12] != ch[12:], "Independent positive control should have c1 != c2"
            enc_perm = fleissner_7x7x2_enc_perm_py(ch, ccw=ccw, center_first=flag2)
        else:
            enc_perm = fleissner_10x10_enc_perm_py(ch, ccw=ccw, pad_start=flag2)

        ct = encrypt_fleissner_py(
            pt,
            enc_perm=enc_perm,
            direction=dtag,
            order=order,
            alpha_name=alpha_name,
            mode=mode,
            key=key,
        )
        do_hold = (part == "A" and len(key) <= 4)
        positives.append({
            "id": cid,
            "part": part,
            "ccw": ccw,
            "flag2": flag2,
            "direction": dtag,
            "order": order,
            "alpha": alpha_name,
            "mode": mode,
            "p": len(key),
            "keyword": kw,
            "choices": ch,
            "key": key,
            "do_holdout": do_hold,
            "pt": pt,
            "ct": ct,
        })
    return positives


def build_negative_shuffles() -> list[dict]:
    rng = random.Random(SEED + 99)
    chars = list(K4_CIPHERTEXT)
    out = []
    for i in range(N_SHUFFLES):
        buf = chars[:]
        rng.shuffle(buf)
        out.append({"id": f"shuffle_{i:02d}", "ct": "".join(buf)})
    return out


def write_lm_file(lm, work_dir: Path) -> Path:
    lm_path = work_dir / "frozen_bigram_lm.txt"
    vals = [f"{x:.10f}" for x in lm.log_pi]
    for row in lm.log_t:
        vals.extend(f"{x:.10f}" for x in row)
    lm_path.write_text(" ".join(vals) + "\n", encoding="utf-8")
    return lm_path


def compile_rust_solver(work_dir: Path) -> Path:
    exe = work_dir / ("fleissner_exact_solver.exe" if os.name == "nt" else "fleissner_exact_solver")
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
    print("=== H293: Fleissner 90-Degree Turning Grille (7x7x2 Shared/Indep & 10x10) Exact Solver ===")
    print(f"K4 len={N}, IoC={index_of_coincidence(K4_CIPHERTEXT):.5f}, threads={THREADS}")

    work_dir = find_temp_dir()
    exe_path: Path | None = None
    try:
        lm_path, _, _, _ = load_frozen_lm_and_texts(work_dir)
        windows = load_disjoint_english_windows()
        kw_path, kw_words, kw_sha16 = build_documented_keywords_96(work_dir)
        print(f"[1/4] Built 96 documented periodic keywords (len 3..20, sha16={kw_sha16})")

        positives = build_positive_controls(windows)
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

        print("[2/4] Compiling Rust exact solver in temporary directory...")
        exe_path = compile_rust_solver(work_dir)

        raw_out = work_dir / "raw_out.json"
        print(f"[3/4] Running exact Fleissner solver across {len(job_lines)} jobs (K4 + 12 positives + 10 shuffles)...")
        cmd = [
            str(exe_path),
            "--keywords", str(kw_path),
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

        # Independent pure-Python 97-char forward re-encryption check of EVERY returned candidate
        print("[4/4] Independently re-encrypting every returned candidate in pure Python (H33 reference)...")
        reenc_checked = 0
        for jid, jres in jobs_map.items():
            t_ct = ct_by_id[jid]
            cands = list(jres["part_a_top"]) + list(jres["part_b_top"]) + list(jres["part_c_top"])
            if jres["part_a_hold_best"] is not None:
                cands.append(jres["part_a_hold_best"])
            for h in cands:
                ok = verify_hit_reencryption_py(h, t_ct)
                assert ok, f"Independent Python re-encryption FAILED on {jid}: {h['desc']}"
                if h["part"] != "PartA_holdout_bc_to_ene":
                    assert check_cribs(h["pt"]) == (24, 24), f"Crib mismatch on {jid}: {h}"
                reenc_checked += 1
        print(f"  -> Independent 97-char Python forward re-encryption PASS ({reenc_checked}/{reenc_checked})")

        # Audit positive controls
        pos_reports = []
        for pos in positives:
            jr = jobs_map[pos["id"]]
            if pos["part"] == "A":
                sat_p = jr["part_a_sat_by_p"][pos["p"] - 1]
                top_list = jr["part_a_top"]
            elif pos["part"] == "B":
                sat_p = jr["part_b_sat_by_p"][pos["p"] - 1]
                top_list = jr["part_b_top"]
            elif pos["part"] == "C1":
                sat_p = jr["part_c_arb_sat_by_p"][pos["p"] - 1]
                top_list = jr["part_c_top"]
            else:
                sat_p = jr["part_c_kw_sat"]
                top_list = jr["part_c_top"]

            detected = sat_p > 0
            exact_pt_top1 = bool(top_list and top_list[0]["pt"] == pos["pt"])
            exact_pt_in_top = any(h["pt"] == pos["pt"] for h in top_list)
            hold_ene = jr["part_a_hold_best"]["ene_hits"] if jr["part_a_hold_best"] is not None else None
            assert detected, f"Positive control NOT detected: {pos['id']}"
            pos_reports.append({
                "id": pos["id"],
                "part": pos["part"],
                "p": pos["p"],
                "keyword": pos["keyword"],
                "direction": pos["direction"],
                "order": pos["order"],
                "alpha": pos["alpha"],
                "mode": pos["mode"],
                "sat_count_at_planted_setting": sat_p,
                "detected": detected,
                "exact_pt_top1": exact_pt_top1,
                "exact_pt_in_top": exact_pt_in_top,
                "holdout_ene_hits": hold_ene,
                "top1_unk_ll": top_list[0]["unk_ll"] if top_list else None,
            })

        k4_res = jobs_map["K4"]
        sh_res = [jobs_map[s["id"]] for s in shuffles]

        # Shuffle benchmark summaries for Part B (4^24 independent grilles)
        sh_part_b_totals = [sum(s["part_b_sat_by_p"]) for s in sh_res]
        sh_part_b_best_lls = [
            s["part_b_top"][0]["unk_ll"] if s["part_b_top"] else None
            for s in sh_res
        ]
        sh_hold_ene = [
            s["part_a_hold_best"]["ene_hits"] if s["part_a_hold_best"] is not None else 0
            for s in sh_res
        ]

        elapsed = time.time() - t0
        summary = {
            "experiment_id": "H293",
            "title": "Fleissner 90-Degree Turning Grille (7x7x2 Shared, 7x7x2 Independent, 10x10) Exact Verification",
            "elapsed_sec": round(elapsed, 3),
            "rust_solver_sec": raw["total_rust_sec"],
            "threads": THREADS,
            "oracle_6x6_checks_passed": raw["oracle_checks_passed"],
            "reencryption_candidates_verified": reenc_checked,
            "keywords_96": {
                "count": len(kw_words),
                "sha16": kw_sha16,
                "words": kw_words,
            },
            "k4": {
                "part_a_7x7x2_shared_sat_by_p_1_to_15": k4_res["part_a_sat_by_p"],
                "part_a_7x7x2_shared_total": sum(k4_res["part_a_sat_by_p"]),
                "part_a_holdout_bc_p2_to_5_sat": k4_res["part_a_hold_sat"],
                "part_a_holdout_best": k4_res["part_a_hold_best"],
                "part_a_top": k4_res["part_a_top"],
                "part_b_7x7x2_independent_sat_by_p_1_to_10": k4_res["part_b_sat_by_p"],
                "part_b_7x7x2_independent_total": sum(k4_res["part_b_sat_by_p"]),
                "part_b_top": k4_res["part_b_top"],
                "part_c1_10x10_arb_sat_by_p_1_to_5": k4_res["part_c_arb_sat_by_p"],
                "part_c1_10x10_arb_total": sum(k4_res["part_c_arb_sat_by_p"]),
                "part_c2_10x10_kw96_sat": k4_res["part_c_kw_sat"],
                "part_c_top": k4_res["part_c_top"],
            },
            "positive_controls": {
                "total": len(pos_reports),
                "detected": sum(1 for r in pos_reports if r["detected"]),
                "exact_pt_top1": sum(1 for r in pos_reports if r["exact_pt_top1"]),
                "records": pos_reports,
            },
            "negative_shuffles": {
                "count": len(sh_res),
                "part_a_totals": [sum(s["part_a_sat_by_p"]) for s in sh_res],
                "part_a_holdout_ene_hits": sh_hold_ene,
                "part_b_sat_by_p_per_shuffle": [s["part_b_sat_by_p"] for s in sh_res],
                "part_b_totals": sh_part_b_totals,
                "part_b_best_unk_lls": sh_part_b_best_lls,
                "part_c1_totals": [sum(s["part_c_arb_sat_by_p"]) for s in sh_res],
                "part_c2_kw96_totals": [s["part_c_kw_sat"] for s in sh_res],
            },
        }

        out_json = HERE / "results.json"
        out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

        print("\n=== H293 K4 Summary ===")
        print(f"  Part A (7x7x2 Shared 4^12, p=1..15):      {k4_res['part_a_sat_by_p']} (total={sum(k4_res['part_a_sat_by_p'])})")
        print(f"  Part A Holdout (BC p=2..5 -> ENE):        sat={k4_res['part_a_hold_sat']}, best={k4_res['part_a_hold_best']}")
        print(f"  Part B (7x7x2 Independent 4^24, p=1..10): {k4_res['part_b_sat_by_p']} (total={sum(k4_res['part_b_sat_by_p'])})")
        if k4_res["part_b_top"]:
            print(f"    Part B K4 best unk_ll = {k4_res['part_b_top'][0]['unk_ll']:.3f} vs shuffles {sh_part_b_best_lls}")
        print(f"  Part C1 (10x10 4^25 Arb Key p=1..5):      {k4_res['part_c_arb_sat_by_p']} (total={sum(k4_res['part_c_arb_sat_by_p'])})")
        print(f"  Part C2 (10x10 4^25 96 Doc Keywords):     {k4_res['part_c_kw_sat']}")
        print(f"  Positives detected: {summary['positive_controls']['detected']}/{len(pos_reports)} (top1 exact PT: {summary['positive_controls']['exact_pt_top1']}/{len(pos_reports)})")
        print(f"  Shuffles Part A totals:  {summary['negative_shuffles']['part_a_totals']}")
        print(f"  Shuffles Part B totals:  {sh_part_b_totals}")
        print(f"  Shuffles Part C1 totals: {summary['negative_shuffles']['part_c1_totals']}")
        print(f"  Shuffles Part C2 totals: {summary['negative_shuffles']['part_c2_kw96_totals']}")
        print(f"  Elapsed: {elapsed:.2f}s -> saved {out_json}")
    finally:
        for fn in ("fleissner_exact_solver.exe", "fleissner_exact_solver", "fleissner_exact_solver.pdb",
                   "raw_out.json", "jobs.tsv", "keywords_96.txt"):
            p = work_dir / fn
            if p.exists():
                try:
                    p.unlink()
                except OSError:
                    pass


if __name__ == "__main__":
    main()
