"""H287: Exact exhaustive verification of:
  1. Same-width double ragged unpadded columnar transposition (6,6), (7,7), (8,8), (9,9)
     across all 4 orientations x all 3 layers (S_T1_T2, T1_S_T2, T1_T2_S) x 2 alphabets x 2 modes
     (covering Vig/Beau/Var) x p = 2..12 = 2,112 non-redundant settings (3,168 schedules).
  2. Remaining unclosed configurations of (8,10) & (10,8) [ABSCISSA x PALIMPSEST lengths]:
     middle sandwich layer T1_S_T2 across all 4 orientations + outer layers (S_T1_T2, T1_T2_S)
     across mixed orientations (fwd_inv, inv_fwd) = 704 non-redundant settings (1,056 schedules).

Total real K4 settings: 2,816 non-redundant settings (= 4,224 full Vig/Beau/Var schedules).
Includes N=29 prime (4,4) & (3,5)/(5,3) 720-setting brute-force oracle, 12 blinded 97-char
planted positive controls with independent Python 97-char re-encryption, and 10 matched K4
shuffle controls across all (6,6), (7,7), and (8,8) schedules (15,840 shuffle settings).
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
    CRIBS,
    CRIB_CHARS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    check_cribs,
)

THREADS = 6
SEED = 2026122280
N_SHUFFLES = 10


def find_temp_dir() -> Path:
    base = Path(os.environ.get("LOCALAPPDATA", tempfile.gettempdir())) / "Temp"
    work = base / "k4_h280_double_col_same_sandwich_work"
    work.mkdir(parents=True, exist_ok=True)
    return work


def build_ordered_crib_pt() -> str:
    ene = "".join(CRIB_CHARS[21 + i] for i in range(13))
    bc = "".join(CRIB_CHARS[63 + i] for i in range(11))
    assert ene == CRIBS[21] and bc == CRIBS[63]
    return ene + bc


CRIB_PT_24 = build_ordered_crib_pt()


def build_stage_map_py(n: int, w: int, pi: list[int], is_inv: bool) -> list[int]:
    q, rem = divmod(n, w)
    out = [0] * n
    off = 0
    if not is_inv:
        for col in pi:
            clen = q + 1 if col < rem else q
            for row in range(clen):
                out[row * w + col] = off + row
            off += clen
    else:
        for col in pi:
            clen = q + 1 if col < rem else q
            for row in range(clen):
                out[off + row] = row * w + col
            off += clen
    assert off == n
    return out


def encrypt_double_py(
    pt: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    alpha_str: str,
    mode: str,
    key_indices: list[int],
) -> str:
    n = len(pt)
    p = len(key_indices)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    ct = [""] * n
    for u in range(n):
        v = t1[u]
        z = t2[v]
        if layer == "S_T1_T2":
            res = u % p
        elif layer == "T1_S_T2":
            res = v % p
        elif layer == "T1_T2_S":
            res = z % p
        else:
            raise ValueError(layer)
        pv = r_map[pt[u]]
        kv = key_indices[res]
        if mode == "Vig":
            cv = (pv + kv) % 26
        elif mode == "Beau":
            cv = (kv - pv) % 26
        elif mode == "Var":
            cv = (pv - kv) % 26
        else:
            raise ValueError(mode)
        ct[z] = alpha_str[cv]
    return "".join(ct)


def decrypt_double_py(
    ct: str,
    w1: int,
    pi1: list[int],
    inv1: bool,
    w2: int,
    pi2: list[int],
    inv2: bool,
    layer: str,
    alpha_str: str,
    mode: str,
    key_indices: list[int],
) -> str:
    n = len(ct)
    p = len(key_indices)
    r_map = {ch: i for i, ch in enumerate(alpha_str)}
    t1 = build_stage_map_py(n, w1, pi1, inv1)
    t2 = build_stage_map_py(n, w2, pi2, inv2)
    pt = [""] * n
    for u in range(n):
        v = t1[u]
        z = t2[v]
        if layer == "S_T1_T2":
            res = u % p
        elif layer == "T1_S_T2":
            res = v % p
        else:
            res = z % p
        cv = r_map[ct[z]]
        kv = [0 if x == 255 else x for x in key_indices][res]
        if mode == "Vig":
            pv = (cv - kv) % 26
        elif mode == "Beau":
            pv = (kv - cv) % 26
        else:
            pv = (cv + kv) % 26
        pt[u] = alpha_str[pv]
    return "".join(pt)


def make_synthetic_pt(rng: random.Random) -> str:
    arr = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for idx, ch in CRIB_CHARS.items():
        arr[idx] = ch
    pt = "".join(arr)
    assert check_cribs(pt) == (24, 24)
    return pt


def main() -> None:
    t0 = time.time()
    work_dir = find_temp_dir()
    print(f"[1/4] Compiling Rust double-columnar solver in temp dir ({work_dir})...", flush=True)
    solver_exe = work_dir / ("h280_double_col_solver.exe" if os.name == "nt" else "h280_double_col_solver")
    subprocess.run(
        [
            "rustc",
            "-C", "opt-level=3",
            "-C", "target-cpu=native",
            str(HERE / "solver.rs"),
            "-o", str(solver_exe),
        ],
        check=True,
    )

    print("[2/4] Building 2,816 K4 settings (heaviest first for optimal load balance) + 12 positives + 10 shuffle suites...", flush=True)
    rng = random.Random(SEED)
    job_lines: list[str] = []

    all_4_dirs = [(0, 0), (1, 1), (0, 1), (1, 0)]
    mixed_2_dirs = [(0, 1), (1, 0)]
    all_3_layers = ["S_T1_T2", "T1_S_T2", "T1_T2_S"]

    # Queue heaviest width pairs first ((9,9), (8,10), (10,8), then (8,8), (7,7), (6,6))
    # Part B: (8, 10) & (10, 8) remaining 8 (dir, layer) combinations x 2 alphas x 2 modes x 11 periods = 704 settings
    rem_8_10_combos = [
        (inv1, inv2, "T1_S_T2") for inv1, inv2 in all_4_dirs
    ] + [
        (inv1, inv2, lay) for inv1, inv2 in mixed_2_dirs for lay in ("S_T1_T2", "T1_T2_S")
    ]
    assert len(rem_8_10_combos) == 8

    k4_count = 0
    for w1, w2 in [(9, 9)]:
        for inv1, inv2 in all_4_dirs:
            for layer in all_3_layers:
                for a_i in (0, 1):
                    for mode_i in (0, 1):
                        for p in range(12, 1, -1):
                            job_lines.append(f"k4\t{K4_CIPHERTEXT}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\n")
                            k4_count += 1

    for w1, w2 in [(8, 10), (10, 8)]:
        for inv1, inv2, layer in rem_8_10_combos:
            for a_i in (0, 1):
                for mode_i in (0, 1):
                    for p in range(12, 1, -1):
                        job_lines.append(f"k4\t{K4_CIPHERTEXT}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\n")
                        k4_count += 1

    for w1, w2 in [(8, 8), (7, 7), (6, 6)]:
        for inv1, inv2 in all_4_dirs:
            for layer in all_3_layers:
                for a_i in (0, 1):
                    for mode_i in (0, 1):
                        for p in range(12, 1, -1):
                            job_lines.append(f"k4\t{K4_CIPHERTEXT}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\n")
                            k4_count += 1

    assert k4_count == 2816, f"Expected 2816 K4 settings, got {k4_count}"

    # 12 blinded 97-char positive controls across all new families (including Var & T1_S_T2)
    pos_specs = [
        (6, 6, 0, 0, "S_T1_T2", 0, "Vig", 7),
        (6, 6, 0, 1, "T1_S_T2", 1, "Var", 9),
        (7, 7, 0, 0, "T1_S_T2", 1, "Vig", 7),
        (7, 7, 1, 0, "T1_T2_S", 0, "Beau", 10),
        (8, 8, 0, 0, "S_T1_T2", 1, "Beau", 8),
        (8, 8, 1, 1, "T1_S_T2", 0, "Var", 11),
        (9, 9, 0, 0, "S_T1_T2", 1, "Vig", 9),
        (9, 9, 0, 1, "T1_S_T2", 0, "Beau", 10),
        (8, 10, 0, 0, "T1_S_T2", 1, "Vig", 10),
        (10, 8, 1, 1, "T1_S_T2", 0, "Var", 8),
        (8, 10, 0, 1, "S_T1_T2", 1, "Beau", 11),
        (10, 8, 1, 0, "T1_T2_S", 0, "Vig", 12),
    ]
    pos_truths = []
    for idx, (w1, w2, inv1, inv2, layer, a_i, mode_name, p) in enumerate(pos_specs):
        pi1 = list(range(w1))
        pi2 = list(range(w2))
        rng.shuffle(pi1)
        rng.shuffle(pi2)
        key_v = [rng.randrange(26) for _ in range(p)]
        alpha_str = STD_ALPHABET if a_i == 0 else KRYPTOS_ALPHABET
        pt_true = make_synthetic_pt(rng)
        ct_syn = encrypt_double_py(
            pt_true, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, alpha_str, mode_name, key_v
        )
        assert (
            decrypt_double_py(ct_syn, w1, pi1, bool(inv1), w2, pi2, bool(inv2), layer, alpha_str, mode_name, key_v)
            == pt_true
        )
        mode_i = 1 if mode_name == "Beau" else 0
        tag = f"pos_{idx}"
        job_lines.append(f"{tag}\t{ct_syn}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\n")
        pos_truths.append(
            {
                "tag": tag,
                "w1": w1,
                "w2": w2,
                "inv1": bool(inv1),
                "inv2": bool(inv2),
                "layer": layer,
                "alpha": "STD" if a_i == 0 else "KRYPTOS",
                "planted_mode": mode_name,
                "p": p,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    # 10 matched multiplicity-preserving shuffles across all (6,6), (7,7), (8,8) full schedules (1,584 settings/shuffle = 15,840 jobs)
    for s in range(N_SHUFFLES):
        shuf_l = list(K4_CIPHERTEXT)
        random.Random(SEED + 9000 + s).shuffle(shuf_l)
        shuf_ct = "".join(shuf_l)
        for w1, w2 in [(8, 8), (7, 7), (6, 6)]:
            for inv1, inv2 in all_4_dirs:
                for layer in all_3_layers:
                    for a_i in (0, 1):
                        for mode_i in (0, 1):
                            for p in range(2, 13):
                                job_lines.append(
                                    f"shuf_{s}\t{shuf_ct}\t{w1}\t{w2}\t{inv1}\t{inv2}\t{layer}\t{a_i}\t{mode_i}\t{p}\n"
                                )

    jobs_file = work_dir / "h280_jobs.tsv"
    jobs_file.write_text("".join(job_lines), encoding="utf-8")
    out_json = work_dir / "h280_out.json"
    print(f"      Total jobs queued: {len(job_lines):,} (K4: 2,816 + Positives: 12 + Shuffles: {N_SHUFFLES * 1584:,})", flush=True)

    print("[3/4] Running Rust exact solver (with N=29 (4,4)&(3,5) 720-setting brute-force oracle)...", flush=True)
    subprocess.run(
        [
            str(solver_exe),
            "--jobs", str(jobs_file),
            "--std-alpha", STD_ALPHABET,
            "--kry-alpha", KRYPTOS_ALPHABET,
            "--crib-pt", CRIB_PT_24,
            "--threads", str(THREADS),
            "--out", str(out_json),
        ],
        check=True,
    )
    raw = json.loads(out_json.read_text(encoding="utf-8"))
    print(
        f"      Oracle N=29: {raw['oracle_n29']['passed']}/{raw['oracle_n29']['total']} PASS, "
        f"all {raw['total_jobs']:,} jobs done in {raw['total_elapsed_sec']:.2f}s!",
        flush=True,
    )

    print("[4/4] Auditing positive controls, K4 results by width pair, and shuffle controls...", flush=True)
    k4_jobs = [j for j in raw["jobs"] if j["tag"] == "k4"]
    pos_jobs = {j["tag"]: j for j in raw["jobs"] if j["tag"].startswith("pos_")}
    shuf_jobs = {s: [j for j in raw["jobs"] if j["tag"] == f"shuf_{s}"] for s in range(N_SHUFFLES)}

    pos_audits = []
    for tr in pos_truths:
        pj = pos_jobs[tr["tag"]]
        assert pj["status"] == "witness_found" and pj["witness"] is not None, f"Missed positive {tr['tag']}!"
        wit = pj["witness"]
        alpha_str = STD_ALPHABET if tr["alpha"] == "STD" else KRYPTOS_ALPHABET
        key_clean = [0 if x == 255 else x for x in wit["key"]]
        pt_rec = decrypt_double_py(
            tr["ct_syn"], tr["w1"], wit["pi1"], tr["inv1"], tr["w2"], wit["pi2"], tr["inv2"],
            tr["layer"], alpha_str, pj["mode"], key_clean,
        )
        re_ct = encrypt_double_py(
            pt_rec, tr["w1"], wit["pi1"], tr["inv1"], tr["w2"], wit["pi2"], tr["inv2"],
            tr["layer"], alpha_str, pj["mode"], key_clean,
        )
        assert re_ct == tr["ct_syn"], f"97-char re-encryption mismatch on {tr['tag']}!"
        assert check_cribs(pt_rec) == (24, 24), f"24-crib check failed on {tr['tag']}!"
        u73 = sum(1 for i in range(97) if i not in CRIB_CHARS and pt_rec[i] == tr["pt_true"][i])
        pos_audits.append(
            {
                "tag": tr["tag"],
                "w1": tr["w1"],
                "w2": tr["w2"],
                "dir": pj["dir"],
                "layer": tr["layer"],
                "alpha": tr["alpha"],
                "planted_mode": tr["planted_mode"],
                "p": tr["p"],
                "status": pj["status"],
                "elapsed_ms": pj["elapsed_ms"],
                "nodes": pj["nodes"],
                "reencrypt_97_verified": True,
                "unknown_73_recovered": u73,
            }
        )

    by_pair = []
    for w1, w2 in [(6, 6), (7, 7), (8, 8), (9, 9), (8, 10), (10, 8)]:
        sub = [j for j in k4_jobs if j["w1"] == w1 and j["w2"] == w2]
        by_pair.append(
            {
                "w1": w1,
                "w2": w2,
                "non_redundant_settings": len(sub),
                "full_schedules_incl_var": (len(sub) * 3) // 2,
                "exact_zero": sum(j["status"] == "exact_zero" for j in sub),
                "witness_found": sum(j["status"] == "witness_found" for j in sub),
                "unresolved_timeout": sum(j["status"] == "unresolved_timeout" for j in sub),
                "total_nodes": sum(j["nodes"] for j in sub),
                "sum_elapsed_ms": sum(j["elapsed_ms"] for j in sub),
            }
        )

    k4_witnesses = []
    for j in k4_jobs:
        if j["status"] == "witness_found":
            wit = j["witness"]
            alpha_str = STD_ALPHABET if j["alpha"] == "STD" else KRYPTOS_ALPHABET
            key_clean = [0 if x == 255 else x for x in wit["key"]]
            pt_rec = decrypt_double_py(
                K4_CIPHERTEXT, j["w1"], wit["pi1"], j["dir"].startswith("inv"),
                j["w2"], wit["pi2"], j["dir"].endswith("inv"),
                j["layer"], alpha_str, j["mode"], key_clean,
            )
            re_ct = encrypt_double_py(
                pt_rec, j["w1"], wit["pi1"], j["dir"].startswith("inv"),
                j["w2"], wit["pi2"], j["dir"].endswith("inv"),
                j["layer"], alpha_str, j["mode"], key_clean,
            )
            assert re_ct == K4_CIPHERTEXT and check_cribs(pt_rec) == (24, 24)
            k4_witnesses.append({**j, "plaintext_97": pt_rec})

    shuf_summary = []
    for s in range(N_SHUFFLES):
        sj = shuf_jobs[s]
        shuf_summary.append(
            {
                "shuffle_idx": s,
                "settings": len(sj),
                "exact_zero": sum(j["status"] == "exact_zero" for j in sj),
                "witness_found": sum(j["status"] == "witness_found" for j in sj),
                "unresolved_timeout": sum(j["status"] == "unresolved_timeout" for j in sj),
            }
        )

    summary = {
        "experiment": "H280_double_col_same_and_sandwich_exact",
        "seed": SEED,
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t0, 3),
        "oracle_n29": raw["oracle_n29"],
        "positive_controls_recovered": f"{len(pos_audits)}/{len(pos_truths)}",
        "positive_controls": pos_audits,
        "k4_summary": {
            "total_non_redundant_settings": len(k4_jobs),
            "total_full_schedules_incl_var": (len(k4_jobs) * 3) // 2,
            "exact_zero": sum(j["status"] == "exact_zero" for j in k4_jobs),
            "witness_found": sum(j["status"] == "witness_found" for j in k4_jobs),
            "unresolved_timeout": sum(j["status"] == "unresolved_timeout" for j in k4_jobs),
            "total_nodes": sum(j["nodes"] for j in k4_jobs),
            "by_width_pair": by_pair,
            "verified_witnesses": k4_witnesses,
            "unresolved_settings": [
                {k: j[k] for k in ("w1", "w2", "dir", "layer", "alpha", "mode", "p", "outer_checked", "nodes")}
                for j in k4_jobs
                if j["status"] == "unresolved_timeout"
            ],
        },
        "shuffle_controls": {
            "n": N_SHUFFLES,
            "settings_per_shuffle": shuf_summary[0]["settings"] if shuf_summary else 0,
            "shuffles_with_witness": sum(x["witness_found"] > 0 for x in shuf_summary),
            "total_witnesses": sum(x["witness_found"] for x in shuf_summary),
            "runs": shuf_summary,
        },
    }
    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"DONE in {summary['total_wall_sec']}s -> pos={summary['positive_controls_recovered']}, "
        f"K4 exact_zero={summary['k4_summary']['exact_zero']}/{len(k4_jobs)}, "
        f"witness={summary['k4_summary']['witness_found']}, "
        f"unresolved={summary['k4_summary']['unresolved_timeout']}, "
        f"shuf_witnesses={summary['shuffle_controls']['total_witnesses']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
