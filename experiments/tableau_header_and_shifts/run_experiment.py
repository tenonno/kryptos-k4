"""Exact test of:
  Part A: Mixed outer-header (STD) x inner-body (KRYPTOS) tableau models (24 models x 92 maps)
          across all primary source corpora + all 2D shifted tableau overlays, with strict
          BERLINCLOCK-only holdout selection -> EASTNORTHEAST prediction and 24/24 exact check.
  Part B: All 2D cyclic shifts & symmetries of the right-hand tableau (4 grid variants, with
          every blank independently expanded over A-Z) x 92 maps x arbitrary shared S_26 alphabet
          (3 modes: Vig/Beau/Var) via the verified symbolic_routes exact solver core.

All K4 constants are loaded directly from k4.data. Compiler artifacts and temporary key streams
are placed in the OS temp directory outside the repository.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import string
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
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402
from experiments.sculpture_text_rk.run_experiment import TABLEAU_ROWS  # noqa: E402
from experiments.carter_rk_routes.routes import build_route_catalog  # noqa: E402

THREADS = 4
SEED = 2026120851
N_SHUFFLES_PART_A = 20
N_SHUFFLES_PART_B = 20

SR_DIR = HERE.parent / "running_key_followup" / "symbolic_routes"
ORIG_SR_SOLVER = (SR_DIR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe").resolve()
ORIG_SR_SRC = (SR_DIR / "solver_rs" / "src" / "main.rs").resolve()
MAPS_92_TSV = (SR_DIR / "maps_92.tsv").resolve()


def find_temp_base() -> Path:
    candidates = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        candidates.append(Path(local_app) / "Temp")
    candidates.append(Path(tempfile.gettempdir()))
    for base in candidates:
        if (base / "carter_vol23_cache").is_dir():
            return base
    return candidates[0]


TEMP_BASE = find_temp_base()
WORK_DIR = TEMP_BASE / "k4_tableau_header_and_shifts_work"
WORK_DIR.mkdir(parents=True, exist_ok=True)


def build_ordered_crib_pt() -> str:
    ene = "".join(CRIB_CHARS[21 + i] for i in range(13))
    bc = "".join(CRIB_CHARS[63 + i] for i in range(11))
    assert ene == CRIBS[21] and bc == CRIBS[63]
    assert len(ene) == 13 and len(bc) == 11
    return ene + bc


CRIB_PT_24 = build_ordered_crib_pt()


def build_24_models_py() -> list[dict]:
    triples = [
        (1, 0, 0),  # C=KRY, P=STD, K=STD
        (0, 1, 0),  # C=STD, P=KRY, K=STD
        (0, 0, 1),  # C=STD, P=STD, K=KRY
        (0, 1, 1),  # C=STD, P=KRY, K=KRY
        (1, 0, 1),  # C=KRY, P=STD, K=KRY
        (1, 1, 0),  # C=KRY, P=KRY, K=STD
    ]
    signs = [(1, 1), (-1, 1), (1, -1), (-1, -1)]
    alphas = [STD_ALPHABET, KRYPTOS_ALPHABET]
    anames = ["STD", "KRY"]
    models = []
    mid = 0
    for ac, ap, ak in triples:
        for sp, sk in signs:
            s_p = "+" if sp > 0 else "-"
            s_k = "+" if sk > 0 else "-"
            models.append(
                {
                    "id": mid,
                    "label": f"C:{anames[ac]}_P:{s_p}{anames[ap]}_K:{s_k}{anames[ak]}",
                    "ac": ac,
                    "ap": ap,
                    "ak": ak,
                    "sp": sp,
                    "sk": sk,
                    "alpha_c": alphas[ac],
                    "alpha_p": alphas[ap],
                    "alpha_k": alphas[ak],
                    "rank_c": {ch: i for i, ch in enumerate(alphas[ac])},
                    "rank_p": {ch: i for i, ch in enumerate(alphas[ap])},
                    "rank_k": {ch: i for i, ch in enumerate(alphas[ak])},
                }
            )
            mid += 1
    assert len(models) == 24
    return models


def encrypt_mixed_97(pt: str, key_win: str, m_full: dict, mdl: dict, d: int) -> str:
    assert len(pt) == 97 and len(key_win) == 97
    out = [""] * 97
    rc_alpha = mdl["alpha_c"]
    rp = mdl["rank_p"]
    rk = mdl["rank_k"]
    sp, sk = mdl["sp"], mdl["sk"]
    c_pos = m_full["c_pos"]
    k_pos = m_full["k_pos"]
    for p_idx in range(97):
        val = (sp * rp[pt[p_idx]] + sk * rk[key_win[k_pos[p_idx]]] + d) % 26
        out[c_pos[p_idx]] = rc_alpha[val]
    assert all(out)
    return "".join(out)


def decrypt_mixed_97(ct: str, key_win: str, m_full: dict, mdl: dict, d: int) -> str:
    assert len(ct) == 97 and len(key_win) == 97
    out = []
    rc = mdl["rank_c"]
    rp_alpha = mdl["alpha_p"]
    rk = mdl["rank_k"]
    sp, sk = mdl["sp"], mdl["sk"]
    c_pos = m_full["c_pos"]
    k_pos = m_full["k_pos"]
    for p_idx in range(97):
        c_val = rc[ct[c_pos[p_idx]]]
        k_val = rk[key_win[k_pos[p_idx]]]
        p_val = (sp * (c_val - sk * k_val - d)) % 26
        out.append(rp_alpha[p_val])
    return "".join(out)


def verify_all_2208_roundtrips(full_maps: list[dict], models: list[dict]) -> None:
    rng = random.Random(20261208)
    pt = "".join(rng.choice(STD_ALPHABET) for _ in range(97))
    kw = "".join(rng.choice(STD_ALPHABET) for _ in range(97))
    for mf in full_maps:
        for mdl in models:
            d = rng.randrange(26)
            ct = encrypt_mixed_97(pt, kw, mf, mdl, d)
            rec = decrypt_mixed_97(ct, kw, mf, mdl, d)
            assert rec == pt, f"Roundtrip mismatch: {mf['label']} {mdl['label']}"


def compile_rust_binaries() -> tuple[Path, Path]:
    mixed_exe = WORK_DIR / "mixed_tableau_scanner.exe"
    subprocess.run(
        ["rustc", "-O", str(HERE / "mixed_tableau_scanner.rs"), "-o", str(mixed_exe)],
        check=True,
    )

    sr_src = ORIG_SR_SRC.read_text(encoding="utf-8")
    assert "let mut out_path = String::new();" in sr_src
    sr_patched = sr_src.replace(
        "let mut out_path = String::new();",
        "let mut out_path = String::new();\n    let mut stride: usize = 1;",
        1,
    )
    sr_patched = sr_patched.replace(
        '"--out" => { i += 1; out_path = args[i].clone(); }',
        '"--out" => { i += 1; out_path = args[i].clone(); }\n            "--stride" => { i += 1; stride = args[i].parse().unwrap(); }',
        1,
    )
    sr_patched = sr_patched.replace(".min(2).max(1)", ".min(4).max(1)", 1)
    sr_patched = sr_patched.replace(
        "let n_win = text.len() - 96;",
        "let max_off = text.len() - 97;\n    let offsets: Arc<Vec<usize>> = Arc::new((0..=max_off).step_by(stride).collect());\n    let n_win = offsets.len();",
        1,
    )
    sr_patched = sr_patched.replace(
        "let text = Arc::clone(&text);",
        "let text = Arc::clone(&text);\n        let offsets = Arc::clone(&offsets);",
        1,
    )
    sr_patched = sr_patched.replace(
        "for off in 0..n_win {",
        "for &off in offsets.iter() {",
        1,
    )
    patched_rs = WORK_DIR / "symbolic_routes_stride.rs"
    patched_exe = WORK_DIR / "symbolic_routes_stride.exe"
    patched_rs.write_text(sr_patched, encoding="utf-8")
    subprocess.run(["rustc", "-O", str(patched_rs), "-o", str(patched_exe)], check=True)

    test_stream = HERE.parent / "sculpture_text_rk" / "streams" / "k123_pt_carved.alpha"
    out_orig = json.loads(
        subprocess.run(
            [str(ORIG_SR_SOLVER), "scan-maps", "--text", str(test_stream), "--maps", str(MAPS_92_TSV), "--threads", "2"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    out_new = json.loads(
        subprocess.run(
            [str(patched_exe), "scan-maps", "--text", str(test_stream), "--maps", str(MAPS_92_TSV), "--threads", "2", "--stride", "1"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )
    for k in ("windows_per_map", "total_sat", "total_unsat", "total_unknown", "total_nodes"):
        assert out_orig[k] == out_new[k], f"Stride-1 parity mismatch on {k}"

    return mixed_exe, patched_exe


def build_shifted_tableau_keys() -> tuple[Path, dict, list[str]]:
    cells = [(25, c) for c in range(28, 32)] + [(r, c) for r in (26, 27, 28) for c in range(1, 32)]
    assert "".join(CIPHER_PANEL_ROWS[r - 1][c - 1] for r, c in cells) == K4_CIPHERTEXT

    grids = {
        "28x31_trunc": [r[:31] for r in TABLEAU_ROWS],
        "28_ragged_extraL": list(TABLEAU_ROWS),
        "26x30_inner": [r[1:31] for r in TABLEAU_ROWS[1:27]],
        "26_ragged_inner_extraL": [r[1:] for r in TABLEAU_ROWS[1:27]],
    }

    raw_count = 0
    templates: set[str] = set()
    per_grid_unique: dict[str, int] = {}
    for gname, g in grids.items():
        H = len(g)
        max_w = max(len(r) for r in g)
        g_set: set[str] = set()
        for dr in range(H):
            for dc in range(max_w):
                for flip_r in (False, True):
                    for flip_c in (False, True):
                        raw_count += 1
                        out = []
                        for r, c in cells:
                            rr = ((H - 1 - (r - 1) if flip_r else (r - 1)) + dr) % H
                            row = g[rr]
                            W = len(row)
                            cc = ((W - 1 - ((c - 1) % W) if flip_c else ((c - 1) % W)) + dc) % W
                            out.append(row[cc])
                        s = "".join(out)
                        g_set.add(s)
                        templates.add(s)
        per_grid_unique[gname] = len(g_set)

    for flip_c in (False, True):
        h110_t = "".join(TABLEAU_ROWS[r - 1][(32 - c if flip_c else c) - 1] for r, c in cells)
        assert h110_t in templates

    blank_hist: dict[int, int] = {}
    expanded_set: set[str] = set()
    for t in sorted(templates):
        b = t.count(" ")
        blank_hist[b] = blank_hist.get(b, 0) + 1
        if b == 0:
            expanded_set.add(t)
        elif b == 1:
            idx = t.index(" ")
            pre, suf = t[:idx], t[idx + 1 :]
            for ch in STD_ALPHABET:
                expanded_set.add(pre + ch + suf)
        elif b == 2:
            i1 = t.index(" ")
            i2 = t.index(" ", i1 + 1)
            p0, p1, p2 = t[:i1], t[i1 + 1 : i2], t[i2 + 1 :]
            for c1 in STD_ALPHABET:
                mid = p0 + c1 + p1
                for c2 in STD_ALPHABET:
                    expanded_set.add(mid + c2 + p2)
        else:
            raise AssertionError(f"Unexpected blank count {b}")

    expanded_keys = sorted(expanded_set)
    concat_str = "".join(expanded_keys)
    out_file = WORK_DIR / "tableau_all_2d_shifts_stride97.alpha"
    out_file.write_text(concat_str, encoding="ascii")
    meta = {
        "raw_configs": raw_count,
        "per_grid_unique_templates": per_grid_unique,
        "unique_templates_total": len(templates),
        "templates_by_blank_count": blank_hist,
        "expanded_unique_97char_keys": len(expanded_keys),
        "concat_sha256": hashlib.sha256(concat_str.encode("ascii")).hexdigest(),
    }
    return out_file, meta, expanded_keys


def collect_corpora(shifts_file: Path) -> list[tuple[str, int, Path]]:
    streams: list[tuple[str, int, Path]] = []

    sc_dir = HERE.parent / "sculpture_text_rk" / "streams"
    for name in [
        "left_rows",
        "left_cols",
        "right_rows",
        "right_cols",
        "screen_rows",
        "k123_pt_carved",
        "k123_pt_intended",
    ]:
        p = sc_dir / f"{name}.alpha"
        assert p.is_file(), f"Missing {p}"
        streams.append((f"sculpture/{name}", 1, p))

    c1_dir = TEMP_BASE / "carter_volume_rk_cache"
    for fn in ["carter_vol1_clean.alpha", "carter_vol1_raw_djvu.alpha"]:
        p = c1_dir / fn
        assert p.is_file(), f"Missing {p}"
        streams.append((f"carter_v1/{fn[:-6]}", 1, p))

    c23_dir = TEMP_BASE / "carter_vol23_cache"
    for name in [
        "vol2_doran_1927",
        "vol2_cassell_1927",
        "vol3_cassell_1933_ignca",
        "vol3_cassell_1933_dli106169",
        "vol3_cassell_1933_dli77360",
    ]:
        p = c23_dir / f"{name}.clean.alpha"
        assert p.is_file(), f"Missing {p}"
        streams.append((f"carter_v23/{name}", 1, p))

    cj_dir = TEMP_BASE / "carter_journals_cache"
    cj_manifest = json.loads((HERE.parent / "carter_journals_rk" / "corpus_manifest.json").read_text(encoding="utf-8"))
    for name in list(cj_manifest["pages"]) + ["all_pages"]:
        p = cj_dir / f"{name}.alpha"
        assert p.is_file(), f"Missing {p}"
        streams.append((f"carter_journals/{name}", 1, p))

    bd_dir = TEMP_BASE / "berlin_docs_cache"
    bd_manifest = json.loads((HERE.parent / "berlin_docs_rk" / "corpus_manifest.json").read_text(encoding="utf-8"))
    for name in bd_manifest["texts"]:
        p = bd_dir / f"{name}.alpha"
        assert p.is_file(), f"Missing {p}"
        streams.append((f"berlin_docs/{name}", 1, p))

    streams.append(("tableau_2d_shifts/all_expanded", 97, shifts_file))
    return streams


def run_mixed_batch(mixed_exe: Path, batch_cts: list[tuple[str, str]], manifest_path: Path) -> dict:
    batch_file = WORK_DIR / "batch_cts.tsv"
    batch_file.write_text(
        "".join(f"{tag}\t{ct}\n" for tag, ct in batch_cts),
        encoding="utf-8",
    )
    out_json = WORK_DIR / "mixed_batch_out.json"
    subprocess.run(
        [
            str(mixed_exe),
            "--batch-cts",
            str(batch_file),
            "--std-alpha",
            STD_ALPHABET,
            "--kry-alpha",
            KRYPTOS_ALPHABET,
            "--crib-pt",
            CRIB_PT_24,
            "--maps",
            str(MAPS_92_TSV),
            "--manifest",
            str(manifest_path),
            "--threads",
            str(THREADS),
            "--out",
            str(out_json),
        ],
        check=True,
    )
    return json.loads(out_json.read_text(encoding="utf-8"))


def make_synthetic_pt(rng: random.Random) -> str:
    filler = [rng.choice(STD_ALPHABET) for _ in range(97)]
    for idx, ch in CRIB_CHARS.items():
        filler[idx] = ch
    pt = "".join(filler)
    assert check_cribs(pt) == (24, 24)
    return pt


def verify_pigeonhole_oracle(mixed_exe: Path, full_maps: list[dict], models: list[dict]) -> None:
    """Verify Rust pigeonhole BC>=9 batch scanner matches naive Python brute force 100%, including perturbed 9/11 & 10/11 cases."""
    rng = random.Random(2026120899)
    sample_text = "".join(rng.choice(STD_ALPHABET) for _ in range(110))  # 14 windows
    p_txt = WORK_DIR / "oracle_test.alpha"
    p_txt.write_text(sample_text, encoding="ascii")
    p_man = WORK_DIR / "oracle_manifest.tsv"
    p_man.write_text(f"oracle\t1\t{p_txt}\n", encoding="utf-8")

    # Plant a 9/11 perturbed ciphertext (2 errors in BC) and a clean 11/11 ciphertext
    pt1 = make_synthetic_pt(rng)
    ct_11 = encrypt_mixed_97(pt1, sample_text[5:102], full_maps[3], models[7], 19)
    pt2 = list(pt1)
    pt2[64] = STD_ALPHABET[(STD_ALPHABET.index(pt2[64]) + 1) % 26]
    pt2[71] = STD_ALPHABET[(STD_ALPHABET.index(pt2[71]) + 1) % 26]
    ct_9 = encrypt_mixed_97("".join(pt2), sample_text[9:106], full_maps[12], models[1], 4)

    batch = [("k4", K4_CIPHERTEXT), ("ct11", ct_11), ("ct9", ct_9)]
    res = run_mixed_batch(mixed_exe, batch, p_man)
    for ci, (tag, ct_test) in enumerate(batch):
        r_entry = res["results"][ci]
        assert r_entry["tag"] == tag
        assert len(r_entry["top_ge9_hits"]) < 30
        rust_set = {
            (h["offset"], h["map_id"], h["model_id"], h["d"], h["bc"], h["ene"])
            for h in r_entry["top_ge9_hits"]
        }
        py_set = set()
        for off in range(len(sample_text) - 96):
            kw = sample_text[off : off + 97]
            for mf in full_maps:
                for mdl in models:
                    for d in range(26):
                        pt = decrypt_mixed_97(ct_test, kw, mf, mdl, d)
                        bc = sum(1 for i in range(11) if pt[63 + i] == CRIB_CHARS[63 + i])
                        if bc >= 9:
                            ene = sum(1 for i in range(13) if pt[21 + i] == CRIB_CHARS[21 + i])
                            py_set.add((off, mf["id"], mdl["id"], d, bc, ene))
        assert rust_set == py_set, f"Oracle mismatch on {tag}: rust={rust_set} vs py={py_set}"


def main() -> None:
    t_start = time.time()
    cat = build_route_catalog()
    full_maps = cat["unique_maps"]
    assert len(full_maps) == 92
    models = build_24_models_py()

    print("[1/5] Verifying 2,208 mixed-tableau roundtrips & compiling Rust binaries...", flush=True)
    verify_all_2208_roundtrips(full_maps, models)
    mixed_exe, sr_stride_exe = compile_rust_binaries()
    verify_pigeonhole_oracle(mixed_exe, full_maps, models)
    print("      PASS: roundtrips, stride-1 parity, and batch pigeonhole BC>=9 oracle verified.", flush=True)

    print("[2/5] Generating all 2D shifted right-tableau keys (4 grids x all shifts x 4 symmetries)...", flush=True)
    shifts_file, shifts_meta, expanded_keys = build_shifted_tableau_keys()
    print(
        f"      Templates: {shifts_meta['unique_templates_total']} -> Expanded unique 97-char keys: {shifts_meta['expanded_unique_97char_keys']}",
        flush=True,
    )

    corpora = collect_corpora(shifts_file)
    manifest_path = WORK_DIR / "all_corpora.tsv"
    manifest_path.write_text(
        "".join(f"{name}\t{stride}\t{path}\n" for name, stride, path in corpora),
        encoding="utf-8",
    )

    # ── Part A: Batch scan Real K4 + 12 Blinded Positives + 20 Shuffles in a single stream pass ──
    print("[3/5] Running Part A single-pass batch scan (Real K4 + 12 blinded positives + 20 shuffles)...", flush=True)
    rng = random.Random(SEED)
    stream_texts = [(name, stride, path.read_text(encoding="ascii")) for name, stride, path in corpora]

    batch_cts: list[tuple[str, str]] = [("k4", K4_CIPHERTEXT)]
    pos_truths: list[dict] = []
    for case_idx in range(12):
        mdl = models[(case_idx * 4 + rng.randrange(4)) % 24]
        mf = rng.choice(full_maps)
        s_idx = (case_idx * 3) % len(stream_texts)
        s_name, s_stride, s_txt = stream_texts[s_idx]
        n_w = (len(s_txt) - 97) // s_stride + 1
        off = rng.randrange(n_w) * s_stride
        d = rng.randrange(26)
        kw = s_txt[off : off + 97]
        pt_true = make_synthetic_pt(rng)
        ct_syn = encrypt_mixed_97(pt_true, kw, mf, mdl, d)
        batch_cts.append((f"pos_{case_idx}", ct_syn))
        pos_truths.append(
            {
                "case": case_idx,
                "stream": s_name,
                "offset": off,
                "map_id": mf["id"],
                "model": mdl["label"],
                "d": d,
                "pt_true": pt_true,
                "ct_syn": ct_syn,
            }
        )

    for s in range(N_SHUFFLES_PART_A):
        shuf_list = list(K4_CIPHERTEXT)
        random.Random(SEED + 1000 + s).shuffle(shuf_list)
        batch_cts.append((f"shuf_{s}", "".join(shuf_list)))

    batch_out = run_mixed_batch(mixed_exe, batch_cts, manifest_path)
    res_by_tag = {r["tag"]: r for r in batch_out["results"]}

    part_a_k4 = res_by_tag["k4"]
    part_a_k4["windows_per_job"] = batch_out["windows_per_job"]
    part_a_k4["num_jobs"] = batch_out["num_jobs"]
    part_a_k4["evaluations_per_ct"] = batch_out["evaluations_per_ct"]
    part_a_k4["batch_elapsed_sec"] = batch_out["elapsed_sec"]

    if part_a_k4["top_ge9_hits"]:
        h0 = part_a_k4["top_ge9_hits"][0]
        kw0 = stream_texts[h0["stream_idx"]][2][h0["offset"] : h0["offset"] + 97]
        pt0 = decrypt_mixed_97(K4_CIPHERTEXT, kw0, full_maps[h0["map_id"]], models[h0["model_id"]], h0["d"])
        assert encrypt_mixed_97(pt0, kw0, full_maps[h0["map_id"]], models[h0["model_id"]], h0["d"]) == K4_CIPHERTEXT
        part_a_k4["holdout_top1_verified_cribs"] = check_cribs(pt0)

    part_a_positives = []
    for tr in pos_truths:
        pr = res_by_tag[f"pos_{tr['case']}"]
        assert pr["bc11_count"] >= 1, f"Part A positive {tr['case']} missed BC=11!"
        top1 = pr["bc11_hits"][0]
        top1_kw = stream_texts[top1["stream_idx"]][2][top1["offset"] : top1["offset"] + 97]
        pt_pred = decrypt_mixed_97(tr["ct_syn"], top1_kw, full_maps[top1["map_id"]], models[top1["model_id"]], top1["d"])
        assert encrypt_mixed_97(pt_pred, top1_kw, full_maps[top1["map_id"]], models[top1["model_id"]], top1["d"]) == tr["ct_syn"]
        ene_match = sum(1 for i in range(13) if pt_pred[21 + i] == tr["pt_true"][21 + i])
        unk73_match = sum(1 for i in range(97) if i not in CRIB_CHARS and pt_pred[i] == tr["pt_true"][i])
        part_a_positives.append(
            {
                "case": tr["case"],
                "planted_stream": tr["stream"],
                "planted_offset": tr["offset"],
                "planted_map_id": tr["map_id"],
                "planted_model": tr["model"],
                "planted_d": tr["d"],
                "bc11_candidates": pr["bc11_count"],
                "full24_candidates": pr["full24_count"],
                "holdout_ene_13": ene_match,
                "unknown_73_recovered": unk73_match,
                "exact_97_recovered": pt_pred == tr["pt_true"],
            }
        )

    part_a_shuffles = []
    for s in range(N_SHUFFLES_PART_A):
        sr = res_by_tag[f"shuf_{s}"]
        part_a_shuffles.append(
            {
                "shuffle_idx": s,
                "full24_count": sr["full24_count"],
                "bc11_count": sr["bc11_count"],
                "max_bc_ge9": sr["max_bc_ge9"],
                "holdout_top1_ene": sr["top_ge9_hits"][0]["ene"] if sr["top_ge9_hits"] else None,
            }
        )

    print(
        f"      Part A batch ({batch_out['elapsed_sec']:.2f}s): evals/ct={batch_out['evaluations_per_ct']:,}, "
        f"pos={sum(p['exact_97_recovered'] for p in part_a_positives)}/12, "
        f"K4 full24={part_a_k4['full24_count']}, K4 bc11={part_a_k4['bc11_count']}, K4 max_bc_ge9={part_a_k4['max_bc_ge9']}, "
        f"shuf bc11_sum={sum(x['bc11_count'] for x in part_a_shuffles)}",
        flush=True,
    )

    # ── Part B: All 2D Shifted Tableau Overlays x 92 Maps x Arbitrary Shared S_26 Alphabet ──
    def run_sr_stride97(ct_override: str | None = None, shuffle_seed: int | None = None, witnesses: int = 5) -> dict:
        cmd = [
            str(sr_stride_exe),
            "scan-maps",
            "--text",
            str(shifts_file),
            "--maps",
            str(MAPS_92_TSV),
            "--modes",
            "vig,beau,var",
            "--max-nodes",
            "2000000",
            "--max-witnesses",
            str(witnesses),
            "--threads",
            str(THREADS),
            "--stride",
            "97",
        ]
        if ct_override:
            cmd += ["--ct-override", ct_override]
        if shuffle_seed is not None:
            cmd += ["--shuffle-seed", str(shuffle_seed)]
        out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
        hits = [
            {"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "sat": j["sat"], "hits": j["sat_hits"]}
            for j in out["jobs"]
            if j["sat"] > 0
        ]
        return {
            "windows_per_map": out["windows_per_map"],
            "num_jobs": out["num_jobs"],
            "total_elapsed_sec": out["total_elapsed_sec"],
            "total_sat": out["total_sat"],
            "total_unsat": out["total_unsat"],
            "total_unknown": out["total_unknown"],
            "total_nodes": out["total_nodes"],
            "sat_jobs": hits,
        }

    print("[4/5] Running Part B positive controls (8 arbitrary-S26 2D-shifted tableau ciphertexts) & real K4 scan...", flush=True)
    part_b_positives = []
    for case_idx in range(8):
        key_idx = rng.randrange(len(expanded_keys))
        kw = expanded_keys[key_idx]
        mf = rng.choice(full_maps)
        mode = rng.choice(["vig", "beau", "var"])
        alpha_perm = list(string.ascii_uppercase)
        rng.shuffle(alpha_perm)
        r_map = {ch: i for i, ch in enumerate(alpha_perm)}
        d = rng.randrange(26)
        ct_arr = [rng.choice(string.ascii_uppercase) for _ in range(97)]
        for q, p_ch in enumerate(CRIB_PT_24):
            p_pos = 21 + q if q < 13 else 63 + (q - 13)
            k_ch = kw[mf["k_pos"][p_pos]]
            if mode == "vig":
                v = r_map[p_ch] + r_map[k_ch] + d
            elif mode == "beau":
                v = r_map[k_ch] - r_map[p_ch] - d
            else:
                v = r_map[p_ch] - r_map[k_ch] - d
            ct_arr[mf["c_pos"][p_pos]] = alpha_perm[v % 26]
        ct_syn = "".join(ct_arr)
        res_b = run_sr_stride97(ct_override=ct_syn, witnesses=5)
        expected_off = key_idx * 97
        recovered = any(
            j["map_id"] == mf["id"]
            and j["mode"] == mode
            and (j["sat"] > len(j["hits"]) or any(h["offset"] == expected_off for h in j["hits"]))
            for j in res_b["sat_jobs"]
        )
        assert recovered, f"Part B positive {case_idx} failed recovery!"
        part_b_positives.append(
            {
                "case": case_idx,
                "key_idx": key_idx,
                "expected_offset": expected_off,
                "map_id": mf["id"],
                "mode": mode,
                "recovered": recovered,
                "total_sat": res_b["total_sat"],
                "total_unknown": res_b["total_unknown"],
            }
        )

    part_b_k4 = run_sr_stride97()
    assert part_b_k4["windows_per_map"] == len(expanded_keys)
    assert part_b_k4["total_unknown"] == 0
    print(
        f"      Part B K4: keys={part_b_k4['windows_per_map']:,}, evals={part_b_k4['windows_per_map']*276:,}, sat={part_b_k4['total_sat']}, unknown={part_b_k4['total_unknown']} ({part_b_k4['total_elapsed_sec']:.2f}s)",
        flush=True,
    )

    print(f"[5/5] Running Part B {N_SHUFFLES_PART_B} shuffle controls...", flush=True)
    part_b_shuffles = []
    for s in range(N_SHUFFLES_PART_B):
        sr_s = run_sr_stride97(shuffle_seed=SEED + 2000 + s)
        part_b_shuffles.append(
            {
                "shuffle_idx": s,
                "total_sat": sr_s["total_sat"],
                "total_unknown": sr_s["total_unknown"],
            }
        )
    print(
        f"      Part B shuffles done: shuffles_with_sat={sum(x['total_sat'] > 0 for x in part_b_shuffles)}/{N_SHUFFLES_PART_B}, total_sat={sum(x['total_sat'] for x in part_b_shuffles)}",
        flush=True,
    )

    summary = {
        "seed": SEED,
        "threads": THREADS,
        "total_wall_sec": round(time.time() - t_start, 3),
        "corpora_summary": [
            {
                "idx": idx,
                "name": name,
                "stride": stride,
                "chars": path.stat().st_size,
                "windows": (path.stat().st_size - 97) // stride + 1,
            }
            for idx, (name, stride, path) in enumerate(corpora)
        ],
        "part_a_mixed_header_body": {
            "num_models": len(models),
            "models": [m["label"] for m in models],
            "num_maps": len(full_maps),
            "positive_controls_recovered": f"{sum(p['exact_97_recovered'] for p in part_a_positives)}/{len(part_a_positives)}",
            "positive_controls": part_a_positives,
            "k4": part_a_k4,
            "shuffle_controls": {
                "n": N_SHUFFLES_PART_A,
                "shuffles_with_full24": sum(x["full24_count"] > 0 for x in part_a_shuffles),
                "total_full24": sum(x["full24_count"] for x in part_a_shuffles),
                "shuffles_with_bc11": sum(x["bc11_count"] > 0 for x in part_a_shuffles),
                "total_bc11": sum(x["bc11_count"] for x in part_a_shuffles),
                "runs": part_a_shuffles,
            },
        },
        "part_b_tableau_all_2d_shifts_any_alphabet": {
            "tableau_shifts_meta": shifts_meta,
            "positive_controls_recovered": f"{sum(p['recovered'] for p in part_b_positives)}/{len(part_b_positives)}",
            "positive_controls": part_b_positives,
            "k4": part_b_k4,
            "shuffle_controls": {
                "n": N_SHUFFLES_PART_B,
                "shuffles_with_sat": sum(x["total_sat"] > 0 for x in part_b_shuffles),
                "total_sat": sum(x["total_sat"] for x in part_b_shuffles),
                "total_unknown": sum(x["total_unknown"] for x in part_b_shuffles),
                "runs": part_b_shuffles,
            },
        },
    }
    out_file = HERE / "results.json"
    out_file.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"DONE in {summary['total_wall_sec']}s -> {out_file}", flush=True)


if __name__ == "__main__":
    main()
