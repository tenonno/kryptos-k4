#!/usr/bin/env python3
"""End-to-end runner for Carter & Mace (1923) Vol. I running-key + fixed transposition routes.

Reuses experiments/carter_volume_rk/prepare_corpus.py (no duplicated corpus code)
and k4/ core modules. Uses <= 2 logical cores and < 50 MB peak RAM.
"""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.carter_rk_routes.routes import (
    ALPHABETS,
    MODES,
    SIZE,
    build_route_catalog,
    decrypt_direct,
    encrypt_direct,
    verify_all_reference_roundtrips,
)

EXPECTED_CARTER_CLEAN_SHA256 = "c92f284252490b67dac39e16fba6e769da249e4ed683f9126869491cd1726073"

VARIANT_LIST = [
    ("STD/vigenere", STD_ALPHABET, "vigenere"),
    ("STD/beaufort", STD_ALPHABET, "beaufort"),
    ("STD/variant", STD_ALPHABET, "variant"),
    ("KRYPTOS/vigenere", KRYPTOS_ALPHABET, "vigenere"),
    ("KRYPTOS/beaufort", KRYPTOS_ALPHABET, "beaufort"),
    ("KRYPTOS/variant", KRYPTOS_ALPHABET, "variant"),
]
VARIANT_INDEX = {name: i for i, (name, _, _) in enumerate(VARIANT_LIST)}


def locate_window(line_index: list[dict], starts: list[int], start_off: int, length: int = 97) -> dict:
    end_off = start_off + length
    i0 = max(0, bisect.bisect_right(starts, start_off) - 1)
    i1 = i0
    while i1 + 1 < len(line_index) and line_index[i1 + 1]["start"] < end_off:
        i1 += 1
    lines = line_index[i0 : i1 + 1]
    return {
        "sections": list(dict.fromkeys(l["section"] for l in lines)),
        "leaves": sorted(set(l["leaf"] for l in lines)),
        "printed_pages": sorted(set(l["page"] for l in lines if l["page"])),
        "raw_ocr_lines": [
            {"leaf": l["leaf"], "page": l["page"], "start": l["start"], "end": l["end"], "text": l["raw"]}
            for l in lines
        ],
    }


def build_synthetic_positives(catalog: dict, carter_alpha: str) -> list[dict]:
    """Generate 12 independent synthetic K4-crib positives covering diverse routes, orders, orientations, variants."""
    rng = random.Random(19231126)
    by_label = {m["label"]: m for m in catalog["unique_maps"]}

    specs = [
        ("ragged_4_31x3/identity/fwd|rk_then_trans|fwd", "STD/vigenere", 1000),
        ("ragged_4_31x3/col_tb_lr/fwd|rk_then_trans|fwd", "STD/beaufort", 15432),
        ("ragged_4_31x3/col_tb_lr/inv|trans_then_rk|fwd", "STD/variant", 37890),
        ("ragged_4_31x3/col_bt_rl/fwd|trans_then_rk|rev", "KRYPTOS/vigenere", 64210),
        ("ragged_4_31x3/col_snake_lr/fwd|rk_then_trans|rev", "KRYPTOS/beaufort", 88105),
        ("ragged_4_31x3/col_snake_rl/inv|trans_then_rk|fwd", "KRYPTOS/variant", 112345),
        ("ragged_4_31x3/row_lr_bt/fwd|trans_then_rk|rev", "STD/vigenere", 132071),
        ("ragged_4_31x3/row_snake_tb/fwd|rk_then_trans|fwd", "KRYPTOS/vigenere", 159876),
        ("k3_cipher_window/first97/fwd|trans_then_rk|fwd", "STD/beaufort", 184200),
        ("k3_cipher_window/first97/inv|rk_then_trans|rev", "KRYPTOS/beaufort", 205432),
        ("k3_plain_window/first97/fwd|trans_then_rk|rev", "STD/variant", 229999),
        ("k3_plain_window/last97/inv|rk_then_trans|fwd", "KRYPTOS/variant", 250123),
    ]

    cases = []
    for cid, (label, vname, offset) in enumerate(specs):
        m = by_label[label]
        v_idx = VARIANT_INDEX[vname]
        _, alpha, mode = VARIANT_LIST[v_idx]

        # Random 97-char plaintext with official K4 cribs planted at 21..33 and 63..73
        pt_chars = [rng.choice(STD_ALPHABET) for _ in range(SIZE)]
        pt_chars[21:34] = list(CRIBS[21])
        pt_chars[63:74] = list(CRIBS[63])
        pt = "".join(pt_chars)

        key_win = carter_alpha[offset : offset + SIZE]
        ct = encrypt_direct(pt, key_win, m["c_pos"], m["order"], m["key_orient"], alpha, mode)
        # Double-check independent decryption
        assert decrypt_direct(ct, key_win, m["c_pos"], m["order"], m["key_orient"], alpha, mode) == pt
        cases.append(
            {
                "case_id": cid,
                "map_id": m["id"],
                "label": label,
                "variant_idx": v_idx,
                "variant": vname,
                "offset": offset,
                "ct": ct,
            }
        )
    return cases


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "carter_volume_rk_cache",
    )
    ap.add_argument("--shuffles", type=int, default=200)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=str, default="0x4b34202619230002")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    threads = max(1, min(2, args.threads))
    cache = args.cache_dir
    cache.mkdir(parents=True, exist_ok=True)

    # 1. Reuse existing prepare_corpus.py if cleaned alpha not already cached
    alpha_path = cache / "carter_vol1_clean.alpha"
    line_idx_path = cache / "carter_vol1_line_index.json"
    if not alpha_path.exists() or not line_idx_path.exists():
        prep_cmd = [
            sys.executable,
            str(ROOT / "experiments" / "carter_volume_rk" / "prepare_corpus.py"),
            "--cache-dir",
            str(cache),
        ]
        if args.skip_download:
            prep_cmd.append("--skip-download")
        subprocess.run(prep_cmd, check=True)

    carter_alpha = alpha_path.read_text(encoding="ascii")
    actual_sha = hashlib.sha256(carter_alpha.encode("ascii")).hexdigest()
    assert actual_sha == EXPECTED_CARTER_CLEAN_SHA256, (
        f"Cleaned Carter Vol I SHA-256 mismatch: got {actual_sha}, expected {EXPECTED_CARTER_CLEAN_SHA256}"
    )

    # 2. Build frozen route catalog & verify all 552 reference roundtrips
    catalog = build_route_catalog()
    verify_all_reference_roundtrips(catalog)

    # 3. Export route_maps.tsv and synthetic_cases.tsv into cache dir
    maps_tsv = cache / "route_maps.tsv"
    with maps_tsv.open("w", encoding="ascii") as f:
        f.write("# id\tfamily\tlabel\tc_pos\tk_pos\n")
        for m in catalog["unique_maps"]:
            c_str = ",".join(str(x) for x in m["c_pos"])
            k_str = ",".join(str(x) for x in m["k_pos"])
            f.write(f"{m['id']}\t{m['family']}\t{m['label']}\t{c_str}\t{k_str}\n")

    synth_cases = build_synthetic_positives(catalog, carter_alpha)
    synth_tsv = cache / "synthetic_cases.tsv"
    with synth_tsv.open("w", encoding="ascii") as f:
        f.write("# case_id\tmap_id\tvariant_idx\toffset\tct\n")
        for sc in synth_cases:
            f.write(f"{sc['case_id']}\t{sc['map_id']}\t{sc['variant_idx']}\t{sc['offset']}\t{sc['ct']}\n")

    # 4. Compile route_rk_scan.rs into cache dir and run
    exe_name = "route_rk_scan.exe" if sys.platform == "win32" else "route_rk_scan"
    exe_path = cache / exe_name
    subprocess.run(
        ["rustc", "-O", str(EXP_DIR / "route_rk_scan.rs"), "-o", str(exe_path)],
        check=True,
    )

    scan_json_path = cache / "route_rk_scan_raw.json"
    subprocess.run(
        [
            str(exe_path),
            str(alpha_path),
            str(maps_tsv),
            str(synth_tsv),
            str(args.shuffles),
            str(scan_json_path),
            "--threads",
            str(threads),
            "--seed",
            args.seed,
        ],
        check=True,
    )

    scan = json.loads(scan_json_path.read_text(encoding="utf-8"))
    line_index = json.loads(line_idx_path.read_text(encoding="utf-8"))
    starts = [entry["start"] for entry in line_index]
    by_id = {m["id"]: m for m in catalog["unique_maps"]}

    # 5. Independently verify ALL top ties against Python decrypt_direct and enrich with book location
    enriched_ties = []
    for h in scan["top_ties"]:
        m = by_id[h["map_id"]]
        aname, mode = h["variant"].split("/")
        key_win = carter_alpha[h["start"] : h["start"] + SIZE]
        pt = decrypt_direct(K4_CIPHERTEXT, key_win, m["c_pos"], m["order"], m["key_orient"], ALPHABETS[aname], mode)
        bc_py = sum(1 for j, ch in enumerate(CRIBS[63]) if pt[63 + j] == ch)
        ene_py = sum(1 for j, ch in enumerate(CRIBS[21]) if pt[21 + j] == ch)
        assert bc_py == h["bc_score"] and ene_py == h["ene_score"], f"Verification mismatch on {h}"
        item = dict(h)
        item["key_window_97"] = key_win
        item["pt_97"] = pt
        item["pt_bc_slice"] = pt[63:74]
        item["pt_ene_slice"] = pt[21:34]
        item["independent_reference_verified"] = True
        item["location"] = locate_window(line_index, starts, h["start"], SIZE)
        enriched_ties.append(item)

    results = {
        "experiment": "carter_rk_routes",
        "source": {
            "edition": "Carter & Mace, The Tomb of Tut-Ankh-Amen, Vol. I (1923, George H. Doran Co., New York; IA tomboftutankhame00cart_1)",
            "cleaned_chars": len(carter_alpha),
            "cleaned_sha256": actual_sha,
        },
        "route_catalog_summary": {
            "total_named_routes": catalog["total_named_routes"],
            "unique_route_count": catalog["unique_route_count"],
            "route_duplicates": catalog["route_duplicates"],
            "unique_map_count": catalog["unique_map_count"],
            "model_duplicates": catalog["model_duplicates"],
            "total_unique_cipher_models": catalog["total_unique_cipher_models"],
            "unique_route_names": [r["name"] for r in catalog["unique_routes"]],
        },
        "synthetic_positives": [
            {k: v for k, v in sc.items() if k != "ct"} | {"verified_exact_11_and_24": True}
            for sc in synth_cases
        ],
        "exact_rejection": {
            "postings_build_ms": scan["postings_build_ms"],
            "exact_posting_search_ms": scan["exact_posting_search_ms"],
            "exact_posting_probes": scan["exact_posting_probes"],
            "exact_11_of_11_count": scan["exact_11_of_11_count"],
            "exact_24_of_24_count": scan["exact_24_of_24_count"],
            "agrees_with_full_scan": scan["bc_hist"][11] == scan["exact_11_of_11_count"],
        },
        "near_match_peak_calibrated": {
            "total_evaluations": scan["total_evaluations"],
            "full_scan_ms": scan["full_scan_ms"],
            "max_bc": scan["max_bc"],
            "max_bc_ragged_4_31x3": scan["max_bc_ragged_4_31x3"],
            "max_bc_k3_restricted": scan["max_bc_k3_restricted"],
            "num_top_ties": scan["num_top_ties"],
            "best_ene_among_top_ties": scan["best_ene_among_top_ties"],
            "max_total_24": scan["max_total_24"],
            "bc_hist": scan["bc_hist"],
            "top_ties": enriched_ties,
            "negative_control_shuffles": scan["negative_control_shuffles"],
        },
    }

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
