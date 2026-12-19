#!/usr/bin/env python3
"""End-to-end reproducible runner for the Carter & Mace (1923) Vol. I running-key experiment.

Reproduces:
  1. Source fetch & cleaning (via prepare_corpus.py) into --cache-dir (outside git).
  2. Compilation of rk_scan.rs (Rust stdlib only, <= 2 logical cores) into --cache-dir.
  3. Full-volume scan of Carter & Mace (1923) Vol. I (Doran US 1st ed.) + 1,000
     ciphertext-multiplicity-preserving shuffles calibrating the entire optimized statistic.
  4. Sensitivity scan on unfiltered Doran djvu.txt A-Z stream.
  5. Cross-edition scan on London Cassell 1923 Vol. I (in.gov.ignca.17094).
  6. Comparable 1923 book control scan (G. Elliot Smith, PG #59783).
  7. Independent Python cross-verification of all top ties against k4.ciphers & k4.data,
     plus exact location-aware mapping (section, leaf, printed page, raw OCR lines).
  8. Compact JSON summary written to experiments/carter_volume_rk/results.json.
"""

from __future__ import annotations

import argparse
import bisect
import json
import subprocess
import sys
import tempfile
from pathlib import Path

EXP_DIR = Path(__file__).resolve().parent
ROOT = EXP_DIR.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from k4 import (
    CRIBS,
    K4_CIPHERTEXT,
    KRYPTOS_ALPHABET,
    STD_ALPHABET,
    beaufort_decrypt,
    variant_beaufort_decrypt,
    vigenere_decrypt,
)

DECRYPT_FN = {
    "vigenere": vigenere_decrypt,
    "beaufort": beaufort_decrypt,
    "variant": variant_beaufort_decrypt,
}
ALPHAS = {"STD": STD_ALPHABET, "KRYPTOS": KRYPTOS_ALPHABET}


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
        "ia_page_urls": [
            f"https://archive.org/details/tomboftutankhame00cart_1/page/n{leaf - 1}/mode/1up"
            for leaf in sorted(set(l["leaf"] for l in lines))
        ],
        "raw_ocr_lines": [
            {"leaf": l["leaf"], "page": l["page"], "start": l["start"], "end": l["end"], "text": l["raw"]}
            for l in lines
        ],
    }


def verify_and_enrich_hits(hits: list[dict], line_index: list[dict], starts: list[int]) -> list[dict]:
    enriched = []
    for h in hits:
        aname, mode = h["variant"].split("/")
        pt_py = DECRYPT_FN[mode](K4_CIPHERTEXT, h["key_97"], ALPHAS[aname])
        assert pt_py == h["pt_97"], f"Python/Rust plaintext mismatch at offset {h['start']}"
        bc_py = sum(1 for j, ch in enumerate(CRIBS[63]) if pt_py[63 + j] == ch)
        ene_py = sum(1 for j, ch in enumerate(CRIBS[21]) if pt_py[21 + j] == ch)
        assert bc_py == h["bc_score"] and ene_py == h["ene_score"], "Crib score mismatch!"
        item = dict(h)
        item["pt_bc_slice"] = pt_py[63:74]
        item["pt_ene_slice"] = pt_py[21:34]
        item["python_verified"] = True
        item["location"] = locate_window(line_index, starts, h["start"], 97)
        enriched.append(item)
    return enriched


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "carter_volume_rk_cache",
    )
    ap.add_argument("--shuffles", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--seed", type=str, default="0x4b34ca17e1231923")
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    threads = max(1, min(2, args.threads))
    cache = args.cache_dir
    cache.mkdir(parents=True, exist_ok=True)

    # 1. Prepare corpus
    prep_cmd = [sys.executable, str(EXP_DIR / "prepare_corpus.py"), "--cache-dir", str(cache)]
    if args.skip_download:
        prep_cmd.append("--skip-download")
    subprocess.run(prep_cmd, check=True)

    # Also write raw IGNCA A-Z stream for secondary 1923 UK edition check
    sys.path.insert(0, str(EXP_DIR))
    import prepare_corpus as pc

    ignca_path = cache / "17094_djvu.txt"
    if not ignca_path.exists():
        ignca_path = cache / "ia_ignca_1923.txt"
    ignca_alpha = pc.normalize_to_alpha(ignca_path.read_text(encoding="utf-8", errors="replace"))
    (cache / "ignca_1923_raw.alpha").write_text(ignca_alpha, encoding="ascii")
    ignca_sha = pc.sha256_bytes(ignca_alpha.encode("ascii"))

    # 2. Compile Rust scanner into cache dir
    exe_name = "rk_scan.exe" if sys.platform == "win32" else "rk_scan"
    exe_path = cache / exe_name
    subprocess.run(
        ["rustc", "-O", str(EXP_DIR / "rk_scan.rs"), "-o", str(exe_path)],
        check=True,
    )

    # 3. Run scans
    def run_scan(alpha_file: Path, n_shuf: int, out_file: Path) -> dict:
        subprocess.run(
            [
                str(exe_path),
                str(alpha_file),
                str(n_shuf),
                str(out_file),
                "--threads",
                str(threads),
                "--seed",
                args.seed,
            ],
            check=True,
        )
        return json.loads(out_file.read_text(encoding="utf-8"))

    primary = run_scan(cache / "carter_vol1_clean.alpha", args.shuffles, cache / "carter_vol1_clean_scan.json")
    raw_doran = run_scan(cache / "carter_vol1_raw_djvu.alpha", 0, cache / "carter_vol1_raw_scan.json")
    ignca_uk = run_scan(cache / "ignca_1923_raw.alpha", 0, cache / "ignca_1923_scan.json")
    smith_ctrl = run_scan(cache / "smith_1923_clean.alpha", 0, cache / "smith_1923_scan.json")

    manifest = json.loads((cache / "corpus_manifest.json").read_text(encoding="utf-8"))
    line_index = json.loads((cache / "carter_vol1_line_index.json").read_text(encoding="utf-8"))
    starts = [entry["start"] for entry in line_index]

    # 4. Cross-verify and enrich primary top ties & best_total_24_hits
    primary_top_ties = verify_and_enrich_hits(primary["top_ties"], line_index, starts)
    primary_best_24 = verify_and_enrich_hits(primary["best_total_24_hits"], line_index, starts)

    results = {
        "experiment": "carter_volume_rk",
        "k4_constants": {
            "ciphertext_len": len(K4_CIPHERTEXT),
            "berlincock_0idx": [63, 74],
            "eastnortheast_0idx": [21, 34],
            "ranking_rule": "Rank strictly by BERLINCLOCK (0-based 63..73, len 11); report all top ties' EASTNORTHEAST (0-based 21..33, len 13) scores; both blocks treated as exploratory, not newly blind.",
        },
        "corpus_manifest": manifest,
        "primary_doran_1923_clean": {
            "text_len": primary["text_len"],
            "num_unique_windows": primary["num_unique_windows"],
            "num_oriented_windows": primary["num_oriented_windows"],
            "num_total_evaluations": primary["num_total_evaluations"],
            "scan_ms": primary["scan_ms"],
            "max_bc": primary["max_bc"],
            "num_top_ties": primary["num_top_ties"],
            "num_unique_top_tie_windows": primary["num_unique_top_tie_windows"],
            "best_ene_among_top_ties": primary["best_ene_among_top_ties"],
            "max_total_24": primary["max_total_24"],
            "unique_windows_by_best_bc": primary["unique_windows_by_best_bc"],
            "per_variant_orientation": primary["series"],
            "top_ties": primary_top_ties,
            "best_total_24_hits": primary_best_24,
            "negative_control_shuffles": primary["negative_control_shuffles"],
        },
        "sensitivity_doran_1923_raw_djvu": {
            "text_len": raw_doran["text_len"],
            "num_unique_windows": raw_doran["num_unique_windows"],
            "max_bc": raw_doran["max_bc"],
            "num_top_ties": raw_doran["num_top_ties"],
            "num_unique_top_tie_windows": raw_doran["num_unique_top_tie_windows"],
            "best_ene_among_top_ties": raw_doran["best_ene_among_top_ties"],
            "max_total_24": raw_doran["max_total_24"],
        },
        "secondary_cassell_1923_uk_ignca": {
            "source_url": "https://archive.org/details/in.gov.ignca.17094",
            "cleaned_alpha_sha256": ignca_sha,
            "text_len": ignca_uk["text_len"],
            "num_unique_windows": ignca_uk["num_unique_windows"],
            "max_bc": ignca_uk["max_bc"],
            "num_top_ties": ignca_uk["num_top_ties"],
            "num_unique_top_tie_windows": ignca_uk["num_unique_top_tie_windows"],
            "best_ene_among_top_ties": ignca_uk["best_ene_among_top_ties"],
            "max_total_24": ignca_uk["max_total_24"],
        },
        "negative_control_book_smith_1923": {
            "title": "G. Elliot Smith, Tutankhamen and the Discovery of His Tomb (1923, PG #59783)",
            "source_url": "https://www.gutenberg.org/cache/epub/59783/pg59783.txt",
            "text_len": smith_ctrl["text_len"],
            "num_unique_windows": smith_ctrl["num_unique_windows"],
            "max_bc": smith_ctrl["max_bc"],
            "num_top_ties": smith_ctrl["num_top_ties"],
            "num_unique_top_tie_windows": smith_ctrl["num_unique_top_tie_windows"],
            "best_ene_among_top_ties": smith_ctrl["best_ene_among_top_ties"],
            "max_total_24": smith_ctrl["max_total_24"],
        },
    }

    out_path = EXP_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[done] Wrote {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
