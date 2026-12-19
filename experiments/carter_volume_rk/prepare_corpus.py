#!/usr/bin/env python3
"""Fetch and clean Howard Carter & A. C. Mace, The Tomb of Tut-Ankh-Amen, Vol. I (1923).

Primary source:
  1923 First US Edition (New York: George H. Doran Company), digitized from MIT Libraries
  by Internet Archive: https://archive.org/details/tomboftutankhame00cart_1
  Files: tomboftutankhame00cart_1_djvu.xml, tomboftutankhame00cart_1_djvu.txt,
         tomboftutankhame00cart_1_page_numbers.json

Secondary source (independent 1923 UK edition scan, for cross-checking top hits):
  1923 First UK Edition (London: Cassell and Company, Ltd.), digitized from Central
  Archaeological Library, New Delhi: https://archive.org/details/in.gov.ignca.17094
  File: 17094_djvu.txt

Comparable 1923 book negative control (public domain, Project Gutenberg #59783):
  G. Elliot Smith, Tutankhamen and the Discovery of His Tomb (London, 1923):
  https://www.gutenberg.org/cache/epub/59783/pg59783.txt

All downloaded third-party texts are kept in --cache-dir (outside the git repository)
so no large third-party data blobs are committed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

IA_DORAN_BASE = "https://archive.org/download/tomboftutankhame00cart_1/"
IA_IGNCA_BASE = "https://archive.org/download/in.gov.ignca.17094/"
PG_SMITH_URL = "https://www.gutenberg.org/cache/epub/59783/pg59783.txt"

SOURCES = {
    "tomboftutankhame00cart_1_djvu.xml": IA_DORAN_BASE + "tomboftutankhame00cart_1_djvu.xml",
    "tomboftutankhame00cart_1_djvu.txt": IA_DORAN_BASE + "tomboftutankhame00cart_1_djvu.txt",
    "tomboftutankhame00cart_1_page_numbers.json": IA_DORAN_BASE + "tomboftutankhame00cart_1_page_numbers.json",
    "17094_djvu.txt": IA_IGNCA_BASE + "17094_djvu.txt",
    "pg59783.txt": PG_SMITH_URL,
}

# Verified leaf ranges in tomboftutankhame00cart_1_djvu.xml (1-indexed leaf numbers)
SECTIONS = [
    ("Dedication", 13, 13, {13}),
    ("Preface", 15, 27, {15}),
    ("Introduction (Lady Burghclere)", 39, 80, {39}),
    ("Chapter I: The King and the Queen", 83, 94, {83}),
    ("Chapter II: The Valley and the Tomb", 97, 112, {97}),
    ("Chapter III: The Valley in Modern Times", 115, 132, {115}),
    ("Chapter IV: Our Prefatory Work at Thebes", 133, 146, {133}),
    ("Chapter V: The Finding of the Tomb", 149, 164, {149}),
    ("Chapter VI: A Preliminary Investigation", 167, 186, {167}),
    ("Chapter VII: A Survey of the Antechamber", 189, 208, {189}),
    ("Chapter VIII: Clearing the Antechamber", 211, 234, {211}),
    ("Chapter IX: Visitors and the Press", 239, 252, {239}),
    ("Chapter X: Work in the Laboratory", 255, 292, {255}),
    ("Chapter XI: The Opening of the Sealed Door", 295, 309, {295}),
    ("Appendix: Description of the Objects", 312, 380, set()),
]

RUNNING_HEADER_Y_MAX = 280


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_sources(cache_dir: Path, skip_download: bool = False) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for fname, url in SOURCES.items():
        p = cache_dir / fname
        # Support alternate local filenames if already downloaded
        if not p.exists() and fname == "tomboftutankhame00cart_1_djvu.txt":
            alt = cache_dir / "ia_doran_1923.txt"
            if alt.exists():
                p = alt
        if not p.exists() and fname == "17094_djvu.txt":
            alt = cache_dir / "ia_ignca_1923.txt"
            if alt.exists():
                p = alt
        if not p.exists():
            if skip_download:
                raise FileNotFoundError(f"Missing cached file {p} and --skip-download set")
            req = urllib.request.Request(url, headers={"User-Agent": "K4-Research-Audit/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            p.write_bytes(data)
            print(f"[fetch] {fname}: {len(data):,} bytes")
        paths[fname] = p
    return paths


def normalize_to_alpha(text: str) -> str:
    """Normalize ligatures/diacritics to ASCII base letters and keep only A-Z."""
    # Expand common ligatures explicitly before NFKD
    text = (
        text.replace("\u00e6", "ae")
        .replace("\u00c6", "AE")
        .replace("\u0153", "oe")
        .replace("\u0152", "OE")
        .replace("\ufb01", "fi")
        .replace("\ufb02", "fl")
        .replace("\ufb00", "ff")
        .replace("\ufb03", "ffi")
        .replace("\ufb04", "ffl")
    )
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed.upper() if "A" <= ch <= "Z")


def extract_lines_from_object(obj: ET.Element) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for line in obj.iter("LINE"):
        words = [w.text for w in line.iter("WORD") if w.text]
        if not words:
            continue
        coords = [w.attrib.get("coords", "") for w in line.iter("WORD")]
        ys = [int(c.split(",")[1]) for c in coords if len(c.split(",")) == 4]
        y_top = min(ys) if ys else 0
        out.append((y_top, " ".join(words)))
    out.sort(key=lambda x: x[0])
    return out


def extract_printed_page(header_text: str, fallback: str) -> str:
    m = re.match(r"^\s*(\d{1,3})\b", header_text)
    if m:
        return m.group(1)
    m = re.search(r"\b(\d{1,3})\s*$", header_text)
    if m:
        return m.group(1)
    return fallback


def is_standalone_noise(line: str) -> bool:
    """Return True if line has zero ASCII letters (e.g., stray OCR punctuation or lone page number)."""
    return not any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in line)


def build_whole_volume_clean(
    xml_path: Path, page_numbers_path: Path
) -> tuple[str, list[dict], dict]:
    """Extract whole-volume cleaned A-Z stream and line-level location index.

    Editorial & layout conventions:
      1. Scope: Dedication, Preface, Introduction (Lady Burghclere), Chapters I-XI,
         and Appendix (Description of the Objects) from the 1923 Doran Vol. I scan.
         Excludes front/back covers, library stamps, title/copyright pages, Table of
         Contents, List of Illustrations, chapter half-title divider leaves, blank
         verso leaves, interleaved photographic plate leaves, and back-of-book Index.
      2. Leaf inclusion rule: within each section's leaf span, include the section's
         opening leaf (explicitly listed) plus every leaf having a running page header
         at y < 280 px. This cleanly excludes all interleaved plate leaves (which have
         no running header) while preserving short chapter-ending text pages.
      3. Running headers: every line with y < 280 px is stripped (and used only to
         record the printed page number).
      4. Standalone non-alphabetic OCR noise lines are stripped.
      5. Hyphenated line/page breaks (e.g., 'anx-\\niously', 'Novem¬\\nber') rejoin
         automatically when stripping non-letters after header/plate removal.
      6. Unicode ligatures and diacritics are decomposed to ASCII base letters;
         only A-Z are retained. No manual OCR typo edits are made so the extraction
         is 100% deterministic from the public Internet Archive XML.
    """
    pn_data = json.loads(page_numbers_path.read_text(encoding="utf-8"))
    leaf_to_page = {p["leafNum"]: p.get("pageNumber", "") for p in pn_data.get("pages", [])}

    tree = ET.parse(xml_path)
    objs = list(tree.getroot().iter("OBJECT"))

    alpha_chunks: list[str] = []
    line_index: list[dict] = []
    section_spans: list[dict] = []
    cursor = 0
    leaves_kept = 0
    leaves_skipped_in_span = 0
    headers_stripped = 0

    for sec_name, start_leaf, end_leaf, opening_leaves in SECTIONS:
        sec_start = cursor
        sec_leaves = 0
        for leaf_num in range(start_leaf, end_leaf + 1):
            lines = extract_lines_from_object(objs[leaf_num - 1])
            if not lines:
                leaves_skipped_in_span += 1
                continue
            has_running_header = any(y < RUNNING_HEADER_Y_MAX for y, _ in lines)
            if not has_running_header and leaf_num not in opening_leaves:
                leaves_skipped_in_span += 1
                continue

            leaves_kept += 1
            sec_leaves += 1
            printed_page = leaf_to_page.get(leaf_num, "")
            kept_lines: list[tuple[int, str]] = []
            for y, text in lines:
                if y < RUNNING_HEADER_Y_MAX:
                    headers_stripped += 1
                    printed_page = extract_printed_page(text, printed_page)
                    continue
                if is_standalone_noise(text):
                    continue
                kept_lines.append((y, text))

            for line_i, (y, text) in enumerate(kept_lines):
                cleaned = normalize_to_alpha(text)
                if not cleaned:
                    continue
                line_index.append(
                    {
                        "start": cursor,
                        "end": cursor + len(cleaned),
                        "section": sec_name,
                        "leaf": leaf_num,
                        "page": printed_page,
                        "y": y,
                        "raw": text,
                    }
                )
                alpha_chunks.append(cleaned)
                cursor += len(cleaned)

        section_spans.append(
            {
                "section": sec_name,
                "start": sec_start,
                "end": cursor,
                "chars": cursor - sec_start,
                "leaves_kept": sec_leaves,
            }
        )

    full_alpha = "".join(alpha_chunks)
    meta = {
        "total_chars": len(full_alpha),
        "cleaned_sha256": sha256_bytes(full_alpha.encode("ascii")),
        "leaves_kept": leaves_kept,
        "leaves_skipped_in_span": leaves_skipped_in_span,
        "headers_stripped": headers_stripped,
        "running_header_y_max": RUNNING_HEADER_Y_MAX,
        "sections": section_spans,
    }
    return full_alpha, line_index, meta


def clean_gutenberg_text(path: Path) -> tuple[str, str]:
    """Strip Project Gutenberg header/footer boilerplate and normalize to A-Z."""
    raw = path.read_text(encoding="utf-8", errors="replace")
    start_m = re.search(r"\*\*\*\s*START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw)
    end_m = re.search(r"\*\*\*\s*END OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", raw)
    body = raw[start_m.end() if start_m else 0 : end_m.start() if end_m else len(raw)]
    cleaned = normalize_to_alpha(body)
    return cleaned, sha256_bytes(cleaned.encode("ascii"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(tempfile.gettempdir()) / "carter_volume_rk_cache",
    )
    ap.add_argument("--skip-download", action="store_true")
    args = ap.parse_args()

    paths = ensure_sources(args.cache_dir, skip_download=args.skip_download)

    full_alpha, line_index, meta = build_whole_volume_clean(
        paths["tomboftutankhame00cart_1_djvu.xml"],
        paths["tomboftutankhame00cart_1_page_numbers.json"],
    )

    # Also build raw unfiltered djvu.txt A-Z stream for sensitivity check
    raw_djvu_txt = paths["tomboftutankhame00cart_1_djvu.txt"].read_text(
        encoding="utf-8", errors="replace"
    )
    raw_djvu_alpha = normalize_to_alpha(raw_djvu_txt)

    # Clean comparable 1923 book control (G. Elliot Smith, PG #59783)
    smith_alpha, smith_sha = clean_gutenberg_text(paths["pg59783.txt"])

    # Save cleaned streams & location index into cache_dir (NOT in git repo)
    (args.cache_dir / "carter_vol1_clean.alpha").write_text(full_alpha, encoding="ascii")
    (args.cache_dir / "carter_vol1_raw_djvu.alpha").write_text(raw_djvu_alpha, encoding="ascii")
    (args.cache_dir / "carter_vol1_line_index.json").write_text(
        json.dumps(line_index), encoding="utf-8"
    )
    (args.cache_dir / "smith_1923_clean.alpha").write_text(smith_alpha, encoding="ascii")

    manifest = {
        "source_files": {
            name: {
                "url": SOURCES[name],
                "bytes": p.stat().st_size,
                "sha256": sha256_file(p),
            }
            for name, p in paths.items()
        },
        "whole_volume_clean": meta,
        "raw_djvu_alpha": {
            "total_chars": len(raw_djvu_alpha),
            "cleaned_sha256": sha256_bytes(raw_djvu_alpha.encode("ascii")),
        },
        "smith_1923_control": {
            "title": "G. Elliot Smith, Tutankhamen and the Discovery of His Tomb (1923, PG #59783)",
            "url": PG_SMITH_URL,
            "total_chars": len(smith_alpha),
            "cleaned_sha256": smith_sha,
        },
    }

    # Verify famous breach passage is intact without running header splice!
    breach_probe = "INQUIREDANXIOUSLYCANYOUSEEANYTHINGITWASALLICOULDDOTOGETOUTTHEWORDSYESWONDERFULTHINGS"
    breach_idx = full_alpha.find(breach_probe)
    manifest["sanity_checks"] = {
        "breach_passage_intact_across_p141_p142_break": breach_idx != -1,
        "breach_passage_offset": breach_idx,
    }

    (args.cache_dir / "corpus_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"Whole-volume cleaned chars: {meta['total_chars']:,}")
    print(f"Whole-volume cleaned SHA256: {meta['cleaned_sha256']}")
    print(f"Leaves kept: {meta['leaves_kept']} | Skipped in span: {meta['leaves_skipped_in_span']} | Headers stripped: {meta['headers_stripped']}")
    print(f"Breach passage intact across p.141->142 break: {breach_idx != -1} (offset {breach_idx})")
    print(f"Raw djvu.txt A-Z chars: {len(raw_djvu_alpha):,} (SHA256: {manifest['raw_djvu_alpha']['cleaned_sha256']})")
    print(f"G. Elliot Smith 1923 control chars: {len(smith_alpha):,} (SHA256: {smith_sha})")
    print("\nSection breakdown:")
    for s in meta["sections"]:
        print(f"  {s['section']:45s}  {s['chars']:7,d} chars  ({s['leaves_kept']:2d} leaves)  [{s['start']}..{s['end']})")


if __name__ == "__main__":
    main()
