#!/usr/bin/env python3
"""Fetch, verify, normalize, and audit the 3 preselected historical sources/representations.

All raw downloaded files and normalized streams are cached strictly outside git in
%TEMP%/k4_sources_rk_cache. Only the provenance manifest (`source_manifest.json`)
is written under experiments/running_key_followup/sources/.
"""

from __future__ import annotations

import difflib
import hashlib
import html
import json
import os
import re
import sys
import tempfile
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.carter_volume_rk.prepare_corpus import (
    RUNNING_HEADER_Y_MAX,
    SECTIONS as DORAN_SECTIONS,
    normalize_to_alpha,
)

OUT_DIR = Path(__file__).resolve().parent
MANIFEST_PATH = OUT_DIR / "source_manifest.json"
CACHE_DIR = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "k4_sources_rk_cache"
USER_AGENT = "K4SourcesAudit/1.0 (academic public-domain historical research)"

RAW_URLS: dict[str, str] = {
    "ike_1959.html": (
        "https://www.presidency.ucsb.edu/documents/"
        "remarks-the-cornerstone-laying-ceremony-for-the-central-intelligence-agency-building"
    ),
    "jfk_1961.html": (
        "https://www.presidency.ucsb.edu/documents/"
        "remarks-upon-presenting-award-allen-w-dulles"
    ),
    "tomboftutankhame00cart_1_djvu.xml": (
        "https://archive.org/download/tomboftutankhame00cart_1/tomboftutankhame00cart_1_djvu.xml"
    ),
    "tomboftutankhame01cart_djvu.xml": (
        "https://archive.org/download/tomboftutankhame01cart/tomboftutankhame01cart_djvu.xml"
    ),
    "tomboftutankhame01cart_djvu.txt": (
        "https://archive.org/download/tomboftutankhame01cart/tomboftutankhame01cart_djvu.txt"
    ),
    "17094_djvu.txt": (
        "https://archive.org/download/in.gov.ignca.17094/17094_djvu.txt"
    ),
}

# Standard abbreviations whose trailing period is NOT a sentence boundary.
ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|St|Sr|Jr|Vol|No|Nos|Ch|Chap|Fig|Pl|p|pp|vs|etc|cf|Capt|Col|Gen|Lt|Maj|Prof|Rev|Hon|Esq|Feb|Jan|Mar|Apr|Aug|Sept|Oct|Nov|Dec|A\.D|B\.C|i\.e|e\.g)\.",
    re.IGNORECASE,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_raw_files(cache_dir: Path = CACHE_DIR) -> dict[str, Path]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    # Check if carter_volume_rk already cached Doran/IGNCA in TEMP
    alt_dirs = [
        cache_dir,
        Path(os.environ.get("TEMP", tempfile.gettempdir())) / "carter_volume_rk_cache",
    ]
    paths: dict[str, Path] = {}
    for fname, url in RAW_URLS.items():
        target = cache_dir / fname
        if not target.exists():
            found = None
            for d in alt_dirs:
                cand = d / fname
                if cand.exists() and cand.stat().st_size > 0:
                    found = cand
                    break
            if found is not None and found != target:
                target.write_bytes(found.read_bytes())
                print(f"[reuse] {fname} from {found} ({target.stat().st_size:,} B)")
            else:
                req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
                with urllib.request.urlopen(req, timeout=90) as resp:
                    data = resp.read()
                target.write_bytes(data)
                print(f"[fetch] {fname}: {len(data):,} B")
        paths[fname] = target
    return paths


# ---------------------------------------------------------------------------
# Number-to-English-words (deterministic pre-1990 prose convention)
# ---------------------------------------------------------------------------

ONES = [
    "ZERO", "ONE", "TWO", "THREE", "FOUR", "FIVE", "SIX", "SEVEN", "EIGHT", "NINE",
    "TEN", "ELEVEN", "TWELVE", "THIRTEEN", "FOURTEEN", "FIFTEEN", "SIXTEEN",
    "SEVENTEEN", "EIGHTEEN", "NINETEEN",
]
TENS = [
    "", "", "TWENTY", "THIRTY", "FORTY", "FIFTY", "SIXTY", "SEVENTY", "EIGHTY", "NINETY"
]


def int_to_words(n: int) -> str:
    if n < 0:
        return "MINUS" + int_to_words(-n)
    if n < 20:
        return ONES[n]
    if n < 100:
        t, r = divmod(n, 10)
        return TENS[t] + (ONES[r] if r else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return ONES[h] + "HUNDRED" + (int_to_words(r) if r else "")
    if 1100 <= n <= 1999:
        # Standard English year / nineteenth-century reading: e.g. 1922 -> NINETEENTWENTYTWO
        hi, lo = divmod(n, 100)
        if lo == 0:
            return int_to_words(hi) + "HUNDRED"
        if lo < 10:
            return int_to_words(hi) + "OH" + ONES[lo]
        return int_to_words(hi) + int_to_words(lo)
    if n < 10000:
        th, r = divmod(n, 1000)
        return ONES[th] + "THOUSAND" + (int_to_words(r) if r else "")
    return "".join(ONES[int(d)] for d in str(n))


def expand_ligatures_ascii(text: str) -> str:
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
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def normalize_sanborn_repr(
    prose: str,
    *,
    x_periods: bool = False,
    spell_numbers: bool = False,
) -> tuple[str, dict[str, int]]:
    """Deterministic pre-1990 hand-transcription normalizer.

    - Rejoins line-break hyphens before normalization.
    - If `spell_numbers`: expands Arabic integers (0..9999) into English words.
    - If `x_periods`: maps sentence-ending '.', '?', '!' (excluding standard
      abbreviations and decimal points) into literal 'X' (matching K2/K3).
    """
    s = expand_ligatures_ascii(prose)
    # Rejoin end-of-line hyphenation (e.g. "anx-\niously" -> "anxiously")
    s = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", s)

    num_count = 0
    if spell_numbers:
        def _repl_num(m: re.Match[str]) -> str:
            nonlocal num_count
            raw = m.group(0).replace(",", "")
            if not raw.isdigit():
                return raw
            num_count += 1
            val = int(raw)
            if val <= 9999:
                return " " + int_to_words(val) + " "
            return " " + "".join(ONES[int(d)] for d in raw) + " "

        s = re.sub(r"\b\d{1,4}(?:,\d{3})*\b", _repl_num, s)

    x_count = 0
    if x_periods:
        # Protect abbreviations so "Mr. Carter" does not insert X
        s = ABBREV_RE.sub(lambda m: m.group(0).replace(".", ""), s)
        # Protect decimal numbers like 6.5 if not already expanded
        s = re.sub(r"(\d)\.(\d)", r"\1 \2", s)

        def _repl_sent(m: re.Match[str]) -> str:
            nonlocal x_count
            x_count += 1
            return " X "

        s = re.sub(r"[.!?]+(?=\s|$|[\"'\)\]])", _repl_sent, s)

    alpha = re.sub(r"[^A-Za-z]+", "", s).upper()
    return alpha, {"x_period_insertions": x_count, "numeral_expansions": num_count}


# ---------------------------------------------------------------------------
# Source 1: UCSB Presidential Remarks at CIA Langley (1959 & 1961)
# ---------------------------------------------------------------------------

def extract_ucsb_speech(html_path: Path) -> str:
    raw = html_path.read_text(encoding="utf-8", errors="replace")
    m = re.search(r'<div class="field-docs-content">(.*?)</div>', raw, re.S)
    if not m:
        raise ValueError(f"Could not find field-docs-content in {html_path}")
    block = m.group(1)
    # Remove any footnote / editorial note spans if present, preserve paragraph breaks
    block = re.sub(r"</p\s*>", "\n", block, flags=re.I)
    block = re.sub(r"<br\s*/?>", "\n", block, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", block)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text).strip()
    return text


# ---------------------------------------------------------------------------
# Source 2 & 3: Carter Vol. I (1923) — Doran MIT XML + Cassell Toronto XML
# ---------------------------------------------------------------------------

def extract_doran_1923_prose(xml_path: Path) -> tuple[str, list[dict[str, Any]]]:
    """Extract clean prose (preserving punctuation and numbers) from Doran 1923 djvu.xml,
    using the exact verified leaf ranges and running-header y-filter from carter_volume_rk.
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objects = root.findall(".//OBJECT")

    section_records: list[dict[str, Any]] = []
    all_prose_parts: list[str] = []

    for sec_name, start_leaf, end_leaf, whitelist in DORAN_SECTIONS:
        sec_lines: list[str] = []
        included_leaves = 0
        for leaf in range(start_leaf, end_leaf + 1):
            obj = objects[leaf - 1]
            lines = obj.findall(".//LINE")
            if not lines:
                continue
            has_running_header = False
            body_lines: list[str] = []
            for ln in lines:
                words = ln.findall("WORD")
                if not words:
                    continue
                ys = [int(w.attrib["coords"].split(",")[1]) for w in words]
                min_y = min(ys)
                line_txt = " ".join((w.text or "") for w in words).strip()
                if not line_txt:
                    continue
                if min_y < RUNNING_HEADER_Y_MAX:
                    has_running_header = True
                else:
                    body_lines.append(line_txt)
            if has_running_header or (leaf in whitelist):
                if body_lines:
                    included_leaves += 1
                    sec_lines.extend(body_lines)
        sec_prose = "\n".join(sec_lines)
        sec_alpha = normalize_to_alpha(sec_prose)
        section_records.append({
            "section": sec_name,
            "leaves_included": included_leaves,
            "alpha_chars": len(sec_alpha),
        })
        all_prose_parts.append(sec_prose)

    return "\n".join(all_prose_parts), section_records


def extract_toronto_cassell_1923_prose(xml_path: Path) -> tuple[str, dict[str, Any]]:
    """Deterministically extract body prose from tomboftutankhame01cart_djvu.xml
    (Cassell & Co. London/NY 1923, University of Toronto / Robarts Library scan).

    Strategy (100% deterministic, zero manual OCR edits):
    - Parse every <OBJECT> leaf and separate running headers (top-of-page lines
      with min_y < 12% of page height) from body lines.
    - Automatically locate the body start (Dedication / Preface) and body end
      (start of INDEX) using deterministic structural anchors.
    - Exclude blank/plate leaves inside the body span (leaves with < 25 alpha chars
      or without running header unless opening a chapter/preface/dedication).
    """
    tree = ET.parse(xml_path)
    root = tree.getroot()
    objects = root.findall(".//OBJECT")

    leaf_infos: list[dict[str, Any]] = []
    for idx, obj in enumerate(objects, start=1):
        height = int(obj.attrib.get("height", "3000"))
        header_y_max = int(height * 0.115)
        lines = obj.findall(".//LINE")
        header_lines: list[str] = []
        body_lines: list[str] = []
        for ln in lines:
            words = ln.findall("WORD")
            if not words:
                continue
            ys = [int(w.attrib["coords"].split(",")[1]) for w in words]
            min_y = min(ys)
            txt = " ".join((w.text or "") for w in words).strip()
            if not txt:
                continue
            if min_y < header_y_max:
                header_lines.append(txt)
            else:
                body_lines.append(txt)
        body_text = "\n".join(body_lines)
        alpha_len = len(re.sub(r"[^A-Za-z]+", "", body_text))
        leaf_infos.append({
            "leaf": idx,
            "header": " ".join(header_lines),
            "body": body_text,
            "alpha_len": alpha_len,
        })

    # Find Preface start and Index start deterministically
    start_leaf = None
    end_leaf = len(leaf_infos)
    for info in leaf_infos:
        u = (info["header"] + "\n" + info["body"]).upper()
        if start_leaf is None and ("PREFACE" in u and "PRESENT PUBLICATION" in u):
            start_leaf = info["leaf"]
        if start_leaf is not None and info["leaf"] > start_leaf + 150:
            if re.search(r"\bINDEX\b", info["header"].upper()) or re.match(r"^\s*INDEX\b", info["body"].upper()):
                end_leaf = info["leaf"] - 1
                break

    if start_leaf is None:
        start_leaf = 1

    # Also check for Dedication just before Preface
    for info in leaf_infos[max(0, start_leaf - 10) : start_leaf - 1]:
        if "CARNARVON" in info["body"].upper() and "MEMORY" in info["body"].upper():
            start_leaf = info["leaf"]
            break

    body_parts: list[str] = []
    included = 0
    skipped = 0
    for info in leaf_infos[start_leaf - 1 : end_leaf]:
        # Skip Table of Contents / List of Illustrations between Preface and Introduction
        hdr_u = info["header"].upper()
        body_u = info["body"].upper()
        if any(k in hdr_u for k in ("CONTENTS", "ILLUSTRATIONS", "LIST OF PLATES")):
            skipped += 1
            continue
        if re.match(r"^\s*(?:CONTENTS|LIST OF ILLUSTRATIONS)\b", body_u):
            skipped += 1
            continue
        # Skip plate/blank leaves: plates typically have no running header and short caption (< 280 alpha)
        is_section_opener = bool(
            re.search(r"\b(PREFACE|INTRODUCTION|CHAPTER\s+[IVX]+|APPENDIX)\b", body_u[:200])
        )
        has_hdr = len(re.sub(r"[^A-Za-z0-9]+", "", info["header"])) >= 2
        if info["alpha_len"] < 60:
            skipped += 1
            continue
        if (not has_hdr) and (not is_section_opener) and info["alpha_len"] < 400:
            skipped += 1
            continue
        included += 1
        body_parts.append(info["body"])

    prose = "\n".join(body_parts)
    meta = {
        "total_xml_leaves": len(leaf_infos),
        "body_leaf_range": [start_leaf, end_leaf],
        "included_leaves": included,
        "skipped_leaves": skipped,
    }
    return prose, meta


# ---------------------------------------------------------------------------
# Cross-Edition & OCR Error Rate Quantification
# ---------------------------------------------------------------------------

def measure_cross_edition_ocr(
    doran_alpha: str,
    toronto_alpha: str,
    ignca_alpha: str,
) -> dict[str, Any]:
    """Quantify character-level OCR & cross-edition divergence across 3 independent 1923 scans
    using 10 verified long-anchor passages spanning the entire volume (including Chapter V breach).
    """
    anchors = [
        ("preface_open", "THISBOOKTHEFIRSTOFASIGNIFICANT", "THEPRESENTPUBLICATIONIS"),
        ("ch1_open", "THEKINGANDTHEQUEEN", "VERYSHORTLYAFTERTHEACCESSION"),
        ("ch2_valley", "THEVALLEYANDTHETOMB", "THEVALLEYOFTHEKINGS"),
        ("ch5_breach_open", "SLOWLYDESPERATELYSLOWLY", "WITHTREMBLINGHANDSIMADE"),
        ("ch5_wonderful", "CANYOUSEEANYTHING", "YESWONDERFULTHINGS"),
        ("ch6_torch", "THEGLINTOFGOLD", "ELECTRIC"),
        ("ch7_antechamber", "THEANTECHAMBER", "COUCHES"),
        ("ch8_clearing", "CLEARINGTHEANTECHAMBER", "PHOTOGRAPH"),
        ("ch10_lab", "WORKINTHELABORATORY", "PRESERVATIVE"),
        ("ch11_sealed_door", "THEOPENINGOFTHESEALEDDOOR", "SHRINE"),
    ]
    # Better: use exact 24-char substrings from Doran sampled evenly across the volume
    # so we get an unbiased estimate of cross-edition/OCR divergence across all chapters!
    sample_offsets = [
        ("Ch_V_breach", doran_alpha.find("SLOWLYDESPERATELYSLOWLY")),
        ("Preface", 2000),
        ("Intro_Burghclere", 25000),
        ("Ch_I", 65000),
        ("Ch_II", 78000),
        ("Ch_III", 95000),
        ("Ch_IV", 110000),
        ("Ch_VI", 136000),
        ("Ch_VIII", 172000),
        ("Ch_X", 215000),
        ("Ch_XI", 242000),
    ]

    window_len = 2000
    comparisons: list[dict[str, Any]] = []
    totals = {
        "toronto": {"chars": 0, "equal": 0, "replace": 0, "insert": 0, "delete": 0},
        "ignca": {"chars": 0, "equal": 0, "replace": 0, "insert": 0, "delete": 0},
    }

    for label, off in sample_offsets:
        if off < 0 or off + window_len > len(doran_alpha):
            continue
        ref = doran_alpha[off : off + window_len]
        probe_start = ref[:28]
        probe_end = ref[-28:]

        row: dict[str, Any] = {"label": label, "doran_offset": off, "ref_len": len(ref)}
        for name, other in [("toronto", toronto_alpha), ("ignca", ignca_alpha)]:
            pos_s = other.find(probe_start)
            if pos_s < 0:
                pos_s = other.find(ref[:18])
            if pos_s < 0:
                pos_s = other.find(ref[20:38])
                if pos_s >= 0:
                    pos_s -= 20
            if pos_s < 0:
                row[name] = {"aligned": False}
                continue
            # Search end anchor within +/- 200 chars of expected end
            search_lo = max(pos_s + 100, pos_s + window_len - 200)
            search_hi = min(len(other), pos_s + window_len + 200)
            pos_e = other.find(probe_end, search_lo, search_hi)
            if pos_e >= 0:
                cand = other[pos_s : pos_e + len(probe_end)]
            else:
                cand = other[pos_s : pos_s + window_len]

            sm = difflib.SequenceMatcher(None, ref, cand, autojunk=False)
            eq = rep = ins = dele = 0
            examples: list[str] = []
            for tag, i1, i2, j1, j2 in sm.get_opcodes():
                if tag == "equal":
                    eq += i2 - i1
                elif tag == "replace":
                    n1, n2 = i2 - i1, j2 - j1
                    m = min(n1, n2)
                    rep += m
                    if n2 > n1:
                        ins += n2 - n1
                    elif n1 > n2:
                        dele += n1 - n2
                    if len(examples) < 3:
                        examples.append(f"{ref[max(0,i1-4):i2+4]}->{cand[max(0,j1-4):j2+4]}")
                elif tag == "insert":
                    ins += j2 - j1
                    if len(examples) < 3:
                        examples.append(f"+{cand[max(0,j1-3):j2+3]}")
                elif tag == "delete":
                    dele += i2 - i1
                    if len(examples) < 3:
                        examples.append(f"-{ref[max(0,i1-3):i2+3]}")

            totals[name]["chars"] += len(ref)
            totals[name]["equal"] += eq
            totals[name]["replace"] += rep
            totals[name]["insert"] += ins
            totals[name]["delete"] += dele
            row[name] = {
                "aligned": True,
                "offset": pos_s,
                "cand_len": len(cand),
                "equal": eq,
                "replace": rep,
                "insert": ins,
                "delete": dele,
                "edit_rate_per_1k": round(1000.0 * (rep + ins + dele) / len(ref), 3),
                "examples": examples,
            }
        comparisons.append(row)

    summary = {}
    for name, t in totals.items():
        c = max(1, t["chars"])
        summary[name] = {
            "total_aligned_chars": t["chars"],
            "substitution_per_1k": round(1000.0 * t["replace"] / c, 3),
            "insertion_per_1k": round(1000.0 * t["insert"] / c, 3),
            "deletion_per_1k": round(1000.0 * t["delete"] / c, 3),
            "indel_per_1k": round(1000.0 * (t["insert"] + t["delete"]) / c, 3),
            "total_edit_per_1k": round(1000.0 * (t["replace"] + t["insert"] + t["delete"]) / c, 3),
            "exact_match_rate": round(t["equal"] / c, 6),
        }

    return {"summary": summary, "windows": comparisons}


def main() -> None:
    paths = ensure_raw_files(CACHE_DIR)
    norm_dir = CACHE_DIR / "normalized"
    norm_dir.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {
        "cache_dir": str(CACHE_DIR),
        "raw_files": {},
        "sources": {},
    }

    for fname, p in paths.items():
        manifest["raw_files"][fname] = {
            "url": RAW_URLS[fname],
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
        }

    # --- Candidate 1: CIA Langley Presidential Remarks (1959 & 1961) ---
    ike_prose = extract_ucsb_speech(paths["ike_1959.html"])
    jfk_prose = extract_ucsb_speech(paths["jfk_1961.html"])

    for sid, title, date_str, prose, raw_key in [
        (
            "cia_ike_1959_cornerstone",
            "Dwight D. Eisenhower, Remarks at the Cornerstone-Laying Ceremony for the CIA Building, Langley, VA",
            "1959-11-03",
            ike_prose,
            "ike_1959.html",
        ),
        (
            "cia_jfk_1961_hq_dulles",
            "John F. Kennedy, Remarks Upon Presenting an Award to Allen W. Dulles, CIA HQ, Langley, VA",
            "1961-11-28",
            jfk_prose,
            "jfk_1961.html",
        ),
    ]:
        alpha, _ = normalize_sanborn_repr(prose, x_periods=False, spell_numbers=False)
        alpha_x, meta_x = normalize_sanborn_repr(prose, x_periods=True, spell_numbers=False)
        (norm_dir / f"{sid}_alpha.txt").write_text(alpha, encoding="ascii")
        (norm_dir / f"{sid}_sanborn_x.txt").write_text(alpha_x, encoding="ascii")
        manifest["sources"][sid] = {
            "candidate_group": "Candidate 1 (NEW — CIA Establishment-Era Langley Remarks)",
            "provenance_tier": "Institutional / site-specific pre-1990 public domain (NOT direct artist testimony)",
            "title": title,
            "date": date_str,
            "raw_file": raw_key,
            "available_by_1990": True,
            "overlap_prior": "None (not in H14/H28/carter/german_and_books/pd_corpus/wave_next_4)",
            "representations": {
                "alpha_clean": {
                    "file": str(norm_dir / f"{sid}_alpha.txt"),
                    "chars": len(alpha),
                    "sha256": sha256_text(alpha),
                },
                "sanborn_x_period": {
                    "file": str(norm_dir / f"{sid}_sanborn_x.txt"),
                    "chars": len(alpha_x),
                    "sha256": sha256_text(alpha_x),
                    **meta_x,
                },
            },
        }
        print(f"[norm] {sid}: alpha={len(alpha):,}, sanborn_x={len(alpha_x):,} (X={meta_x['x_period_insertions']})")

    # --- Candidate 2 & 3: Carter Vol. I (1923) Cross-Edition + Sanborn Representations ---
    doran_prose, doran_secs = extract_doran_1923_prose(paths["tomboftutankhame00cart_1_djvu.xml"])
    toronto_prose, toronto_meta = extract_toronto_cassell_1923_prose(paths["tomboftutankhame01cart_djvu.xml"])
    toronto_raw_txt = paths["tomboftutankhame01cart_djvu.txt"].read_text(encoding="utf-8", errors="replace")
    ignca_raw_txt = paths["17094_djvu.txt"].read_text(encoding="utf-8", errors="replace")

    doran_alpha, _ = normalize_sanborn_repr(doran_prose, x_periods=False, spell_numbers=False)
    doran_x, doran_x_meta = normalize_sanborn_repr(doran_prose, x_periods=True, spell_numbers=False)
    doran_num, doran_num_meta = normalize_sanborn_repr(doran_prose, x_periods=False, spell_numbers=True)
    doran_xnum, doran_xnum_meta = normalize_sanborn_repr(doran_prose, x_periods=True, spell_numbers=True)

    toronto_alpha, _ = normalize_sanborn_repr(toronto_prose, x_periods=False, spell_numbers=False)
    toronto_x, toronto_x_meta = normalize_sanborn_repr(toronto_prose, x_periods=True, spell_numbers=False)
    toronto_raw_alpha = normalize_to_alpha(toronto_raw_txt)
    ignca_raw_alpha = normalize_to_alpha(ignca_raw_txt)

    # Save normalized streams
    stream_map = {
        "carter_doran_1923_alpha": doran_alpha,
        "carter_doran_1923_sanborn_x": doran_x,
        "carter_doran_1923_sanborn_num": doran_num,
        "carter_doran_1923_sanborn_xnum": doran_xnum,
        "carter_toronto_1923_alpha": toronto_alpha,
        "carter_toronto_1923_sanborn_x": toronto_x,
        "carter_toronto_1923_raw_alpha": toronto_raw_alpha,
        "carter_ignca_1923_raw_alpha": ignca_raw_alpha,
    }
    for k, txt in stream_map.items():
        (norm_dir / f"{k}.txt").write_text(txt, encoding="ascii")
        print(f"[norm] {k}: {len(txt):,} chars (sha256={sha256_text(txt)[:16]})")

    manifest["sources"]["carter_toronto_1923"] = {
        "candidate_group": "Candidate 2 (Existing Book — NEW 3rd Independent 1923 Scan & Cross-Edition Audit)",
        "provenance_tier": "Direct artist / K3 textual source (Tier 1 verified in K3); NOT claimed as a new book",
        "title": "Howard Carter & A. C. Mace, The Tomb of Tut-Ankh-Amen, Vol. I (Cassell & Co., London/NY, 1923; Univ. of Toronto Robarts scan)",
        "date": "1923",
        "raw_file": "tomboftutankhame01cart_djvu.xml",
        "available_by_1990": True,
        "overlap_prior": "Book Vol. I scanned in carter_volume_rk (Doran MIT & IGNCA raw); this 3rd independent scan (tomboftutankhame01cart) and cross-edition OCR audit are new",
        "xml_cleaning": toronto_meta,
        "representations": {
            "alpha_clean": {
                "file": str(norm_dir / "carter_toronto_1923_alpha.txt"),
                "chars": len(toronto_alpha),
                "sha256": sha256_text(toronto_alpha),
            },
            "sanborn_x_period": {
                "file": str(norm_dir / "carter_toronto_1923_sanborn_x.txt"),
                "chars": len(toronto_x),
                "sha256": sha256_text(toronto_x),
                **toronto_x_meta,
            },
            "raw_djvu_alpha": {
                "file": str(norm_dir / "carter_toronto_1923_raw_alpha.txt"),
                "chars": len(toronto_raw_alpha),
                "sha256": sha256_text(toronto_raw_alpha),
            },
        },
    }

    manifest["sources"]["carter_doran_1923_sanborn_repr"] = {
        "candidate_group": "Candidate 3 (Existing Book — NEW Sanborn-Convention Hand-Transcription Representations)",
        "provenance_tier": "Direct artist / K3 textual source + direct artist K2/K3 transcription conventions (Tier 1); NOT claimed as a new book",
        "title": "Howard Carter & A. C. Mace, The Tomb of Tut-Ankh-Amen, Vol. I (Doran 1923 MIT XML, Sanborn X-period & spelled-numeral representations)",
        "date": "1923",
        "raw_file": "tomboftutankhame00cart_1_djvu.xml",
        "available_by_1990": True,
        "overlap_prior": "Plain A-Z baseline tested in carter_volume_rk; Sanborn X-period, spelled-numeral, and combined representations are new",
        "doran_sections_count": len(doran_secs),
        "representations": {
            "alpha_clean_baseline": {
                "file": str(norm_dir / "carter_doran_1923_alpha.txt"),
                "chars": len(doran_alpha),
                "sha256": sha256_text(doran_alpha),
            },
            "sanborn_x_period": {
                "file": str(norm_dir / "carter_doran_1923_sanborn_x.txt"),
                "chars": len(doran_x),
                "sha256": sha256_text(doran_x),
                **doran_x_meta,
            },
            "sanborn_spelled_nums": {
                "file": str(norm_dir / "carter_doran_1923_sanborn_num.txt"),
                "chars": len(doran_num),
                "sha256": sha256_text(doran_num),
                **doran_num_meta,
            },
            "sanborn_x_and_nums": {
                "file": str(norm_dir / "carter_doran_1923_sanborn_xnum.txt"),
                "chars": len(doran_xnum),
                "sha256": sha256_text(doran_xnum),
                **doran_xnum_meta,
            },
        },
    }

    manifest["sources"]["carter_ignca_1923_reference"] = {
        "candidate_group": "Reference Scan for Cross-Edition Audit (Cassell 1923 IGNCA)",
        "raw_file": "17094_djvu.txt",
        "representations": {
            "raw_djvu_alpha": {
                "file": str(norm_dir / "carter_ignca_1923_raw_alpha.txt"),
                "chars": len(ignca_raw_alpha),
                "sha256": sha256_text(ignca_raw_alpha),
            }
        },
    }

    # --- Cross-edition / OCR divergence measurement ---
    ocr_audit = measure_cross_edition_ocr(doran_alpha, toronto_alpha, ignca_raw_alpha)
    manifest["cross_edition_ocr_audit"] = ocr_audit
    print("[ocr-audit] summary:", json.dumps(ocr_audit["summary"], indent=2))

    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[done] Wrote {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
