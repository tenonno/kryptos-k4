"""Fetch and clean Carter, The Tomb of Tut.ankh.Amen, Vol. II (1927) and Vol. III (1933) OCR texts.

Texts are cached outside git (default: %TEMP%/carter_vol23_cache). Writes <cache>/<scan>.clean.alpha,
<cache>/<scan>.raw.alpha and corpus_manifest.json (sizes and SHA-256) next to this script.

clean: drop lines without any lowercase letter when shorter than 70 characters (running heads,
chapter titles, page numbers), then keep A-Z only, uppercased.
raw: every A-Z letter of the OCR file, uppercased (sensitivity check).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCANS = {
    "vol2_doran_1927": ("tomboftutankhame02cart", "tomboftutankhame02cart_djvu.txt"),
    "vol2_cassell_1927": ("in.gov.ignca.17095", "17095_djvu.txt"),
    "vol3_cassell_1933_ignca": ("in.gov.ignca.17096", "17096_djvu.txt"),
    "vol3_cassell_1933_dli106169": ("in.ernet.dli.2015.106169", "2015.106169.Tomb-Of-Tut-Ankh-Amen-Vol3_djvu.txt"),
    "vol3_cassell_1933_dli77360": ("in.ernet.dli.2015.77360", "2015.77360.The-Tomb-Of-Tut-Ankh-Amen-Vol-Iii_djvu.txt"),
}


def to_alpha(text: str) -> str:
    text = unicodedata.normalize("NFKD", text)
    return re.sub(r"[^A-Z]", "", text.upper())


def clean_lines(text: str) -> str:
    kept = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if len(s) < 70 and not re.search(r"[a-z]", s):
            continue
        kept.append(s)
    return "\n".join(kept)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(Path(tempfile.gettempdir()) / "carter_vol23_cache"))
    args = ap.parse_args()
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    manifest = {"cache_dir": str(cache), "scans": {}}
    for name, (ident, fname) in SCANS.items():
        raw_path = cache / f"{name}.djvu.txt"
        if not raw_path.exists():
            url = f"https://archive.org/download/{ident}/{fname}"
            with urllib.request.urlopen(url, timeout=120) as r:
                raw_path.write_bytes(r.read())
        data = raw_path.read_bytes()
        text = data.decode("utf-8", errors="replace")
        clean = to_alpha(clean_lines(text))
        raw = to_alpha(text)
        (cache / f"{name}.clean.alpha").write_text(clean, encoding="ascii")
        (cache / f"{name}.raw.alpha").write_text(raw, encoding="ascii")
        manifest["scans"][name] = {
            "archive_org_id": ident,
            "url": f"https://archive.org/details/{ident}",
            "djvu_txt_bytes": len(data),
            "djvu_txt_sha256": sha(data),
            "clean_chars": len(clean),
            "clean_sha256": sha(clean.encode()),
            "raw_chars": len(raw),
            "raw_sha256": sha(raw.encode()),
        }
        print(name, len(clean), len(raw))
    (HERE / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
