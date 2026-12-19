"""Download public Antipodes English-side imagery to OS temp and inspect dimensions/EXIF/dates.

Respects image rights: images are stored ONLY in OS temp (%TEMP%/antipodes_imgs), never in repo.
Also extracts primary Hirshhorn Museum collection record metadata.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile
import urllib.request

from PIL import Image
from PIL.ExifTags import TAGS

HEADERS = {"User-Agent": "K4AntipodesResearch/1.0 (academic archival study)"}
BASE = "https://www.elonka.com/kryptos/sanborn/antipodes/images/"

ENGLISH_AND_OVERVIEW_FILES = [
    "EnglishR.jpg",
    "EnglishR1.jpg",
    "LeftEnglish.jpg",
    "LowerLeftEnglish.jpg",
    "TopEnglishR.jpg",
    "TopLeftEnglish.jpg",
    "TopRightEnglish.jpg",
    "AntipodesDetail.jpg",
    "AntipodesLower.jpg",
    "AntipodesHirshhorn.jpg",
    "Antipodes.jpg",
    "SideView.jpg",
    "Kryptos2Large.jpg",
    "Antipodes1.jpg",
    "Antipodes2.jpg",
    "Antipodes3.jpg",
    "Antipodes4.jpg",
    "Antipodes5.jpg",
    "Antipodes6.jpg",
    "Antipodes7.jpg",
    "Antipodes8.jpg",
    "Antipodes9.jpg",
    "Antipodes10.jpg",
    "Antipodes11.jpg",
    "Antipodes12.jpg",
    "Antipodes13.jpg",
    "Antipodes14.jpg",
    "Antipodes15.jpg",
    "Antipodes16.jpg",
    "Antipodes17.jpg",
]


def get_exif_date(img: Image.Image) -> str:
    exif = img.getexif()
    if not exif:
        return "none"
    found = {}
    for k, v in exif.items():
        name = TAGS.get(k, str(k))
        if name in ("DateTimeOriginal", "DateTime", "DateTimeDigitized", "Make", "Model"):
            found[name] = str(v)
    return "; ".join(f"{k}={v}" for k, v in sorted(found.items())) if found else "none"


def main() -> None:
    tmp_dir = Path(tempfile.gettempdir()) / "antipodes_imgs"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"Temp image dir: {tmp_dir}\n")

    print(f"{'Filename':24s} {'WxH':12s} {'Bytes':8s} {'Last-Modified':30s} {'EXIF'}")
    print("-" * 110)
    for fname in ENGLISH_AND_OVERVIEW_FILES:
        url = BASE + fname
        dst = tmp_dir / fname
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=20) as r:
                lm = r.headers.get("Last-Modified", "unknown")
                data = r.read()
            dst.write_bytes(data)
            with Image.open(dst) as im:
                w, h = im.size
                exif_s = get_exif_date(im)
            print(f"{fname:24s} {w:4d}x{h:<7d} {len(data):8d} {lm:30s} {exif_s}")
        except Exception as exc:
            print(f"{fname:24s} ERROR: {exc}")

    # Also extract full Hirshhorn record text from archived collection_object.asp
    print("\n=== HIRSHHORN ARCHIVED RECORD BODY ===")
    h_url = "https://web.archive.org/web/20100604125304/http://www.hirshhorn.si.edu/visit/collection_object.asp?key=32&subkey=14714"
    try:
        req = urllib.request.Request(h_url, headers=HEADERS)
        raw = urllib.request.urlopen(req, timeout=25).read().decode("utf-8", errors="replace")
        txt = re.sub(r"<script.*?</script>", " ", raw, flags=re.S | re.I)
        txt = re.sub(r"<style.*?</style>", " ", txt, flags=re.S | re.I)
        txt = re.sub(r"<[^>]+>", "\n", txt)
        lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
        # Find where Sanborn or Antipodes appears
        for idx, ln in enumerate(lines):
            if "sanborn" in ln.lower() or "antipodes" in ln.lower() or "98.22" in ln.lower():
                start = max(0, idx - 3)
                end = min(len(lines), idx + 35)
                print("\n".join(lines[start:end]))
                break
    except Exception as exc:
        print("Hirshhorn archive error:", exc)


if __name__ == "__main__":
    main()
