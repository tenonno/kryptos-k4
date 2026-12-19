"""Fetch metadata for the 4 Wikipedia Antipodes images and Elonka Dunin's Antipodes gallery."""

from __future__ import annotations

import json
import re
import urllib.parse
import urllib.request

HEADERS = {"User-Agent": "K4AntipodesResearch/1.0 (academic archival study)"}


def get_json(url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def get_text(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", errors="replace")


def main() -> None:
    # 1. Single batched query on en.wikipedia.org for the 4 Antipodes files
    titles = "|".join([
        "File:Antipodes Front.jpg",
        "File:Antipodes Label.jpg",
        "File:Antipodes Proper Left.jpg",
        "File:Antipodes Proper Right.jpg",
    ])
    q = urllib.parse.quote(titles)
    u = (
        f"https://en.wikipedia.org/w/api.php?action=query&titles={q}"
        "&prop=imageinfo&iiprop=url|size|timestamp|extmetadata&format=json"
    )
    d = get_json(u)
    print("=== EN.WIKIPEDIA ANTIPODES FILES ===")
    for pg in d["query"]["pages"].values():
        ii = pg.get("imageinfo", [{}])[0]
        meta = ii.get("extmetadata", {})
        print("FILE:", pg.get("title"))
        print("  URL:", ii.get("url"))
        print("  SIZE:", ii.get("width"), "x", ii.get("height"))
        print(
            "  DATE:", meta.get("DateTimeOriginal", {}).get("value"),
            "| UPLOAD:", ii.get("timestamp"),
            "| LICENSE:", meta.get("LicenseShortName", {}).get("value"),
        )
        print("  DESC:", re.sub(r"<[^>]+>", "", meta.get("ImageDescription", {}).get("value", ""))[:220])

    # 2. Elonka gallery pages
    print("\n=== ELONKA ANTIPODES GALLERY ===")
    for page in ("images1.html", "images2.html", "images3.html", "images4.html"):
        u3 = f"https://www.elonka.com/kryptos/sanborn/antipodes/{page}"
        try:
            html = get_text(u3)
            links = sorted(set(re.findall(r'(?:href|src)=["\']([^"\']+)["\']', html, re.I)))
            imgs = [m for m in links if m.lower().endswith((".jpg", ".jpeg", ".png")) and "thumb" not in m.lower()]
            print(f"{page} (len={len(html)}): {len(imgs)} full-size images")
            for m in imgs:
                print("  ", m)
        except Exception as exc:
            print(f"{page}: {exc}")

    # 3. Also check Wayback Machine for John's SciRealm Antipodes page & Hirshhorn record
    for label, url in [
        ("scirealm_archive", "https://web.archive.org/web/20110707190819/http://www.austininc.com/SciRealm/Antipodes.html"),
        ("hirshhorn_archive", "https://web.archive.org/web/20100604125304/http://www.hirshhorn.si.edu/visit/collection_object.asp?key=32&subkey=14714"),
    ]:
        print(f"\n=== {label} ===")
        try:
            raw = get_text(url)
            txt = re.sub(r"<script.*?</script>", " ", raw, flags=re.S | re.I)
            txt = re.sub(r"<style.*?</style>", " ", txt, flags=re.S | re.I)
            txt = re.sub(r"<[^>]+>", "\n", txt)
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            print("\n".join(lines[:100]))
        except Exception as exc:
            print("ERR:", exc)


if __name__ == "__main__":
    main()
