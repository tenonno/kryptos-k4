"""Fetch primary collection records and public documentation for Jim Sanborn's Antipodes.

Strictly read-only HTTP GET to public museum/encyclopedia/archive URLs.
No outside messages, no K4 plaintext searches, images stored only in OS temp.
"""

from __future__ import annotations

import html as html_mod
from pathlib import Path
import re
import urllib.request

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) K4AntipodesResearch/1.0"}


def fetch_text(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return resp.read().decode("utf-8", errors="replace")


def strip_tags(s: str) -> str:
    s = re.sub(r"<script.*?</script>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<style.*?</style>", " ", s, flags=re.S | re.I)
    s = re.sub(r"<br\s*/?>", "\n", s, flags=re.I)
    s = re.sub(r"</p>|</tr>|</li>|</div>|</h[1-6]>", "\n", s, flags=re.I)
    s = re.sub(r"<[^>]+>", "", s)
    s = html_mod.unescape(s)
    lines = [ln.strip() for ln in s.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def main() -> None:
    targets = [
        ("elonka_antipodes", "https://www.elonka.com/kryptos/sanborn/antipodes.html"),
        ("wikipedia_antipodes", "https://en.wikipedia.org/wiki/Antipodes_(sculpture)"),
        ("si_collections", "https://collections.si.edu/search/results.htm?q=Antipodes+Sanborn"),
    ]
    for name, url in targets:
        print(f"\n==================== {name}: {url} ====================")
        try:
            raw = fetch_text(url)
            print(f"Length: {len(raw)} bytes")
            imgs = re.findall(r'(?:src|href)=["\']([^"\']+)["\']', raw, flags=re.I)
            img_hits = sorted(
                set(
                    u for u in imgs
                    if any(k in u.lower() for k in ("antipod", "sanborn", "hirshhorn", ".jpg", ".jpeg", ".png", "edanmdm", "hmsg"))
                )
            )
            print(f"Relevant links/images ({len(img_hits)}):")
            for u in img_hits[:60]:
                print("  ", u)
            if name == "elonka_antipodes":
                print("\n--- ELONKA PAGE TEXT ---")
                print(strip_tags(raw)[:12000])
            elif name == "wikipedia_antipodes":
                print("\n--- WIKIPEDIA PAGE TEXT (first 6000 chars) ---")
                print(strip_tags(raw)[:6000])
            elif name == "si_collections":
                # Look for record links
                rec_links = [u for u in imgs if "detail" in u.lower() or "hmsg" in u.lower() or "edan" in u.lower()]
                print("SI record links:", rec_links[:20])
        except Exception as exc:
            print(f"ERROR fetching {url}: {exc}")


if __name__ == "__main__":
    main()
