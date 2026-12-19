"""Fetch the Griffith Institute transcripts of Carter's excavation journals, Carter's pocket diaries and Mace's
diaries (14 pages), keep the transcript body only, and write <cache>/<name>.alpha (A-Z, uppercase).

Body = everything after the site note on scans; caption lines ("(c) Griffith Institute") and site boilerplate are
dropped. Writes corpus_manifest.json. Texts are cached outside git (%TEMP%/carter_journals_cache).
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = "https://www.griffith.ox.ac.uk/discoveringTut/journals-and-diaries/"
PAGES = [f"season-{s}/{k}.html" for s in range(1, 10) for k in ("journal", "diary", "mace")
         if not (k == "diary" and s > 3) and not (k == "mace" and s > 2)]
CACHE = Path(tempfile.gettempdir()) / "carter_journals_cache"
MONTH = r"(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?"
DATE = re.compile(rf"^\s*(\d{{1,2}}(st|nd|rd|th)?\s+{MONTH}|{MONTH}\s+\d{{1,2}})(\s|,|\.|$)")


class Text(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.skip = 0
        self.out: list[str] = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.skip += 1
        if tag in ("p", "br", "div", "li", "tr", "h1", "h2", "h3", "td"):
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style") and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def body(html: str) -> str:
    t = Text()
    t.feed(html)
    lines = [l.strip() for l in "".join(t.out).splitlines()]
    # The transcript starts right after the site's note on scans ("... magnified by positioning the pointer ...").
    marks = [i for i, l in enumerate(lines) if "positioning the pointer" in l]
    start = marks[0] + 1 if marks else next(i for i, l in enumerate(lines) if DATE.match(l))
    kept = []
    for l in lines[start:]:
        if "Griffith Institute" in l or "©" in l:
            continue
        if l.startswith(("Original concept", "Copyright", "Back to", "Return to")):
            break
        kept.append(l)
    return "\n".join(kept)


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = {"cache_dir": str(CACHE), "pages": {}}
    for page in PAGES:
        name = page.replace("/", "_").replace(".html", "")
        raw = CACHE / f"{name}.html"
        if not raw.exists():
            req = urllib.request.Request(BASE + page, headers={"User-Agent": "Mozilla/5.0"})
            raw.write_bytes(urllib.request.urlopen(req, timeout=120).read())
        data = raw.read_bytes()
        text = body(data.decode("utf-8", errors="replace"))
        alpha = re.sub(r"[^A-Z]", "", text.upper())
        (CACHE / f"{name}.txt").write_text(text, encoding="utf-8")
        (CACHE / f"{name}.alpha").write_text(alpha, encoding="ascii")
        manifest["pages"][name] = {"url": BASE + page, "html_sha256": hashlib.sha256(data).hexdigest(),
                                   "alpha_chars": len(alpha),
                                   "alpha_sha256": hashlib.sha256(alpha.encode()).hexdigest()}
        print(name, len(alpha))
    (HERE / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
