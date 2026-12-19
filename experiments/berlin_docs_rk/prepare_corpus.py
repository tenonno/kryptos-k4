"""Fetch Berlin-related documents and cut out the text body (between fixed markers). Writes
%TEMP%/berlin_docs_cache/<name>.alpha and corpus_manifest.json.

Texts that existed before Kryptos was finished (1990): Reagan 1987, Kennedy 1963, and the German transcript of
Schabowski's 9 Nov 1989 press conference (the quoted note existed in 1989; the transcript is from Hertle 2009).
The English excerpt (Sargeant translation, CWIHP, 2000s) is included for completeness although it postdates 1990.
"""

from __future__ import annotations

import hashlib
import html
import json
import re
import tempfile
import unicodedata
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = Path(tempfile.gettempdir()) / "berlin_docs_cache"
UA = {"User-Agent": "Mozilla/5.0"}
SOURCES = {
    "reagan_1987": ("https://www.reaganlibrary.gov/archives/speech/remarks-east-west-relations-brandenburg-gate-west-berlin",
                    "Thank you very much. Chancellor Kohl", "Thank you and God bless you all."),
    "schabowski_de_1989": ("https://www.bundesregierung.de/breg-de/schwerpunkte/deutsche-einheit/ausschnitt-aus-der-pressekonferenz-von-sed-politbuero-mitglied-guenter-schabowski-am-9-november-1989-in-berlin-403860",
                           "Allerdings ist heute, soviel ich", "zur BRD bzw. zu Berlin-West erfolgen."),
    "schabowski_en_excerpt": ("https://1989.rrchnm.org/items/show/449.html",
                              "So, we want... through a number of changes", "from theGDR to the FRG and West Berlin, respectively."),
}
JFK_API = "https://en.wikisource.org/w/api.php?action=parse&page=Ich%20bin%20ein%20Berliner&prop=text&format=json"


def fetch(url: str) -> bytes:
    return urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120).read()


def plain(h: str) -> str:
    h = re.sub(r"(?is)<(script|style)[^>]*>.*?</\1>", " ", h)
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", h)))


def alpha(text: str, umlaut: str) -> str:
    if umlaut == "digraph":
        for a, b in (("ä", "ae"), ("ö", "oe"), ("ü", "ue"), ("Ä", "Ae"), ("Ö", "Oe"), ("Ü", "Ue"), ("ß", "ss")):
            text = text.replace(a, b)
    else:
        text = text.replace("ß", "ss")
    text = unicodedata.normalize("NFKD", text)
    return re.sub(r"[^A-Z]", "", text.upper())


def main() -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    manifest = {"cache_dir": str(CACHE), "texts": {}}
    bodies = {}
    for name, (url, start, end) in SOURCES.items():
        data = fetch(url)
        t = plain(data.decode("utf-8", errors="replace"))
        i, j = t.index(start), t.index(end) + len(end)
        bodies[name] = (url, data, t[i:j])
    data = fetch(JFK_API)
    h = json.loads(data)["parse"]["text"]["*"]
    ps = [plain(p).strip() for p in re.findall(r"<p>(.*?)</p>", h, re.S)]
    ps = [p for p in ps if p and not p.startswith("Public domain") and "public domain" not in p.lower()
          and "U.S.C" not in p]
    bodies["kennedy_1963"] = (JFK_API, data, " ".join(ps))
    # The note Schabowski read aloud (quoted passages only): the part of the transcript that existed in 1989.
    url, data, body = bodies["schabowski_de_1989"]
    quotes = re.findall(r'"([^"]+)"', body)
    bodies["schabowski_note_de_1989"] = (url, data, " ".join(quotes))
    for name, (url, data, body) in bodies.items():
        variants = ["plain"] + (["digraph"] if "_de_1989" in name else [])
        for v in variants:
            key = name if v == "plain" else f"{name}_umlaut_digraph"
            a = alpha(body, v)
            (CACHE / f"{key}.alpha").write_text(a, encoding="ascii")
            manifest["texts"][key] = {"url": url, "source_sha256": hashlib.sha256(data).hexdigest(),
                                      "chars": len(a), "alpha_sha256": hashlib.sha256(a.encode()).hexdigest(),
                                      "head": a[:40], "tail": a[-40:]}
            print(key, len(a), a[:30], "...", a[-30:])
    (HERE / "corpus_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
