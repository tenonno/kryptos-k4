"""Verify public accessibility, HTTP status, title, and direct primary URLs for the
three candidate primary materials in experiments/public_constraint_delta/.
Strictly public, attributable primary URLs only.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import urllib.error
import urllib.request

OUT_DIR = Path(__file__).resolve().parent
URLS = {
    "npr_2010_11_22": "https://www.npr.org/2010/11/22/131520768/kryptos-sculptor-drops-new-clue-in-20-year-mystery",
    "nyt_2010_11_21": "https://www.nytimes.com/2010/11/21/us/21code.html",
    "cia_foia_stein_1999": "https://www.cia.gov/readingroom/document/06712772",
    "nsarchive_stein_pdf": "https://nsarchive2.gwu.edu/NSAEBB/NSAEBB431/docs/intell_ebb_010.PDF",
    "bean_histocrypt_2021_ep": "https://ecp.ep.liu.se/index.php/histocrypt/article/view/153",
    "aaa_si_sanborn": "https://www.aaa.si.edu/collections/jim-sanborn-papers-15950",
    "aaa_oral_history_2009": "https://www.aaa.si.edu/collections/interviews/oral-history-interview-jim-sanborn-15700",
    "nsa_foia_kryptos_summary_2007": "https://www.nsa.gov/Portals/70/documents/news-features/declassified-documents/cia-kryptos-sculpture/KRYPTOS_Summary.pdf",
    "schmeh_2015_workshop_yt": "https://www.youtube.com/watch?v=25YFYKKKkDo",
}

HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; KryptosPublicAudit/1.0)"}


def probe(name: str, url: str) -> dict:
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            status = resp.status
            final_url = resp.geturl()
            ctype = resp.headers.get("Content-Type", "")
            raw = resp.read(200_000)
            rec = {
                "name": name,
                "url": url,
                "final_url": final_url,
                "status": status,
                "content_type": ctype,
                "bytes_read": len(raw),
            }
            if "text/html" in ctype.lower():
                text = raw.decode("utf-8", errors="ignore")
                m = re.search(r"<title[^>]*>(.*?)</title>", text, re.I | re.S)
                rec["title"] = re.sub(r"\s+", " ", m.group(1)).strip() if m else ""
                # Check for specific verifiable keywords (without scraping full text)
                for kw in ("forensic", "coding chart", "more than one stage", "masking", "BERLIN", "Kryptos", "restricted", "PALIMPSEST"):
                    rec[f"has_{kw.replace(' ', '_')}"] = (kw.lower() in text.lower())
            return rec
    except urllib.error.HTTPError as e:
        return {"name": name, "url": url, "status": e.code, "error": str(e)}
    except Exception as e:
        return {"name": name, "url": url, "status": None, "error": repr(e)}


def main() -> None:
    results = [probe(k, v) for k, v in URLS.items()]
    out_path = OUT_DIR / "source_access_probe.json"
    out_path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    for r in results:
        print(f"[{r['name']}] status={r.get('status')} title={r.get('title', '')[:60]} err={r.get('error', '')}")


if __name__ == "__main__":
    main()
