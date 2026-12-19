"""Download and inspect David Stein's declassified 1999 Studies in Intelligence
paper (CIA FOIA / National Security Archive public PDF) for exact page numbers
and any concrete observations on K4 (Part IV).
"""

from __future__ import annotations

from pathlib import Path
import urllib.request

OUT_DIR = Path(__file__).resolve().parent
PDF_URL = "https://nsarchive2.gwu.edu/NSAEBB/NSAEBB431/docs/intell_ebb_010.PDF"
PDF_PATH = OUT_DIR / "stein_1999_declassified.pdf"

if not PDF_PATH.exists():
    req = urllib.request.Request(PDF_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        PDF_PATH.write_bytes(resp.read())

print(f"Downloaded {PDF_PATH.name}: {PDF_PATH.stat().st_size} bytes")

# Try pypdf / fitz / pdfminer if installed
text_extracted = False
for mod in ("pypdf", "PyPDF2", "fitz"):
    try:
        if mod in ("pypdf", "PyPDF2"):
            m = __import__(mod)
            reader = m.PdfReader(str(PDF_PATH))
            print(f"[{mod}] pages={len(reader.pages)}")
            for idx, page in enumerate(reader.pages, 1):
                t = page.extract_text() or ""
                if any(kw in t.lower() for kw in ("fourth", "part 4", "part iv", "97", "unsolved", "tableau", "obkr", "question")):
                    print(f"--- Page {idx} (len={len(t)}) ---")
                    print(t[:1200])
            text_extracted = True
            break
        elif mod == "fitz":
            import fitz
            doc = fitz.open(str(PDF_PATH))
            print(f"[fitz] pages={len(doc)}")
            for idx, page in enumerate(doc, 1):
                t = page.get_text() or ""
                if any(kw in t.lower() for kw in ("fourth", "part 4", "part iv", "97", "unsolved", "tableau", "obkr", "question")):
                    print(f"--- Page {idx} (len={len(t)}) ---")
                    print(t[:1200])
            text_extracted = True
            break
    except Exception as e:
        print(f"Module {mod} unavailable: {e}")

if not text_extracted:
    print("No PDF text extractor installed; PDF saved for read_file inspection.")
