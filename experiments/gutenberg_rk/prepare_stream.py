"""Stream txt-files.tar.zip (possibly still downloading) into batch files of English books, A-Z only.

The zip holds one deflated member, txt-files.tar, with members cache/epub/<id>/pg<id>.txt. The deflate stream is
read from the local header onward, waiting while the file grows, until the stream ends. For each member whose
catalog entry is Type=Text and Language=en, the Gutenberg header/footer (outside the *** START OF / *** END OF
lines) is dropped and A-Z kept. Books are written as "<id>\t<letters>" lines into batch_<n>.txt (about
BATCH_CHARS letters each); batch_<n>.done marks a finished batch. Writes book_index.tsv (id, batch, letters).

Usage: python prepare_stream.py <zip> <catalog.csv> <workdir> [initials]
With "initials", only the first letter of every word is kept (experiments/initials_rk/SPEC.md).
"""

from __future__ import annotations

import csv
import re
import struct
import sys
import tarfile
import time
import unicodedata
import zlib
from pathlib import Path

BATCH_CHARS = 150_000_000
START = re.compile(r"\*\*\*\s*START OF (THE|THIS) PROJECT GUTENBERG", re.I)
END = re.compile(r"\*\*\*\s*END OF (THE|THIS) PROJECT GUTENBERG", re.I)
NAME = re.compile(r"cache/epub/(\d+)/pg\1\.txt$")


class GrowingDeflate:
    """File-like reader over the raw deflate stream of the first zip member, tolerant of a growing file."""

    def __init__(self, path: Path) -> None:
        self.f = open(path, "rb")
        hdr = self._exact(30)
        sig, _, _, comp, _, _, _, _, _, nlen, xlen = struct.unpack("<IHHHHHIIIHH", hdr)
        assert sig == 0x04034B50 and comp == 8
        self._exact(nlen + xlen)
        self.d = zlib.decompressobj(-15)
        self.buf = b""

    def _exact(self, n: int) -> bytes:
        out = b""
        while len(out) < n:
            chunk = self.f.read(n - len(out))
            if not chunk:
                time.sleep(5)
            out += chunk
        return out

    def read(self, n: int = -1) -> bytes:
        while (n < 0 or len(self.buf) < n) and not self.d.eof:
            chunk = self.f.read(1 << 20)
            if not chunk:
                time.sleep(5)
                continue
            self.buf += self.d.decompress(chunk)
        if n < 0:
            n = len(self.buf)
        out, self.buf = self.buf[:n], self.buf[n:]
        return out


def body(raw: bytes) -> str:
    text = raw.decode("utf-8", errors="replace")
    lines = text.splitlines()
    s = next((i + 1 for i, l in enumerate(lines) if START.search(l)), 0)
    e = next((i for i, l in enumerate(lines) if i >= s and END.search(l)), len(lines))
    return "\n".join(lines[s:e])


def clean(raw: bytes) -> str:
    return re.sub(r"[^A-Z]", "", body(raw).upper())


WORD = re.compile(r"[A-Z]+(?:'[A-Z]+)*")


def initials(raw: bytes) -> str:
    """First letter of every word: runs of letters, apostrophes join, accents folded to A-Z."""
    text = body(raw).replace("’", "'")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").upper()
    return "".join(w[0] for w in WORD.findall(text))


def main() -> None:
    zpath, cat_path, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    extract = initials if len(sys.argv) > 4 and sys.argv[4] == "initials" else clean
    work.mkdir(parents=True, exist_ok=True)
    english = {r["Text#"] for r in csv.DictReader(open(cat_path, encoding="utf-8"))
               if r["Type"] == "Text" and r["Language"] == "en"}
    stream = GrowingDeflate(zpath)
    tar = tarfile.open(fileobj=stream, mode="r|")
    index = open(work / "book_index.tsv", "w", encoding="utf-8")
    batch, size, out = 0, 0, None
    seen = kept = 0
    for member in tar:
        m = NAME.search(member.name)
        if not member.isfile() or not m:
            continue
        seen += 1
        if m.group(1) not in english:
            continue
        letters = extract(tar.extractfile(member).read())
        if len(letters) < 97:
            continue
        if out is None:
            out = open(work / f"batch_{batch:04d}.txt", "w", encoding="ascii")
        out.write(f"{m.group(1)}\t{letters}\n")
        index.write(f"{m.group(1)}\t{batch}\t{len(letters)}\n")
        kept += 1
        size += len(letters)
        if size >= BATCH_CHARS:
            out.close()
            (work / f"batch_{batch:04d}.done").write_text(str(size))
            print(f"batch {batch} done: {size} letters, seen {seen}, kept {kept}", flush=True)
            batch, size, out = batch + 1, 0, None
    if out is not None:
        out.close()
        (work / f"batch_{batch:04d}.done").write_text(str(size))
    index.close()
    (work / "ALL_BATCHES_WRITTEN").write_text(f"{seen} {kept}")
    print(f"finished: seen {seen}, kept {kept}, batches {batch + 1}", flush=True)


if __name__ == "__main__":
    main()
