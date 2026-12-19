"""Re-extract the 97-letter key windows of stage-2 hits from the bulk archive.

Usage: python extract_hit_windows.py <txt-files.tar.zip> <stage2_hits.jsonl> <out.json>
Streams the archive once (same cleaning as prepare_stream.py) and saves, for every hit, the window
text[offset:offset+97] of its book.
"""

from __future__ import annotations

import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prepare_stream import NAME, GrowingDeflate, clean  # noqa: E402


def main() -> None:
    zpath, hits_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    hits = [json.loads(l) for l in hits_path.read_text().splitlines() if l.strip()]
    need = defaultdict(list)
    for i, h in enumerate(hits):
        need[h["book"]].append(i)
    tar = tarfile.open(fileobj=GrowingDeflate(zpath), mode="r|")
    found = 0
    for member in tar:
        m = NAME.search(member.name)
        if not member.isfile() or not m or m.group(1) not in need:
            continue
        text = clean(tar.extractfile(member).read())
        for i in need[m.group(1)]:
            hits[i]["window"] = text[hits[i]["offset"]:hits[i]["offset"] + 97]
        found += 1
        if found == len(need):
            break
    missing = [h for h in hits if len(h.get("window", "")) != 97]
    out_path.write_text(json.dumps(hits), encoding="utf-8")
    print(f"books {found}/{len(need)}, hits {len(hits)}, missing windows {len(missing)}")


if __name__ == "__main__":
    main()
