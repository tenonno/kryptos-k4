"""既存の著者別試験の英字列と同じ版の原文だけをキャッシュに復元する。"""

import hashlib
import json
import tempfile
import time
import urllib.request
from pathlib import Path

from experiments.running_key_followup.audit.fetch_corpora import (
    RAW_DIR,
    clean_to_alpha,
    pglaf_urls,
)

HERE = Path(__file__).resolve().parent
DOC = json.loads((HERE.parent / "running_key_followup/audit/corpus_manifest.json").read_text())
GROUPS = ("test_pt", "test_key")
CACHE = Path(tempfile.gettempdir()) / "k4_anchors_219"
ITEMS = [x for g in GROUPS for x in DOC[g]]


def path(entry):
    return CACHE / ("pg" + str(entry["pg_id"]) + ".txt")


def validate(data, entry):
    chars = clean_to_alpha(data.decode("utf8", errors="replace"))
    return (
        len(chars) == entry["alpha_len"]
        and hashlib.sha256(chars.encode()).hexdigest() == entry["alpha_sha256"]
    )


def restore(entry, first):
    file = path(entry)
    for candidate in [file, RAW_DIR / file.name]:
        if candidate.exists() and validate(candidate.read_bytes(), entry):
            if candidate != file:
                file.write_bytes(candidate.read_bytes())
            return True
    n = entry["pg_id"]
    links = (
        [entry["source_url"]]
        if first
        else [u for u in pglaf_urls(n) if u != entry["source_url"]]
        + [
            f"https://www.gutenberg.org/cache/epub/{n}/pg{n}.txt",
            f"https://www.gutenberg.org/files/{n}/{n}-0.txt",
        ]
    )
    for url in links:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "K4-Audit-Benchmark/1.0"})
            with urllib.request.urlopen(req, timeout=12) as res:
                data = res.read()
            time.sleep(0.4)
        except OSError as e:
            print(n, type(e).__name__, str(e)[:110], flush=True)
            continue
        if validate(data, entry):
            file.write_bytes(data)
            return True
        print(n, "別の版", flush=True)
    return False


def main():
    CACHE.mkdir(exist_ok=True)
    pending = ITEMS
    for first in [True, False]:
        todo = []
        for j, item in enumerate(pending):
            if not restore(item, first):
                todo.append(item)
            if j % 8 == 7:
                print("processed", j + 1, "missing", len(todo), flush=True)
        pending = todo
        if not pending:
            break
    print("missing", [x["pg_id"] for x in pending], flush=True)


if __name__ == "__main__":
    main()
