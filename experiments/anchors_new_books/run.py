"""H230　同じ35〜46の全候補を、別著者の2つの資料で評価し直す。"""

import gc
import json
import re
import unicodedata
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from experiments.anchors_breaks.run import Model
from experiments.anchors_constrained_readings.run import study
from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)

HERE = Path(__file__).resolve().parent
CAP = 100000


def material(group):
    sources = json.loads((HERE.parent / "anchors_replication/results.json").read_text())
    blocked = defaultdict(set)
    for g, book, i, _ in sources["positions"]:
        if g == group:
            blocked[book].update(range(i - 1, i + 96))
    docs = []
    books = []
    for rec in ITEMS:
        if rec["split"] != group:
            continue
        book = rec["pg_id"]
        text = strip_gutenberg_boilerplate(path(rec).read_bytes().decode("utf8", errors="replace"))
        norm = unicodedata.normalize("NFKD", text).upper().replace("'", "").replace("’", "")
        words = re.findall("[A-Z]+", norm)
        assert sha256("".join(words).encode()).hexdigest() == rec["alpha_sha256"]
        mask = blocked[book]
        retained = 0
        dropped = 0
        pos = 0
        chunk = []
        for word in words:
            end = pos + len(word)
            if end > CAP:
                break
            if mask.isdisjoint(range(pos, end)):
                chunk.append(word)
                retained += len(word)
            else:
                if chunk:
                    docs.append(chunk)
                chunk = []
                dropped += len(word)
            pos = end
        if chunk:
            docs.append(chunk)
        assert pos == retained + dropped
        books.append(
            {"id": book, "alpha_sha256": rec["alpha_sha256"], "kept": retained, "dropped": dropped}
        )
    assert len(books) == 24
    meta = {
        "books": books,
        "length": sum(b["kept"] for b in books),
        "words": sum(map(len, docs)),
        "parts": len(docs),
        "hash": sha256("\n".join(" ".join(row) for row in docs).encode()).hexdigest(),
    }
    return Model(docs), meta


def main():
    for group in GROUPS:
        folder = HERE / group
        folder.mkdir(exist_ok=True)
        model, meta = material(group)
        print(group, meta["length"], meta["words"], model.n, flush=True)
        (folder / "source.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
        study(folder, model)
        del model
        gc.collect()


if __name__ == "__main__":
    main()
