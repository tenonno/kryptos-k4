"""H230　学習範囲と各試料の結果を照合し、二つの資料群で共通する文字を集計する。"""

import gc
import json
import re
import unicodedata
from hashlib import sha256

from experiments.anchors_constrained_readings.verify import verify
from experiments.anchors_new_books.run import (
    CAP,
    GROUPS,
    HERE,
    ITEMS,
    material,
    path,
    strip_gutenberg_boilerplate,
)


def independently(group, source):
    info = json.loads((HERE.parent / "anchors_replication/results.json").read_text())
    chunks = []
    records = [r for r in ITEMS if r["split"] == group]
    for r, stats in zip(records, source["books"], strict=True):
        ident = r["pg_id"]
        assert ident == stats["id"]
        t = path(r).read_bytes().decode("utf8", errors="replace")
        raw = unicodedata.normalize("NFKD", strip_gutenberg_boilerplate(t)).upper()
        words = re.split("[^A-Z]+", re.sub("['’]", "", raw))
        spans = [(p - 1, p + 96) for g, b, p, _ in info["positions"] if g == group and b == ident]
        start = 0
        count = 0
        keep = []
        for word in filter(None, words):
            end = start + len(word)
            if end > CAP:
                break
            if any(start < b and end > a for a, b in spans):
                if keep:
                    chunks.append(" ".join(keep))
                keep = []
            else:
                keep.append(word)
                count += len(word)
            start = end
        if keep:
            chunks.append(" ".join(keep))
        assert count == stats["kept"] and start - count == stats["dropped"]
    assert sha256("\n".join(chunks).encode()).hexdigest() == source["hash"]


def main():
    results = {}
    original = json.loads((HERE.parent / "anchors_constrained_readings/results.json").read_text())[
        "trials"
    ]
    for group in GROUPS:
        folder = HERE / group
        model, source = material(group)
        assert json.loads((folder / "source.json").read_text()) == source
        independently(group, source)
        verify(folder, model)
        del model
        gc.collect()
        data = json.loads((folder / "results.json").read_text())["trials"]
        for a, b in zip(original, data, strict=True):
            assert a["cipher"] == b["cipher"] and a["words"] == b["words"]
            for k in a["scores"]:
                assert a["scores"][k]["old"] == b["scores"][k]["old"]
        summary = {}
        for name, s in data[0]["scores"].items():
            assert s["decided"] and len(s["leaders"]) == 10
            rows = list(s["leaders"])
            summary[name] = {
                "first": rows[0],
                "P": sum(w[4] == "P" for w in rows),
                "T": sum(w[9] == "T" for w in rows),
                "joint": sum(w[4] == "P" and w[9] == "T" for w in rows),
            }
        results[group] = summary
        print(group, summary, flush=True)
    (HERE / "summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
