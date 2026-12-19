"""H230と同一の抜粋を再現し、ローマ数字を外したときの比較に使う。"""

import json
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256

from experiments.anchors_breaks.run import Model, read_books
from experiments.anchors_replication.restore import ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)

from .common import HERE

ROMAN = {
    a + b
    for a in ("", "X", "XX", "XXX", "XL", "L", "LX", "LXX", "LXXX", "XC")
    for b in ("", "I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX")
    if len(a + b) >= 2
}


def words(rec):
    text = strip_gutenberg_boilerplate(
        path(rec).read_bytes().decode("utf8", errors="replace")
    )
    norm = unicodedata.normalize("NFKD", text).upper().replace("'", "").replace("’", "")
    out = re.findall("[A-Z]+", norm)
    assert sha256("".join(out).encode()).hexdigest() == rec["alpha_sha256"]
    return out


def sources(group):
    if group == "original":
        return list(read_books().values())[:6]
    h219 = json.loads(
        (HERE.parent / "anchors_replication/results.json").read_text("utf8")
    )
    blocked = defaultdict(set)
    for g, b, start, _ in h219["positions"]:
        if g == group:
            blocked[b].update(range(start - 1, start + 96))
    chunks = []
    for r in ITEMS:
        if r["split"] != group:
            continue
        idx = 0
        current = []
        skips = blocked[r["pg_id"]]
        for word in words(r):
            end = idx + len(word)
            if end > 100000:
                break
            if skips.isdisjoint(range(idx, end)):
                current.append(word)
            elif current:
                chunks.append(current)
                current = []
            idx = end
        if current:
            chunks.append(current)
    meta = json.loads(
        (HERE.parent / "anchors_new_books" / group / "source.json").read_text("utf8")
    )
    text = "\n".join(" ".join(row) for row in chunks)
    assert sha256(text.encode()).hexdigest() == meta["hash"]
    return chunks


def reduced(group):
    chunks = []
    removed = Counter()
    raw = sources(group)
    for row in raw:
        current = []
        for word in row:
            if word in ROMAN:
                removed[word] += 1
                if current:
                    chunks.append(current)
                    current = []
            else:
                current.append(word)
        if current:
            chunks.append(current)
    count = sum(map(len, raw))
    assert count == sum(map(len, chunks)) + sum(removed.values())
    return Model(chunks), {
        "before": count,
        "removed": dict(removed),
        "count": sum(removed.values()),
    }


def diagnostic():
    def counts(docs):
        stats = Counter()
        for row in docs:
            text = " " + " ".join(row) + " "
            alpha = "".join(row)
            for token in ("ONLY STILL", "I ONLY STILL", "CLOCK TURTLE", "MOCK TURTLE"):
                stats[token] += text.count(" " + token + " ")
            for token in ("ONLYSTILL", "IONLYSTILL"):
                stats[token] += alpha.count(token)
        return dict(stats)

    raw = {
        g: counts([words(x) for x in ITEMS if x["split"] == g])
        for g in ("test_pt", "test_key")
    }
    raw["original"] = counts(sources("original"))
    return raw
