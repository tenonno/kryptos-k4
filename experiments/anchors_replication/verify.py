"""H219　本文からの位置、全長の構成、全ての不成立を再計算する。"""

import gzip
import json
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256

from experiments.anchors_progression_range.verify import param, refute, unpack
from experiments.anchors_replication.restore import HERE, ITEMS, clean_to_alpha, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from k4.data import CRIB_CHARS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

PUBLIC = {i + 1: x for i, x in CRIB_CHARS.items()}
KNOWN = {36: PUBLIC[27], 40: PUBLIC[67], 41: PUBLIC[23], 42: PUBLIC[69]}


def reconstruct(meta):
    texts = []
    for rec in ITEMS:
        book = str(rec["pg_id"])
        if book not in meta["source"]:
            assert not path(rec).is_file()
            continue
        saved = meta["source"][book]
        assert saved["group"] == rec["split"]
        data = path(rec).read_bytes()
        assert sha256(data).hexdigest() == saved["raw_hash"]
        body = data.decode("utf8", errors="replace")
        alpha = clean_to_alpha(body)
        assert sha256(alpha.encode()).hexdigest() == saved["alpha_hash"] == rec["alpha_sha256"]
        norm = unicodedata.normalize("NFKD", strip_gutenberg_boilerplate(body)).upper()
        breaks = set()
        n = 0
        for ch in norm:
            if ch in AZ:
                n += 1
            elif ch not in "'’" and not unicodedata.combining(ch):
                breaks.add(n)
        assert n == len(alpha) == saved["characters"]
        hits = 0
        cursor = alpha.find(KNOWN[40] + KNOWN[41] + KNOWN[42], 39)
        while cursor >= 0:
            start = cursor - 39
            if start + 97 <= len(alpha) and alpha[start + 35] == KNOWN[36]:
                assert meta["positions"][len(texts)] == [
                    rec["split"],
                    rec["pg_id"],
                    start + 1,
                    start + 34 in breaks,
                ]
                texts.append(
                    "".join(PUBLIC.get(i, ch) for i, ch in enumerate(alpha[start : start + 97], 1))
                )
                hits += 1
            cursor = alpha.find(KNOWN[40] + KNOWN[41] + KNOWN[42], cursor + 1)
        assert hits == saved["windows"]
    assert len(texts) == len(meta["positions"])
    return texts


def check_counts(groups, meta, texts, indices):
    for name, summary in groups.items():
        eligible = [i for i in indices if meta["positions"][i][0] == name]
        assert len(eligible) == summary["n"]
        words = Counter(texts[i][36:39] for i in eligible)
        assert words == summary["triples"] and summary["urp"] == words["URP"]
        leaders = [i for i in eligible if texts[i][36:39] == "URP"]
        assert {
            str(k): n for k, n in Counter(meta["positions"][i][1] for i in leaders).items()
        } == summary["volumes"]
        assert (
            Counter(texts[i][36:39] for i in eligible if meta["positions"][i][3]) == summary["boundary"]
        )
        ranks = sorted(words.values(), reverse=True)
        assert summary["rank"] == (ranks.index(len(leaders)) + 1 if leaders else None)


def main():
    meta = json.loads((HERE / "results.json").read_text())
    assert meta["orientation"] == "forward" and meta["alphabet"] == AZ and meta["initial_row"] == 0
    assert meta["width"] == 9 and meta["first_position"] == 1
    bank = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    texts = reconstruct(meta)
    seen = Counter()
    failed = Counter()
    base = None
    for t in meta["trials"]:
        ct = t["cipher"]
        if t["origin"] == "actual":
            assert ct == K4_CIPHERTEXT
        if t["origin"].endswith("shuffle"):
            assert sorted(ct) == sorted(base)
            assert all(
                x == y if i in PUBLIC or i in KNOWN else (AZ.index(x) - AZ.index(y)) % 2 == 0
                for i, (x, y) in enumerate(zip(ct, base, strict=True), 1)
            )
        else:
            base = ct
        info = {
            "pair_outputs": "".join(dict.fromkeys(ct[i : i + 2] for i in range(0, 96, 2))),
            "last": ct[-1],
        }
        for name, rows in t["checks"].items():
            rule = param(name, 9)
            remaining = set(range(len(texts)))
            for a, b in [(35, 43), (35, 44), (35, 45), (35, 46), (35, 63), (1, 97)]:
                row = rows[f"{a}-{b}"]
                assert not row["pending"]
                groups = defaultdict(list)
                for i in sorted(remaining):
                    groups[texts[i][a - 1 : b]].append(i)
                remaining = set()
                yes = 0
                for s, idx in groups.items():
                    known = PUBLIC | dict(enumerate(s, a))
                    ref = row["keys"].get(str(idx[0]))
                    if ref is None:
                        failed[refute(ct, 9, rule, known)] += 1
                        continue
                    seen[ref] += 1
                    yes += 1
                    shifts, q, pairs, _ = unpack(bank[ref], info, ct, 9, known, False)
                    assert (q or not rule[0]) and (pairs or not rule[1]) and shifts <= rule[2]
                    remaining.update(idx)
                assert len(remaining) == row["n"] and yes == len(row["keys"])
                if t["truth"] is not None:
                    assert row["truth"] == (t["truth"] in remaining)
                if t["origin"] == "actual":
                    check_counts(row["groups"], meta, texts, remaining)
    assert set(seen) == set(range(len(bank))) and set(seen.values()) == {1}
    print(len(texts), len(seen), failed)


if __name__ == "__main__":
    main()
