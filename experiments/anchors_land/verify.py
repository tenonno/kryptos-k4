"""H225　保存鍵の平文から成立窓を逆引きし、語境界と頻度を照合する。"""

import gzip
import json
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from math import isclose
from pathlib import Path

from experiments.anchors_progression_range.verify import param, refute, unpack
from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from k4.data import CRIB_CHARS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
H219 = HERE.parent / "anchors_replication"
PUBLIC = {i + 1: x for i, x in CRIB_CHARS.items()}
MATCH = {36: PUBLIC[27], 40: PUBLIC[67], 41: PUBLIC[23], 42: PUBLIC[69]}


def passages(meta, cases):
    # 記号に出会った時点の英字数を記録し、区切りの範囲から単語を切り出す。
    seq, starts, kinds = [], [], []
    for rec in ITEMS:
        book = rec["pg_id"]
        data = path(rec).read_bytes()
        assert sha256(data).hexdigest() == meta["source"][str(book)]["raw_hash"]
        text = strip_gutenberg_boilerplate(data.decode("utf8", errors="replace"))
        alpha, edges = [], [0]
        for ch in unicodedata.normalize("NFKD", text).upper():
            if ch in AZ:
                alpha.append(ch)
            elif (
                ch not in "'’"
                and not unicodedata.combining(ch)
                and edges[-1] != len(alpha)
            ):
                edges.append(len(alpha))
        if edges[-1] < len(alpha):
            edges.append(len(alpha))
        body = "".join(alpha)
        assert sha256(body.encode()).hexdigest() == rec["alpha_sha256"]
        j = 38
        while (j := body.find("".join(MATCH[k] for k in range(40, 43)), j + 1)) >= 0:
            start = j - 39
            if body[j - 4] != MATCH[36] or start + 97 > len(body):
                continue
            i = len(seq)
            lo = bisect_right(edges, j) - 1
            hi = bisect_right(edges, j + 3) - 1
            cuts = [
                z - start + 1
                for z in edges[bisect_right(edges, j - 6) : bisect_right(edges, j + 7)]
            ]
            assert meta["positions"][i] == [rec["split"], book, start + 1, 35 in cuts]
            seq.append(body[j - 5 : j + 7])
            starts.append(cuts)
            kind = (
                "cross"
                if hi > lo
                else (("internal", "suffix"), ("prefix", "word"))[j == edges[lo]][
                    j + 4 == edges[hi + 1]
                ]
            )
            kinds.append(kind)
            if i not in cases:
                continue
            c = cases[i]
            assert [c["group"], c["book"], c["start"]] == meta["positions"][i][:3]
            assert c["35_46"] == seq[i] and c["starts"] == cuts and c["kind"] == kind
            assert c["within"] == [
                body[edges[a] : edges[a + 1]] for a in range(lo, hi + 1)
            ]
            if seq[i][8] == "D":
                assert c["before"] == (body[edges[lo - 1] : edges[lo]] if lo else "")
                assert c["after"] == (
                    body[edges[hi + 1] : edges[hi + 2]] if hi + 2 < len(edges) else ""
                )
    assert len(seq) == len(meta["positions"])
    return seq, starts, kinds


def check(stats, ids, stop, docs, detail=False):
    positions, seq, starts, kinds = docs
    books = Counter(str(positions[i][1]) for i in ids)
    assert stats["n"] == len(ids) and stats["books"] == len(books)
    assert stats["unique"] == len({seq[i][: stop - 34] for i in ids})
    assert stats["head35"] == sum(35 in starts[i] for i in ids)
    assert stats["P"] == sum(seq[i][4] == "P" for i in ids)
    for col, end, targets in (("43", 9, {"D", "S"}), ("43-44", 10, {"DA", "ST"})):
        if end > stop - 34:
            break
        counts = Counter(seq[i][8:end] for i in ids)
        ranks = sorted(counts.values(), reverse=True)
        assert stats[col + "_first"] == sorted(
            k for k in counts if counts[k] == ranks[0]
        )
        assert set(stats[col]) == (targets | set(counts) if detail else targets)
        for key, r in stats[col].items():
            found = [i for i in ids if seq[i][8:end] == key]
            hits = Counter(str(positions[i][1]) for i in found)
            assert r["volumes"] == len(hits) and r["n"] == len(found)
            assert r["P"] == sum(seq[i][4] == "P" for i in found)
            assert r["rank"] == (ranks.index(len(found)) + 1 if found else None)
            if books:
                assert isclose(
                    r["book_mean"],
                    sum(hits[b] / n for b, n in books.items()) / len(books),
                )
            else:
                assert r["book_mean"] is None
            if detail:
                assert r["books"] == hits and r["kind"] == Counter(
                    kinds[i] for i in found
                )
                assert r["unique"] == len({seq[i][: stop - 34] for i in found})
                for k, a in (("head35", 35), ("starts40", 40), ("starts44", 44)):
                    assert r[k] == sum(a in starts[i] for i in found)


def main():
    meta = json.loads((H219 / "results.json").read_text())
    saved = json.loads((HERE / "results.json").read_text())
    examples = json.loads((HERE / "examples.json").read_text())
    cases = {c["source_index"]: c for c in examples}
    assert len(cases) == len(examples)
    assert meta["orientation"] == "forward" and meta["alphabet"] == AZ
    assert (meta["width"], meta["first_position"], meta["initial_row"]) == (9, 1, 0)
    assert meta["seed"] == saved["seed"]
    bank = json.loads(gzip.decompress((H219 / "witnesses.json.gz").read_bytes()))
    docs = meta["positions"], *passages(meta, cases)
    positions, seq, _, _ = docs
    groups = {"all": set(range(len(seq)))}
    for group in GROUPS:
        groups[group] = {i for i in groups["all"] if positions[i][0] == group}
    for group, ids in groups.items():
        check(saved["baseline"][group], ids, 44, docs, True)

    refs = defaultdict(dict)
    seen = set()
    rejected = 0
    base = None
    assert meta["trials"][0]["cipher"] == K4_CIPHERTEXT
    for t, result in zip(meta["trials"], saved["trials"], strict=True):
        ct = t["cipher"]
        assert (
            t["origin"] == result["origin"]
            and result["modes"].keys() == t["checks"].keys()
        )
        if t["origin"].endswith("shuffle"):
            assert Counter(base) == Counter(ct)
            for i, (x, y) in enumerate(zip(base, ct, strict=True), 1):
                assert (
                    (x == y)
                    if i in PUBLIC or i in MATCH
                    else ((AZ.index(x) - AZ.index(y)) % 2 == 0)
                )
        else:
            base = ct
        info = {
            "pair_outputs": "".join(
                dict.fromkeys(ct[i : i + 2] for i in range(0, 96, 2))
            ),
            "last": ct[-1],
        }
        for mode, rows in result["modes"].items():
            allowed = groups["all"]
            rule = param(mode, 9)
            for stop in range(43, 47):
                step = str(stop)
                row = t["checks"][mode][f"35-{stop}"]
                assert not row["pending"]
                found = {}
                for leader, key in row["keys"].items():
                    s = bank[key]["pt"][34:stop]
                    assert (
                        s == seq[int(leader)][: stop - 34]
                        and s not in found
                        and key not in seen
                    )
                    known = PUBLIC | dict(enumerate(s, 35))
                    shifts, odd, pairs, _ = unpack(bank[key], info, ct, 9, known, False)
                    # 二字組なしの判定では、追加の二字組にも合う保存鍵を許す。
                    assert odd and (pairs or not rule[1]) and shifts <= rule[2]
                    found[s] = key
                    seen.add(key)
                absent = {seq[i][: stop - 34] for i in allowed} - found.keys()
                for s in absent:
                    refute(ct, 9, rule, PUBLIC | dict(enumerate(s, 35)))
                rejected += len(absent)
                ids = {i for i, s in enumerate(seq) if s[: stop - 34] in found}
                assert ids <= allowed and len(ids) == row["n"]
                allowed = ids
                check(rows[step], ids, stop, docs)
                if t["truth"] is not None:
                    assert (
                        rows[step]["recovered"] == (t["truth"] in ids) == row["truth"]
                    )
                if t["origin"] != "actual":
                    continue
                for group, pool in groups.items():
                    check(
                        saved["actual"][mode][step][group], ids & pool, stop, docs, True
                    )
                for i in ids:
                    refs[i].setdefault(mode, {})[step] = found[seq[i][: stop - 34]]
    assert refs == {i: c["keys"] for i, c in cases.items()}
    for mode, tests in saved["agree"].items():
        for name, outcome in tests.items():
            stop, target = name.split("_")
            col = "43" if len(target) == 1 else "43-44"
            ok = True
            for group in GROUPS:
                row = saved["actual"][mode][stop][group][col]
                ok &= row[target]["volumes"] >= 2 and all(
                    row[target]["n"] > other["n"]
                    for key, other in row.items()
                    if key != target
                )
            assert ok == outcome
    print(
        len(seq),
        "windows,",
        len(examples),
        "examples,",
        len(seen),
        "verified keys,",
        rejected,
        "rejected",
    )


if __name__ == "__main__":
    main()
