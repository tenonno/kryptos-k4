"""H225　H219の保存判定を各窓に展開し、43、43〜44字と原文の語境界を数える。"""

import json
import re
import unicodedata
from bisect import bisect_right
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate
from pathlib import Path

from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from k4.data import K4_CIPHERTEXT as CT

HERE = Path(__file__).resolve().parent
H219 = HERE.parent / "anchors_replication"
MODES = ("parity_small", "parity_all", "both_small", "both_all")
KEYS = ("D", "S", "DA", "ST")
STAGES = tuple(range(43, 47))


def context(meta):
    # 35〜46と LAND を含む語の直前、直後だけを参照し、元の窓番号を保つ。
    table = {r["pg_id"]: r for r in ITEMS}
    docs = defaultdict(list)
    for i, (group, book, start, boundary) in enumerate(meta["positions"]):
        docs[book].append((i, group, start, boundary))
    result = [None] * len(meta["positions"])
    for book, items in docs.items():
        rec = table[book]
        raw = path(rec).read_bytes()
        assert sha256(raw).hexdigest() == meta["source"][str(book)]["raw_hash"]
        body = strip_gutenberg_boilerplate(raw.decode("utf8", errors="replace"))
        norm = unicodedata.normalize("NFKD", body).upper()
        words = re.findall(
            "[A-Z]+",
            "".join(x for x in norm if not unicodedata.combining(x) and x not in "'’"),
        )
        source = "".join(words)
        assert sha256(source.encode()).hexdigest() == rec["alpha_sha256"]
        ends = list(accumulate(map(len, words)))
        edges = set(ends)
        for i, group, start, boundary in items:
            j = start - 1
            assert group == rec["split"]
            whole = source[j + 34 : j + 46]
            breaks = [k for k in range(35, 48) if j + k - 1 in edges]
            assert (35 in breaks) == boundary
            lo = bisect_right(ends, j + 39)
            hi = bisect_right(ends, j + 42)
            if lo != hi:
                kind = "cross"
            elif 40 in breaks:
                kind = "word" if 44 in breaks else "prefix"
            else:
                kind = "suffix" if 44 in breaks else "internal"
            result[i] = {
                "source_index": i,
                "group": group,
                "book": book,
                "start": start,
                "35_46": whole,
                "starts": breaks,
                "kind": kind,
                "within": words[lo : hi + 1],
                "before": words[lo - 1] if lo else "",
                "after": words[hi + 1] if hi + 1 < len(words) else "",
            }
    assert all(result)
    return result


def classes(selected, stop):
    words = defaultdict(list)
    for row in selected:
        words[row["35_46"][: stop - 34]].append(row["source_index"])
    return words


def apply(rows, rule):
    remaining = rows
    for stop in STAGES:
        stage = rule[f"35-{stop}"]
        assert not stage["pending"]
        labels = classes(remaining, stop)
        refs = {}
        for indices in labels.values():
            key = stage["keys"].get(str(indices[0]))
            if key is not None:
                refs.update(dict.fromkeys(indices, key))
        assert len(set(refs.values())) == len(stage["keys"])
        remaining = [r for r in remaining if r["source_index"] in refs]
        assert len(remaining) == stage["n"]
        yield stop, remaining, refs


def summarize(rows, stop, detail=False):
    n = len(rows)
    books = Counter(r["book"] for r in rows)
    stats = {
        "n": n,
        "books": len(books),
        "unique": len(classes(rows, stop)),
        "P": sum(r["35_46"][4] == "P" for r in rows),
        "head35": sum(35 in r["starts"] for r in rows),
    }
    for width in [1, 2] if stop >= 44 else [1]:
        grouping = defaultdict(list)
        for row in rows:
            grouping[row["35_46"][8 : 8 + width]].append(row)
        pool = sorted(grouping, key=lambda s: (-len(grouping[s]), s))
        leaders = [w for w in pool if len(grouping[w]) == len(grouping[pool[0]])]
        section = "43" if width == 1 else "43-44"
        stats[section + "_first"] = leaders
        scores = {}
        for key in (pool if detail else []) + [w for w in KEYS if len(w) == width]:
            if key in scores:
                continue
            subset = grouping.get(key, [])
            counts = Counter(row["book"] for row in subset)
            amount = len(subset)
            record = {
                "n": amount,
                "volumes": len(counts),
                "rank": 1 + sum(len(g) > amount for g in grouping.values())
                if amount
                else None,
                "P": sum(r["35_46"][4] == "P" for r in subset),
                "book_mean": sum(c / books[b] for b, c in counts.items()) / len(books)
                if books
                else None,
            }
            if detail:
                record.update(
                    books=dict(counts),
                    unique=len(classes(subset, stop)),
                    head35=sum(35 in r["starts"] for r in subset),
                    starts40=sum(40 in r["starts"] for r in subset),
                    starts44=sum(44 in r["starts"] for r in subset),
                    kind=dict(Counter(r["kind"] for r in subset)),
                )
            scores[key] = record
        stats[section] = scores
    return stats


def groups(rows, stop):
    return {
        g: summarize([r for r in rows if g == "all" or r["group"] == g], stop, True)
        for g in ("all", *GROUPS)
    }


def main():
    source = json.loads((H219 / "results.json").read_text())
    assert source["trials"][0]["cipher"] == CT
    rows = context(source)
    actual = {}
    examples = {}
    trials = []
    for i, t in enumerate(source["trials"]):
        brief = {"origin": t["origin"], "modes": {}}
        for mode in MODES:
            stages = {}
            if i == 0:
                actual[mode] = {}
            for stop, accepted, refs in apply(rows, t["checks"][mode]):
                stats = summarize(accepted, stop)
                if t["truth"] is not None:
                    stats["recovered"] = t["truth"] in refs
                stages[stop] = stats
                if i == 0:
                    actual[mode][stop] = groups(accepted, stop)
                    for r in accepted:
                        j = r["source_index"]
                        ex = examples.setdefault(j, r | {"keys": {}})
                        ex["keys"].setdefault(mode, {})[stop] = refs[j]
            brief["modes"][mode] = stages
        trials.append(brief)
    for mode in MODES[:2]:
        for stop in STAGES:
            a = actual[mode][stop]["all"]
            print(
                mode,
                stop,
                a["n"],
                a["books"],
                a["43"]["D"]["n"],
                a["43_first"],
                a.get("43-44_first"),
                a["P"],
                flush=True,
            )
    cases = []
    for i in sorted(examples):
        row = examples[i]
        if row["35_46"][8] != "D":
            del row["before"], row["after"]
        cases.append(row)
    agree = {}
    for mode in MODES[:2]:
        agree[mode] = {}
        for stop, col, query in ((43, "43", "D"), (44, "43", "D"), (44, "43-44", "DA")):
            choices = [actual[mode][stop][g] for g in GROUPS]
            agree[mode][str(stop) + "_" + query] = all(
                v[col + "_first"] == [query] and v[col][query]["volumes"] >= 2
                for v in choices
            )
    data = {
        "seed": source["seed"],
        "baseline": groups(rows, 44),
        "agree": agree,
        "actual": actual,
        "trials": trials,
    }
    for name, obj in (("results", data), ("examples", cases)):
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
