"""H271　書籍別の照合、語の境界、著者群を分けた陽性と陰性の採点。"""

from collections import Counter
from hashlib import sha256
from random import Random

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS
from experiments.width_blind_t.common import pattern, shuffle
from experiments.width_blind_t.context import extract
from experiments.width_st_books.census import book, digits, evaluate, expand, project
from experiments.width_st_books.common import (
    AREAS,
    CT,
    GIVEN,
    LONG,
    PAIRS,
    PER_BOOK,
    PUBLIC,
    SEED,
    ST,
    N,
    Q,
    encode,
    save,
)


def contexts(stats, text, words, ids, mass):
    ends = np.cumsum([len(w) for w in words])
    at = np.searchsorted(ends, ids[:, None] + np.arange(40, 44), side="right")
    for j, (off, where) in enumerate(zip(ids.tolist(), at.tolist(), strict=True)):
        pair = text[off + 40 : off + 42]
        joined = " ".join(words[where[0] : where[3] + 1])
        letters = pair + ST
        boundary = "".join(
            (" " if t and where[t] != where[t - 1] else "") + x for t, x in enumerate(letters)
        )
        for mode, v in mass.items():
            w = int(v[j])
            if w:
                stats[mode][0][pair, joined] += w
                stats[mode][1][boundary] += w


def summarize_context(context, scores):
    output = {}
    for mode, (tokens, pieces) in context.items():
        wanted = {v for v, _ in scores[mode]["top"][:6]} | {"AN"}
        out = output[mode] = {}
        for pair in sorted(wanted):
            words = Counter({token: w for (p, token), w in tokens.items() if p == pair})
            cuts = Counter({k: w for k, w in pieces.items() if k.replace(" ", "") == pair + ST})
            assert (
                sum(words.values()) == sum(cuts.values()) == scores[mode]["weights"][PAIRS.index(pair)]
            )
            out[pair] = {
                "weight": sum(words.values()),
                "cuts": dict(cuts),
                "words": words.most_common(12),
            }
    return output


def plant(entry, text, ids, rng, records, digest):
    for j in rng.sample(ids.tolist(), min(PER_BOOK, len(ids))):
        seed = SEED * 1000000 + len(records)
        pt = "".join(PUBLIC.get(i, x) for i, x in enumerate(text[j : j + N]))
        assert pt[42:44] == ST
        code = encode(pt, seed)
        assert all(code[i] == CT[i] for i in [*PUBLIC, *GIVEN])
        digest.update(code.encode())
        row = [entry["split"], entry["pg_id"], j + 1, seed, pt[40:42], "".join(code[i] for i in LONG)]
        for name, slots in AREAS.items():
            other = shuffle(code, slots, Random(seed + 1000000) if name == "target" else rng)
            digest.update(other.encode())
            row.append("".join(other[i] for i in slots))
        records.append(row)


def assess(choices, records):
    results = {}
    for g, ref in zip(GROUPS, GROUPS[::-1], strict=True):
        tally = results[g] = {name: {"positive": Counter(), "negative": Counter()} for name in AREAS}
        for group, _, _, _, truth, c, *negs in records:
            if group != g:
                continue
            orig = dict(zip(LONG, c, strict=True))
            for (name, slots), neg in zip(AREAS.items(), negs, strict=True):
                for kind, data in (("positive", orig), ("negative", dict(zip(slots, neg, strict=True)))):
                    h = tally[name][kind]
                    key = pattern(data, slots)
                    label = choices[ref][name][key]
                    answer = None if label < 0 else PAIRS[label]
                    h["n"] += 1
                    h["empty"] += answer is None
                    h["AN"] += truth == "AN"
                    h["hit"] += answer == truth
                    h["guess_AN"] += answer == "AN"
                    h["correct_AN"] += answer == truth == "AN"
                    h["same"] += key == Q[name]
                    h["same_hit"] += key == Q[name] and answer == truth
                    h["same_AN"] += key == Q[name] and truth == "AN"
    return results


def main():
    rng = Random(SEED)
    digest = sha256()
    records = []
    choices = {}
    results = {}
    bookwise = []
    contexts_all = {}
    excerpts = []
    combined = np.zeros((1 << len(LONG), 676), np.int64)
    for g in GROUPS:
        table = np.zeros((1 << len(LONG), 676), np.int64)
        context = {name: (Counter(), Counter()) for name in AREAS}
        docs = []
        for rec in ITEMS:
            if rec["split"] != g:
                continue
            text, words = extract(rec)
            x, ids = digits(text)
            d, mass = book(x, ids)
            for j, w in zip(ids.tolist(), mass["long"].tolist(), strict=True):
                if w and text[j + 40 : j + 42] == "AN":
                    excerpts.append([g, rec["pg_id"], j + 1, text[j + 34 : j + 50], w])
            docs.append({"id": rec["pg_id"], "group": g, "n": len(x) - N + 1, "st": len(ids), "data": d})
            contexts(context, text, words, ids, mass)
            expand(table, x, ids)
            plant(rec, text, ids, rng, records, digest)
            if len(docs) % 6 == 0:
                print(g, len(docs), len(records), flush=True)
        bookwise.extend(docs)
        combined += table
        tables = project(table)
        choices[g] = {
            k: np.where(t.sum(1) > 0, np.argmax(t, axis=1), -1).tolist() for k, t in tables.items()
        }
        summary = results[g] = evaluate(tables, docs)
        contexts_all[g] = summarize_context(context, summary)
        for name, info in summary.items():
            print(g, name, info["raw"]["total"], info["rank"], info["AN"], info["top"][:4], flush=True)
        del table, tables, context
    save(
        "results.json",
        {
            "groups": results,
            "actual": Q,
            "seed": SEED,
            "controls": assess(choices, records),
            "pooled": evaluate(project(combined), bookwise),
            "long_AN": excerpts,
        },
    )
    save("books.json.gz", bookwise)
    save("context.json", contexts_all)
    save("choices.json.gz", choices)
    save(
        "samples.json.gz",
        {
            "records": records,
            "digest": digest.hexdigest(),
            "direction": "forward",
            "first_phase": 1,
            "count": len(records),
        },
    )


if __name__ == "__main__":
    main()
