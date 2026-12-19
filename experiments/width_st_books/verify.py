"""H271　全分割と直接の語境界、全パターンの首位、合成97字の再暗号化を検算。"""

import re
from bisect import bisect_right
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import accumulate, combinations
from math import comb
from random import Random

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS
from experiments.width_blind_t.common import read, secret
from experiments.width_blind_t.context import extract
from experiments.width_st_books.common import load, save
from k4.data import CRIB_CHARS as KNOWN_TEXT
from k4.data import K4_CIPHERTEXT as C
from k4.data import STD_ALPHABET as ABC
from k4.data import check_cribs

GIVEN = KNOWN_TEXT[32] + KNOWN_TEXT[33]
assert C[32:34] == C[42:44] and GIVEN[0] != GIVEN[1]
NEAR = [37, 38, 39, 44, 45, 46]
MORE = [34, 35, 36, 47, 48, 49]
ALL = NEAR + [40, 41] + MORE
MODES = {
    "st": [],
    "short_hide": NEAR,
    "short": NEAR + [40, 41],
    "long_hide": NEAR + MORE,
    "long": ALL,
    "target": [40, 41],
}
PAIRS = [x + y for x in ABC for y in ABC]
K = PAIRS.index("AN")


def parity(c, i):
    return (ABC.index(c) ^ (i + 1)) & 1


def signature(word, slots):
    return sum(parity(word[i], i) << k for k, i in enumerate(slots))


TAGS = {x: parity(C[i], i) for i, x in KNOWN_TEXT.items()}
for i, x in KNOWN_TEXT.items():
    assert TAGS[x] == parity(C[i], i)
assert all(TAGS[x] == parity(C[i], i) for i, x in enumerate(GIVEN, 42))
FREE = sorted(set(ABC) - TAGS.keys())
N = 13 - sum(TAGS.values())
NPART = comb(len(FREE), N)
FULL = (1 << NPART) - 1


def support():
    allow = {x: [0, 0] for x in ABC}
    for index, chosen in enumerate(combinations(FREE, N)):
        for x in ABC:
            allow[x][TAGS.get(x, x in chosen)] |= 1 << index
    return {i: {x: allow[x][parity(C[i], i)] for x in ABC} for i in ALL}


@lru_cache(maxsize=8192)
def variants(marks):
    # 各未定文字を出現位置の集合で表し、奇数組に入れる文字の部分集合を列挙。
    out = []
    for n in range(len(marks) + 1):
        if 0 <= N - n <= len(FREE) - len(marks):
            w = comb(len(FREE) - len(marks), N - n)
            out.extend((sum(chosen), w) for chosen in combinations(marks, n))
    assert sum(w for _, w in out) == NPART
    return out


def verify_book(doc, text, words, masks, table, contexts, excerpts):
    ends = list(accumulate(map(len, words)))
    ids = [m.start() - 42 for m in re.finditer(GIVEN, text) if 42 <= m.start() <= len(text) - 55]
    assert (len(text) - 96, len(ids)) == (doc["n"], doc["st"])
    results = {mode: {"weighted": [0] * 676, "raw": [0] * 676} for mode in MODES}
    for start in ids:
        pair = text[start + 40 : start + 42]
        p = 26 * ABC.index(pair[0]) + ABC.index(pair[1])
        pos = [bisect_right(ends, start + i) for i in range(40, 44)]
        cut = "".join(
            text[start + i + 40] + (" " if i < 3 and pos[i] != pos[i + 1] else "") for i in range(4)
        )
        token = " ".join(words[pos[0] : pos[-1] + 1])
        for mode, slots in MODES.items():
            valid = FULL
            for i in slots:
                valid &= masks[i][text[start + i]]
                if not valid:
                    break
            if valid:
                weight = valid.bit_count()
                results[mode]["weighted"][p] += weight
                results[mode]["raw"][p] += 1
                if mode == "long" and pair == "AN":
                    excerpts.append(
                        [doc["group"], doc["id"], start + 1, text[start + 34 : start + 50], weight]
                    )
                if pair in contexts[mode]:
                    cuts, tokens = contexts[mode][pair]
                    cuts[cut] += weight
                    tokens[token] += weight
        fixed = 0
        marks = {}
        for j, i in enumerate(ALL):
            x = text[start + i]
            if x in TAGS:
                fixed += TAGS[x] << j
            else:
                marks[x] = marks.get(x, 0) + (1 << j)
        for label, w in variants(tuple(marks.values())):
            table[fixed + label, p] += w
    assert results == doc["data"]
    return ids


def verify_context(context, saved):
    for mode, chosen in context.items():
        for pair, (cuts, tokens) in chosen.items():
            original = saved[mode][pair]
            assert cuts == original["cuts"]
            assert [list(row) for row in tokens.most_common(12)] == original["words"]
            assert sum(cuts.values()) == sum(tokens.values()) == original["weight"]


def verify_counts(info, values):
    counts = values.tolist()
    total = sum(counts)
    assert counts == info["weights"] and total == info["total"]
    assert info["AN"] == counts[K] / total
    assert info["rank"] == 1 + sum(v > counts[K] for v in counts)
    order = sorted(range(676), key=counts.__getitem__, reverse=True)
    assert info["top"] == [[PAIRS[p], counts[p] / total] for p in order[:12] if counts[p]]


def verify_patterns(g, table, docs, report, choices):
    total = 0
    for mode, slots in MODES.items():
        s = report["pooled"][mode] if g is None else report["groups"][g][mode]
        projected = np.zeros((1 << len(slots), 676), np.int64)
        for i, row in enumerate(table):
            j = sum(((i >> ALL.index(k)) & 1) << p for p, k in enumerate(slots))
            projected[j] += row
        key = signature(C, slots)
        assert key == report["actual"][mode]
        actual = projected[key]
        if g is not None:
            assert [int(row.argmax()) if row.any() else -1 for row in projected] == choices[g][mode]
        total += len(projected)
        weights = np.array([d["data"][mode]["weighted"] for d in docs])
        raw = np.array([d["data"][mode]["raw"] for d in docs])
        assert np.array_equal(weights.sum(0), actual)
        verify_counts(s, actual)
        verify_counts(s["raw"], raw.sum(0))

        def first(row):
            return int(row[K] > max(row[:K].max(), row[K + 1 :].max()))

        assert sum(first(row) for row in weights) == s["AN_first"]
        assert sum(first(actual - row) for row in weights) == s["AN_first_loo"]
        assert Counter(PAIRS[row.argmax()] for row in actual - weights if row.any()) == s["loo_top"]
        assert [float(row[K] / row.sum()) for row in actual - weights if row.any()] == s[
            "AN_without_one"
        ]
        assert sum(row.any() for row in weights) == s["active"]
        assert sum(row[K] > 0 for row in weights) == s["AN_books"]
        assert weights.sum(1).max() / actual.sum() == s["max_book"]
        null = Counter()
        for subset in combinations(slots, sum(ABC.index(C[i]) & 1 for i in slots)):
            code = {i: ABC[int(i in subset)] for i in slots}
            row = projected[signature(code, slots)]
            null["n"] += 1
            if not row.any():
                null["empty"] += 1
                continue
            diff = int(row[K]) * int(actual.sum()) - int(actual[K]) * int(row.sum())
            null["ge"] += diff >= 0
            null["tie"] += diff == 0
            null["first"] += first(row)
        assert null == Counter(s["null"])
    return total


def verify_encryption(records, ids, text, group, rng, digest, controls, choice):
    starts = rng.sample(ids, min(len(ids), 256))
    assert len(starts) == len(records)
    for start, row in zip(starts, records, strict=True):
        g, _, offset, seed, truth, visible, *negs = row
        assert group == g and start + 1 == offset
        pt = list(text[start : start + 97])
        for i, x in KNOWN_TEXT.items():
            pt[i] = x
        pt = "".join(pt)
        assert check_cribs(pt) == (24, 24) and pt[40:44] == truth + GIVEN
        alpha, delta = secret(seed)
        assert sorted(alpha) == list(ABC)
        for i in (42, 43):
            delta[i] = (ABC.index(C[i]) - alpha.index(pt[i])) % 26
        assert all((j - i - 1) % 2 == 0 for i, j in enumerate(delta))
        intermediate = pt.translate(str.maketrans(alpha, ABC))
        code = "".join(
            (ABC[j:] + ABC[:j])[ABC.index(x)] for x, j in zip(intermediate, delta, strict=True)
        )
        assert len(code) == 97 and all(code[i] == C[i] for i in [*KNOWN_TEXT, 42, 43])
        assert "".join(code[i] for i in ALL) == visible
        digest.update(code.encode())
        for (mode, slots), moved in zip(MODES.items(), negs, strict=True):
            source = Random(seed + 1000000) if mode == "target" else rng
            assert moved == "".join(code[i] for i in source.sample(slots, len(slots)))
            other = list(code)
            for i, x in zip(slots, moved, strict=True):
                other[i] = x
            assert Counter(code) == Counter(other)
            digest.update("".join(other).encode())
            for kind, data in (("positive", code), ("negative", other)):
                idx = signature(data, slots)
                label = choice[mode][idx]
                guess = PAIRS[label] if label >= 0 else "-"
                same = idx == signature(C, slots)
                controls[mode][kind].update(
                    {
                        "n": 1,
                        "hit": guess == truth,
                        "empty": label < 0,
                        "AN": truth == "AN",
                        "guess_AN": guess == "AN",
                        "correct_AN": guess == truth == "AN",
                        "same": same,
                        "same_hit": same and guess == truth,
                        "same_AN": same and truth == "AN",
                    }
                )


def main():
    report = load("results.json")
    samples = load("samples.json.gz")
    docs = load("books.json.gz")
    choice = load("choices.json.gz")
    contexts = load("context.json")
    rng = Random(report["seed"])
    digest = sha256()
    masks = support()
    assert report["seed"] == 27143 and len(docs) == len(ITEMS) == 48
    patterns = 0
    excerpts = []
    combined = np.zeros((1 << len(ALL), 676), np.int64)
    for group, ref in zip(GROUPS, GROUPS[::-1], strict=True):
        table = np.zeros((1 << len(ALL), 676), np.int64)
        ctrl = {mode: {kind: Counter() for kind in ("positive", "negative")} for mode in MODES}
        ctx = {
            mode: {pair: (Counter(), Counter()) for pair in chosen}
            for mode, chosen in contexts[group].items()
        }
        group_docs = [d for d in docs if d["group"] == group]
        for doc in group_docs:
            (item,) = [e for e in ITEMS if e["pg_id"] == doc["id"] and e["split"] == group]
            text, words = extract(item)
            assert text == read(item)
            ids = verify_book(doc, text, words, masks, table, ctx, excerpts)
            records = [row for row in samples["records"] if row[:2] == [group, doc["id"]]]
            verify_encryption(records, ids, text, group, rng, digest, ctrl, choice[ref])
        assert ctrl == report["controls"][group]
        patterns += verify_patterns(group, table, group_docs, report, choice)
        combined += table
        verify_context(ctx, contexts[group])
        print(group, "ok", flush=True)
        del table
    assert samples["count"] == len(samples["records"]) and samples["digest"] == digest.hexdigest()
    pooled_patterns = verify_patterns(None, combined, docs, report, choice)
    assert excerpts == report["long_AN"]
    result = {
        "books": len(docs),
        "windows": sum(d["n"] for d in docs),
        "st_windows": sum(d["st"] for d in docs),
        "partitions": NPART,
        "patterns": patterns,
        "pooled_patterns": pooled_patterns,
        "checked_positive_97": samples["count"],
        "checked_negative_97": len(MODES) * samples["count"],
        "digest": digest.hexdigest(),
    }
    save("verification.json", result)
    print(result)


if __name__ == "__main__":
    main()
