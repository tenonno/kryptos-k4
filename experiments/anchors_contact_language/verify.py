"""H211　列の送りを独立に復元し、全文の各位置から一致する窓を数える。"""

import json
from math import comb
from pathlib import Path

from experiments.anchors_words.run import np, read_books
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def targets():
    domain, observed = {}, {}
    for column in range(1, 10):
        pos = list(range(column, 98, 9))
        pins = [i for i in pos if i - 1 in PUBLIC]
        steps = []
        for d in range(1, 26, 2):
            base = {i: (AZ.index(CT[i - 1]) - ((i - 1) // 9) * d) % 26 for i in pos}
            if all((base[i] == base[j]) == (PUBLIC[i - 1] == PUBLIC[j - 1]) for i in pins for j in pins):
                steps.append(base)
        if len(steps) != 1:
            continue
        base = steps[0]
        for i in pos:
            if i not in pins:
                domain[i] = "".join(sorted({PUBLIC[j - 1] for j in pins}))
                for j in pins:
                    if base[i] == base[j]:
                        observed[i] = PUBLIC[j - 1]
    return dict(sorted(domain.items())), dict(sorted(observed.items()))


def study(text, domain, observed):
    n = len(text) - 96
    a = np.frombuffer(text.encode("ascii"), dtype="u1")
    h = np.zeros(n, dtype="i2")
    inside = h.copy()
    literal = np.ones(n, dtype=bool)
    low = np.full(n, 41, dtype="i2")
    high = np.zeros(n, dtype="i2")
    run = np.zeros(n, dtype=bool)
    streak = np.zeros(n, dtype="i2")
    for rank, (i, letters) in enumerate(domain.items(), 1):
        values = a[i - 1 : i + n - 1]
        hit = np.zeros(n, dtype=bool)
        for x in letters:
            hit |= values == ord(x)
        h += hit
        if i in observed:
            inside += hit
            literal &= values == ord(observed[i])
        low[(low == 41) & hit] = rank
        high[hit] = rank
        streak = (streak + 1) * hit
        run |= streak >= 4
    span = np.maximum(0, high - low + 1)
    counts = np.bincount(41 * h + span, minlength=41 * 41)
    small = 0
    for code in np.flatnonzero(counts):
        k, s = divmod(int(code), 41)
        if k >= 2:
            num = sum((41 - r) * comb(r - 2, k - 2) for r in range(k, s + 1))
            small += int(counts[code]) * (num * comb(40, 4) <= 37 * comb(40, k))
    uniq = set()
    pos = list(domain)
    for start in np.flatnonzero((h == 4) & run):
        idx = low[start] - 1
        uniq.add(tuple(start + j for j in pos[idx : idx + 4]))
    outside = h - inside
    record = {
        "n": n,
        "as_low": small,
        "h4": int((h == 4).sum()),
        "h4_s4": int((run & (h == 4)).sum()),
        "run4": int(run.sum()),
        "fixed4": int((inside == 4).sum()),
        "fixed4_only": int(((inside == 4) & (h == 4)).sum()),
        "literal": int(literal.sum()),
        "literal_only": int((literal & (h == 4)).sum()),
        "outside_none": int((outside == 0).sum()),
    }
    return (
        record,
        len(uniq),
        np.bincount(37 * inside + outside, minlength=5 * 37),
        np.bincount(outside[literal], minlength=37),
        [int(i) for i in np.flatnonzero(literal)],
    )


def main():
    doc = json.loads((HERE / "results.json").read_text("utf8"))
    domain, observed = targets()
    assert {str(i): s for i, s in domain.items()} == doc["targets"]
    assert {str(i): s for i, s in observed.items()} == doc["observed"]
    assert doc["score"] == 37 / comb(40, 4)
    old = json.loads((HERE.parent / "anchors_clusters/results.json").read_text("utf8"))
    earlier = old["controls"]["all9"]["natural"]["models"]["progress9"]
    overlap = doc["overlap"]
    assert earlier["equal_hits"] == overlap["h4"]
    assert earlier["equal_and_low"] == overlap["h4_s4"]
    assert earlier["as_low"] == overlap["as_low"]
    assert earlier["histogram"] == overlap["histogram"][: len(earlier["histogram"])]
    books = read_books()
    hist = np.zeros(5 * 37, dtype=int)
    literal = np.zeros(37, dtype=int)
    index = []
    for num, terms in books.items():
        source = "".join(terms)
        rec, n, counts, lcounts, offsets = study(source, domain, observed)
        for offset in offsets:
            text = source[offset : offset + 97]
            assert all(text[i - 1] == x for i, x in observed.items())
            hits = [i for i, labels in domain.items() if text[i - 1] in labels]
            index.append(
                {
                    "book": num,
                    "start": offset + 1,
                    "35_46": text[34:46],
                    "hits": hits,
                    "outside": len(hits) - len(observed),
                }
            )
        saved = doc["books"][str(num)]
        assert rec == saved["natural"] == saved["planted"] and n == saved["distinct_contacts"]
        hist += counts
        literal += lcounts
    natural = doc["totals"]["natural"]
    assert hist.reshape(5, 37).tolist() == natural["inside_outside"]
    assert literal.tolist() == natural["literal_outside"]
    assert np.bincount([r["outside"] for r in index], minlength=37).tolist() == literal.tolist()
    assert sorted(index, key=lambda r: r["outside"])[:6] == doc["examples"]["literal"]
    for name, summary in doc["totals"].items():
        assert summary["n"] == natural["n"]
        for key in doc["books"][str(next(iter(books)))][name]:
            assert sum(b[name][key] for b in doc["books"].values()) == summary[key]
    for kind, examples in doc["examples"].items():
        for ex in examples:
            start = ex["start"] - 1
            text = "".join(books[ex["book"]])[start : start + 97]
            assert text[34:46] == ex["35_46"]
            hits = [i for i, letters in domain.items() if text[i - 1] in letters]
            assert ex["hits"] == hits and ex["outside"] == len(hits) - 4
            assert set(observed) <= set(hits)
            if kind == "literal":
                assert all(text[i - 1] == v for i, v in observed.items())
    (HERE / "literal.json").write_text(json.dumps(index, indent=1) + "\n", "utf8")
    print(
        "verified",
        len(books),
        "books",
        natural["n"],
        "windows",
        overlap["n"],
        "H207 windows",
    )


if __name__ == "__main__":
    main()
