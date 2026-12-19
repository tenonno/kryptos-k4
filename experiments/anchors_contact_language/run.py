"""H211　公開文字と同じ文字になる位置を8冊の全97字窓で数える。"""

import json
from pathlib import Path

from experiments.anchors_clusters.run import patterns, ranges, sample
from experiments.anchors_influence.run import corpus
from experiments.anchors_prose.run import plant
from experiments.anchors_unseen.run import np
from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 21136
BLOCK = 8192
N = len(CT)
DOMAIN = patterns()["progress9"]
POS = list(DOMAIN)
M = len(POS)
FREE = [i for i in range(N) if i not in PUBLIC]
G = len(AZ)
RANGES = ranges(M)
NAMES = ("natural", "planted", "plain_shuffle", "cipher_shuffle")
assert M == 40 and len(FREE) == 73


def tables():
    plain = np.full((M, G), G, dtype=np.uint8)
    cipher = plain.copy()
    for j, i in enumerate(POS):
        labels = {x for u, x in PUBLIC.items() if (i - u) % 9 == 0}
        for x in labels:
            plain[j, AZ.index(x)] = AZ.index(x)
        for code, x in DOMAIN[i].items():
            cipher[j, code] = AZ.index(x)
        assert labels == set(DOMAIN[i].values())
    target = cipher[np.arange(M), [AZ.index(CT[i]) for i in POS]]
    hit = np.flatnonzero(target != G)
    assert len(hit) == 4 and hit[-1] + 1 - hit[0] == 4
    return plain, cipher, hit, target[hit]


PLAIN, CIPHER, FIXED, LETTERS = tables()


def substitution(seed):
    # 同じ生成種で各平文字を入れて全位置の出力を一度だけ作る。
    table = np.array([plant(x * N, 1, seed) for x in AZ], dtype=np.uint8).T
    assert (np.sort(table[FREE], axis=1) == np.arange(G)).all()
    assert all(np.all(table[i] == AZ.index(CT[i])) for i in PUBLIC)
    return table


def fresh():
    return {
        "joint": np.zeros((M + 1, M + 1), dtype=np.int64),
        "inside_outside": np.zeros((5, M - 3), dtype=np.int64),
        "literal_outside": np.zeros(M - 3, dtype=np.int64),
        "run4_outside": np.zeros(M - 3, dtype=np.int64),
        "compact_starts": np.zeros(M - 3, dtype=np.int64),
    }


def add(rows, stat):
    hits = rows != G
    h = hits.sum(axis=1)
    a = hits.argmax(axis=1)
    s = np.where(h > 0, M - hits[:, ::-1].argmax(axis=1) - a, 0)
    inside = hits[:, FIXED].sum(axis=1)
    outside = h - inside
    literal = (rows[:, FIXED] == LETTERS).all(axis=1)
    run = (hits[:, :-3] & hits[:, 1:-2] & hits[:, 2:-1] & hits[:, 3:]).any(axis=1)
    compact = (h == 4) & (s == 4)
    np.add.at(stat["joint"], (h, s), 1)
    np.add.at(stat["inside_outside"], (inside, outside), 1)
    np.add.at(stat["literal_outside"], outside[literal], 1)
    np.add.at(stat["run4_outside"], h[run] - 4, 1)
    np.add.at(stat["compact_starts"], a[compact], 1)
    return a, compact, inside, literal, outside


def summary(stat):
    tab = stat["joint"]
    short = tab[RANGES <= RANGES[4, 4] + 1e-15]
    assert tab[4, 4] == stat["run4_outside"][0] == stat["compact_starts"].sum()
    assert tab.sum() == stat["inside_outside"].sum()
    return {
        "n": int(tab.sum()),
        "as_low": int(short.sum()),
        "h4": int(tab[4].sum()),
        "h4_s4": int(tab[4, 4]),
        "run4": int(stat["run4_outside"].sum()),
        "fixed4": int(stat["inside_outside"][4].sum()),
        "fixed4_only": int(stat["inside_outside"][4, 0]),
        "literal": int(stat["literal_outside"].sum()),
        "literal_only": int(stat["literal_outside"][0]),
        "outside_none": int(stat["inside_outside"][:, 0].sum()),
        "histogram": tab.sum(axis=1).tolist(),
        **{k: v.tolist() for k, v in stat.items() if k != "joint"},
    }


def save_example(examples, name, num, start, source, rows, cnt):
    places = [POS[j] + 1 for j, x in enumerate(rows) if x != G]
    examples[name].append(
        {
            "outside": int(cnt),
            "book": num,
            "start": start + 1,
            "35_46": source[start + 34 : start + 46],
            "hits": places,
        }
    )


def main():
    totals = {name: fresh() for name in NAMES}
    examples = {"fixed4": [], "literal": []}
    books = {}
    total_ids = 0
    prng = np.random.default_rng(SEED)
    crng = np.random.default_rng(SEED + 1)
    overlap = fresh()
    for _, _, text in corpus():
        add(PLAIN[np.arange(M), [AZ.index(text[i]) for i in POS]][None, :], overlap)
    for k, (num, terms) in enumerate(read_books().items()):
        source = "".join(terms)
        values = np.array(list(map(AZ.index, source)), dtype=np.uint8)
        windows = np.lib.stride_tricks.sliding_window_view(values, N)
        stat = {name: fresh() for name in NAMES}
        unique = set()
        table = substitution(SEED + 100 + k)
        for offset in range(0, len(windows), BLOCK):
            raw = windows[offset : offset + BLOCK]
            row = PLAIN[np.arange(M), raw[:, POS]]
            a, compact, inside, literal, outside = add(row, stat["natural"])
            for j in np.flatnonzero(compact):
                unique.add(tuple(offset + int(j) + p for p in POS[a[j] : a[j] + 4]))
            for name, found in (("fixed4", inside == 4), ("literal", literal)):
                for j in np.flatnonzero(found):
                    save_example(examples, name, num, offset + int(j), source, row[j], outside[j])
            cipher = table[np.arange(N), raw]
            predicted = CIPHER[np.arange(M), cipher[:, POS]]
            assert np.array_equal(row, predicted)
            add(predicted, stat["planted"])
            shuffled = raw.copy()
            shuffled[:, FREE] = prng.permuted(raw[:, FREE], axis=1)
            add(PLAIN[np.arange(M), shuffled[:, POS]], stat["plain_shuffle"])
            negative = sample(cipher, crng)
            add(CIPHER[np.arange(M), negative[:, POS]], stat["cipher_shuffle"])
            assert np.array_equal(negative % 2, cipher % 2)
            assert np.array_equal(np.sort(negative, axis=1), np.sort(cipher, axis=1))
            assert np.array_equal(np.sort(shuffled, axis=1), np.sort(raw, axis=1))
        rec = {}
        for name in NAMES:
            for field, data in stat[name].items():
                totals[name][field] += data
            rec[name] = {a: v for a, v in summary(stat[name]).items() if isinstance(v, int)}
        rec["distinct_contacts"] = len(unique)
        total_ids += len(unique)
        books[num] = rec
        print(num, rec["natural"], len(unique), flush=True)
    for name, ex in examples.items():
        ex.sort(key=lambda z: z["outside"])
        examples[name] = ex[:6]
    output = {name: summary(totals[name]) for name in NAMES}
    assert output["natural"] == output["planted"]
    for name, s in output.items():
        print(name, {a: v for a, v in s.items() if isinstance(v, int)}, flush=True)
    result = {
        "seed": SEED,
        "targets": {i + 1: "".join(sorted(DOMAIN[i].values())) for i in POS},
        "observed": {POS[j] + 1: AZ[x] for j, x in zip(FIXED, LETTERS, strict=True)},
        "score": float(RANGES[4, 4]),
        "books": books,
        "totals": output,
        "distinct_contacts": total_ids,
        "overlap": summary(overlap),
        "examples": examples,
    }
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
