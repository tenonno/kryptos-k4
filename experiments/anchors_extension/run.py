"""H213　直接の一致だけで連続して予測できる長さを、幅と二字組の開始を選び直して比較。"""

import json
from collections import Counter
from pathlib import Path
from random import Random

from experiments.anchors_clusters.run import EMPTY, patterns, sample
from experiments.anchors_influence.run import SEED as PREV
from experiments.anchors_influence.run import corpus
from experiments.anchors_prose.run import plant
from experiments.anchors_unseen.run import CODE, NAMES, PINS, N, np
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 21336
GRID = patterns()
PICKS = np.asarray([i for i, row in GRID["progress9"].items() if CODE[i] in row])
ALL = np.arange(N)
PUB = np.array([PINS.get(i, -1) + 1 for i in range(N)], np.uint8)
METRICS = ("columns", "pairs", "nine", "first", "nine_first", "nine_either", "union")
CHUNK = 4000


def column_table(domain):
    a = np.zeros((N, 26), np.uint8)
    for i, mapping in domain.items():
        for y, x in mapping.items():
            a[i, y] = AZ.index(x) + 1
    return a


TABLES = {k: column_table(t) for k, t in GRID.items() if t}


def direct_pairs(data, start):
    """同じ刻字対の同じ側に公開文字を直接移す。公開対応が衝突する側だけ空白。"""
    a = data[:, start : start + 96 : 2].astype(np.int16)
    b = data[:, start + 1 : start + 96 : 2]
    tokens = a * 26 + b
    out = np.zeros_like(data)
    cols = np.arange(start, start + 96, 2)
    for side in (0, 1):
        seen = PUB[cols + side]
        transferred = out[:, cols + side]
        for k in np.flatnonzero(seen):
            valid = tokens == tokens[:, k : k + 1]
            mismatch = valid & (transferred != 0) & (transferred != seen[k])
            transferred[valid] = seen[k]
            transferred[mismatch] = 255
        transferred[transferred == 255] = 0
        out[:, cols + side] = transferred
    out[:, PUB > 0] = 0
    return out


def union(x, y):
    return np.where((x == 0) | (y == 0) | (x == y), x | y, 0)


def length(a):
    block = np.zeros((len(a), 16), np.uint8)
    block[:, :13] = np.packbits(a != 0, axis=1, bitorder="little")
    lo, hi = block.view("<u8").T
    out = np.zeros(len(a), np.uint8)
    while (alive := (lo | hi) != 0).any():
        out += alive
        lo = lo & ((lo >> 1) | (hi << 63))
        hi = hi & (hi >> 1)
    return out


def evaluate(data, conditioned=False, truth=None):
    pairs = [direct_pairs(data, start) for start in (0, 1)]
    counts = np.array([length(p) for p in pairs])
    pair = counts.max(axis=0)
    both = pair.copy()
    col = np.zeros(len(data), np.uint8)
    nine = first = one = two = None
    if truth is not None:
        total = matched = exact = runs = 0
    for name, table in TABLES.items():
        if conditioned and name != "progress9":
            continue
        transfer = table[ALL, data]
        simple = length(transfer)
        np.maximum(col, simple, out=col)
        for start, y in enumerate(pairs):
            result = union(transfer, y)
            combined = length(result)
            np.maximum(both, combined, out=both)
            if name == "progress9":
                nine = simple
                first = counts[0]
                if not start:
                    one = combined
                else:
                    two = combined
            if truth is not None:
                for k in np.flatnonzero(combined >= 5):
                    for _, _, seq in spans(result[k], 5):
                        left = seq[0]
                        right = seq[-1] + 1
                        correct = int(np.sum(result[k, left:right] == truth[k, left:right]))
                        matched += correct
                        total += right - left
                        runs += 1
                        exact += int(correct == right - left)
    if conditioned:
        return {"nine_first": one, "nine_second": two, "nine_either": np.maximum(one, two)}, {}
    quality = (
        {"number": runs, "letters": total, "correct": matched, "all": exact} if truth is not None else {}
    )
    return dict(
        zip(METRICS, (col, pair, nine, first, one, np.maximum(one, two), both), strict=True)
    ), quality


def spans(row, minimum):
    i = 0
    while i < N:
        if row[i] == 0:
            i += 1
            continue
        j = i + 1
        while j < N and row[j]:
            j += 1
        if j - i >= minimum:
            yield i + 1, "".join(AZ[x - 1] for x in row[i:j]), list(range(i, j))
        i = j


def observed():
    trials = np.array([CODE], np.uint8)
    pairs = [direct_pairs(trials, s)[0] for s in range(2)]
    items = []
    for name, table in TABLES.items():
        for start, y in enumerate(pairs):
            row = union(table[ALL, CODE], y)
            for i, txt, _ in spans(row, 3):
                items.append([name, start + 1, i, txt])
    return {"runs": items, "statistics": {k: int(v[0]) for k, v in evaluate(trials)[0].items()}}


def metrics(rows, conditioned=False, truth=None):
    result = {}
    stats = Counter()
    for i in range(0, len(rows), CHUNK):
        part = rows[i : i + CHUNK]
        cnt, quality = evaluate(part, conditioned, None if truth is None else truth[i : i + CHUNK])
        for name, v in cnt.items():
            if name not in result:
                result[name] = np.zeros(N + 1, dtype=int)
            result[name] += np.bincount(v, minlength=N + 1)
        stats.update(quality)
    return {
        "n": len(rows),
        "histogram": {k: np.trim_zeros(v, "b").tolist() for k, v in result.items()},
        "five": {k: int(v[5:].sum()) for k, v in result.items()},
        "comparison": dict(stats),
    }


def nulls(rng, size=99999):
    data = np.tile(np.array(CODE, np.uint8), (size, 1))
    for k in range(0, size, CHUNK):
        data[k : k + CHUNK] = sample(data[k : k + CHUNK], rng)
    return data


def conditioned(rng, size=100000):
    written = 0
    trials = 0
    result = np.empty((size, N), np.uint8)
    while written < size:
        data = np.tile(np.array(CODE, np.uint8), (CHUNK, 1))
        for b in (0, 1):
            idx = np.array([i for i in EMPTY if CODE[i] % 2 == b and i not in PICKS])
            data[:, idx] = np.array(CODE)[idx][rng.random((len(data), len(idx))).argsort(axis=1)]
        valid = np.sum(TABLES["progress9"][ALL, data] != 0, axis=1) == len(PICKS)
        take = min(size - written, int(valid.sum()))
        result[written : written + take] = data[valid][:take]
        written += take
        trials += len(data)
    return trials, result


def pair_plant(pt, seed):
    rng = Random(seed)
    blocks = [26 * pt[i] + pt[i + 1] for i in range(0, 96, 2)]
    assigned = {}
    col = {}
    for i, x in enumerate(blocks):
        if not PUB[2 * i] and not PUB[2 * i + 1]:
            continue
        a = CODE[i * 2] if PUB[2 * i] else None
        b = CODE[i * 2 + 1] if PUB[2 * i + 1] else None
        for h, y in enumerate((a, b)):
            if y is not None and assigned.setdefault((x, h), y) != y:
                return None
    for x in dict.fromkeys(blocks):
        if (x, 0) in assigned and (x, 1) in assigned:
            col[x] = assigned[x, 0] * 26 + assigned[x, 1]
    if len(set(col.values())) != len(col):
        return None
    used = set(col.values())
    free = [x for x in dict.fromkeys(blocks) if x not in col]
    free.sort(key=lambda x: (x, 0) not in assigned and (x, 1) not in assigned)
    for x in free:
        for _ in range(100):
            y = assigned.get((x, 0), rng.randrange(26)) * 26 + assigned.get((x, 1), rng.randrange(26))
            if y not in used:
                col[x] = y
                used.add(y)
                break
        else:
            return None
    code = [y for x in blocks for y in divmod(col[x], 26)]
    shift = rng.randrange(26)
    code.append((pt[-1] + shift) % 26)
    assert all(code[i] == CODE[i] for i in PINS)
    reverse = {y: x for x, y in col.items()}
    assert len(reverse) == len(col)
    assert all(
        divmod(reverse[26 * code[i] + code[i + 1]], 26) == tuple(pt[i : i + 2]) for i in range(0, 96, 2)
    )
    assert (code[-1] - shift) % 26 == pt[-1]
    return code


def main():
    rng = np.random.default_rng(SEED)
    actual = observed()
    print(actual, flush=True)
    null = metrics(nulls(rng))
    attempts, data = conditioned(rng)
    given = metrics(data, True)
    print(null["five"], given["five"], attempts, flush=True)
    book = list(corpus())
    pts = [[PINS.get(i, AZ.index(c)) for i, c in enumerate(txt)] for _, _, txt in book]
    controls = {}
    for k, name in enumerate((*NAMES, "pairs")):
        rows = []
        truths = []
        for i, (_, _, txt) in enumerate(book):
            code = (
                plant(txt, k, PREV + 100000 * k + 3 * i + 1) if k < 3 else pair_plant(pts[i], SEED + i)
            )
            if code is not None:
                rows.append(code)
                truths.append(pts[i])
        data = np.array(rows, np.uint8)
        natural = metrics(data, truth=np.array(truths, np.uint8) + 1)
        negative = metrics(sample(data, rng))
        controls[name] = {"natural": natural, "negative": negative}
        print(name, len(data), natural["five"], natural["comparison"], flush=True)
    obj = {
        "seed": SEED,
        "actual": actual,
        "unconditional": null,
        "conditioned": given,
        "attempted": attempts,
        "controls": controls,
    }
    (HERE / "results.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
