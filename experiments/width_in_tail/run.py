"""同じ窓の後半だけでの順位を先に出し、別の著者群の中央を加えて再集計する。"""

from collections import Counter
from itertools import product

import numpy as np

from .common import AZ, GROUPS, IN, KNOWN, TAIL, encode, inputs, save, sources
from .model import Solver
from .short import shorten


def ranking(counter):
    values = counter.most_common()
    total = sum(counter.values())
    if not total:
        return {"total": 0}
    weight = counter[IN]
    return {
        "total": total,
        "mass_IN": weight / total,
        "rank_IN": 1 + sum(v > weight for _, v in values) if weight else None,
        "top": [[x, v / total] for x, v in values[:6]],
        "weights": dict(values),
    }


def pairs(solver):
    found = {}
    for x, y in product(solver.opts[92], solver.opts[93]):
        s = x + y
        n = solver.splits(s)
        if n and solver.check(s) == "ok":
            found[s] = n
    return found


def evaluate(solver, pair, books, other):
    allowed = np.array([[x in solver.opts[i] for x in AZ] for i in TAIL])
    good = np.ones(len(books.tail), dtype=bool)
    for j in range(12):
        good &= allowed[j, books.tail[:, j]]
    weights = {
        k: Counter()
        for k in (
            "pair",
            "one",
            "tail",
            "raw",
            "boundary",
            "joined",
            "at79",
            "at78",
            "at93",
        )
    }
    for xy, n in pair.items():
        weights["pair"][xy] += int(books.xy[encode(xy)]) * n
    hits = []
    reasons = Counter()
    shared = Counter()
    passed = set()
    books_in = set()
    joined_books = set()
    keep = KNOWN[solver.mode]
    for k in np.flatnonzero(good):
        s = "".join(AZ[x] for x in books.tail[k])
        xy = s[7:9]
        assert s[3] == xy[1]
        z = s[4]
        n = solver.splits(s)
        if not n:
            reasons["parity"] += 1
            continue
        weights["one"][xy] += n
        result = solver.check(s)
        reasons[result] += 1
        if result != "ok":
            continue
        assert xy in pair
        book, j, stop = books.origin[k].tolist()
        passed.add(book)
        if xy == IN:
            books_in.add(book)
        weights["tail"][xy] += n
        weights["raw"][xy] += 1
        weights["at79"][z] += n
        weights["at78"][xy[1]] += n
        weights["at93"][xy[0]] += n
        if stop:
            weights["boundary"][xy] += n
        options = []
        for x in solver.opts[42]:
            count = int(other.mid[encode(x + xy + z)])
            if not count:
                continue
            middle = keep[41] + x + keep[43] + xy + z
            text = s + middle
            m = solver.splits(text)
            outcome = solver.check(text) if m else "parity"
            shared[outcome] += 1
            if outcome == "ok":
                options.append([x, count, m])
                joined_books.add(book)
                weights["joined"][xy] += count * m
        hits.append([book, j, stop, s, n, options])
    info = {
        "single": int(good.sum()),
        "reasons": dict(reasons),
        "books": len(passed),
        "books_IN": len(books_in),
        "with_center": dict(shared),
        "joined_books": len(joined_books),
    }
    info.update(
        {
            k: ranking(u) if not k.startswith("at") else dict(u.most_common())
            for k, u in weights.items()
        }
    )
    info["short4"] = ranking(shorten(solver, pair, books, False))
    info["short7"] = ranking(shorten(solver, pair, books, True))
    return info, hits


def main():
    books = sources()
    cases = inputs(books)
    save("inputs.json", cases)
    results = {"corpus": {g: [v.total, len(v.tail)] for g, v in books.items()}}
    proof = {}
    windows = {}
    for mode, rows in cases.items():
        results[mode], proof[mode], windows[mode] = {}, {}, {}
        for name, (c, secret) in rows.items():
            s = Solver(c, mode)
            row = {"reason": s.reason, "domains": {i + 1: v for i, v in s.opts.items()}}
            results[mode][name] = row
            if s.reason:
                print(mode, name, s.reason, flush=True)
                continue
            pair = pairs(s)
            row["pairs"] = len(pair)
            windows[mode][name] = {}
            for i, g in enumerate(GROUPS):
                item, hits = evaluate(s, pair, books[g], books[GROUPS[1 - i]])
                row[g] = item
                windows[mode][name][g] = hits
            row["states"] = dict(Counter(s.checked.values()))
            row["attempts"] = dict(s.attempts)
            proof[mode][name] = s.proof()
            print(
                mode,
                name,
                len(pair),
                row["attempts"],
                [
                    (
                        row[g]["reasons"].get("ok", 0),
                        row[g]["tail"].get("top", [])[:1],
                        row[g]["tail"].get("rank_IN"),
                    )
                    for g in GROUPS
                ],
                flush=True,
            )
        save("all.json.gz", results)
        save(
            "results.json",
            {"corpus": results["corpus"]}
            | {m: v["actual"] for m, v in results.items() if m != "corpus"},
        )
        save("keys.json.gz", proof)
        save("windows.json.gz", windows)


if __name__ == "__main__":
    main()
