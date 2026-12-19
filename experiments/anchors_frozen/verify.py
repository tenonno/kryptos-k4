"""H210の別検算。1列ずつ差に合う全送りを探し、保留の全順列を点検する。"""

import json
from collections import Counter
from functools import cache
from itertools import combinations
from math import comb
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .contact import np
from .run import count

HERE = Path(__file__).resolve().parent
F, H = [dict(enumerate(x, offset)) for offset, x in sorted(CRIBS.items())]
N, M = len(CT), len(AZ)
C = list(map(AZ.index, CT))


@cache
def allowed(conditions):
    valid = []
    for d in range(1, M, 2):
        if all(
            (x == y) == ((a - b - ((i - j) // 9) * d) % 26 == 0)
            for (i, x, a), (j, y, b) in combinations(conditions, 2)
        ):
            valid.append(d)
    return valid


def one(ct, labels):
    targets, contacts, forced = [], {}, {}
    for j in range(9):
        positions = range(j, N, 9)
        pins = tuple((i, labels[i], ct[i]) for i in positions if i in labels)
        ds = allowed(pins)
        if not ds:
            return [], {}, {}
        if len(ds) != 1:
            continue
        forced[j] = ds[0]
        for i in positions:
            if i in labels:
                continue
            targets.append(i)
            for k, x, code in pins:
                if (ct[i] - code) % 26 == ((i - k) // 9 * ds[0]) % 26:
                    contacts[i] = x
    return sorted(targets), contacts, forced


@cache
def rank(n, h, s):
    # 最初の一致の前方の空白を数えてから、残る位置を窓内で選ぶ。
    if h <= 1:
        return 1.0
    return sum(comb(min(n - i, s) - 1, h - 1) for i in range(n - h + 1)) / comb(n, h)


def outcome(targets, contacts):
    hits = sorted(k for k in contacts if k in targets)
    h = len(hits)
    s = targets.index(hits[-1]) - targets.index(hits[0]) + 1 if hits else 0
    return h, s, rank(len(targets), h, s)


def direct(arr, ref):
    totals = Counter()
    records = {n: Counter() for n in ref["levels"]}
    for ct in arr:
        front, a, d = one(ct, F)
        unseen = [i for i in front if i not in H]
        held = [(i, x) for i, x in a.items() if i in H]
        links = {}
        for i in unseen:
            for j in H:
                if i % 9 == j % 9 and (ct[j] - ct[i]) % 26 == ((j - i) // 9 * d[i % 9]) % 26:
                    links[i] = j
        only = list(a) == [40]
        total, b, _ = one(ct, PUBLIC)
        valid = bool(total)
        extra = {i: x for i, x in b.items() if i not in a}
        four = all(b.get(i) == x for i, x in zip((35, 39, 40, 41), "OLAN"))
        trio = 40 in a and links.get(39) == 66 and links.get(41) == 68
        precise = trio and (set(a) | set(links)) & set(unseen) == {39, 40, 41}
        low_full = valid and outcome(total, b)[2] <= ref["levels"]["full"]["score"]
        totals.update(
            {
                "trio": int(trio),
                "trio_valid": int(trio and valid),
                "precise_trio": int(precise),
                "precise_valid": int(precise and valid),
                "precise_with36": int(precise and four),
                "trio_low": int(trio and low_full),
                "precise_low": int(precise and low_full),
            }
        )
        totals.update(
            {
                "total": 1,
                "valid": int(valid),
                "direct41": int(40 in a),
                "direct41_valid": int(valid and 40 in a),
                "only41": int(only),
                "held_predictions": len(held),
                "held_misses": sum(x != H[i] for i, x in held),
                "held_correct": sum(x == H[i] for i, x in held),
                "held_relations": len(links),
                "two": int(links.get(39) == 66 and links.get(41) == 68),
                "returned36": int(35 in b),
                "all_four": int(four),
                "only_four": int(four and len(b) == 4),
            }
        )
        views = {"front": (front, a), "front_unknown": (unseen, a), "labels_hidden": (unseen, a | links)}
        if valid:
            views.update(full=(total, b), gain=(total, extra), omit41=([i for i in total if i != 40], b))
        for label, (domain, predictions) in views.items():
            h, s, score = outcome(domain, predictions)
            target = ref["levels"][label]
            if ct == C:
                assert (h, s, score) == (target["h"], target["s"], target["score"])
                calls = {
                    str(i + 1): f"={x + 1}" if type(x) is int else x
                    for i, x in ((k, predictions[k]) for k in sorted(predictions) if k in domain)
                }
                assert [i + 1 for i in domain] == target["eligible"] and calls == target["calls"]
            low = score <= target["score"]
            equal = h == target["h"]
            records[label].update(
                {
                    "eligible": 1,
                    "as_low": int(low),
                    "equal_h": int(equal),
                    "same_low": int(equal and low),
                    "at_least_h": int(h >= target["h"]),
                    "at_least2": int(h >= 2),
                    "only41_low": int(only and low),
                    "only41_equal": int(only and equal),
                    "only41_same_low": int(only and low and equal),
                    "given41_low": int(low and 40 in a),
                }
            )
    return dict(totals) | {"levels": {k: dict(v) for k, v in records.items()}}


def arrange():
    seq = C.copy()
    available = Counter(C[i] for i in H)

    def visit(slots):
        if not slots:
            yield seq.copy()
            return
        i = slots[0]
        for x in available:
            if x % 2 == C[i] % 2 and available[x]:
                available[x] -= 1
                seq[i] = x
                yield from visit(slots[1:])
                available[x] += 1

    yield from visit(list(H))


def witness(record):
    pt, code, maps, steps = [record[k] for k in ("plaintext", "cipher", "maps", "step")]
    assert record["direction"] == "forward" and record["first_row"] == 0 and record["first_column"] == 1
    assert check_cribs(pt) == (24, 24)
    assert all(code[i] == CT[i] for i in F) and all(sorted(row) == list(AZ) for row in maps)
    bits = {}
    recovered = []
    for i, c in enumerate(code):
        r, j = divmod(i, len(steps))
        x = AZ[maps[j].index(AZ[(AZ.index(c) - r * steps[j]) % M])]
        b = (i + 1 + AZ.index(c)) % 2
        assert bits.setdefault(x, b) == b
        recovered.append(x)
    assert "".join(recovered) == pt


def main():
    record = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    ref = record["actual"]
    old = json.loads((HERE.parent / "anchors_clusters/results.json").read_text(encoding="utf-8"))
    prior = old["actual"]["models"]["progress9"]
    full = ref["levels"]["full"]
    for name, k in (
        ("predicted", "calls"),
        ("span", "s"),
        ("hits", "h"),
        ("score", "score"),
        ("eligible", "eligible"),
    ):
        assert prior[name] == full[k]
    for group in record["controls"].values():
        witness(group["example"])
    assert direct([C], ref) == count(np.asarray([C]), ref)
    rng = np.random.default_rng(4210)
    for test in ("free84", "frozen41"):
        movable = [i for i in range(N) if i not in F and (i != 40 or test == "free84")]
        rows = np.tile(C, (2000, 1))
        for r in rows:
            for b in (0, 1):
                slots = [i for i in movable if C[i] % 2 == b]
                r[slots] = rng.permutation(r[slots])
        assert direct(rows.tolist(), ref) == count(rows, ref)
        print(test, "独立2000本の判定一致", flush=True)
    held = direct(arrange(), ref)
    assert held == record["reorders"]["held"] and held["total"] == 60480
    assert held["two"] * 28 == held["total"] == held["all_four"] * 168
    print("保留全順列と実物、合成3例を確認")


if __name__ == "__main__":
    main()
