"""H245　全てのNを起点に窓ごとに分割を数え直し、秘密鍵も再構成する。"""

import gzip
import json
from collections import Counter
from itertools import combinations

from experiments.width_41_books.run import (
    AZ,
    CT,
    FOCUS,
    GROUPS,
    HERE,
    ITEMS,
    NEXT,
    PUBLIC,
    TARGET,
    N,
    keyparts,
    read,
)
from k4.data import check_cribs


def check_lines(s, eligible, goal, sides):
    all_counts = Counter()
    hidden = Counter()
    exact = Counter()
    for i in range(len(s) - N + 1):
        if s[i + NEXT] != PUBLIC[NEXT - 16]:
            continue
        before = s[i + TARGET]
        all_counts[before] += 1
        need = {}
        for j in FOCUS:
            if j == TARGET:
                continue
            x = s[i + j]
            if sides.get(x, need.setdefault(x, goal[j])) != goal[j]:
                break
        else:
            possible = eligible
            for x, q in need.items():
                possible &= sides_map[x][q]
            hidden[before] += possible.bit_count()
            exact[before] += (possible & sides_map[before][goal[TARGET]]).bit_count()
    return {
        k: [d[x] for x in AZ] for k, d in [("raw", all_counts), ("hidden", hidden), ("exact", exact)]
    }


goal = [(i + 1 + AZ.index(x)) % 2 for i, x in enumerate(CT)]
sides = {x: goal[j] for j, x in PUBLIC.items()}
subsets = [
    set(s) | {x for x, b in sides.items() if b}
    for s in combinations(sorted(set(AZ) - sides.keys()), 13 - sum(sides.values()))
]
eligible = (1 << len(subsets)) - 1
sides_map = {
    x: [sum(1 << j for j, a in enumerate(subsets) if (x in a) == bool(q)) for q in range(2)] for x in AZ
}


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as file:
        samples = json.load(file)
    data = json.loads((HERE / "results.json").read_text())
    pop = 0
    total = 0
    counts = {g: [Counter(), Counter()] for g in GROUPS}
    for item, book in zip(ITEMS, data["books"], strict=True):
        assert item["pg_id"] == book["pg_id"]
        s = read(item)
        d = check_lines(s, eligible, goal, sides)
        assert d["raw"] == book["counts"]["next_only"][1]
        assert d["exact"] == book["counts"]["38-44/next"][0]
        assert d["hidden"] == book["counts"]["38-44/hidden"][0]
        pop += sum(d["raw"])
        for group, pg, offset, seed, truth, code, neg in samples[book["start"] : book["start"] + 512]:
            assert group == item["split"] and pg == item["pg_id"]
            ref = next(g for g in GROUPS if g != group)
            plain = list(s[offset : offset + N])
            for j, x in PUBLIC.items():
                plain[j] = x
            plain = "".join(plain)
            assert check_cribs(plain) == (len(PUBLIC), len(PUBLIC))
            assert plain[TARGET] == truth and plain[NEXT] == PUBLIC[NEXT - 16]
            alpha, key = keyparts(seed)
            wheels = [AZ[k:] + AZ[:k] for k in range(26)]
            expected = "".join(wheels[key[j]][alpha.index(x)] for j, x in enumerate(plain))
            assert expected == code and Counter(code) == Counter(neg)
            assert all(code[j] == neg[j] for j in range(N) if j not in FOCUS or j == NEXT)
            total += 1
            for cnt, c in zip(counts[group], (code, neg), strict=True):
                bits = "".join(str((AZ.index(c[j]) + j + 1) % 2) for j in FOCUS)
                row = data["tables"][ref][bits]
                best = AZ[row.index(max(row))]
                cnt["cases"] += 1
                cnt["correct"] += int(best == truth)
                if best == "A":
                    cnt["pred_A"] += 1
                    cnt["correct_A"] += int(truth == best)
                if bits == data["actual"]:
                    cnt["match"] += 1
                    cnt["match_correct"] += int(truth == best)
    assert total == len(samples)
    for g in GROUPS:
        for name, cnt in zip(("positive", "negative"), counts[g], strict=True):
            assert all(data["controls"][g][name][k] == v for k, v in cnt.items())
    record = {
        "books": len(ITEMS),
        "windows_with_next": pop,
        "verified_samples": total,
        "partitions": len(subsets),
    }
    (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")
    print(record)


if __name__ == "__main__":
    main()
