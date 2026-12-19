"""H257 不一致を示す位置対、4行の証明と全試料の集計。"""

import gzip
import json
from collections import Counter
from itertools import combinations
from math import comb, factorial

from experiments.width_row_mergers.input import AZ, CT, HERE, STYLES, P, legal_rows


def reason(i, j):
    if i in P and j in P:
        if P[i] == P[j] and CT[i] != CT[j]:
            return "one_plain_two_cipher"
        if P[i] != P[j] and CT[i] == CT[j]:
            return "one_cipher_two_plain"
    if (i + j) % 2 and CT[i] == CT[j]:
        return "parity"
    return None


def small_example(key):
    out = {}
    for i, j in combinations(range(len(CT)), 2):
        a, b = sorted([key[i % len(key)], key[j % len(key)]])
        if a != b and (why := reason(i, j)):
            out.setdefault((a, b), [i + 1, j + 1, why])
    return out


def forest(vertices, edges):
    pairs = [(a, b) for a, b in edges if a in vertices and b in vertices]
    remaining = set(vertices)
    while remaining:
        v = next(
            x for x in remaining if sum(x in ab and set(ab).issubset(remaining) for ab in pairs) <= 1
        )
        remaining.remove(v)
    n, m = len(vertices), len(pairs)
    # 森の彩色多項式を、使用した色数別の分割数に変換。
    counts = [
        sum((-1) ** (k - j) * comb(k, j) * j ** (n - m) * (j - 1) ** m for j in range(k + 1))
        // factorial(k)
        for k in range(n + 1)
    ]
    return {"vertices": n, "edges": m, "by_rows": counts}


def graph(data):
    key = list(map(AZ.index, data["components"]))
    n = data["n"]
    legal = set(legal_rows(CT, key, P))
    witness = small_example(key)
    blocked = [(1 << a) | (1 << b) for a, b in witness]
    for bits in range(1, 1 << n):
        assert (bits not in legal) == any(bits & m == m for m in blocked)
    assert set(key[0::2]).isdisjoint(key[1::2])
    odd = forest(set(key[0::2]), witness)
    even = forest(set(key[1::2]), witness)
    total = Counter()
    for a, x in enumerate(odd["by_rows"]):
        for b, y in enumerate(even["by_rows"]):
            total[a + b] += x * y
    for level, counts in data["pure"]["levels"].items():
        assert total[int(level)] == counts["candidates"]
    proof = {}
    if len(key) == 16:
        for i, j in [
            (67, 71),
            (3, 32),
            (3, 74),
            (3, 46),
            (87, 32),
            (87, 74),
            (87, 46),
            (32, 74),
            (64, 30),
            (25, 67),
            (89, 10),
        ]:
            assert reason(i - 1, j - 1)
            proof[f"{i},{j}"] = reason(i - 1, j - 1)
        # 独立な16位相の表にまで緩めても、4種類ならこの6位相の関係が必要。
        assert len({CT[i - 1] for i in (46, 74, 78, 94)}) == 1
        assert CT[40] not in {CT[22], CT[31]} and P[22] == P[31]
    else:
        # 統合が不要な部分グラフを優先して4頂点の完全グラフを探す。
        for independent in [True, False]:
            labels = list(range(len(key))) if independent else key
            edges = small_example(labels)
            nodes = next(
                (
                    q
                    for q in combinations(sorted(set(labels)), 4)
                    if all(x in edges for x in combinations(q, 2))
                ),
                None,
            )
            if nodes:
                proof = {
                    "independent": independent,
                    "phases": [[i + 1 for i, x in enumerate(labels) if x == v] for v in nodes],
                    "witnesses": [edges[x] for x in combinations(nodes, 2)],
                }
                break
        assert proof
    return {
        "groups": [[i + 1 for i, x in enumerate(key) if x == v] for v in range(n)],
        "edges": [[a + 1, b + 1, *info] for (a, b), info in sorted(witness.items())],
        "odd": odd,
        "even": even,
        "four": proof,
    }


def reduction(stage):
    result = {}
    for family in ["all", "pure"]:
        source = stage[family]
        assert not source["undecided"]
        sections = {}
        for k, v in source["levels"].items():
            assert not v.get("unknown")
            sections[k] = {
                "n": v["candidates"],
                "counts": {x: c.get("yes", 0) for x, c in v["verdicts"].items()},
            }
            if "domains" in v:
                sections[k]["domains"] = v["domains"]
            if "forced" in v:
                sections[k]["forced"] = v["forced"]
        result[family] = {"minimum": source["min"], "by_rows": sections}
    return result


def controls(rows, bank):
    stats = Counter()
    minima = Counter()
    for case in rows:
        stats["n"] += 1
        full = case["public"]["all"]
        first = case["front"]["all"]
        minima[str(full["min"])] += 1
        if first["min"] is not None:
            stats["front_ok"] += 1
            q = first["levels"][str(first["min"])]["forced"]
            stats["holdout_hits"] += q["hit"]
            stats["holdout_misses"] += q["miss"]
        if full["min"] is not None:
            stats["full_ok"] += 1
            t = full["levels"][str(full["min"])]
            for name, g in t["verdicts"].items():
                stats["minimum_" + name] += int(g.get("yes", 0) > 0)
            if case["public"]["kind"] == "positive":
                source = bank[case["public"]["ref"]]
                effective = len(set(source["key"]))
                stats["rows_match"] += int(effective == full["min"])
                assert effective >= full["min"]
                groups = case["public"]["components"]
                always = {(groups[i % len(groups)], source["cipher"][i]) for i in P}
                flags = []
                for position, letter in (t["forced"]["direct"] | t["forced"]["extra"]).items():
                    i = int(position) - 1
                    correct = source["plain"][i] == letter
                    if (groups[i % len(groups)], source["cipher"][i]) in always:
                        assert correct
                        stats["prior"] += 1
                    else:
                        flags.append(correct)
                        stats["added_right" if correct else "added_wrong"] += 1
                stats["any_wrong"] += int(not all(flags))
    return {"minima": dict(minima), "totals": dict(stats)}


def main():
    doc = json.loads(gzip.decompress((HERE / "details.json.gz").read_bytes()))
    records = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    bank = json.loads(gzip.decompress((HERE.parent / "width_contacts/samples.json.gz").read_bytes()))[
        "bank"
    ]
    results = {"seed": doc["seed"], "queries": doc["queries"], "limit": doc["cap"]}
    for style in STYLES:
        inputs = [
            (r, p) for r, p in zip(doc["cases"], records, strict=True) if r["public"]["style"] == style
        ]
        row, saved = inputs[0]
        public = row["public"]
        assert public["kind"] == "actual"
        keys = sorted(
            tag.split("-")[1] for tag in saved["public"]["examples"] if tag.startswith("minimum-")
        )
        assert len(keys) == public["all"]["levels"]["4"]["candidates"]
        results[style] = {
            "graph": graph(public),
            "minimum_keys": keys,
            "front": reduction(row["front"]),
            "public": reduction(public),
            "single": public["single"],
            "controls": {
                kind: controls([case for case, _ in inputs if case["public"]["kind"] == kind], bank)
                for kind in ("actual_shuffled", "positive", "negative")
            },
        }
    work = {}
    for stage in ["front", "public"]:
        all_inputs = [item[stage] for item in doc["cases"]]
        work[stage] = {
            "partitions": sum(a["partitions"] for a in all_inputs),
            "actual": sum(a["partitions"] for a in all_inputs if a["kind"] == "actual"),
            "max_tries": max(a["max_tries"] for a in all_inputs),
            "responses": dict(sum((Counter(a["steps"]) for a in all_inputs), Counter())),
            "examples": sum(len(record[stage]["examples"]) for record in records),
        }
    results["effort"] = work
    print(work, flush=True)
    print(results["both24"]["graph"]["four"])
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
