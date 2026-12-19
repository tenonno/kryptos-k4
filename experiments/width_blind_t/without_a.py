"""最大寄与を見た後の感度比較。46 A でない原文窓のみに制限する。"""

from .census import census, evaluate, select, sizes
from .common import AREAS, AZ, I, T, read, save
from .context import GROUPS, ITEMS, load, masks, np, weights
from .run import assess


def main():
    raw = load("context.json")
    main_result = load("results.json")
    books = {}
    tables = {}
    results = {}
    allowed = masks()
    for group in GROUPS:
        total = np.zeros((4096, 26), dtype=np.int64)
        docs = []
        for entry in ITEMS:
            if entry["split"] != group:
                continue
            text = read(entry)
            books[entry["pg_id"]] = text
            a = np.frombuffer(text.encode(), np.uint8) - ord(AZ[0])
            table = census(text, True)
            total += table
            info = {}
            for area, positions in AREAS.items():
                values = select(table, positions)
                ids, wt = weights(a, positions, allowed)
                verify = np.bincount(
                    a[ids + 43], weights=wt * (a[ids + 45] != 0), minlength=26
                )
                assert np.array_equal(values, verify)
                info[area] = values.tolist()
            docs.append(info)
        tables[group] = sizes(total)
        results[group] = evaluate(total, docs)
        for name in AREAS:
            first = raw[group][name]["words"][0]
            assert first[:2] == ["start", "THAT"]
            w = main_result[group][name]["weights"].copy()
            w[I[T]] -= round(first[2] * w[I[T]])
            desc = results[group][name]
            desc["subtract_THAT"] = {
                "T": w[I[T]] / sum(w),
                "leader": AZ[int(np.argmax(w))],
            }
            print(group, name, desc["top"][:2], desc["subtract_THAT"], flush=True)
    records = [
        row
        for row in load("samples.json.gz")["records"]
        if books[row[1]][row[2] - 1 + 45] != AZ[0]
    ]
    results["control"] = assess(tables, records)
    save("without_a.json", results)
    save("without_a_tables.json.gz", {g: v["long"].tolist() for g, v in tables.items()})


if __name__ == "__main__":
    main()
