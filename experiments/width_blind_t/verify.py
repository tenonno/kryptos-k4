"""H263　伏せた位置を読まないこと、陰性全列挙、採点、全長の再暗号化を照合。"""

from collections import Counter
from hashlib import sha256
from itertools import combinations

from k4.data import K4_CIPHERTEXT, check_cribs

from .common import encrypt, exposed, pattern, read, save, secret
from .context import (
    AREAS,
    AZ,
    GROUPS,
    ITEMS,
    LONG,
    PUBLIC,
    SHORT,
    SIZE,
    Q,
    T,
    load,
    np,
    reduce_table,
)

IDX = AZ.index(T)


def index(slots, code):
    return int(
        "".join(str((AZ.index(code[i]) + i + 1) % 2) for i in reversed(slots)), 2
    )


def guard(info):
    class Guard:
        def __getitem__(self, i):
            assert i in Q and not 40 <= i < 44
            return K4_CIPHERTEXT[i]

    actual = exposed(Guard())
    for j in range(40, 44):
        for x in AZ:
            test = exposed(actual | {j: x})
            assert test == actual
            for name, ids in AREAS.items():
                assert pattern(test, ids) == index(ids, actual) == info["actual"][name]
    return actual


def confirm_null(area, slots, table, c):
    # 標準番号の奇数の場所を選び直し、分母を払った整数で比較する。
    num = sum(AZ.index(c[i]) % 2 for i in slots)
    target = table[index(slots, c)]
    assert list(target) == area["weights"]

    def scores(row):
        v = int(row[IDX])
        return (
            v,
            v - max(int(x) for i, x in enumerate(row) if i != IDX),
            sum(map(int, row)),
        )

    val, gap, n = scores(target)
    values = Counter()
    for ids in combinations(slots, num):
        q = int("".join(str((j + 1 + int(j in ids)) % 2) for j in reversed(slots)), 2)
        a, b, m = scores(table[q])
        values["patterns"] += 1
        values["T_sole"] += int(b > 0)
        values["ge_T"] += int(a * n >= val * m)
        values["ge_margin"] += int(b * n >= gap * m)
    assert all(area["null"][k] == v for k, v in values.items())


def read_tables(path, results, c):
    outputs = {}
    for g, rows in load(path).items():
        outputs[g] = {
            "long": np.array(rows, dtype=np.int64),
            "short": reduce_table(rows, SHORT),
        }
        for name, slots in AREAS.items():
            v = outputs[g][name]
            assert list(v.sum(0)) == results[g]["baseline"]["weights"]
            confirm_null(results[g][name], slots, v, c)
            for j in slots:
                code = index(slots, c)
                joined = v[code] + v[code ^ (1 << slots.index(j))]
                assert list(joined) == results[g][name]["drop"][str(j + 1)]["weights"]
    return outputs


def update(counter, ref, slots, real, answers, truth):
    flags = []
    hits = []
    for name, text in zip(("positive", "negative"), answers, strict=True):
        chosen = index(slots, text)
        a = ref[chosen]
        lead = AZ[a.index(max(a))]
        row = counter[name]
        row["n"] += 1
        row["hit"] += lead == truth
        row["actual_T"] += truth == T
        row["guess_T"] += lead == T
        row["correct_T"] += lead == truth == T
        if chosen == real:
            row["same"] += 1
            row["same_truth_T"] += truth == T
            row["same_hit"] += truth == lead
        flags.append(chosen)
        hits.append(lead == truth)
    counter["paired"]["unchanged_pattern"] += flags[0] == flags[1]
    counter["paired"]["gain"] += hits == [True, False]
    counter["paired"]["loss"] += hits == [False, True]


def verify_samples(c, all_tables, controls):
    records = load("samples.json.gz")
    books = {r["pg_id"]: read(r) for r in ITEMS}
    sums = sha256()
    grouped = {
        k: {
            g: {
                a: {name: Counter() for name in ("positive", "negative", "paired")}
                for a in AREAS
            }
            for g in GROUPS
        }
        for k in all_tables
    }
    refs = {
        k: {g: {a: tab.tolist() for a, tab in z.items()} for g, z in table.items()}
        for k, table in all_tables.items()
    }
    seen = set()
    for g, book, place, seed, truth, positive, *shuffles in records["records"]:
        assert (book, place) not in seen
        seen.add((book, place))
        source = books[book][place - 1 : place + 96]
        assert len(source) == 97 and source[43] == truth
        pt = "".join(PUBLIC.get(i, x) for i, x in enumerate(source))
        assert check_cribs(pt) == (24, 24)
        alphabet, shifts = secret(seed)
        assert sorted(alphabet) == list(AZ)
        assert all((v - i) % 2 == 0 for i, v in enumerate(shifts, 1))
        numbered = pt.translate(str.maketrans(alphabet, AZ))
        cipher = "".join(
            (AZ[v:] + AZ[:v])[AZ.index(x)]
            for x, v in zip(numbered, shifts, strict=True)
        )
        assert cipher == encrypt(pt, seed) and all(cipher[j] == c[j] for j in PUBLIC)
        assert "".join(cipher[j] for j in LONG) == positive
        sums.update(cipher.encode())
        other = next(label for label in GROUPS if label != g)
        for (name, slots), changed in zip(AREAS.items(), shuffles, strict=True):
            info = list(cipher)
            for i, y in zip(slots, changed, strict=True):
                info[i] = y
            neg = "".join(info)
            assert sorted(neg) == sorted(cipher)
            sums.update(neg.encode())
            for k, ref in refs.items():
                if k == "without_a" and pt[45] == AZ[0]:
                    continue
                update(
                    grouped[k][g][name],
                    ref[other][name],
                    slots,
                    index(slots, c),
                    (cipher, neg),
                    truth,
                )
    assert sums.hexdigest() == records["sha256"]
    for k, groups in grouped.items():
        for g, areas in groups.items():
            for name, out in areas.items():
                orig = controls[k][g][name]
                assert all(orig[key] == value for key, value in out.items())
                other = next(label for label in GROUPS if label != g)
                predicted = [row.index(max(row)) for row in refs[k][other][name]]
                correct = sum(
                    row[x] for row, x in zip(refs[k][g][name], predicted, strict=True)
                )
                assert correct == orig["all"]["hits"]
                assert orig["all"]["total"] % SIZE == 0
    return len(seen)


def main():
    results = load("results.json")
    extra = load("without_a.json")
    c = guard(results)
    table = {
        "main": read_tables("tables.json.gz", results, c),
        "without_a": read_tables("without_a_tables.json.gz", extra, c),
    }
    src = {"main": load("control.json"), "without_a": extra["control"]}
    summary = {"samples": verify_samples(c, table, src), "hidden_changes": 4 * 26}
    for k, data in src.items():
        summary[k] = {}
        for name in AREAS:
            combo = {
                key: dict(sum((Counter(data[g][name][key]) for g in GROUPS), Counter()))
                for key in ("positive", "negative", "paired")
            }
            summary[k][name] = combo
    books = load("bookwise.json")
    for g in GROUPS:
        rows = [b for b in books if b["group"] == g]
        counts = {}
        for key in AREAS:
            position = np.array([b[key] for b in rows], dtype=np.int64)
            rest = position.sum(axis=0) - position
            counts[key] = int(
                (rest[:, IDX] > np.delete(rest, IDX, axis=1).max(1)).sum()
            )
        summary[g + "_leave_one_book"] = counts
    save("verification.json", summary)
    print(summary)


if __name__ == "__main__":
    main()
