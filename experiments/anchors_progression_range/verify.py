"""独立検算。使用した鍵の展開、全行の条件と97字の順方向照合、対立仮説の除外。"""

import csv
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET, check_cribs

HERE = Path(__file__).resolve().parent
AZ = STD_ALPHABET
N = len(K4_CIPHERTEXT)
M = len(AZ)
POS = range(1, N + 1)
BLOCKS = range(1, N, 2)
PUBLIC = {i + 1: x for i, x in CRIB_CHARS.items()}
FIRST, SECOND = [{s + j + 1: x for j, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
WATCH = (36, 40, 41, 42, 43, 44, 46, 78)
PAIR = (46, 78)
QUERIES = {
    "36O": {36: "O"},
    "36I": {36: "I"},
    "78N": {78: "N"},
    "46=78": {},
    "46!=78": {},
    "NN": {46: "N", 78: "N"},
    "O+LAN": {36: "O", 40: "L", 41: "A", 42: "N"},
    "O+LAN+NN": {36: "O", 40: "L", 41: "A", 42: "N", 46: "N", 78: "N"},
    "I+NN": {36: "I", 46: "N", 78: "N"},
}


def param(name, w):
    bits = name.split("_")
    q = bits[0] in ("parity", "both")
    pairs = bits[0] in ("pairs", "both")
    limit = 3 if bits[1] == "small" else M // 2
    shifts = {
        d % M
        for d in range(-limit, limit + 1)
        if (not q or (w + d) % 2 == 0) and ("nz" not in bits or d != 0)
    }
    return q, pairs, shifts


def demand(c, i):
    return (i ^ AZ.index(c[i - 1])) & 1


def reencrypt(c, t, d, tables, odd, enc, last):
    w = len(tables)
    assert len(t) == N
    for j, row in enumerate(tables, 1):
        assert set(row) == set(AZ) and set(row.values()) == set(AZ)
        if odd:
            # サイズの偶奇が全行を保証する。さらに未使用欄も含め2行を実査。
            assert (d[j - 1] - w) % 2 == 0
            for x, y in row.items():
                for r in (0, 1):
                    assert (j + r * w + AZ.index(y) + r * d[j - 1]) % 2 == (x in odd)
    built = []
    for i, x in enumerate(t):
        j = i % w
        y = tables[j][x]
        built.append(AZ[(AZ.index(y) + d[j] * (i // w)) % M])
    assert "".join(built) == c
    if enc is not None:
        assert len(enc) == len(set(enc.values()))
        assert "".join(enc[t[i - 1 : i + 1]] for i in BLOCKS) + last[t[-1]] == c


def unpack(sample, block_data, c, w, known, both=True):
    t = sample["pt"]
    d = [AZ.index(x) for x in sample["d"]]
    assert len(d) == w and all(t[i - 1] == x for i, x in known.items())
    if known == PUBLIC:
        assert check_cribs(t) == (len(PUBLIC),) * 2
    odd = set(sample["odd"])
    assert not odd or odd < set(AZ) and len(odd) == len(sample["odd"]) == M // 2
    tables = []
    src = iter(sample["B"])
    for j in range(w):
        row = {x: next(src) for x in sorted(set(t[j::w]))}
        for x in AZ:
            if x not in row:
                row[x] = next(
                    y
                    for y in AZ
                    if y not in row.values() and (not odd or (AZ.index(y) + j + 1) % 2 == (x in odd))
                )
        tables.append(row)
    assert next(src, None) is None
    enc = last = None
    if sample["pairs"]:
        tokens = list(dict.fromkeys(t[i - 1 : i + 1] for i in BLOCKS))
        stream = block_data["pair_outputs"]
        enc = dict(
            zip(
                tokens,
                [stream[j : j + 2] for j in range(0, len(stream), 2)],
                strict=True,
            )
        )
        last = {t[-1]: block_data["last"]}
    reencrypt(c, t, d, tables, odd, enc, last)
    texts = [t]
    if both:
        spare = "".join(x for x in AZ if x not in known.values())
        trans = str.maketrans(spare, spare[1:] + spare[0])
        alt = t.translate(trans)
        assert all(alt[i - 1] == x for i, x in known.items())
        columns = [{x.translate(trans): y for x, y in table.items()} for table in tables]
        renamed = {x.translate(trans) for x in odd}
        if enc is not None:
            enc = {x.translate(trans): y for x, y in enc.items()}
            last = {x.translate(trans): y for x, y in last.items()}
        reencrypt(c, alt, d, columns, renamed, enc, last)
        texts.append(alt)
    return set(d), bool(odd), enc is not None, texts


def double_column(c, w, rule, known, eq, ne):
    """幅2なら、戻した2番号の組の一致と平文対の一致が同値。全送り対を列挙する。"""
    _, pairs, shifts = rule
    assert w == 2 and pairs and eq is None and ne and ne[0] % 2 == ne[1] % 2
    for d in product(shifts, repeat=2):
        values = {i: (AZ.index(c[i - 1]) - ((i - 1) // 2) * d[(i - 1) % 2]) % M for i in POS}
        if values[ne[0]] == values[ne[1]]:
            continue
        if any(
            i % 2 == j % 2 and (known[i] == known[j]) != (values[i] == values[j])
            for i, j in combinations(known, 2)
        ):
            continue
        assert any(
            (c[i - 1 : i + 1] == c[j - 1 : j + 1])
            != ((values[i], values[i + 1]) == (values[j], values[j + 1]))
            for i, j in combinations(BLOCKS, 2)
        )


def refute(c, w, rule, known, eq=None, ne=None):
    """各列の送りを直接列挙し、全てで同じ平文字になる位置を反復統合する。"""
    q, pairs, shifts = rule
    names = {i: known.get(i, i) for i in POS}
    links = []
    if eq:
        links.append(eq)
    if pairs:
        for i, j in combinations(BLOCKS, 2):
            if c[i - 1 : i + 1] == c[j - 1 : j + 1]:
                links.extend([(i, j), (i + 1, j + 1)])
    while True:
        for i, j in links:
            a, b = names[i], names[j]
            if a == b:
                continue
            if isinstance(a, str):
                if isinstance(b, str):
                    return "labels"
                a, b = b, a
            names = {k: b if x == a else x for k, x in names.items()}
        links = []
        if q:
            rc = {}
            for i, x in names.items():
                if rc.setdefault(x, demand(c, i)) != demand(c, i):
                    return "parity"
            if max(Counter(rc[x] for x in rc if isinstance(x, str)).values()) > M // 2:
                return "capacity"
        different = set()
        if ne:
            u, v = names[ne[0]], names[ne[1]]
            if u == v:
                return "equality"
            different.add((u, v))
        if pairs:
            seen = defaultdict(dict)
            for i in BLOCKS:
                for side in (0, 1):
                    x, y = names[i + side], names[i + 1 - side]
                    by = seen[side, x]
                    stamp = c[i - 1 : i + 1]
                    if by.setdefault(y, stamp) != stamp:
                        return "digraph"
            for pool in seen.values():
                different.update(combinations(pool, 2))
        for col in range(1, w + 1):
            idx = range(col, N + 1, w)
            if len(idx) < 2:
                continue
            agree = None
            for d in shifts:
                values = {}
                for r, i in enumerate(idx):
                    y = (AZ.index(c[i - 1]) - r * d) % M
                    if values.setdefault(names[i], y) != y:
                        break
                else:
                    fixed = [z for x, z in values.items() if isinstance(x, str)]
                    if len(set(fixed)) < len(fixed):
                        continue
                    if any(x in values and y in values and values[x] == values[y] for x, y in different):
                        continue
                    same = {
                        (i, j)
                        for i, j in combinations(idx, 2)
                        if names[i] != names[j] and values[names[i]] == values[names[j]]
                    }
                    agree = same if agree is None else agree & same
                    if not agree:
                        break
            if agree is None:
                return "column"
            links.extend(agree)
        if not links:
            break
    double_column(c, w, rule, known, eq, ne)
    return "double_column"


def inspect(c, w, mode, record, proofs, front, stats):
    known = FIRST if front else PUBLIC
    q, pairs, allowed = rule = param(mode, w)
    texts = [
        t
        for d, has_q, has_pairs, pool in proofs
        if d <= allowed and (not q or has_q) and (not pairs or has_pairs)
        for t in pool
    ]
    if record is None:
        assert not texts
        stats[refute(c, w, rule, known)] += 1
        return
    assert texts and not record.get("pending"), (w, mode, record)
    for i in WATCH + tuple(SECOND) if front else WATCH:
        seen = {t[i - 1] for t in texts}
        if str(i) in record["forced"]:
            x = record["forced"][str(i)]
            assert seen == {x}
            j = next(j for j, v in known.items() if v == x)
            stats[refute(c, w, rule, known, ne=(i, j))] += 1
        else:
            assert len(seen) > 1, (i, w, mode)
    if front:
        held = {i: x for i, x in record["forced"].items() if int(i) in SECOND}
        assert held == record["held"] and record["hits"] == sum(
            SECOND[int(i)] == v for i, v in held.items()
        )
        return
    for key, fixed in QUERIES.items():
        eq = PAIR if key == "46=78" else None
        ne = PAIR if key == "46!=78" else None
        matches = any(
            all(t[i - 1] == x for i, x in fixed.items())
            and (not eq or t[45] == t[77])
            and (not ne or t[45] != t[77])
            for t in texts
        )
        assert matches == (key in record["possible"]), (w, key, mode)
        if not matches:
            stats[refute(c, w, rule, known | fixed, eq, ne)] += 1


def main():
    results, examples = [
        json.loads((HERE / (stem + ".json")).read_text(encoding="utf-8"))
        for stem in ("results", "examples")
    ]
    meta = examples["meta"]
    assert meta["input"] == meta["output"] == AZ and meta["first_column"] == meta["digraph_start"] == 1
    assert meta["direction"] == "forward" and meta["first_row_shift"] == 0
    assert (
        set(QUERIES) == set(results["meta"]["queries"]) and list(WATCH) == results["meta"]["positions"]
    )
    assert set(results["cases"]) == set(examples["cases"])
    assert results["cases"]["real"]["cipher"] == K4_CIPHERTEXT
    stats = Counter()
    counts = Counter()
    for name, case in results["cases"].items():
        samples = examples["cases"][name]
        c = case["cipher"]
        if name in meta["truth"]:
            m = meta["truth"][name]
            width = int(name.removeprefix("positive"))
            d, q, pairs, _ = unpack(m, samples, c, width, PUBLIC, False)
            counts["secret"] += 1
            assert q and pairs and d <= param("both_small", width)[2]
            for stage in ("front", "public"):
                rec = case[stage][str(width)]["both_small"]
                assert rec is not None and all(
                    m["pt"][int(i) - 1] == v for i, v in rec["forced"].items()
                )
            for k, fixed in QUERIES.items():
                if (
                    all(m["pt"][i - 1] == x for i, x in fixed.items())
                    and (k != "46=78" or m["pt"][45] == m["pt"][77])
                    and (k != "46!=78" or m["pt"][45] != m["pt"][77])
                ):
                    assert k in rec["possible"]
        if name.endswith("_shuffled"):
            src = results["cases"][name.removesuffix("_shuffled")]["cipher"]
            assert Counter(src) == Counter(c) and all(src[i - 1] == c[i - 1] for i in PUBLIC)
        for tag, known in [("front", FIRST), ("public", PUBLIC)]:
            assert set(map(int, case[tag])) == set(range(1, 49))
            for width, tests in case[tag].items():
                assert len(tests) == 10 and set(tests) == set(results["meta"]["conditions"])
                w = int(width)
                proofs = [unpack(m, samples, c, w, known) for m in samples[tag][width]]
                counts[tag] += len(proofs)
                counts["pairs"] += sum(b for _, _, b, _ in proofs)
                for mode, record in tests.items():
                    inspect(c, w, mode, record, proofs, tag == "front", stats)
        print(name, counts, stats, flush=True)
    return results, stats, counts


def publish(results, stats, counts):
    """実物について全幅・条件の比較を1枚の表に出す。"""

    def line(values):
        return " ".join(str(i) + x for i, x in values.items()) or "なし"

    modes = list(reversed(results["meta"]["conditions"]))
    summaries = {}
    for name, case in results["cases"].items():
        summaries[name] = {}
        for mode in modes:
            rows = [r[mode] for r in case["public"].values() if r[mode]]
            front = [r[mode] for r in case["front"].values() if r[mode]]
            summaries[name][mode] = {
                "feasible": len(rows),
                "front_feasible": len(front),
                "predictions": sum(len(r["held"]) for r in front),
                "hits": sum(r["hits"] for r in front),
                "counts": {k: sum(k in r["possible"] for r in rows) for k in QUERIES},
            }
    summary = {"examples": counts, "exclusions": stats, "cases": summaries}
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    case = results["cases"]["real"]
    with (HERE / "widths.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "幅",
                "偶奇",
                "二字組",
                "送り",
                "送り0",
                "前半の可否",
                "前半からの対象予測",
                "後半への予測",
                "一致数",
                "公開24字の可否",
                *[str(i) + "字目" for i in WATCH],
                "36 O",
                "36 I",
                "78 N",
                "46と78が同じ",
                "46と78が違う",
                "46と78がN",
                "36 Oと40〜42 LAN",
                "左と46・78 N",
                "36 Iと46・78 N",
            ]
        )
        for mode in modes:
            for w in range(1, 49):
                q, dg, _steps = param(mode, w)
                front = case["front"][str(w)][mode]
                full = case["public"][str(w)][mode]
                row = [
                    w,
                    "あり" if q else "なし",
                    "あり" if dg else "なし",
                    "小" if "small" in mode else "全",
                    "禁止" if mode.endswith("_nz") else "幅の偶奇に従う" if q else "可",
                ]
                if front:
                    row += [
                        "可",
                        line({i: x for i, x in front["forced"].items() if int(i) in WATCH}),
                        line(front["held"]),
                        front["hits"],
                    ]
                else:
                    row += ["不可", "", "", ""]
                if full:
                    row += [
                        "可",
                        *[full["forced"].get(str(i), "複数") for i in WATCH],
                        *["可" if k in full["possible"] else "不可" for k in QUERIES],
                    ]
                else:
                    row += ["不可"] + [""] * (len(WATCH) + len(QUERIES))
                writer.writerow(row)


if __name__ == "__main__":
    publish(*main())
