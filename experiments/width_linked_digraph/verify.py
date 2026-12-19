"""H234　別の連結成分計算で必要性・矛盾を調べ、保存鍵を順方向に展開する。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FRONT, HELD = [dict(enumerate(text, j)) for j, text in sorted(CRIBS.items())]
POS = range(97)
STARTS = {"none": set(), "first": {0}, "second": {1}, "both": {0, 1}}
FAMILIES = {"latin", "latin_q", "free", "free_q"}
STATS = Counter()


def questions():
    # 実物の反復位置を刻字から読み直す。指定位相は対照に対しても同じ番号。
    checks = {}
    extras = [(6, 51), (60, 78), (4, 49), (13, 94), (88, 97), (7, 79)]
    tail = [(36, 27), (40, 67), (41, 23), (42, 26)]
    for s in (0, 1):
        stamps = defaultdict(list)
        for j in range(s, 96, 2):
            stamps[CT[j : j + 2]].append(j + 1)
        all_links = []
        for hits in stamps.values():
            if len(hits) == 1:
                continue
            a, b = hits
            group = [(a, b), (a + 1, b + 1)]
            for u, v in group:
                checks[f"{u}={v}"] = [(u, v)]
            checks[f"block{a}"] = group
            all_links.extend(group)
        checks[f"repeat{s + 1}"] = all_links
        checks[f"links{s + 1}"] = all_links + extras
        checks[f"letters{s + 1}"] = all_links + extras + tail
    for u, v in [*extras, (7, 47), (46, 60)]:
        checks[f"{u}={v}"] = [(u, v)]
    checks["7=47=79"] = [(7, 47), (47, 79)]
    checks["46=60=78"] = [(46, 60), (60, 78)]
    return checks


def components(seq, edges):
    graph = defaultdict(set)
    for i, j in edges:
        graph[seq[i]].add(seq[j])
        graph[seq[j]].add(seq[i])
    ids = {}
    for v in seq:
        if v not in ids:
            todo = [v]
            while todo:
                x = todo.pop()
                if x not in ids:
                    ids[x] = v
                    todo.extend(graph[x] - ids.keys())
    return [ids[t] for t in seq]


def collect(identifiers):
    first = {}
    for i, x in enumerate(identifiers):
        if x in first:
            yield i, first[x]
        else:
            first[x] = i


def infer(c, p, family, start, known, links=()):
    # 最初は各位相に仮の行を与える。区別を要求せず、等しい根拠が出た時だけ合わせる。
    names = [known.get(i, i) for i in POS]
    extra = [(a - 1, b - 1) for a, b in links]
    for s in STARTS[start]:
        values = [c[j : j + 2] for j in range(s, 96, 2)]
        for left, right in collect(values):
            extra.extend((2 * left + s + k, 2 * right + s + k) for k in (0, 1))
    labels = components(names, extra)
    rows = [i % p for i in POS]
    while True:
        if family.startswith("latin"):
            rows = components(rows, collect(zip(labels, c)))
        nxt = components(labels, collect(zip(rows, c)))
        if nxt == labels:
            break
        labels = nxt
    assigned = {}
    forward = {}
    for i, x in known.items():
        if assigned.setdefault(labels[i], x) != x:
            return None
    for r, x, y in zip(rows, labels, c, strict=True):
        if forward.setdefault((r, x), y) != y:
            return None
    if family.endswith("_q"):
        tags = {}
        caps = defaultdict(set)
        for i, x in enumerate(labels):
            b = (i + 1 + AZ.index(c[i])) & 1
            if tags.setdefault(x, b) != b:
                return None
            caps[rows[i], b].add(x)
            if x in assigned:
                caps[-1, b].add(x)
        if any(len(v) > 13 for v in caps.values()):
            return None
    for s in STARTS[start]:
        out = {}
        for i in range(s, 96, 2):
            if out.setdefault(tuple(labels[i : i + 2]), c[i : i + 2]) != c[i : i + 2]:
                return None
    return [assigned.get(v, v) for v in labels]


def restore_latin(rows, salt):
    """未使用欄を展開する。平文字→刻字で保存された使用部分を変えずに埋める。"""
    rng = Random(salt)
    columns = {y: {x for row in rows for x, z in row.items() if z == y} for y in AZ}
    for row in rows:
        choices = sorted(set(AZ) - row.keys())
        rng.shuffle(choices)
        available = {y: [x for x in choices if x not in columns[y]] for y in AZ if y not in row.values()}
        matching = {}

        def augment(needed, visited, matching=matching, available=available):
            for x in available[needed]:
                if x in visited:
                    continue
                visited.add(x)
                if x not in matching or augment(matching[x], visited):
                    matching[x] = needed
                    return True
            return False

        for y in sorted(available, key=lambda k, options=available: len(options[k])):
            assert augment(y, set())
        for x, y in matching.items():
            row[x] = y
            columns[y].add(x)


def tables(w, p):
    if "key" in w:
        order = [AZ.index(k) for k in w["key"]]
        assert len(order) == p
        used = [set() for _ in AZ]
    else:
        order = list(range(p))
        used = [set() for _ in order]
    for i, x in enumerate(w["pt"]):
        used[order[i % p]].add(x)
    pairs = iter(w["tab"])
    rows = [{x: next(pairs) for x in sorted(group)} for group in used]
    assert next(pairs, None) is None
    if "key" in w:
        restore_latin(rows, w["salt"])
    else:
        for row in rows:
            row.update(
                zip(sorted(set(AZ) - row.keys()), sorted(set(AZ) - set(row.values())), strict=True)
            )
    return order, rows


def check_digraph(saved, text, c, s):
    decoded = {}
    encoded = {}
    for j in range(s, 96, 2):
        plain = text[j : j + 2]
        code = c[j : j + 2]
        if encoded.setdefault(plain, code) != code or decoded.setdefault(code, plain) != plain:
            return False
    letters = saved["codes"][s]
    outputs = [letters[j : j + 2] for j in range(0, len(letters), 2)]
    forward = dict(zip(encoded, outputs, strict=True))
    domain = ["".join(x) for x in product(AZ, repeat=2)]
    forward.update(
        zip(sorted(set(domain) - forward.keys()), sorted(set(domain) - set(outputs)), strict=True)
    )
    assert len(forward) == len(set(forward.values())) == 26**2
    cipher = "".join(forward[text[j : j + 2]] for j in range(s, 96, 2))
    single = {text[0 if s else -1]: saved["single"][s]}
    single.update(
        zip(sorted(set(AZ) - single.keys()), sorted(set(AZ) - set(single.values())), strict=True)
    )
    assert (single[text[0]] + cipher if s else cipher + single[text[-1]]) == c
    return True


def reencrypt(saved, w, c, p, known, secret=False):
    text = w["pt"]
    assert len(text) == 97 and all(text[i] == x for i, x in known.items())
    if known == PUBLIC:
        assert check_cribs(text) == (24, 24)
    if secret:
        order = list(map(AZ.index, w["key"]))
        rows = [dict(zip(AZ, line, strict=True)) for line in w["rows"]]
    else:
        order, rows = tables(w, p)
    for row in rows:
        assert sorted(row) == sorted(row.values()) == list(AZ)
    if "key" in w:
        assert len(rows) == 26 and all(len({r[x] for r in rows}) == 26 for x in AZ)
    if w["odd"] is not None:
        odd = set(w["odd"])
        assert len(odd) == 13 and odd <= set(AZ)
        assert all((x in odd) == bool((i + AZ.index(c[i - 1])) % 2) for i, x in enumerate(text, 1))
    for j, r in enumerate(order):
        assert text[j::p].translate(str.maketrans(rows[r])) == c[j::p]
    styles = [s for s in (0, 1) if check_digraph(saved, text, c, s)]
    if secret:
        assert set(styles) == STARTS[w["mode"]]
        STATS["secret"] += 1
    else:
        assert styles == w["starts"] and 1 <= w["trial"] <= 256
        # 未指定文字の同時改名が同じ鍵族のまま全位置で使えることも確認。
        outside = "".join(x for x in AZ if x not in known.values())
        rename = str.maketrans(outside, outside[1:] + outside[:1])
        second = text.translate(rename)
        assert all(second[i] == x for i, x in known.items())
        moved = [{x.translate(rename): y for x, y in row.items()} for row in rows]
        assert "".join(moved[order[i % p]][x] for i, x in enumerate(second)) == c
        if w["odd"] is not None:
            updated = set(w["odd"].translate(rename))
            assert all(
                (x in updated) == bool((i + AZ.index(c[i - 1])) % 2) for i, x in enumerate(second, 1)
            )
        for s in styles:
            assert check_digraph(saved, second, c, s)
        STATS["latin" if "key" in w else "free"] += 1
        STATS["digraph"] += len(styles)


def validate(name, saved, c, p, family, start, stage, rec, seen, items):
    known = FRONT if stage == "front" else PUBLIC
    labels = infer(c, p, family, start, known)
    assert (labels is None) == ("reject" in rec), (name, p, family, start, stage)
    if labels is None:
        STATS["rejected"] += 1
        return
    assert "pending" not in rec and rec["proof"], (name, p, family, start, stage, rec)
    texts = []
    for idx in rec["proof"]:
        w = saved["examples"][idx - 1]
        if idx not in seen:
            reencrypt(saved, w, c, p, known)
            seen[idx] = p, stage
        assert seen[idx] == (p, stage)
        assert not family.startswith("latin") or "key" in w
        assert not family.endswith("_q") or w["odd"] is not None
        assert STARTS[start] <= set(w["starts"])
        texts.append(w["pt"])
    # 観測した全例の縦列が同じ位置だけが必須の同字群である。
    signatures = {}
    assigned = {}
    unknown = defaultdict(list)
    for i, (label, sig) in enumerate(zip(labels, zip(*texts), strict=True)):
        assert signatures.setdefault(sig, label) == label
        assert assigned.setdefault(label, sig) == sig
        if isinstance(label, str):
            assert set(sig) == {label}
        else:
            unknown[label].append(i + 1)
    fixed = {str(i + 1): x for i, x in enumerate(labels) if isinstance(x, str) and i not in known}
    assert fixed == rec["fixed"]
    assert [v for v in unknown.values() if len(v) > 1] == rec["groups"]
    if stage == "front":
        held = {k: x for k, x in fixed.items() if int(k) - 1 in HELD}
        assert held == rec["held"] and sum(x == HELD[int(k) - 1] for k, x in held.items()) == rec["hits"]
    elif start == "none":
        for pairs, flag in zip(items.values(), rec["queries"], strict=True):
            must = all(labels[i - 1] == labels[j - 1] for i, j in pairs)
            can = any(all(t[i - 1] == t[j - 1] for i, j in pairs) for t in texts)
            assert flag == ("!" if must else "+" if can else "-")
            if not can:
                assert infer(c, p, family, start, known, pairs) is None
            STATS["query_" + flag] += 1
    STATS["fit"] += 1


def totals(by_period, group, items):
    full = {p: r["full"] for p, r in by_period.items() if "proof" in r["full"]}
    early = {p: r["front"] for p, r in by_period.items() if "proof" in r["front"]}
    assert group["periods"] == sorted(map(int, full)) and not group["pending"]
    assert group["front_count"] == len(early)
    assert group["hits"] == sum(x["hits"] for x in early.values())
    assert group["held"] == {p: x["held"] for p, x in early.items() if x["held"]}
    assert group["forecasts"] == sum(len(v) for v in group["held"].values())
    assert group["fixed"] == {p: v["fixed"] for p, v in full.items() if int(p) <= 48}
    if "queries" in group:
        for j, key in enumerate(items):
            v = group["queries"][key]
            assert not v["pending"]
            assert v["must"] == sorted(int(p) for p, x in full.items() if x["queries"][j] == "!")
            assert v["no"] == sorted(int(p) for p, x in full.items() if x["queries"][j] == "-")


def main():
    report = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    detail = json.loads(gzip.decompress((HERE / "details.json.gz").read_bytes()))
    keys = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    examples = json.loads((HERE / "examples.json").read_text(encoding="utf8"))
    items = report["queries"]
    assert {k: sorted(map(tuple, v)) for k, v in items.items()} == {
        k: sorted(v) for k, v in questions().items()
    }
    for file in (report, detail, keys, examples):
        assert file["alphabet"] == AZ and file["direction"] == "forward" and file["first_phase"] == 1
        assert file["queries"] == items and file["limit"] == 256 and file["seed"] == 23414
    assert report["cases"]["actual"]["cipher"] == CT
    assert (
        len(report["cases"]) == 8
        and report["cases"].keys() == detail["cases"].keys() == keys["cases"].keys()
    )
    for name, case in detail["cases"].items():
        print(name, dict(STATS), flush=True)
        saved = keys["cases"][name]
        summary = report["cases"][name]
        c = case["cipher"]
        assert summary["cipher"] == c and set(case["tests"]) == FAMILIES
        assert len(saved["examples"]) == summary["examples"]
        assert summary["max_tries"] == max(w["trial"] for w in saved["examples"])
        if name.startswith("mix_"):
            base = report["cases"][name[4:]]["cipher"]
            assert Counter(c) == Counter(base)
            locked = (
                set(PUBLIC)
                | {6, 59}
                | {i - 1 for k in ("repeat1", "repeat2") for pair in items[k] for i in pair}
            )
            assert all(c[i] == base[i] for i in locked)
            assert all((AZ.index(c[i]) - AZ.index(base[i])) % 2 == 0 for i in POS)
        seen = {}
        for family, mode in case["tests"].items():
            aggregate = summary["tests"][family]
            assert set(mode) == set(STARTS)
            for start, by_period in mode.items():
                assert set(map(int, by_period)) == set(range(1, 97))
                for sid, rows in by_period.items():
                    assert set(rows) == {"front", "full"}
                    for stage, rec in rows.items():
                        validate(name, saved, c, int(sid), family, start, stage, rec, seen, items)
                totals(by_period, aggregate[start], items)
            comp = defaultdict(list)
            for p in range(1, 97):
                mask = tuple(p in aggregate[s]["periods"] for s in ("none", "first", "second", "both"))
                assert (mask[0] or not any(mask[1:])) and (not mask[3] or all(mask[:3]))
                if mask[0] and not mask[3]:
                    comp[
                        {
                            (True, False): "first_only",
                            (False, True): "second_only",
                            (True, True): "separate_only",
                            (False, False): "neither",
                        }[mask[1:3]]
                    ].append(p)
            assert all(v == comp[k] for k, v in aggregate["compare"].items())
        assert seen.keys() == set(range(1, len(saved["examples"]) + 1))
        if name == "actual":
            for sid, models in examples["cases"].items():
                for mode, record in models.items():
                    original = case["tests"]["latin_q"][mode][sid]["full"]
                    assert {k: v for k, v in record.items() if k != "first_example"} == original
                    if "proof" in original:
                        assert saved["examples"][original["proof"][0] - 1] == record["first_example"]
        if saved["secret"]:
            w = saved["secret"]
            p = len(w["key"])
            reencrypt(saved, w, c, p, PUBLIC, True)
            t = w["pt"]
            for modes in case["tests"].values():
                for s, periods in modes.items():
                    if STARTS[s] <= STARTS[w["mode"]]:
                        for record in periods[str(p)].values():
                            assert all(t[int(i) - 1] == x for i, x in record["fixed"].items())
                            assert all(len({t[i - 1] for i in v}) == 1 for v in record["groups"])
                for q, flag in zip(
                    items.values(), modes["none"][str(p)]["full"]["queries"], strict=True
                ):
                    answer = all(t[a - 1] == t[b - 1] for a, b in q)
                    assert flag == "+" or answer == (flag == "!")
    print(dict(STATS))
    (HERE / "verification.json").write_text(
        json.dumps(STATS, indent=1, sort_keys=True) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
