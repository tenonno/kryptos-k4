"""H257 別実装の成分・分割・衝突判定。保存例を26行に延長して暗号化する。"""

import base64
import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as REAL
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
F, H = [dict(enumerate(t, i)) for i, t in sorted(CRIBS.items())]
MODES = {"first16": (16, [0]), "second16": (16, [1]), "both24": (24, [0, 1])}
U = sorted(set(range(97)) - set(PUBLIC))


def read(file):
    return json.loads(gzip.decompress((HERE / file).read_bytes()))


def pairs(text, side):
    return [text[i : i + 2] for i in range(side, 96, 2)]


def all_groups(text, starts):
    links = []
    edges = []
    for side in starts:
        used = {}
        for k, k2 in enumerate(pairs(text, side)):
            i = side + 2 * k
            j = used.setdefault(k2, i)
            if j == i:
                edges.append(i)
            else:
                links.extend([(j, i), (j + 1, i + 1)])
    return edges, links


def components(code, w, links, known):
    to_join = [(i, j) for i, j in combinations(known, 2) if known[i] == known[j] and code[i] == code[j]]
    connected = [{i} for i in range(w)]
    for a, b in links + to_join:
        connected[a % w].add(b % w)
        connected[b % w].add(a % w)
    keys = []
    for i in range(w):
        for group in keys:
            if i in group:
                break
        else:
            waiting = {i}
            seen = set()
            while waiting:
                v = waiting.pop()
                seen.add(v)
                waiting.update(connected[v] - seen)
            keys.append(seen)
    return [next(j for j, block in enumerate(keys) if i in block) for i in range(w)]


def row_options(labels, code, known):
    groups = max(labels) + 1
    allowed = set()
    pos = [[] for _ in range(groups)]
    for i in range(97):
        pos[labels[i % len(labels)]].append(i)
    for bits in range(1, 1 << groups):
        ids = [i for g, block in enumerate(pos) if bits >> g & 1 for i in block]
        letters = {code[i] for i in ids}
        colors = {(code[i], (i + 1 + AZ.index(code[i])) % 2) for i in ids}
        if len(letters) != len(colors) or max(Counter(q for _, q in colors).values()) > 13:
            continue
        assigned = {(code[i], known[i]) for i in ids if i in known}
        if len({x for x, _ in assigned}) == len(assigned) == len({y for _, y in assigned}):
            allowed.add(bits)
    return allowed


def enumerate_parts(n, allowed):
    # 位相群を順番に既存の行へ加えるか、新しい行を一つ作る。
    stack = [()]
    for i in range(n):
        value = 1 << i
        new = []
        for blocks in stack:
            for j, old in enumerate(blocks):
                if old | value in allowed:
                    new.append(blocks[:j] + (old | value,) + blocks[j + 1 :])
            if value in allowed:
                new.append((*blocks, value))
        stack = new
    return sorted(stack)


def solve_key(blocks, phase):
    ids = [0] * len(phase)
    for index, block in enumerate(blocks):
        while block:
            g = (block & -block).bit_length() - 1
            ids[g] = index
            block &= block - 1
    return tuple(ids[j] for j in phase)


def extend(text):
    # ラテン長方形を、まだ使っていない刻字と平文字のマッチングで26行に延長する。
    assert len(text) % 26 == 0
    rows = [text[i : i + 26] for i in range(0, len(text), 26)]
    used = [set() for _ in range(26)]
    for row in rows:
        assert sorted(row) == list(AZ)
        for x, c in enumerate(row):
            assert c not in used[x]
            used[x].add(c)
    for _ in range(len(rows), 26):
        assignment = {}

        def assign(position, visited, table=assignment):
            for c in AZ:
                if c in used[position] or c in visited:
                    continue
                visited.add(c)
                if c not in table or assign(table[c], visited):
                    table[c] = position
                    return True
            return False

        for position in range(26):
            assert assign(position, set())
        for c, x in assignment.items():
            used[x].add(c)
        rows.append("".join(sorted(assignment, key=assignment.__getitem__)))
    assert all(len(v) == 26 for v in used)
    return rows


def audit_example(item, code, mode, known):
    text = item["plain"]
    width, starts = MODES[mode]
    assert len(item["key"]) == width and len(text) == 97
    assert all(text[i] == x for i, x in known.items())
    if known == PUBLIC:
        assert check_cribs(text) == (24, 24)
    rows = extend(item["rows"])
    key = list(map(AZ.index, item["key"]))
    assert set(key) == set(range(len(item["rows"]) // 26))
    assert "".join(rows[key[i % width]][AZ.index(x)] for i, x in enumerate(text)) == code
    sets = [{t for i, t in enumerate(text) if (i + 1 + AZ.index(code[i])) % 2 == b} for b in (0, 1)]
    assert sets[0].isdisjoint(sets[1]) and max(map(len, sets)) <= 13
    for s in starts:
        left, right = pairs(text, s), pairs(code, s)
        mapping = dict(zip(left, right, strict=True))
        assert len(mapping) == len(set(right))
        paired = "".join(mapping[a] for a in left)
        assert (code[:1] + paired if s else paired + code[-1:]) == code


def local_checks(key, code, known, edges, bit):
    # 同じ行・刻字の組を整数で符号化し、未定マスには別々の仮文字を与える。
    width = len(key)
    cells = [26 * key[i % width] + v + 26 for i, v in enumerate(code)]
    row = {}
    col = {}
    token = list(range(26 * (1 + max(key) + 1)))
    required = {}
    for i, p in known.items():
        row[key[i % width], p] = code[i]
        col[code[i], p] = key[i % width]
        token[cells[i]] = p
        required[p] = bit[i]
    assert len(col) == len({(code[i], known[i]) for i in known})
    graph = [(i % 2, cells[i], cells[i + 1]) for i in edges]
    base = {(s, token[a], token[b]) for s, a, b in graph}
    if len(base) < len(graph):
        return None, None
    # ここからは差し替えた頂点を含む辺だけ調べればよい。
    touched = defaultdict(list)
    for e in graph:
        if token[e[1]] >= 26:
            touched[e[1]].append(e)
        if token[e[2]] >= 26:
            touched[e[2]].append(e)

    def admit(extra):
        pending = {}
        labels = {}
        places = set()
        for i, p in extra:
            c = code[i]
            r = key[i % width]
            if required.get(p, bit[i]) != bit[i]:
                return False
            if token[cells[i]] < 26:
                if token[cells[i]] != p:
                    return False
                continue
            if (r, p) in row or (c, p) in col:
                return False
            if pending.setdefault(cells[i], p) != p:
                return False
            if labels.setdefault((r, p), c) != c or labels.setdefault((26 + c, p), r) != r:
                return False
            places.update(touched[cells[i]])
        new = set()
        for s, a, b in places:
            symbol = (s, pending.get(a, token[a]), pending.get(b, token[b]))
            if symbol in base or symbol in new:
                return False
            new.add(symbol)
        return True

    return [token[v] for v in cells], admit


def query_values(name):
    if name == "base":
        return []
    if name[0].isdigit():
        return [(int(name[:-1]) - 1, AZ.index(name[-1]))]
    return list(enumerate(map(AZ.index, name), 44 if len(name) == 2 else 40))


def verify_stage(item, record, front, titles):
    code = item["code"]
    mode = item["style"]
    w, starts = MODES[mode]
    known = F if front else PUBLIC
    targets = list(H) if front else U
    edges, links = all_groups(code, starts)
    phase = components(code, w, links, known)
    assert "".join(AZ[x] for x in phase) == item["components"]
    n = max(phase) + 1
    allowed = row_options(phase, code, known)
    assert len(allowed) == item["legal_rows"]
    parts = enumerate_parts(n, allowed)
    assert len(parts) == item["partitions"]
    numeric = list(map(AZ.index, code))
    pins = {i: AZ.index(x) for i, x in known.items()}
    bit = [(i + 1 + y) % 2 for i, y in enumerate(numeric)]
    names = titles[:1] if front else titles
    probes = list(map(query_values, names))
    ledger = base64.b64decode(record["status"])
    assert len(ledger) == len(parts) * len(names)
    count = defaultdict(Counter)
    valid = defaultdict(Counter)
    common = {}
    domains = defaultdict(set)
    for j, blocks in enumerate(parts):
        k = len(blocks)
        key = solve_key(blocks, phase)
        pure = set(key[::2]).isdisjoint(key[1::2])
        families = ("all", "pure") if pure else ("all",)
        tokens, admit = local_checks(key, numeric, pins, edges, bit)
        results = ledger[j * len(names) : (j + 1) * len(names)]
        assert all(x < 7 for x in results)
        # 単独の基礎条件で失敗していれば追加指定でも矛盾する。
        expected = [admit(extra) if admit else False for extra in probes]
        assert expected == [s == 0 for s in results], (mode, blocks, results, expected)
        for label in families:
            count[label, k]["n"] += 1
            valid[label, k].update(x for x, y in zip(names, expected, strict=True) if y)
            if not expected[0]:
                continue
            info = item[label]["levels"][str(k)]
            if "forced" in info:
                previous = common.setdefault(
                    (label, k), {i: tokens[i] for i in targets if tokens[i] < 26}
                )
                for i in list(previous):
                    if previous[i] != tokens[i]:
                        del previous[i]
        if expected[0] and not front and item["kind"] == "actual":
            for i in range(40, 46):
                possible = {x for p, x in enumerate(AZ) if admit([(i, p)])}
                for label in families:
                    domains[label, k, i].update(possible)
    for label in ("all", "pure"):
        for sk, info in item[label]["levels"].items():
            k = int(sk)
            assert count[label, k]["n"] == info["candidates"]
            assert all(valid[label, k][x] == a.get("yes", 0) for x, a in info["verdicts"].items())
            if "forced" in info:
                confirmed = {str(i + 1): AZ[y] for i, y in common[label, k].items()}
                detail = info["forced"]
                assert confirmed == detail["direct"] and not detail["unknown"] and not detail["extra"]
                if front:
                    assert detail["hit"] == sum(x == H[int(i) - 1] for i, x in confirmed.items())
                    assert detail["miss"] == len(confirmed) - detail["hit"]
            if not front and item["kind"] == "actual":
                for i in range(40, 46):
                    assert domains[label, k, i] == set(info["domains"][str(i + 1)])
                assert not info["unknown"]
    for name, example in record["examples"].items():
        audit_example(example, code, mode, known)
        last = name.split("-")[-1]
        if name.startswith(("minimum-", "merged-")):
            assert example["key"] == last
        elif "-not-" in name:
            assert example["plain"][int(last[:-1]) - 1] != last[-1]
        else:
            assert all(example["plain"][i] == AZ[p] for i, p in query_values(last))
    return len(record["examples"])


def main():
    results = read("details.json.gz")
    examples = read("examples.json.gz")
    sources = read("../width_contacts/samples.json.gz")["bank"]
    totals = json.loads((HERE / "results.json").read_bytes())
    diagnostics = defaultdict(Counter)
    assert len(examples) == len(results["cases"]) == 78
    checked = 0
    for idx, (case, saved) in enumerate(zip(results["cases"], examples, strict=True)):
        item = case["public"]
        ref = item["ref"]
        code = item["code"]
        original = REAL if ref is None else sources[ref]["cipher"]
        if item["kind"] in ("positive", "actual"):
            assert code == original and item["all"]["min"] is not None
        else:
            assert code != original and sorted(code) == sorted(original)
            assert all((AZ.index(x) - AZ.index(y)) % 2 == 0 for x, y in zip(code, original, strict=True))
            assert all(code[i] == original[i] for i in PUBLIC)
            pair_sides = MODES[item["style"]][1]
            orig_edges = all_groups(original, pair_sides)
            assert orig_edges == all_groups(code, pair_sides)
            assert all(code[i] == original[i] for x in orig_edges[1] for i in x)
        if ref is not None:
            s = sources[ref]
            assert s["style"] == item["style"] and s["regime"] == "replacement"
            key = s["key"]
            assert (
                "".join(
                    AZ[(s["alphabet"].index(x) + key[i % len(key)]) % 26]
                    for i, x in enumerate(s["plain"])
                )
                == original
            )
            if item["kind"] == "positive":
                counters = diagnostics[item["style"]]
                count = item["all"]["min"]
                counters["rows_match"] += int(len(set(key)) == count)
                known_ok = True
                phases = item["components"]
                fixed = item["all"]["levels"][str(count)]["forced"]
                for a, x in (fixed["direct"] | fixed["extra"]).items():
                    j = int(a) - 1
                    old = any(
                        phases[i % len(phases)] == phases[j % len(phases)] and code[i] == code[j]
                        for i in PUBLIC
                    )
                    correct = x == s["plain"][j]
                    assert correct or not old
                    counters["prior" if old else ("added_right" if correct else "added_wrong")] += 1
                    known_ok &= correct
                counters["any_wrong"] += int(not known_ok)
        for stage in ("front", "public"):
            assert case[stage]["code"] == code
            checked += verify_stage(case[stage], saved[stage], stage == "front", results["queries"])
        if idx % 5 == 0:
            print(idx, item["style"], item["kind"], checked, flush=True)
    for mode, stats in diagnostics.items():
        stored = totals[mode]["controls"]["positive"]["totals"]
        assert all(
            stats[k] == stored.get(k, 0)
            for k in ["rows_match", "any_wrong", "added_right", "added_wrong", "prior"]
        )
    print("verified", checked, "saved rectangles, all partition counts and joint probes")


if __name__ == "__main__":
    main()
