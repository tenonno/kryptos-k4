"""二字組でつながる位相をグラフでたどり、前半の辞書とH178の暗号化で検算する。"""

import json
from collections import Counter
from itertools import pairwise, product
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "position45_passages"
K = len(CT)
FRONT, HELD = [dict(enumerate(text, pos)) for pos, text in sorted(CRIBS.items())]
SKIP = {44, 45, 92, 93}
MODES = ("all", "hide_four", "omit_pair")


def blocks(ct, start, mode):
    seen = {}
    for i, (x, y) in enumerate(zip(ct[start - 1 :: 2], ct[start::2])):
        pos = 2 * i + start - 1
        if mode == "hide_four" and (pos in SKIP or pos + 1 in SKIP):
            continue
        if mode == "omit_pair" and x + y == ct[32:34]:
            continue
        seen.setdefault((x, y), []).append(pos)
    return tuple(tuple(g) for g in seen.values() if len(g) > 1)


def closure(period, copies):
    # 隣接する出現だけを辺とし、連結成分の最小位相を全頂点の代表にする。
    edges = {}
    for seq in copies:
        for l, r in pairwise(seq):
            for x, y in [(l % period, r % period), ((l + 1) % period, (r + 1) % period)]:
                edges.setdefault(x, set()).add(y)
                edges.setdefault(y, set()).add(x)
    rows = list(range(period))
    while edges:
        a = min(edges)
        todo = {a}
        while todo:
            x = todo.pop()
            rows[x] = a
            todo.update(i for i in edges.pop(x) if i in edges)
    return rows


def predict(ct, rows):
    # 実際に各位相に辞書を作り、前半との一対一対応を確認する。
    p = len(rows)
    inv, forward = {}, {}
    for i, plain in FRONT.items():
        row = rows[i % p]
        if (
            inv.setdefault((row, ct[i]), plain) != plain
            or forward.setdefault((row, plain), ct[i]) != ct[i]
        ):
            return None
    return {j: inv[rows[j % p], ct[j]] for j in HELD if (rows[j % p], ct[j]) in inv}


def tests(ct, copies, grid=None):
    if not copies and grid is None:
        return []
    pair = set()
    for seq in copies:
        for q in (0, 1):
            slots = {i + q for i in seq}
            if slots.intersection(FRONT):
                pair.update(slots)
    events = []
    for p in range(1, 49):
        calls = predict(ct, closure(p, copies))
        if grid is not None:
            expected = None if calls is None else {str(j + 1): x for j, x in calls.items()}
            assert grid[str(p)] == expected
        if calls and all(HELD[j] == x for j, x in calls.items()):
            ordinary = predict(ct, list(range(p)))
            new = set(calls).difference(ordinary)
            if new:
                events.append((p, len(new), bool(new - pair), not ordinary))
    return events


def scores(ct, grid=None):
    cache, out = {}, {}
    for m in MODES:
        matched = []
        for start in (1, 2):
            copies = blocks(ct, start, m)
            if copies not in cache or grid is not None:
                cache[copies] = tests(ct, copies, grid[m][str(start)] if grid else None)
            matched.extend([p, start, n, a, b] for p, n, a, b in cache[copies])
        out[m] = matched
    return out


def check_witness(ct, example):
    text = example["plaintext"]
    rows, key = example["rows"], example["key"]
    assert check_cribs(text) == (24, 24) and example["direction"] == "forward"
    assert example["first"] == 1 and len(key) == 16 and example["alphabet"] == AZ
    assert all(1 <= n <= len(AZ) for n in key)
    assert len(rows) == len(AZ) and all(sorted(r) == list(AZ) for r in rows)
    assert all(sorted(col) == list(AZ) for col in zip(*rows))
    for i, n in enumerate(key):
        assert text[i::16].translate(str.maketrans(AZ, rows[n - 1])) == ct[i::16]
    for size, seq in [(1, [K - 1]), (2, range(0, K - 1, 2))]:
        targets = example["words"][str(size)]
        chunks = [targets[j : j + size] for j in range(0, len(targets), size)]
        assert sorted(chunks) == ["".join(t) for t in product(AZ, repeat=size)]
        for i in seq:
            idx = 0
            for x in text[i : i + size]:
                idx = idx * len(AZ) + AZ.index(x)
            assert chunks[idx] == ct[i : i + size]


def check_profile(ct, mode, record, example):
    repeated = blocks(ct, 1, mode)
    assert record["repeated"] == [[i + 1 for i in seq] for seq in repeated]
    row = closure(16, repeated)
    labels = [[j + 1 for j in range(16) if row[j] == a] for a in sorted(set(row))]
    assert record["equal_phases"] == [g for g in labels if len(g) > 1]
    assert all(example["key"][i] == example["key"][r] for i, r in enumerate(row))
    for method in ("pair", "period", "joint"):
        if method == "pair":
            expected = [[i + 1 + q for i in seq] for seq in repeated for q in (0, 1)]
        else:
            rows = row if method == "joint" else list(range(16))
            included = [j for j in range(K) if mode != "hide_four" or j not in SKIP]
            links = {
                tuple(i + 1 for i in included if ct[i] == ct[j] and rows[i % 16] == rows[j % 16])
                for j in included
            }
            expected = [list(g) for g in sorted(links) if len(g) >= 2]
        results = record[method]
        assert results["groups"] == expected
        for g in expected:
            assert len({example["plaintext"][j - 1] for j in g}) == 1
        for given, label in [(FRONT, "front"), (PUBLIC, "both_public")]:
            calls = {
                str(j): given[i - 1]
                for g in expected
                for i in g
                if i - 1 in given
                for j in g
                if j - 1 not in given
            }
            assert results[label] == calls
        held = {i: x for i, x in results["front"].items() if int(i) - 1 in HELD}
        assert held == results["held"] and results["hits"] == sum(
            HELD[int(i) - 1] == x for i, x in held.items()
        )


def negative(ct, rng):
    hidden = sorted(set(range(K)).difference(PUBLIC))
    permuted = iter(rng.sample([ct[i] for i in hidden], len(hidden)))
    output = "".join(x if i in PUBLIC else next(permuted) for i, x in enumerate(ct))
    assert sorted(output) == sorted(ct)
    return output


def verify_null(data, rng):
    matched = {m: [] for m in MODES}
    for _ in range(data["draws"]):
        for m, records in scores(negative(CT, rng)).items():
            matched[m].append(records)
    for m, sequences in matched.items():
        saved = data["null"][m]
        assert Counter(str(len(x)) for x in sequences) == saved["histogram"]
        totals = Counter((r[0], r[1]) for seq in sequences for r in seq)
        for start in (1, 2):
            assert [totals[p, start] for p in range(1, 49)] == saved["by_start"][str(start)]
        for scope in ("fixed", "family"):
            rows = [[r for r in seq if scope == "family" or r[:2] == [16, 1]] for seq in sequences]
            counts = saved["counts"]
            assert counts[scope + "_added"] == sum(bool(s) for s in rows)
            assert counts[scope + "_neither"] == sum(any(r[3] for r in s) for s in rows)
            assert counts[scope + "_period_silent"] == sum(any(r[4] for r in s) for s in rows)
        print(m, saved["counts"])


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    cases = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))["trials"]
    examples = json.loads((SOURCE / "examples.json").read_text(encoding="utf-8"))
    assert data["draws"] == 9999 and data["seed"] == 18045
    assert len(data["cases"]) == 4
    rng = Random(data["seed"])
    verify_null(data, rng)
    for entry in data["cases"]:
        k = entry["source_trial"] - 1
        case = cases[k]
        ct = case["ct"]
        if k:
            assert case["origin"] == "latin"
            other = negative(ct, rng)
            assert entry["negative"] == {"cipher": other, "successes": scores(other)}
        else:
            assert ct == CT
        assert scores(ct, entry.get("heldout_grid")) == entry["successes"]
        accepted = [
            t
            for t in examples[str(k)]
            if t["mode"] == "latin" and (not k or t["word"] == case["answer"])
        ]
        assert len(accepted) == (1 if k else 3)
        if not k:
            assert set(data["applications"]) == {r["word"] for r in accepted}
        for record in accepted:
            witness = record["example"]
            check_witness(ct, witness)
            for mode, profile in entry["profiles"].items():
                check_profile(ct, mode, profile, witness)
            if not k:
                word = record["word"]
                use = data["applications"][word]
                start = use["first"] - 1
                assert start == (85 - len(word)) // 2
                pt = witness["plaintext"]
                assert pt[start : start + len(word)] == word
                window = set(range(start + 1, start + len(word) + 1))
                linked = {
                    j
                    for g in entry["profiles"]["all"]["joint"]["groups"]
                    if window.intersection(g)
                    for j in g
                    if j not in window
                }
                assert use["extra"] == {str(j): pt[j - 1] for j in linked}
    print("全試料の集計、位置群、6例の97字の再暗号化が一致")


if __name__ == "__main__":
    main()
