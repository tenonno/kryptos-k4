"""H167の上限を位置対から求め、代表の全文字置換も含め実例を順方向に検算する。"""

import json
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path

from k4.data import CRIB_CHARS as KNOWN
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
ALPHABET = set(AZ)
FREE = [x for x in AZ if x not in KNOWN.values()]
ALL = ["".join(w) for w in product(AZ, repeat=2)]
ENDS = ((44, 45), (92, 93))
TOGETHER = tuple(zip(*ENDS))


def expand(record, rep, pair):
    if rep == pair:
        return record
    mapping = dict(zip(rep, pair))
    assert len(mapping) == len(set(mapping.values()))
    assert all((a == b or (a in FREE and b in FREE)) for a, b in mapping.items())
    remain = set(mapping.values())
    mapping.update(zip([x for x in FREE if x not in mapping], [x for x in FREE if x not in remain]))
    move = str.maketrans(mapping)
    table = AZ.translate(move)
    cols = [table.index(x) for x in AZ]
    odd = record["odd"]
    return record | {
        "plaintext": record["plaintext"].translate(move),
        "odd": odd.translate(move) if odd else None,
        "rows": ["".join(row[j] for j in cols) for row in record["rows"]],
    }


def check(ct, instance, p, parity):
    assert instance["alphabet"] == AZ and instance["direction"] == "forward"
    assert instance["first_phase"] == 1
    rows, key = instance["rows"], instance["key"]
    assert len(key) == p and min(key) >= 1 and max(key) <= 26
    assert len(rows) == len(AZ)
    assert all(len(row) == 26 and set(row) == ALPHABET for row in rows)
    assert all(set(col) == ALPHABET for col in zip(*rows))
    plain = instance["plaintext"]
    assert check_cribs(plain) == (24, 24)
    if parity:
        odd = instance["odd"]
        assert len(odd) == len(set(odd)) == 13 and set(odd) <= ALPHABET
        assert all(
            (x in odd) == ((i + AZ.index(y)) % 2)
            for i, (x, y) in enumerate(zip(plain, ct, strict=True), start=1)
        )
    else:
        assert instance["odd"] is None
    encrypted = [""] * len(plain)
    for phase, r in enumerate(key):
        table = str.maketrans(AZ, rows[r - 1])
        encrypted[phase::p] = plain[phase::p].translate(table)
    assert "".join(encrypted) == ct
    for a, b in TOGETHER:
        assert (plain[a] == plain[b]) == (ct[a] == ct[b])


def possible(ct, p, parity, fixed):
    """同じ対応を持つ位相を隣接リストで結び、同一行内の文字衝突を検査する。"""
    nodes = [set() for _ in range(p)]
    seen, labels = {}, (set(), set())
    for i, x in fixed.items():
        if parity:
            q = (i + 1 + AZ.index(ct[i])) % 2
            labels[q].add(x)
            if x in labels[1 - q] or len(labels[q]) > 13:
                return False
        a, b = i % p, seen.setdefault((x, ct[i]), i % p)
        nodes[a].add(b)
        nodes[b].add(a)
    roots = [None] * p
    for j in range(p):
        if roots[j] is not None:
            continue
        stack = [j]
        while stack:
            i = stack.pop()
            if roots[i] is None:
                roots[i] = j
                stack.extend(nodes[i])
    # 偶数周期では同じ位相の位置の偶奇が等しい。上で合併した位相についても確認。
    if parity:
        assert all(a % 2 == b % 2 for a, b in enumerate(roots))
    entries = {(roots[i % p], x, ct[i]) for i, x in fixed.items()}
    return len(entries) == len({(a, x) for a, x, _ in entries}) == len({(a, y) for a, _, y in entries})


def verify_upper(ct, period, parity, positions, allowed):
    bound = {word for word in ALL if possible(ct, period, parity, KNOWN | dict(zip(positions, word)))}
    assert bound == allowed, (ct, period, parity, positions, bound ^ allowed)


def load(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def test_front(ct, p, parity, item):
    train, held = [dict(enumerate(word, a)) for a, word in sorted(CRIBS.items())]
    fit = possible(ct, p, parity, train)
    assert fit == item["consistent"]
    direct = {}
    if fit:
        for i in range(len(ct)):
            if i in train:
                continue
            # 最初の2候補があれば一意性は消える。
            options = []
            for x in AZ:
                if possible(ct, p, parity, train | {i: x}):
                    options.append(x)
                    if len(options) == 2:
                        break
            if len(options) == 1:
                direct[str(i + 1)] = options[0]
    assert direct == item["predictions"]
    calls = [i for i in held if str(i + 1) in direct]
    assert item["held"] == len(calls)
    assert item["hits"] == sum(direct[str(i + 1)] == held[i] for i in calls)


def word_check(ct, p, parity, row):
    test_front(ct, p, parity, row["early"])
    assert row["same"] == [ct[i] == ct[j] for i, j in TOGETHER]
    for label, where in zip(("left", "right"), ENDS):
        data = row[label]
        assert not data["pending"] and data["max_attempts"] <= 64
        choices = {"".join(u) for u in product(*data["letters"])} - set(data["exclusions_from_product"])
        assert len(choices) == data["count"]
        assert all("".join(sorted({w[d] for w in choices})) == s for d, s in enumerate(data["letters"]))
        if "pairs" in data:
            assert sorted(choices) == data["pairs"]
        verify_upper(ct, p, parity, where, choices)
    assert row["joint_equal"] == (row["left"]["count"] if all(row["same"]) else 0)
    assert row["visible_matches"] == [
        [j + 1 for j in range(len(ct)) if (i - j) % p == 0 and ct[i] == ct[j]] for i in ENDS[0]
    ]
    ids = ENDS[0] + ENDS[1]
    known_bag = row["multiset"]
    orders = sorted(set(permutations(ct[i] for i in ids)))
    assert known_bag["total"] == len(orders) and not known_bag["pending"]
    expected = set()
    for order in orders:
        trial = list(ct)
        for i, c in zip(ids, order):
            trial[i] = c
        if possible(trial, p, parity, KNOWN):
            expected.add("".join(order))
    assert set(known_bag["allowed"]) == expected


def replace(text, ids, chars):
    letters = list(text)
    for i, c in zip(ids, chars, strict=True):
        letters[i] = c
    return "".join(letters)


def real_examples(row, bank, p, parity):
    used = set()
    assert row["right"] == row["left"] and bank["right"] == "left"
    for pair in row["left"]["pairs"]:
        names = list(dict.fromkeys(x for x in pair if x in FREE))
        rep = pair.translate(str.maketrans(dict(zip(names, FREE))))
        used.add(rep)
        witness = expand(bank["left"][rep], rep, pair)
        check(CT, witness, p, parity)
        for loc in ENDS:
            assert "".join(witness["plaintext"][j] for j in loc) == pair
    assert used == set(bank["left"])
    ids = ENDS[0] + ENDS[1]
    n_cases, masks = 0, set()
    for label, witness in bank.items():
        if label in ("left", "right", "multiset"):
            continue
        detail = row[label]
        assert detail["status"] == "all"
        hidden = tuple(j - 1 for j in detail["positions"])
        masks.add(hidden)
        comparisons = [g for g in TOGETHER if set(g) & set(hidden)]
        assert set(detail["patterns"]) == {"".join(s) for s in product("=!", repeat=len(comparisons))}
        for pattern, sample in detail["patterns"].items():
            cipher = replace(CT, hidden, sample["cipher"])
            plain = replace(witness["plaintext"], hidden, sample["plain"])
            assert all(
                any(j not in hidden and (i - j) % p == 0 and cipher[i] == CT[j] for j in range(len(CT)))
                for i in hidden
            )
            check(cipher, witness | {"plaintext": plain}, p, parity)
            assert "".join("=" if plain[a] == plain[b] else "!" for a, b in comparisons) == pattern
            n_cases += 1
    assert masks == {choice for k in range(1, 5) for choice in combinations(ids, k)}
    assert set(bank["multiset"]) == set(row["multiset"]["allowed"])
    for order, record in bank["multiset"].items():
        text = replace(CT, ids, order)
        assert sorted(text) == sorted(CT)
        check(text, record, p, parity)
        assert "".join(record["plaintext"][i] for i in ids) == row["multiset"]["allowed"][order]
    return len(used), n_cases


def main():
    real = load("results.json")["real"]
    examples = load("examples.json")
    samples = load("controls.json")
    assert Counter(s["kind"] for s in samples) == {"positive": 16, "whole": 8, "hidden": 8}
    planted = Counter()
    for item in samples:
        cipher = item["cipher"]
        if item["kind"] == "positive":
            check(cipher, item["key"], item["period"], item["parity"])
            text = item["key"]["plaintext"]
            assert item["pattern"] == [text[i] == text[j] for i, j in TOGETHER]
            planted[item["period"], item["parity"], tuple(item["pattern"])] += 1
            row = item["results"][f"p{item['period']}" + ("_parity" if item["parity"] else "")]
            for loc, label in zip(ENDS, ("left", "right")):
                pair = "".join(text[i] for i in loc)
                assert all(c in chars for c, chars in zip(pair, row[label]["letters"]))
                assert pair not in row[label]["exclusions_from_product"]
        else:
            assert sorted(cipher) == sorted(CT)
            if item["kind"] == "hidden":
                assert all(cipher[i] == CT[i] for i in KNOWN)
    assert len(planted) == 16
    for name, row in real.items():
        p, parity = int(name.partition("_")[0][1:]), name.endswith("parity")
        word_check(CT, p, parity, row)
        reps, variants = real_examples(row, examples[name], p, parity)
        print(name, "平文対", row["left"]["count"], "代表数", reps, "刻字の補完例", variants)
        for kind in ("positive", "whole", "hidden"):
            trials = [s for s in samples if s["kind"] == kind]
            examined = [s["results"][name] for s in trials]
            for s in trials:
                trial = s["results"][name]
                word_check(s["cipher"], p, parity, trial)
                masked = [v["status"] for v in trial.values() if isinstance(v, dict) and "status" in v]
                assert len(masked) == 15 and set(masked) <= {"all", "conflict"}
            print(
                kind,
                "検査数",
                len(trials),
                "成立",
                sum(bool(r["left"]["count"]) for r in examined),
                "両方一致",
                sum(bool(r["joint_equal"]) for r in examined),
                "保留区間の直接予測",
                sum(r["early"]["held"] for r in examined),
                "的中",
                sum(r["early"]["hits"] for r in examined),
            )


if __name__ == "__main__":
    main()
