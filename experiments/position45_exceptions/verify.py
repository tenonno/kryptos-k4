"""保存した証明を検査する。探索側の関数は使わない。"""

import json
from collections import Counter, defaultdict
from pathlib import Path

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET, check_cribs

HERE = Path(__file__).resolve().parent
AZ = STD_ALPHABET
N = len(K4_CIPHERTEXT)
TARGET = (45, 46, 93, 94)
OPEN = set(range(1, N + 1)) - set(TARGET)
PUBLIC = {i + 1: x for i, x in CRIB_CHARS.items()}
FIRST, SECOND = [{i + j + 1: x for j, x in enumerate(w)} for i, w in sorted(CRIBS.items())]
UNKNOWN = OPEN - set(PUBLIC)
Y = {x: j for j, x in enumerate(AZ)}


def tag(c, i):
    return (i ^ Y[c[i - 1]]) & 1


def check_constraints(c, p, known, positions):
    """鍵ごとに公開対応の差を記号で表し、同じ差を含む集合を閉じる。"""
    rows = defaultdict(set)
    for i, x in known.items():
        y = c[i - 1]
        rows[i % p].add((x, y) if x != y else ())
    for j in range(p):
        rows[j].add(j)
    for j in range(p):
        for h in range(p):
            if rows[h] & rows[j]:
                joint = rows[h] | rows[j]
                for k in joint:
                    if isinstance(k, int):
                        rows[k] = joint
    row = {j: min(x for x in d if isinstance(x, int)) for j, d in rows.items()}
    encode, decode = {}, {}
    for i, x in known.items():
        r, y = row[i % p], c[i - 1]
        if () in rows[r] and x != y:
            return None
        if encode.setdefault((r, x), y) != y or decode.setdefault((r, y), x) != x:
            return None
    q = {}
    assignments = {}
    for i in positions:
        r, y = row[i % p], c[i - 1]
        x = y if () in rows[r] else decode.get((r, y), (r, y))
        b = tag(c, i)
        if q.setdefault(x, b) != b:
            return None
    for i in OPEN:
        r, y = row[i % p], c[i - 1]
        x = y if () in rows[r] else decode.get((r, y))
        if x is not None:
            assignments[i] = x
    return assignments


def verify_model(m, c, p, optimize=True):
    a = m["input"]
    assert m["direction"] == "forward" and m["first_phase"] == 1 and m["operation"] == "add"
    assert "".join(sorted(a)) == AZ and m["output"] == a
    assert m["period"] == p == len(m["key"]) and all(0 <= k < len(a) for k in m["key"])
    odd, text = set(m["odd"]), m["plaintext"]
    assert len(odd) == len(m["odd"]) == len(a) // 2 and odd < set(AZ)
    assert check_cribs(text) == (len(PUBLIC), len(PUBLIC))
    # 順位の引き算による復号とは逆に、各行の暗号化表を先に展開する。
    tables = [dict(zip(a, a[k:] + a[:k], strict=True)) for k in m["key"]]
    assert "".join(tables[j % p][x] for j, x in enumerate(text)) == c
    assert "".join(text[i - 1] for i in TARGET) == m["targets"]
    errors = {i for i in OPEN if (text[i - 1] in odd) != tag(c, i)}
    assert errors <= UNKNOWN and sorted(errors) == m["exceptions"]
    if optimize:
        # q の自由な1字ずつを交換して改善する余地がないことは最適の必要十分条件。
        counts = Counter((text[i - 1], tag(c, i)) for i in UNKNOWN)
        scores = {x: counts[x, 1] - counts[x, 0] for x in set(AZ) - set(PUBLIC.values())}
        assert min(v for x, v in scores.items() if x in odd) >= max(
            v for x, v in scores.items() if x not in odd
        )
    return len(errors)


def verify_primary(case):
    c = case["cipher"]
    early = {}
    for p in range(1, N // 2 + 1):
        assumed = check_constraints(c, p, FIRST, FIRST)
        if assumed is not None:
            pred = {str(i): assumed[i] for i in SECOND if i in assumed}
            early[str(p)] = {
                "predicted": pred,
                "hits": sum(SECOND[int(i)] == x for i, x in pred.items()),
            }
    assert case["early"] == early
    assert set(map(int, case["periods"])) == set(range(1, N // 2 + 1))
    n = 0
    for period, rec in case["periods"].items():
        p = int(period)
        if "public_impossible" in rec:
            where = set(rec["public_impossible"]["positions"])
            assert where <= set(PUBLIC)
            assert check_constraints(c, p, {i: PUBLIC[i] for i in where}, where) is None
            continue
        assert check_constraints(c, p, PUBLIC, PUBLIC) is not None
        used = set()
        for s in rec["disjoint"]:
            where = set(s["proof"]["positions"])
            extra = where - set(PUBLIC)
            assert extra == set(s["extra"]) and extra and extra <= UNKNOWN and not extra & used
            assert check_constraints(c, p, {i: PUBLIC[i] for i in where if i in PUBLIC}, where) is None
            used |= extra
        assert rec["lower"] == len(rec["disjoint"]) <= rec["upper"]
        assert 1 <= len(rec["examples"]) <= 8 and 1 <= rec["trials"] <= 12_000_000
        for m in rec["examples"]:
            assert verify_model(m, c, p) == rec["upper"]
            n += 1
    return n


def valid_four(c, m):
    return all((m["plaintext"][i - 1] in m["odd"]) == tag(c, i) for i in TARGET)


def supports(c, models, all_four):
    sets = {str(i): set() for i in TARGET}
    patterns = set()
    for m in models:
        if all_four and not valid_four(c, m):
            continue
        for i in TARGET:
            sets[str(i)].add(m["plaintext"][i - 1])
        patterns.add(
            "".join("1" if m["plaintext"][i - 1] == m["plaintext"][i + 47] else "0" for i in TARGET[:2])
        )
    return {s: "".join(sorted(v)) for s, v in sets.items()}, sorted(patterns)


def limit(c, q):
    out = {}
    for i in TARGET:
        y = c[i - 1]
        (j,) = (j for j in PUBLIC if i % 28 == j % 28)
        letters = []
        for x in AZ:
            if x in q and q[x] != tag(c, i):
                continue
            if (x == y) != (PUBLIC[j] == c[j - 1]):
                continue
            if (x == PUBLIC[j]) != (y == c[j - 1]):
                continue
            letters.append(x)
        out[str(i)] = "".join(letters)
    return out


def verify_more(c, batch, low, cap, take):
    assert 1 <= batch["trials"] <= cap and batch["upper"] == low
    assert 1 <= batch["observed"]["count"] <= take
    assert batch["all"]["count"] <= batch["observed"]["count"]
    models = batch["examples"]
    for m in models:
        assert verify_model(m, c, 28) == low
    for name in ("observed", "all"):
        group = batch[name]
        q = {x: tag(c, i) for i, x in PUBLIC.items()} if name == "all" else {}
        assert limit(c, q) == group["limit"]
        actual, patterns = supports(c, models, name == "all")
        assert actual == group["actual"] and patterns == group["patterns"]
        for i, letters in actual.items():
            assert set(letters) <= set(group["limit"][i])
            assert group["missing"][i] == "".join(sorted(set(group["limit"][i]) - set(letters)))
    return len(models)


def real_bounds(c, models):
    # 各周期で、例外0または例外位置1個を指定して矛盾を再判定する。
    survivors = {}
    for p in range(1, N // 2 + 1):
        for omission in [0] + sorted(UNKNOWN):
            if check_constraints(c, p, PUBLIC, OPEN - {omission}) is not None:
                survivors.setdefault(p, []).append(omission)
    assert survivors == {28: [89]}
    print("necessary", survivors)
    labels = {x: tag(c, i) for i, x in PUBLIC.items()}
    fixed = check_constraints(c, 28, PUBLIC, OPEN - {89})
    assert fixed[89] == PUBLIC[30] and tag(c, 89) != labels[PUBLIC[30]]
    for i, x in fixed.items():
        if i != 89:
            assert labels.setdefault(x, tag(c, i)) == tag(c, i)
    out = {
        "survivors": survivors,
        "labels": labels,
        "forced_before_reveal": {i: x for i, x in fixed.items() if i not in PUBLIC},
    }
    for extra in [False, True]:
        actual, patterns = supports(c, models, extra)
        assert actual == limit(c, labels if extra else {})
        assert patterns == ["00", "10"]
        assert actual["46"] == c[45] and c[45] not in actual["94"]
        print("all_four", extra, actual, patterns)
        out["require_four_tags" if extra else "without_four_tags"] = {
            "exact_marginal_sets": actual,
            "patterns": patterns,
        }
    return out


def main():
    primary, extended, follow = [
        json.loads((HERE / (f + ".json")).read_text(encoding="utf-8"))
        for f in ("results", "extended", "follow")
    ]
    cases = primary["cases"]
    assert set(cases) == set(extended) == set(follow)
    assert cases["real"]["cipher"] == K4_CIPHERTEXT
    assert primary["known"] == sorted(PUBLIC) and primary["hidden"] == sorted(UNKNOWN)
    assert tuple(primary["target"]) == TARGET
    total = 0
    summary = {}
    for name, case in cases.items():
        c = case["cipher"]
        assert all(c[i - 1] == K4_CIPHERTEXT[i - 1] for i in PUBLIC)
        if name.endswith("_shuffled"):
            other = cases[name.removesuffix("_shuffled")]["cipher"]
            assert Counter(c) == Counter(other)
            assert all(c[i - 1] == other[i - 1] for i in set(PUBLIC) | set(TARGET))
        if name in primary["truth"]:
            assert verify_model(primary["truth"][name], c, 28, optimize=False) == 1
            assert case["periods"]["28"]["upper"] <= 1
            total += 1
        total += verify_primary(case)
        lower = {int(p): rec["lower"] for p, rec in case["periods"].items() if "lower" in rec}
        print(name, lower)
        assert set(lower) == {27, 28, 29, 30, 41}
        for p, value in lower.items():
            if p != 41 or name == "real":
                assert case["periods"][str(p)]["upper"] == value
        alt = extended[name]["41"]
        assert 1 <= len(alt["trials"]) <= 8
        assert verify_model(alt["example"], c, 41) == lower[41]
        total += 1
        total += verify_more(c, extended[name]["28"], lower[28], 30_000_000, 1024)
        total += verify_more(c, follow[name]["28"], lower[28], 60_000_000, 2048)
        four = extended[name]["28"]["examples"] + follow[name]["28"]["examples"]
        choices = [m["plaintext"] for m in four if valid_four(c, m)]
        same = {
            i: choices[0][i - 1]
            for i in range(1, N + 1)
            if i not in PUBLIC and len({t[i - 1] for t in choices}) == 1
        }
        summary[name] = {
            "minima": lower,
            "public_impossible": [
                int(p) for p, rec in case["periods"].items() if "public_impossible" in rec
            ],
            "common_in_saved_p28_with_four_tags": same,
            "holdout_periods": len(case["early"]),
            "predictions": sum(len(r["predicted"]) for r in case["early"].values()),
            "hits": sum(r["hits"] for r in case["early"].values()),
        }
    facts = real_bounds(
        K4_CIPHERTEXT, extended["real"]["28"]["examples"] + follow["real"]["28"]["examples"]
    )
    guaranteed = facts["forced_before_reveal"] | {46: K4_CIPHERTEXT[45]}
    assert summary["real"]["common_in_saved_p28_with_four_tags"] == guaranteed
    print("verified 97-letter witnesses", total)
    out = {"verified": total, "real": facts, "cases": summary}
    (HERE / "summary.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
