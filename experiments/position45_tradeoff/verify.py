"""保存した下限、上限、保留予測を探索側とは別の実装で検算する。"""

import json
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

from k4.data import (
    CRIB_CHARS,
    CRIBS,
    check_cribs,
)
from k4.data import (
    K4_CIPHERTEXT as CT,
)
from k4.data import (
    STD_ALPHABET as AZ,
)

HERE = Path(__file__).resolve().parent
PUBLIC = {i + 1: x for i, x in CRIB_CHARS.items()}
FIRST, SECOND = [{i + j + 1: x for j, x in enumerate(w)} for i, w in sorted(CRIBS.items())]
LOC = range(1, len(CT) + 1)
TARGET = (45, 46, 93, 94)


def bit(c, i):
    return (i ^ AZ.index(c[i - 1])) & 1


def grouped(c, p, test, known):
    # 位相の番号を併合せず、同じ移動量を用いる位置をグラフ上でたどる。
    kind, spec = test.split("_")
    guess = dict(known)
    mode = spec.split("+")[0]
    if mode in ("IN", "HA"):
        for i in (45, 93):
            guess[i], guess[i + 1] = mode
    if "+" in spec:
        guess.update(enumerate("LANST", 40))
    by = defaultdict(list)
    for i in LOC:
        by[i % p].append(i)
        if i in guess:
            x, y = guess[i], c[i - 1]
            by["identity" if x == y else (x, y)].append(i)
        if (kind == "pairs" and i < len(CT)) or i in TARGET:
            j = i - 1 - (i - 1) % 2
            by[(c[j : j + 2], i % 2)].append(i)
    adjacency = defaultdict(set)
    for lst in by.values():
        for i in lst[1:]:
            adjacency[lst[0]].add(i)
            adjacency[i].add(lst[0])
    labels = {}
    for i in LOC:
        if i in labels:
            continue
        queue = [i]
        labels[i] = i
        for j in queue:
            for k in adjacency[j]:
                if k not in labels:
                    queue.append(k)
                    labels[k] = i
    # 検査は同一行で単射、同一対応は同一行、恒等行で全字固定を用いる。
    lookup = {j: {} for j in set(labels.values())}
    for i, x in guess.items():
        r, y = labels[i], c[i - 1]
        if lookup[r].setdefault(y, x) != x:
            return None
    for r, t in lookup.items():
        if len(set(t.values())) != len(t):
            return None
        if any(y == x for y, x in t.items()):
            if any(y != x for y, x in t.items()):
                return None
            lookup[r] = {x: x for x in AZ}
    marked = {i: lookup[labels[i]].get(c[i - 1], (labels[i], c[i - 1])) for i in LOC}
    if kind == "pairs":
        used = {}
        for i in range(1, len(CT), 2):
            if isinstance(marked[i], str) and isinstance(marked[i + 1], str):
                plain = marked[i] + marked[i + 1]
                if used.setdefault(plain, c[i - 1 : i + 1]) != c[i - 1 : i + 1]:
                    return None
    return marked


def validate_lower(c, marked, record):
    groups = defaultdict(list)
    for i, x in marked.items():
        groups[x].append(i)
    forced = {str(i): x for i, x in marked.items() if isinstance(x, str) and i not in PUBLIC}
    assert forced == record["forced"]
    choices = {}
    for positions in groups.values():
        # 二値のどちらに割り当ててもよいという緩和。公開での違反を許さない。
        opts = [tuple(i for i in positions if bit(c, i) != b) for b in (0, 1)]
        opts = [v for v in opts if not set(v) & set(PUBLIC)]
        size = min(map(len, opts))
        if size:
            choices[tuple(positions)] = {v for v in opts if len(v) == size}
    assert len(choices) == len(record["costs"])
    for cost in record["costs"]:
        real = choices[tuple(cost["positions"])]
        assert real == set(map(tuple, cost["options"])) and all(len(v) == cost["lower"] for v in real)
    possible = {tuple(sorted(i for s in sets for i in s)) for sets in product(*choices.values())}
    assert all(len(s) == record["lower"] for s in possible)
    return possible


def encrypt(c, test, p, m):
    t, a, k = m["plaintext"], m["input"], m["key"]
    assert p == m["period"] == len(k) and a == m["output"] and "".join(sorted(a)) == AZ
    assert all(0 <= v < len(AZ) for v in k)
    assert (m["first_phase"], m["direction"], m["operation"]) == (1, "forward", "add")
    assert check_cribs(t) == (len(PUBLIC), len(PUBLIC))
    # 順方向の各行を置換表として展開する。
    tables = [dict(zip(a, a[d:] + a[:d], strict=True)) for d in k]
    assert "".join(tables[i % p][x] for i, x in enumerate(t)) == c
    assert t[44:46] == t[92:94] and t[44:46] * 2 == m["targets"]
    kind, mode = test.split("_")
    if not mode.startswith("same"):
        assert t[44:46] == mode[:2]
    if "+" in mode:
        assert t[39:44] == "LANST"
    if kind == "pairs":
        f = m["pairs"]
        assert len(set(f.values())) == len(f)
        assert "".join(f[t[i : i + 2]] for i in range(0, len(CT) - 1, 2)) + m["last"][t[-1]] == c
    odd = set(m["odd"])
    assert odd < set(AZ) and len(m["odd"]) == len(odd) == len(AZ) // 2
    errors = [i for i in LOC if (t[i - 1] in odd) != bit(c, i)]
    assert errors == m["exceptions"] and not set(errors) & set(PUBLIC)
    return tuple(errors)


def verify_case(c, tests, real):
    summary = {}
    count = pair_count = 0
    for test, data in tests.items():
        periods = data["periods"]
        lo = hi = 100
        optimal = {}
        for p in range(1, len(CT) // 2 + 1):
            early = grouped(c, p, test, FIRST)
            saved = data["early"].get(str(p))
            if early is None:
                assert saved is None
            else:
                pred = {str(i): early[i] for i in SECOND if isinstance(early[i], str)}
                assert saved == {
                    "predicted": pred,
                    "hits": sum(x == SECOND[int(i)] for i, x in pred.items()),
                }
            marked = grouped(c, p, test, PUBLIC)
            rec = periods.get(str(p))
            if marked is None:
                assert rec is None
                continue
            assert rec is not None
            masks = validate_lower(c, marked, rec)
            lo = min(lo, rec["lower"])
            seen = set()
            for m in rec.get("examples", []):
                err = encrypt(c, test, p, m)
                assert len(err) == rec["upper"] >= rec["lower"]
                if len(err) == rec["lower"]:
                    assert err in masks
                if len(err) == data["upper"]:
                    optimal.setdefault(p, []).append(err)
                seen.add(err)
                count += 1
                pair_count += int(test.startswith("pairs_"))
                hi = min(hi, len(err))
            if real and "+" not in test and rec["lower"] == data["upper"]:
                assert masks == seen
        assert lo == hi
        ans = lo if lo < 100 else None
        assert ans == data["lower"] == data["upper"]
        summary[test] = {
            "minimum": ans,
            "examples_at_minimum": optimal,
            "early_predictions": sum(len(r["predicted"]) for r in data["early"].values()),
            "early_hits": sum(r["hits"] for r in data["early"].values()),
        }
    return summary, count, pair_count


def main():
    record = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    lanst = json.loads((HERE / "lanst.json").read_text(encoding="utf-8"))
    cases = record["cases"]
    assert cases["real"]["cipher"] == CT and set(cases) == set(lanst)
    summary = {}
    total = pairs = 0
    for name, case in cases.items():
        c = case["cipher"]
        assert all(c[i - 1] == CT[i - 1] for i in set(PUBLIC) | set(TARGET))
        assert len(case["tests"]) == 6 and len(lanst[name]["tests"]) == 3 and c == lanst[name]["cipher"]
        if name in record["truth"]:
            spec = "pairs_" + name[-2:]
            assert encrypt(c, spec, 41, record["truth"][name]) == ()
            assert case["tests"][spec]["upper"] == 0
            total += 1
            pairs += 1
        if name.endswith("_shuffled"):
            assert Counter(c) == Counter(cases[name.removesuffix("_shuffled")]["cipher"])
        summary[name], n, b = verify_case(c, case["tests"] | lanst[name]["tests"], name == "real")
        total += n
        pairs += b
        print(name, [v["minimum"] for v in summary[name].values()])
    print("verified 97-letter encryptions", total, pairs)
    result = {"additive": total, "digraph": pairs, "cases": summary}
    (HERE / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
