"""H276　独立の再暗号化と、小さな部分問題の直接列挙。"""

from collections import Counter
from itertools import product
from math import comb

import numpy as np

from experiments.width_clock_remote.experiment import (
    AZ,
    CT,
    HYP,
    KINDS,
    LIVE,
    MODES,
    NEG,
    PARTICLES,
    REPS,
    RULE,
    SEED,
    Engine,
    N,
    execute,
    load_data,
    models,
    pins,
    read_gz,
    render,
    write_json,
)
from experiments.width_double_grid.audit import admits, reencrypt, repeat_list
from k4.data import check_cribs


def check_rows(data):
    assert data["particles"] == PARTICLES and data["reps"] == REPS
    assert LIVE == "1" * 21 + "0" * 13 + "1" * 22 + "0" * 18 + "1" * 23
    assert len(data["cases"]) == 1 + 2 * NEG + 3 * 18
    assert len({r["seed"] for r in data["cases"]}) == len(data["cases"])
    library = {r["trial_id"]: r["plaintext_97"] for r in load_data()[2]}
    sources = [set() for _ in range(3)]
    base = {"real": CT}
    true = Counter()
    for i, p in enumerate(data["plants"]):
        base[f"plant{i:02}"] = p["code"]
        true[p["target"]] += 1
        assert admits(p["key"], RULE.name)
        assert reencrypt(p["code"], p["key"], 9, pins(p["target"])) == 2
        assert check_cribs(p["key"]["pt"]) == (24, 24)
        for j, (tag, span) in enumerate(
            zip(p["source"].split(","), (slice(0, 21), slice(34, 56), slice(74, 97)), strict=True)
        ):
            assert library[tag][span] == p["key"]["pt"][span]
            assert tag not in sources[j]
            sources[j].add(tag)
    assert true == {"AND A": 6, "I FOUND A": 6, "X": 6}
    count = empty = 0
    by = Counter()
    for r in data["cases"]:
        code = r["code"]
        group = r["group"]
        by[group, r["kind"]] += 1
        expected = base[group]
        assert sorted(code) == sorted(expected)
        assert all(a == b or flag == "1" for a, b, flag in zip(code, expected, LIVE, strict=True))
        if r["kind"] == "original":
            assert code == expected
        else:
            assert code != expected
            assert r["moved"] == sum(a != b for a, b in zip(code, expected, strict=True))
        if r["kind"] == "matched":
            frozen = {13, 35, *range(39, 44)}
            assert repeat_list(code) == repeat_list(expected)
            for pairs in repeat_list(expected):
                for a, b in pairs:
                    frozen.update((a, b))
            assert all(code[i] == expected[i] for i in frozen)
            assert all((AZ.index(a) - AZ.index(b)) % 2 == 0 for a, b in zip(code, expected, strict=True))
        assert set(r["samples"]) == set(HYP)
        for name, record in r["samples"].items():
            assert set(record) == set(MODES)
            for runs in record.values():
                assert len(runs) == REPS and any(runs)
                for z in runs:
                    if z is None:
                        empty += 1
                        continue
                    value, key = z
                    assert np.isfinite(value)
                    assert admits(key, RULE.name)
                    assert reencrypt(code, key, 9, pins(name)) == 2
                    assert check_cribs(key["pt"]) == (24, 24)
                    count += 1
    for group in base:
        assert by[group, "original"] == 1
        for kind in KINDS:
            assert by[group, kind] == (NEG if group == "real" else 1)
    return {
        "examples": count,
        "empty": empty,
        "plants": len(data["plants"]),
        "cases": len(data["cases"]),
    }


def partitions(letters):
    # 位置ごとに偶奇を決め、未使用の残りの英字を分配する通り数。
    bit = {}
    for i, x in letters.items():
        q = (i + 1 + AZ.index(CT[i])) % 2
        if bit.setdefault(x, q) != q:
            return 0
    if max(Counter(bit.values()).values()) > 13:
        return 0
    return comb(26 - len(bit), 13 - sum(bit.values()))


def allowed(pt):
    for s in (0, 1):
        a, b = {}, {}
        for i in range(s, N - 1, 2):
            u, v = pt[i : i + 2], CT[i : i + 2]
            if a.setdefault(u, v) != v or b.setdefault(v, u) != u:
                return False
    for j in range(9):
        for d in range(1, 26, 2):
            a, b = {}, {}
            for k, x in enumerate(pt[j::9]):
                v = (AZ.index(CT[j + 9 * k]) - k * d) % 26
                if a.setdefault(x, v) != v or b.setdefault(v, x) != x:
                    break
            else:
                break
        else:
            return False
    return True


def weights(pt):
    out = np.ones(len(MODES))
    for s in (pt[:21], pt[34:56], pt[74:]):
        last = 26
        for x in s:
            cur = AZ.index(x)
            out *= models()[:, last, cur]
            last = cur
    return out


def exact(pt, groups):
    # 同じ値になる位置を手で組にし、残りは試料のとおり固定。
    unknown = set().union(*groups)
    given = {i: x for i, x in enumerate(pt) if i + 1 not in unknown}
    denominator = partitions(given)
    total = np.zeros(len(MODES))
    count = 0
    for names in product(AZ, repeat=len(groups)):
        chars = list(pt)
        for group, x in zip(groups, names, strict=True):
            for j in group:
                chars[j - 1] = x
        txt = "".join(chars)
        mult = partitions(dict(enumerate(txt)))
        if mult and allowed(txt):
            count += 1
            total += mult / denominator * weights(txt)
    assert count > 0
    return given, np.log(total), count


def small(pt):
    n = 32768
    header = f"{n} 2 {len(MODES)} " + " ".join(map(str, models().ravel()))
    answer = []
    for j, holes in enumerate(
        [
            [[1], [2]],
            [[18, 62], [19, 63]],
            [[13, 46, 60, 78, 94], [45, 93]],
            [[56, 84], [57, 85]],
            [[75], [76], [77]],
            [],
        ]
    ):
        given, truth, count = exact(pt, holes)
        state = Engine(CT, 9).prepare(RULE, given)
        entries = execute([header, render(CT, state, SEED + 10000 * j)], 2)[0]
        sampled = np.array([[t[0] for t in row] for row in entries])
        delta = np.logaddexp.reduce(sampled, axis=1) - np.log(2) - truth
        for row in entries:
            for v, plain, d in row:
                key = Engine(CT, 9).encode(plain, [AZ.index(x) for x in d])
                assert reencrypt(CT, key, 9, given) == 2
        answer.append({"gaps": holes, "valid": count, "absolute_log_error": np.abs(delta).tolist()})
        assert np.max(np.abs(delta)) < 0.06
    return answer


def main():
    data = read_gz("samples.json.gz")
    result = check_rows(data)
    print(result, flush=True)
    pt = data["cases"][0]["samples"]["base"]["uniform"][0][1]["pt"]
    result["enumerated"] = small(pt)
    print("最大誤差", max(max(r["absolute_log_error"]) for r in result["enumerated"]))
    write_json("verification.json", result)


if __name__ == "__main__":
    main()
