"""H177 別実装。保存した平文での再暗号化と必要条件による不成立の検算。"""

import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FIRST, HELD = [{a + j: x for j, x in enumerate(w)} for a, w in sorted(CRIBS.items())]
POSITIONS = (36, 42, 44, 45, 46, 78, 93, 94)
COLUMNS = (45, 46, 93, 94)
ALL = ["".join(w) for w in product(AZ, repeat=2)]
FREE = [x for x in AZ if x not in PUBLIC.values()]
TOTALS = Counter()


def encrypt(ct, case, p, parity, training=False, names=None):
    change = str.maketrans(names or {})
    a = case["plain_table"].translate(change)
    b = case["cipher_table"]
    pt = case["plaintext"].translate(change)
    key = case["key"]
    assert case["direction"] == "forward" and case["first_phase"] == 1
    assert "".join(sorted(a)) == "".join(sorted(b)) == AZ
    assert len(pt) == len(ct) == len(CT) and len(key) == p and set(key) <= set(range(26))
    if training:
        assert all(pt[i] == x for i, x in FIRST.items())
    else:
        assert check_cribs(pt) == (24, 24)
    shifts = [dict(zip(a, b[k:] + b[:k])) for k in key]
    assert "".join(shifts[j % p][x] for j, x in enumerate(pt)) == ct
    if parity:
        groups = [
            {x for i, (x, y) in enumerate(zip(pt, ct), 1) if (i + AZ.index(y)) % 2 == t} for t in (0, 1)
        ]
        assert groups[0].isdisjoint(groups[1]) and max(map(len, groups)) <= 13
    TOTALS["expanded" if names is not None else "saved"] += 1
    return pt


def get_names(word):
    """公開語にない英字への改名を、未使用の英字も含めた全単射に補う。"""
    used = list(dict.fromkeys(x for x in word if x in FREE))
    perm = dict(zip(FREE, used + [x for x in FREE if x not in used]))
    return word.translate(str.maketrans({x: y for y, x in perm.items()})), perm


def rows(ct, known, p, parity):
    forced = defaultdict(set)
    for i, x in known.items():
        forced[x, ct[i]].add(i % p)
    parts = [{k} for k in range(p)]
    for phases in forced.values():
        joined = set().union(*(s for s in parts if s & phases))
        parts = [s for s in parts if s.isdisjoint(phases)] + [joined]
    mapping = {}
    for s in parts:
        pairs = {(ct[i], x) for i, x in known.items() if i % p in s}
        if len({x for _, x in pairs}) != len(pairs) or len(dict(pairs)) != len(pairs):
            return None
        if parity:
            # 同じ刻字を同じ鍵で読めば、位置の偶奇も一致する。
            cells = [{ct[i] for i in range(t, len(ct), 2) if i % p in s} for t in (0, 1)]
            if cells[0] & cells[1]:
                return None
        for k in s:
            mapping[k] = dict(pairs)
    if parity:
        classes = [{x for i, x in known.items() if (i + 1 + AZ.index(ct[i])) % 2 == t} for t in (0, 1)]
        if classes[0] & classes[1] or any(len(c) > 13 for c in classes):
            return None
    return mapping


def implied(ct, known, p, m):
    """同位相どうしを引いて鍵を消し、差が行空間にある文字の組を求める。"""
    eqs = []
    for i, j in combinations(known, 2):
        if (i - j) % p:
            continue
        row = [0] * 52
        row[AZ.index(known[i])] += 1
        row[AZ.index(known[j])] -= 1
        row[26 + AZ.index(ct[i])] -= 1
        row[26 + AZ.index(ct[j])] += 1
        eqs.append([v % m for v in row])
    pivots = []
    for col in reversed(range(52)):
        t = next((k for k in range(len(pivots), len(eqs)) if eqs[k][col]), None)
        if t is None:
            continue
        r = len(pivots)
        eqs[r], eqs[t] = eqs[t], eqs[r]
        inv = pow(eqs[r][col], -1, m)
        eqs[r] = [(x * inv) % m for x in eqs[r]]
        for j, row in enumerate(eqs):
            if j != r and row[col]:
                eqs[j] = [(x - row[col] * y) % m for x, y in zip(row, eqs[r])]
        pivots.append(col)
    vectors = [[int(i == j) for j in range(52)] for i in range(52)]
    for j, r in enumerate(pivots):
        vectors[r] = [(x - y) % m for x, y in zip(vectors[r], eqs[j])]
    return {
        (i, j) for i, j in combinations(range(52), 2) if i // 26 == j // 26 and vectors[i] == vectors[j]
    }


def reject(ct, known, p, parity):
    if rows(ct, known, p, parity) is None:
        return
    collision = implied(ct, known, p, 2) & implied(ct, known, p, 13)
    assert collision, (ct, known, p, parity)
    TOTALS["algebra"] += 1


def verify(ct, p, parity, r, saved):
    for key, case in saved.items():
        pt = encrypt(ct, case, p, parity, key == "first")
        if "_" in key:
            label, word = key.split("_")
            if label == "both":
                assert pt[44:46] == pt[92:94] == word
            elif label.startswith("cmp"):
                assert pt[44 + int(label[-1])] + pt[92 + int(label[-1])] == word
            else:
                assert pt[int(label) - 1] == word
    if r["training"] == "yes":
        assert "first" in saved
        phases = rows(ct, FIRST, p, parity)
        pred = {str(i + 1): phases[i % p][ct[i]] for i in HELD if ct[i] in phases[i % p]}
        assert pred == r["direct"] and r["hits"] == sum(HELD[int(i) - 1] == x for i, x in pred.items())
    else:
        assert r["training"] in ("latin", "linear")
        reject(ct, FIRST, p, parity)
    if r["public"] != "yes":
        assert r["public"] in ("latin", "linear")
        reject(ct, PUBLIC, p, parity)
        return
    assert "public" in saved
    for j in POSITIONS:
        ok, missing = r["domains"][str(j)], r["pending"].get(str(j), "")
        assert not set(ok) & set(missing)
        for x in AZ:
            if x in ok:
                rep, perm = get_names(x)
                assert encrypt(ct, saved[f"{j}_{rep}"], p, parity, names=perm)[j - 1] == x
            elif x not in missing:
                reject(ct, PUBLIC | {j - 1: x}, p, parity)
    assert not set(r["same"]) & set(r["same_pending"])
    for word in ALL:
        if word in r["same"]:
            rep, perm = get_names(word)
            pt = encrypt(ct, saved["both_" + rep], p, parity, names=perm)
            assert pt[44:46] == pt[92:94] == word
        elif word not in r["same_pending"]:
            reject(ct, PUBLIC | dict(zip((44, 45, 92, 93), word * 2)), p, parity)
    for i, j in ((44, 92), (45, 93)):
        for name, same in (("equal", True), ("different", False)):
            actual = r["equality"][str(i + 1)][name]
            if actual == "yes":
                assert any(
                    (v["plaintext"][i] == v["plaintext"][j]) == same
                    for k, v in saved.items()
                    if k != "first"
                )
            else:
                assert actual in ("latin", "linear")
                if i % p == j % p and (ct[i] == ct[j]) != same:
                    continue
                for x, y in ALL:
                    if (x == y) == same:
                        reject(ct, PUBLIC | {i: x, j: y}, p, parity)


def supplement(ct, p, parity, r, addon):
    reserved = {str(i + 1) for i in HELD} if r["training"] == "yes" else set()
    assert set(addon["holdout"]) == reserved - set(r["direct"])
    spare = [x for x in AZ if x not in FIRST.values()]
    for pos, records in addon["holdout"].items():
        i = int(pos) - 1
        letters = set()
        for case in records:
            pt = encrypt(ct, case, p, parity, True)
            letters.add(pt[i])
            if pt[i] == spare[0]:
                mapping = {spare[0]: spare[1], spare[1]: spare[0]}
                other = encrypt(ct, case, p, parity, True, mapping)
                letters.add(other[i])
        assert len(letters) >= 2
        TOTALS["not_unique"] += 1
    todo = [{j: x} for j, opts in r.get("pending", {}).items() for x in opts]
    todo += [dict(zip(map(str, COLUMNS), word * 2)) for word in r.get("same_pending", [])]
    assert [item["fixed"] for item in addon["followup"]] == todo
    for item in addon["followup"]:
        assert item["status"] in ("OPTIMAL", "FEASIBLE")
        pt = encrypt(ct, item["case"], p, parity)
        assert all(pt[int(i) - 1] == x for i, x in item["fixed"].items())
        TOTALS["resolved"] += 1


def main():
    data, examples = (
        json.loads((HERE / n).read_text(encoding="utf8")) for n in ("results.json", "examples.json")
    )
    assert data["real"]["cipher"] == CT and len(data) == 8
    extra = json.loads((HERE / "supplement.json").read_text(encoding="utf8"))
    for name, sample in data.items():
        ct = sample["cipher"]
        if name.startswith("shuffle_"):
            original = data[name[8:]]["cipher"]
            assert sorted(ct) == sorted(original) and all(ct[i] == original[i] for i in PUBLIC)
        if sample["planted"]:
            p = len(sample["planted"]["key"])
            pt = encrypt(ct, sample["planted"], p, p % 2 == 0)
            for label in ["basic", "parity"] if p % 2 == 0 else ["basic"]:
                r = sample["modes"][f"{p}_{label}"]
                assert all(pt[j - 1] in r["domains"][str(j)] for j in POSITIONS)
                assert all(
                    r["equality"][str(i + 1)]["equal" if pt[i] == pt[i + 48] else "different"] == "yes"
                    for i in (44, 45)
                )
                assert all(HELD[int(j) - 1] == x for j, x in r["direct"].items())
        assert len(sample["modes"]) == 6
        for p, tag in product((8, 13, 16), ("basic", "parity")):
            label = f"{p}_{tag}"
            r = sample["modes"][label]
            verify(ct, p, tag == "parity", r, examples[name][label])
            supplement(ct, p, tag == "parity", r, extra[name][label])
            TOTALS["pending"] += sum(map(len, r.get("pending", {}).values())) + len(
                r.get("same_pending", [])
            )
        print(name, "ok", dict(TOTALS), flush=True)


if __name__ == "__main__":
    main()
