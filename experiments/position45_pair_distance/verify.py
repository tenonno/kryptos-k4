"""手で追える異字の条件から下界を作り、実物の共通対すべてで上界と照合。"""

import json
from collections import Counter
from itertools import product
from pathlib import Path

from experiments.position45_distance.verify import bound, compare
from experiments.position45_free_order.verify import get_names
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def rename(proof, pair):
    _, change = get_names(pair)
    inverse = str.maketrans({y: x for x, y in change.items()})
    trans = str.maketrans(change)
    indices = [AZ.index(x) for x in AZ.translate(inverse)]
    result = {}
    for section, flag, table, code in [
        ("nine", "zero_group", "tables", "encrypt_in_lexical_order"),
        ("latin", "odd", "rows", "words"),
    ]:
        rec = proof[section]
        inst = rec.copy()
        for k in ("plaintext", flag):
            inst[k] = rec[k].translate(trans)
        inst[table] = ["".join(t[i] for i in indices) for t in rec[table]]
        inst[code] = {}
        for n in (1, 2):
            row = rec[code][str(n)]
            order = indices if n == 1 else [26 * j + k for j, k in product(indices, repeat=2)]
            inst[code][str(n)] = "".join(row[i * n : i * n + n] for i in order)
        result[section] = inst
    return result


def col(i, d):
    return (AZ.index(CT[i - 1]) - ((i - 1) // 9) * d) % 26


def lower(pair, small):
    x, y = pair
    conditions = [{36}]
    if small:
        conditions.append({2, 20})
    assert bound(small, False) == len(conditions)
    if x == "H":
        assert PUBLIC[29] == x
        assert [d for d in range(1, 26, 2) if col(30, d) == col(93, d)] == [21]
        assert col(3, 21) == col(75, 21)
        assert CT[50:52] == CT[80:82] and CT[32:34] == CT[42:44]
        assert CT[2] != CT[74] and not small
        conditions.append({3, 75})
    if x == "R":
        assert PUBLIC[65] == PUBLIC[27] == x
        assert [d for d in range(1, 26, 2) if col(66, d) == col(93, d)] == [5]
        assert col(12, 5) == col(66, 5)
        assert CT[11] != CT[27] and not small
        conditions.append({12})
    if y == "N":
        assert bound(small, True) == 2 + int(small)
        conditions.append({78})
    if y == "T":
        assert CT[12] != CT[28] and PUBLIC[28] == y
        assert CT[59] != CT[43] and CT[32:34] == CT[42:44] and PUBLIC[33] == y
        assert col(13, 1) == col(94, 1) and col(60, 1) == col(78, 1)
        for first, last in [(22, 31), (24, 33)]:
            assert PUBLIC[first - 1] == PUBLIC[last - 1]
            assert [d for d in range(26) if col(first, d) == col(last, d)] == [1]
        conditions.extend([{13}, {60, 78}])
    assert len(set.union(*conditions)) == sum(map(len, conditions))
    return conditions


def main():
    data = json.loads((HERE / "results.json").read_text("utf8"))
    library = json.loads((HERE / "examples.json").read_text("utf8"))
    allowed = json.loads((HERE.parent / "position45_joint/results.json").read_text("utf8"))["real"]
    inputs = json.loads((HERE.parent / "position45_distance/results.json").read_text("utf8"))
    for key, report in data.items():
        j, m = key.split("_")
        ct = report["cipher"]
        assert ct == inputs[int(j)]["cipher"]
        ok, stats = set(), Counter()
        for word, rec in report["results"].items():
            assert rec["status"] == "exact"
            for pair in rec["group"]:
                assert pair not in ok and get_names(pair)[0] == word
                ok.add(pair)
                proof = rename(library[key][word], pair)
                diff = compare(ct, proof, m)
                assert diff == rec["diff"] and len(diff) == rec["lower"] == rec["upper"]
                for item in proof.values():
                    pt = item["plaintext"]
                    assert pt[44:46] == pt[92:94] == pair
                stats[str(len(diff))] += 1
                if not int(j):
                    obligations = lower(pair, m == "small")
                    assert len(diff) == len(obligations) and all(
                        s.intersection(diff) for s in obligations
                    )
        if not int(j):
            assert ok == set(allowed[m]["pairs"]) & set(allowed["latin"]["pairs"])
        if inputs[int(j)]["truth"] and m == "nine":
            assert "IN" in ok
        assert stats == report["counts"]
        print(key, len(ok), dict(stats))


if __name__ == "__main__":
    main()
