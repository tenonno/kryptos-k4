"""H237 有理数で元の配置・全同点を照合し、合成の鍵を逆順の式で検査。"""

import json
from collections import defaultdict
from fractions import Fraction as Fr
from functools import cache
from math import factorial, prod

from experiments.width_permutations.run import AZ, CODE, FRONT, HERE, REGIONS, B, F, P
from k4.data import check_cribs

MODES = [(a, k) for a in (1, 3, 5, 7, 9, 11) for k in range(1, 8)]


@cache
def rates(w, obs):
    scores = {}
    for d in range(w % 2, 26, 2):
        cells = {}
        fraction = Fr(1)
        for r, x, y in obs:
            z = (y - r * d) % 26
            if x in cells:
                if cells[x] != z:
                    fraction = 0
                    break
                fraction *= 13
            elif z in cells.values():
                fraction = 0
                break
            else:
                fraction *= Fr(13, 13 - sum((e - z) % 2 == 0 for e in cells.values()))
                cells[x] = z
        scores[d] = fraction
    rows = []
    for a, k in MODES:
        keep = {a * d % 26 for d in range(-13, 14) if (w - d) % 2 == 0 and abs(d) < 2 * k}
        rows.append(sum((scores[y] for y in keep), Fr()) / len(keep))
    return rows


def direct(code, places):
    pins = B | {i: P[i] for i in places}
    weights = []
    for w in range(1, 49):
        columns = defaultdict(list)
        for i, x in sorted(pins.items()):
            columns[i % w].append((i // w, x, code[i]))
        row = [Fr(1)] * 42
        for records in columns.values():
            if len(records) > 1:
                vec = rates(w, tuple(records))
                row = [x * y for x, y in zip(row, vec, strict=True)]
                if not any(row):
                    break
        weights.append((sum(row) / 42, sum(row[:7]) / 7, row[1]))
    return [sum(a) for a in zip(*weights, strict=True)], weights[8]


def main():
    result = json.loads((HERE / "results.json").read_text())
    plant = result["plant"]
    assert check_cribs(plant["plain"]) == (len(P), len(P))
    ct = []
    for i, x in enumerate(plant["plain"]):
        d = plant["shifts"][i % 9]
        wheel = AZ
        for _ in range(i // 9):
            wheel = wheel[d:] + wheel[:d]
        ct.append(AZ.index(wheel[AZ.index(plant["rows"][i % 9][AZ.index(x)])]))
    assert ct == plant["code"]
    errors = []
    checks = 0
    for label, code in [("actual", CODE), ("synthetic", ct)]:
        base, _ = direct(code, [])
        item = result[label]
        for key, positions in REGIONS.items():
            total, nine = direct(code, positions)
            for k in range(3):
                errors.append(abs(float(total[k] / base[k]) - item["parts"][key]["ratio"][k]))
                errors.append(abs(float(nine[k] / total[k]) - item["parts"][key]["weight9"][k]))
        count = prod(factorial(sum(code[i] % 2 == q for i in FRONT)) for q in (0, 1))
        count //= prod(factorial(sum(code[i] == y for i in FRONT)) for y in range(26))
        assert count == item["scores"]["all"]["size"]
        target, _ = direct(code, FRONT)
        seen = {}
        for k, sets in enumerate(item["ties"]):
            for letters in sets:
                seq = code.copy()
                for i, x in zip(FRONT, letters, strict=True):
                    seq[i] = x
                key = tuple(letters)
                if key not in seen:
                    seen[key] = direct(seq, F)[0]
                assert seen[key][k] == target[k]
                checks += 1
    assert max(errors) < 1e-11
    row = {"enciphered": len(ct), "exact_ties": checks, "metrics": len(errors), "error": max(errors)}
    (HERE / "verification.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf8")
    print(row)


if __name__ == "__main__":
    main()
