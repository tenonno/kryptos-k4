"""位相の同一性の必要条件を表の集合から求め、実物の全成立例を暗号化する。"""

import json
from collections import Counter
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
PAIRS = [(45, 93), (46, 94)]


def groups(cipher, width, pattern):
    rows = [set() for _ in range(width)]
    for i, x in PUBLIC.items():
        rows[i % width].add((x, cipher[i]))
    rows.append({(x, x) for x in AZ})
    links = [{j for j, r in enumerate(rows) if r & row} | {i} for i, row in enumerate(rows)]
    for (a, b), flag in zip(PAIRS, pattern):
        i, j = (a - 1) % width, (b - 1) % width
        if flag == "1":
            links[i].add(j)
            links[j].add(i)
    for k in range(len(links)):
        for row in links:
            if k in row:
                row.update(links[k])
    for (a, b), flag in zip(PAIRS, pattern):
        if flag == "0" and (a - 1) % width in links[(b - 1) % width]:
            return None
    tables = [set().union(*(rows[j] for j in link)) for link in links]
    for pairs in tables:
        if len({x for x, y in pairs}) != len(pairs) or len({y for x, y in pairs}) != len(pairs):
            return None
    return tables


def encode(alpha, key, pt):
    columns = [alpha[z:] + alpha[:z] for z in key]
    return "".join(columns[i % len(key)][alpha.index(x)] for i, x in enumerate(pt))


def main():
    raw = json.loads((HERE / "results.json").read_text("utf-8"))
    real = raw["real"]
    assert raw["pending"] == 0
    cases = {(c["period"], c["pattern"]): c for c in real["cases"]}
    proof = {}
    for p in range(1, 49):
        for pattern in ("00", "01", "10", "11"):
            state = groups(CT, p, pattern)
            assert bool(state) == ((p, pattern) in cases)
            if not state:
                continue
            k = cases[p, pattern]
            a, key, pt = k["input"], k["key"], k["plaintext"]
            assert sorted(a) == list(AZ) and a == k["output"]
            assert len(key) == p and all(0 <= j < len(AZ) for j in key)
            assert (k["first_phase"], k["direction"], k["operation"]) == (1, "forward", "add")
            assert check_cribs(pt) == (24, 24) and encode(a, key, pt) == CT
            assert pattern == "".join(str(int(pt[i - 1] == pt[j - 1])) for i, j in PAIRS)
            forced = {}
            for i in (45, 46, 93, 94):
                inverse = {y: x for x, y in state[(i - 1) % p]}
                if CT[i - 1] in inverse:
                    forced[i] = inverse[CT[i - 1]]
                    assert pt[i - 1] == forced[i]
            if forced:
                proof[p, pattern] = forced
    assert all(
        len({k["plaintext"][i - 1] for k in cases.values() if k["pattern"] == "11"}) > 1
        for i in (45, 46, 93, 94)
    )
    print("certified examples", len(cases), "forced by rows", proof)
    rng = Random(raw["seed"])
    book = (HERE.parent / "sculpture_text_rk/streams/k123_pt_carved.alpha").read_text().strip()
    for j, trial in enumerate(raw["truth"]):
        width = trial["period"]
        start = rng.randrange(len(book) - len(CT) + 1)
        pt = "".join(PUBLIC.get(i, x) for i, x in enumerate(book[start : start + len(CT)]))
        a = "".join(rng.sample(AZ, len(AZ)))
        key = rng.choices(range(len(AZ)), k=width)
        ct = encode(a, key, pt)
        pattern = "".join(str(int(key[(x - 1) % width] == key[(y - 1) % width])) for x, y in PAIRS)
        assert (start + 1, pattern) == (trial["start"], trial["pattern"])
        for rec in raw["controls"][j * 3 : j * 3 + 3]:
            sample = list(ct)
            if rec["kind"] != "positive":
                positions = [i for i in range(len(ct)) if i not in PUBLIC or rec["kind"] == "all"]
                for i, u in zip(positions, rng.sample(positions, len(positions))):
                    sample[i] = ct[u]
            else:
                assert rec["data"]["status"][str(width)][pattern] == "feasible"
            assert "".join(sample) == rec["cipher"] and Counter(sample) == Counter(ct)
    for text, result in [(CT, real)] + [(r["cipher"], r["data"]) for r in raw["controls"]]:
        for p, line in result["status"].items():
            for mask, label in line.items():
                assert (groups(text, int(p), mask) is None) == (label == "collision")
    print("controls and necessary tests", len(raw["controls"]), 48 * 4 * (len(raw["controls"]) + 1))


if __name__ == "__main__":
    main()
