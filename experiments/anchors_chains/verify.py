"""実物の12字列を単語の開始位置ごとに集合で計算し直す。"""

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from experiments.anchors_words.run import data, read_books
from experiments.position36_parity.verify import Q, compatible, parameters
from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def upper(latin):
    freq, test = data()
    links = defaultdict(set)
    for num, book in read_books().items():
        if num not in test:
            for x, y in pairwise(book):
                if x in freq and y in freq:
                    links[x].add(y)
    # 直接衝突だけでも必要な条件を使い、語の連鎖を別に構成。
    bits = {x: Q[i] for i, x in PUBLIC.items()}
    fixed = dict(enumerate("ST", 42))
    par = parameters("p16+first" if latin else "first")
    if latin:
        fixed.update({35: "I", 41: "N"})
        assert all([x for x in AZ if compatible(par, PUBLIC | {i: x})] == [a] for i, a in fixed.items())
    else:
        rows = {}
        for i in range(34, 46):
            local = [(a, x) for a, x in PUBLIC.items() if (a - i) % 9 == 0]
            masks = []
            for d in range(1, 26, 2):
                known = {(AZ.index(CT[a]) - d * (a // 9)) % 26: x for a, x in local}
                if len(known) == len(set(known.values())) == len({x for a, x in local}) and all(
                    known[(AZ.index(CT[a]) - d * (a // 9)) % 26] == x for a, x in local
                ):
                    y = (AZ.index(CT[i]) - d * (i // 9)) % 26
                    masks.append({known[y]} if y in known else set(AZ) - set(known.values()))
            rows[i] = set.union(*masks)
        assert {i: next(iter(rows[i])) for i in (35, 39, 40, 41) if len(rows[i]) == 1} == {
            35: "O",
            39: "L",
            40: "A",
            41: "N",
        }
        assert "O" not in rows[44]
        fixed.update({i: next(iter(xs)) for i, xs in rows.items() if len(xs) == 1})
    rooms = [
        {x for x in AZ if bits.get(x, Q[i]) == Q[i] and fixed.get(i, x) == x} for i in range(34, 46)
    ]
    states = [defaultdict(set) for _ in rooms]
    states[0][None].add("")
    possible = set()
    for k, current in enumerate(states):
        valid = {w for w in freq if all(x in rooms[k + j] for j, x in enumerate(w[: 12 - k]))}
        for prev, texts in current.items():
            for word in valid & links[prev] if prev else valid:
                for s in texts:
                    t = (s + word)[:12]
                    merged = PUBLIC | dict(enumerate(t, 34))
                    if any(
                        Q[i] != Q[j] and a == b for i, a in merged.items() for j, b in merged.items()
                    ):
                        continue
                    if len(t) == 12:
                        if compatible(par, merged) and (
                            latin or all(x in rows[i] for i, x in enumerate(t, 34))
                        ):
                            possible.add(t)
                    else:
                        states[len(t)][word].add(t)
    return possible


def main():
    meta = json.loads((HERE / "results.json").read_text())
    proofs = json.loads((HERE / "examples.json").read_text())
    assert meta["trials"][0]["cipher"] == CT
    for mode in ("nine", "latin"):
        full = upper(mode == "latin")
        found = set(meta["trials"][0]["conditions"][mode]["accepted"])
        print(mode, len(full), len(found), sorted(full - found)[:12], sorted(found - full)[:12])
        assert full == found
    count = 0
    for k, entry in enumerate(meta["trials"]):
        for name, case in entry["conditions"].items():
            bank = proofs.get(f"{k}_{name}", {})
            assert sorted(bank) == case["pairs"]
            if k == 0:
                assert sorted(bank) == sorted({t[-2:] for t in case["accepted"]})
            for pair, proof in bank.items():
                verify(entry["cipher"], name, proof)
                if k == 0:
                    assert proof["plaintext"][34:46] in case["accepted"]
                assert proof["plaintext"][44:46] == pair
                count += 1
    print("examples", count)


if __name__ == "__main__":
    main()
