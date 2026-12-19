"""最少枚数の場合の対象平文対と78字目。公開語に現れない文字を改名して集計する。"""

import json
from itertools import product
from random import Random

from experiments.anchors_progression_range.columns import Grid, Mode
from k4.data import CRIB_CHARS as PUBLIC

from .algebra import AZ, PAIRS, SEED, Problem
from .run import HERE, SCOPES, SINGLE, try_mask

NAMES = set(PUBLIC.values())
OTHER = "".join(x for x in AZ if x not in NAMES)


def canonical(word):
    fresh = iter(OTHER)
    mapping = {x: x for x in NAMES}
    for x in word:
        if x not in mapping:
            mapping[x] = next(fresh)
    return "".join(mapping[x] for x in word)


def study(c, record, small):
    eligible = [m for m, i in record.items() if type(i) == int]
    assert not any(i == "pending" for i in record.values())
    if not eligible:
        return None, []
    if SINGLE in eligible:
        eligible = [SINGLE]
    rng = Random(SEED)
    rng.shuffle(eligible)
    grid = Grid(c, 9)
    mode = Mode(True, True, 3 if small else 13)
    witnesses = []
    proofs = {}

    def find(fixed, eq=None):
        given = PUBLIC | fixed
        if grid.state(mode, given, eq, None) is None:
            return "column"
        p = Problem(c, given, [eq] if eq else ())
        pending = False
        for mask in eligible:
            status, m = try_mask(p, mask, small, rng)
            if m is not None:
                witnesses.append(m)
                return len(witnesses) - 1
            pending |= status == "pending"
        return "pending" if pending else "excluded"

    for word in map("".join, product(AZ, repeat=2)):
        key = canonical(word)
        if key not in proofs:
            proofs[key] = find(dict(zip(PAIRS, key * 2, strict=True)))
    letters = {x: find({77: x}) for x in sorted(NAMES | {OTHER[0]})}
    equal = find({}, (45, 77))
    different = next((k for k, m in enumerate(witnesses) if m["pt"][45] != m["pt"][77]), "pending")
    actual = [
        word for word in map("".join, product(AZ, repeat=2)) if type(proofs[canonical(word)]) == int
    ]
    options = "".join(x for x in AZ if type(letters[canonical(x)]) == int)
    pending = [
        k
        for k, v in (proofs | letters | {"equal": equal, "different": different}).items()
        if v == "pending"
    ]
    print(
        "small" if small else "all",
        len(eligible),
        len(actual),
        options,
        "pending",
        pending,
        "equal",
        equal,
        "different",
        different,
        flush=True,
    )
    return {
        "tables": 1 if eligible == [SINGLE] else 2,
        "pairs": actual,
        "at78": options,
        "pending": pending,
        "pair_index": proofs,
        "index78": letters,
        "equal": equal,
        "different": different,
    }, witnesses


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["cases"]
    results = {}
    samples = {}
    for name, case in data.items():
        print(name, flush=True)
        results[name] = {}
        samples[name] = {}
        for scope, small in SCOPES.items():
            results[name][scope], samples[name][scope] = study(
                case["cipher"], case["tables"][scope]["any"], small
            )
    for stem, payload in [("domains", results), ("witnesses", samples)]:
        (HERE / (stem + ".json")).write_text(
            json.dumps(payload, indent=2 if stem == "domains" else None) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
