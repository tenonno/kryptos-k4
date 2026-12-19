"""未公開の文字名の入替えを展開し、全組の全97字を二つの鍵で検算。"""

import functools
import json
import operator
from itertools import product
from pathlib import Path

from experiments.position36_joint.verify import confirm
from experiments.position36_parity.verify import encrypt, parameters
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
EXTRA = "".join(x for x in AZ if x not in PUBLIC.values())
OTHER_PAIRS = {
    PUBLIC[i] + PUBLIC[i + 1]: CT[i : i + 2]
    for i in range(0, len(CT), 2)
    if i in PUBLIC and i + 1 in PUBLIC
}


def data(folder, filename="results"):
    return json.loads((HERE.parent / folder / f"{filename}.json").read_text("utf-8"))


def expand(mode, lib, pair):
    new = "".join(dict.fromkeys([x for x in pair if x in EXTRA] + list(EXTRA)))
    prev = str.maketrans(new, EXTRA)
    after = str.maketrans(EXTRA, new)
    original = lib[pair.translate(prev)]
    case = original.copy()
    case["plaintext"] = original["plaintext"].translate(after)
    abc = AZ.translate(prev)
    order = [AZ.index(x) for x in abc]
    flag, matrix, words = (
        ("odd", "rows", "words")
        if mode == "latin"
        else ("zero_group", "tables", "encrypt_in_lexical_order")
    )
    case[flag] = original[flag].translate(after)
    case[matrix] = ["".join(row[i] for i in order) for row in original[matrix]]
    case[words] = {}
    for k, row in original[words].items():
        width = int(k)
        out = []
        for indices in product(order, repeat=width):
            pos = indices[0] if width == 1 else len(AZ) * indices[0] + indices[1]
            out.append(row[pos * width : (pos + 1) * width])
        case[words][k] = "".join(out)
    return case


def main():
    results = data("position45_joint")
    library = data("position45_joint", "examples")
    old9 = data("position45_columns")["real"]
    old16 = data("position45_latin")["real"]["p16_parity"]
    assert old16["same"] == [True, True]
    bounds = {
        name: set(functools.reduce(operator.iadd, old9[k]["groups"].values(), []))
        for name, k in [("small", "3"), ("nine", "13")]
    }
    bounds["latin"] = set(old16["left"]["pairs"])
    assert CT[44:46] == CT[92:94]
    for mode, rec in results["real"].items():
        assert not rec["pending"]
        forbidden = {pt for pt, ct in OTHER_PAIRS.items() if ct != CT[44:46]}
        assert sorted(bounds[mode] - forbidden) == rec["pairs"]
        for pair in rec["pairs"]:
            case = expand(mode, library[mode], pair)
            text = case["plaintext"]
            assert text[44:46] == text[92:94] == pair
            if mode == "latin":
                encrypt(parameters("p16+first"), case)
                assert text[77] == text[45]
            else:
                confirm(case, 3 if mode == "small" else 13)
                assert text[12] == text[93]
        print(mode, len(rec["pairs"]), "excluded", sorted(bounds[mode] & forbidden))
    nine = set(results["real"]["nine"]["pairs"])
    lat = set(results["real"]["latin"]["pairs"])
    assert results["comparison"] == {
        "both": sorted(nine & lat),
        "only_nine": sorted(nine - lat),
        "only_latin": sorted(lat - nine),
    }
    for sample in results["controls"]:
        assert not any(r["pending"] for r in sample["results"].values())
        if sample["target"]:
            assert sample["results"][sample["origin"]]["accepts"]
            source = sample["source"]
        else:
            if sample["origin"] == "actual_shuffle":
                source = CT
            assert sorted(source) == sorted(sample["source"])
            assert all(source[i] == sample["source"][i] for i in [*PUBLIC, 44, 45, 92, 93])
    print("controls", len(results["controls"]))


if __name__ == "__main__":
    main()
