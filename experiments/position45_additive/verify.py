"""全候補の改名を逆算し、別の実装で二通りの再暗号化を行う。"""

import functools
import json
import operator
from itertools import product
from pathlib import Path

from experiments.position45_free_order.verify import HELD, encrypt, get_names
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def load(folder, filename="results"):
    return json.loads((HERE.parent / f"position45_{folder}/{filename}.json").read_text("utf8"))


def check(ct, example, rename=None, early=False):
    plain = encrypt(ct, example, 16, True, early, rename)
    translation = str.maketrans(rename or {})
    assert example["first_pair"] == 1
    table = {}
    for length in (1, 2):
        inputs = ["".join(x) for x in product(AZ, repeat=length)]
        outputs = example["words"][str(length)]
        values = [outputs[i : i + length] for i in range(0, len(outputs), length)]
        assert sorted(values) == inputs
        table.update(zip([s.translate(translation) for s in inputs], values))
    assert "".join(table[plain[i : i + 2]] for i in range(0, len(ct), 2)) == ct
    return plain


def main():
    library = load("additive", "examples")
    results = load("additive")
    trials = load("passages")["trials"]
    assert results["0"]["cipher"] == CT
    assert results["0"]["results"]["yes"] == load("joint")["real"]["latin"]["pairs"]
    assert results["0"]["direct"] == {"66": HELD[65]}
    assert CT[32:34] == CT[42:44] and CT[27] == CT[65]
    assert (65 - 33) % 16 == (43 - 27) % 16 == 0
    for tag, summary in results.items():
        keys = library[tag]
        ct = summary["cipher"]
        assert trials[int(tag)]["ct"] == ct
        assert not summary["results"].get("pending")
        assert sorted(functools.reduce(operator.iadd, summary["results"].values(), [])) == [
            x + y for x in AZ for y in AZ
        ]
        train = check(ct, keys["training"], early=True)
        assert all(train[int(pos) - 1] == x for pos, x in summary["direct"].items())
        for word in summary["results"]["yes"]:
            name, perm = get_names(word)
            actual = check(ct, keys[name], perm)
            assert actual[44:46] == actual[92:94] == word
        for label, status in summary["extra"].items():
            if status == "yes":
                actual = check(ct, keys[label])
                if label.startswith("IN_"):
                    assert actual[44:46] == "IN"
                    assert (actual[12] == "N") == (label == "IN_repeat")
                else:
                    edge = (len(label) - 11) // 2
                    assert actual[37 - edge : 48 + edge] == label
        print(tag, len(summary["results"]["yes"]), summary["hits"])


if __name__ == "__main__":
    main()
