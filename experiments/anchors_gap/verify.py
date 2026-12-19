"""H198　任意の1境界で左右に分けて、通常の語対を独立に列挙。"""

import json
from itertools import product
from pathlib import Path

from experiments.anchors_chains.run import lexicon
from experiments.anchors_progression_range.columns import Grid, Mode
from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def segments(start, end, allowed, links):
    output = set()
    stack = [(start, None, "")]
    while stack:
        i, last, text = stack.pop()
        choices = allowed[i] & links.get(last, set()) if last else allowed[i]
        for w in choices:
            j = i + len(w)
            if j < end:
                stack.append((j, w, text + w))
            elif j == end or end == 12:
                output.add((text + w)[: end - start])
    return output


def upper(limit, vocab, links):
    grid = Grid(CT, 9)
    mode = Mode(True, True, limit)

    def valid(pins):
        return grid.state(mode, PUBLIC | pins, None, None) is not None

    options = [{x for x in AZ if valid({i: x})} for i in range(34, 46)]
    allowed = [
        {w for w in vocab if all(x in options[i + h] for h, x in enumerate(w[: 12 - i]))}
        for i in range(12)
    ]
    all_texts = segments(0, 12, allowed, links)
    for k in range(1, 12):
        left = segments(0, k, allowed, links)
        if left:
            right = segments(k, 12, allowed, links)
            all_texts.update(a + b for a, b in product(left, right))
    return {s for s in all_texts if valid(dict(enumerate(s, 34)))}


def main():
    results = json.loads((HERE / "results.json").read_text())
    keys = json.loads((HERE / "examples.json").read_text())
    vocab, links, _, _ = lexicon()
    total = 0
    for k, t in enumerate(results["trials"]):
        for name, r in t["conditions"].items():
            bank = keys[f"{k}_{name}"]
            assert sorted(bank) == r["pairs"]
            for xy, w in bank.items():
                verify(t["cipher"], name, w)
                total += 1
                assert w["plaintext"][44:46] == w["plaintext"][92:94] == xy
            if k:
                continue
            assert not r["limited"] and not r["pending"]
            found = set(r["accepted"])
            candidates = upper(3 if name == "small" else 13, vocab, links)
            print(name, len(found), len(candidates), sorted(candidates - found)[:5])
            assert found == candidates
            for txt, (words, gap) in r["accepted"].items():
                seq = words.split()
                assert "".join(seq)[:12] == txt
                assert [i for i in range(1, len(seq)) if seq[i] not in links.get(seq[i - 1], set())] == [
                    gap
                ]
    print("examples", total)


if __name__ == "__main__":
    main()
