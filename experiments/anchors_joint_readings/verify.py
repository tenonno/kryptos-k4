"""H226　空白の全配置、分割数、列ごとの対応の重みと97字の再暗号化を検算。"""

import gzip
import json
from functools import cache
from math import comb
from pathlib import Path

from experiments.anchors_blind_pair.marginal import PINS, PUBLIC
from experiments.anchors_our_plan.language import AZ, START, S, np, train
from experiments.anchors_progression_range.verify import unpack
from experiments.anchors_words.run import read_books

HERE = Path(__file__).resolve().parent


def gaps(length=10, model=None):
    m = train(read_books(), False)[0] if model is None else model
    initial = m.visible("".join(PINS[i] for i in range(START, 34)))
    vec = np.zeros(m.n)
    for h, v in initial.items():
        vec[h] = v
    for i in range(34, 42):
        vec = m.advance(vec, PINS.get(i))
    denominator = vec.sum()
    branches = (np.arange(1 << length)[:, None] & (1 << np.arange(length))) != 0

    @cache
    def evaluate(s):
        assert len(s) == length
        weights = np.zeros(len(branches))
        for h, v in initial.items():
            states = np.full(len(weights), h)
            each = np.full(len(weights), v)
            for pos, x in enumerate(s):
                b = branches[:, pos]
                each[b] *= m.p[states[b], S]
                states[b] = m.next[states[b], S]
                each *= m.p[states, AZ.index(x)]
                states = m.next[states, AZ.index(x)]
            weights += each
        i = int(np.argmax(weights))
        sequence = "".join((" " if b else "") + x for b, x in zip(branches[i], s, strict=True))
        return float(weights.sum() / denominator), sequence, float(weights[i] / weights.sum())

    return evaluate


def factors(ct, pins, name):
    q = [(i + 1 + AZ.index(x)) % 2 for i, x in enumerate(ct)]
    pools = [{x for i, x in pins.items() if q[i] == b} for b in (0, 1)]
    assert pools[0].isdisjoint(pools[1])
    value = comb(26 - sum(map(len, pools)), 13 - len(pools[0])) / 1716
    if name == "parity":
        return value
    for j in range(9):
        known = [i for i in PUBLIC if i % 9 == j]
        observed = [i for i in pins if i % 9 == j]
        counts = []
        for d in range(1, 26, 2):
            if name == "small" and 3 < d < 23:
                continue

            def valid(indices, step=d):
                points = {(pins[i], (AZ.index(ct[i]) - step * (i // 9)) % 26) for i in indices}
                return len(points) == len(dict(points)) == len({z for _, z in points})

            if valid(known):
                counts.append(int(valid(observed)))
        value *= sum(counts) / len(counts)
        for b in (0, 1):
            old = {pins[i] for i in known if q[i] == b}
            all_letters = {pins[i] for i in observed if q[i] == b}
            for k in range(len(old), len(all_letters)):
                value /= 13 - k
    return value


def parity_key(w, ct, pins):
    pt = w["pt"]
    assert all(pt[i] == x for i, x in pins.items())
    groups = ["".join(x for x in AZ if x not in w["odd"]), w["odd"]]
    assert list(map(len, groups)) == [13, 13]
    built = []
    for i, (shift, x) in enumerate(zip(w["rotation"], pt, strict=True)):
        b = int(x in groups[1])
        output = AZ[((b + i + 1) % 2) :: 2]
        table = dict(zip(groups[b], output[shift:] + output[:shift], strict=True))
        built.append(table[x])
    assert "".join(built) == ct


def main():
    d = json.loads((HERE / "results.json").read_text())
    assert (d["alphabet"], d["initial_row"], d["direction"], d["width"], d["first_position"]) == (
        AZ,
        0,
        "forward",
        9,
        1,
    )
    keys = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    used = set()
    language = gaps()
    errors = []
    separate = {}
    for trial in d["trials"]:
        ct = trial["cipher"]
        for name, row in trial["scores"].items():
            for text, prob in row["leaders"].items():
                known = PINS | dict(enumerate(text, 34))
                ref = row["keys"][text]
                assert ref is not None and ref not in used
                used.add(ref)
                if name == "parity":
                    parity_key(keys[ref], ct, known)
                else:
                    shifts, q, pairs, _ = unpack(
                        keys[ref], {}, ct, 9, {i + 1: x for i, x in known.items()}, False
                    )
                    assert all(y % 2 and (name == "all" or min(y, 26 - y) <= 3) for y in shifts)
                    assert q and not pairs
                p, phrase, rank = language(text)
                errors.append(abs(p * factors(ct, known, name) / (prob * row["mass"]) - 1))
                if trial["origin"] == "actual":
                    separate[text] = {"phrase": phrase, "share": rank}
    assert used == set(range(len(keys)))
    print(len(used), max(errors), len(separate))
    assert max(errors) < 1e-9
    (HERE / "spacing.json").write_text(json.dumps(separate, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
