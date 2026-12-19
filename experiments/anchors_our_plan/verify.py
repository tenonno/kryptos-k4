"""H215　分割の組合せ数、H165の上界、全長再暗号化、左からの英文確率を照合。"""

import gc
import gzip
import json
from collections import Counter, defaultdict
from itertools import product
from math import comb

from experiments.anchors_passages.run import check
from experiments.anchors_progression_range.columns import Grid
from experiments.anchors_words.run import read_books
from experiments.position36_joint.run import pair_collision, propagate

from .columns import FORMS, SPARE, pins
from .language import (
    AZ,
    COUNT,
    CT,
    HERE,
    HOLES,
    NUM,
    PINS,
    START,
    S,
    bit,
    encode,
    joint,
    np,
    parity,
    spell,
    train,
)


def count(p):
    tags = {}
    for i, x in p.items():
        if tags.setdefault(x, bit(CT, i)) != bit(CT, i):
            return 0
    need = 13 - sum(tags.values())
    return 0 if need < 0 else comb(26 - len(tags), need)


def classes():
    keys = []
    for word in product(AZ, repeat=4):
        rename = {}
        normal = ""
        for x in word:
            if x in SPARE:
                rename.setdefault(x, SPARE[len(rename)])
            normal += rename.get(x, x)
        keys.append(encode(normal))
    classes = np.array(keys, dtype=int)
    denominator = count(PINS)
    weights = np.zeros(COUNT, dtype=float)
    for i in np.unique(classes):
        weights[i] = count(pins(spell(int(i)))) / denominator
    assert np.allclose(weights[classes], parity(CT, PINS), rtol=1e-12, atol=0)
    return classes


def controls(raw):
    trials = json.loads((HERE / "columns.json").read_text())
    for j, t in enumerate(trials):
        ct = t["cipher"]
        assert all(x == CT[i] for i, x in enumerate(ct) if i not in HOLES)
        if t["source"].endswith("shuffle"):
            assert Counter(ct) == Counter(trials[j - 1]["cipher"])
        for k, (name, form) in enumerate(FORMS.items()):
            data = t["conditions"][name]
            a = raw[j, k].reshape(26, -1)
            assert int(a.sum()) == data["found"] and not data["pending"]
            assert int(a.any(axis=0).sum()) == data["triples"]
            if "example" in data:
                check(data["example"], ct, PINS, form)
            if name == t["source"]:
                proof = t["truth"]
                check(proof, ct, PINS, form)
                assert raw[j, k, encode("".join(proof["pt"][i] for i in HOLES))]


def check_all(raw, names):
    keys = json.loads(gzip.decompress((HERE / "keys.json.gz").read_bytes()))
    doc = json.loads((HERE / "results.json").read_text("utf8"))
    saved = {
        "direction": "先頭から9列、上から下、各行左から右。表Bは各列ごとの使用平文字の辞書順。"
        "dはA=0の送り、初期行の送りは0。二字組は初出順に出力を並べ、97は単字。",
        "alphabet": AZ,
        "pair_outputs": "".join(dict.fromkeys(CT[j : j + 2] for j in range(0, 96, 2))),
        "last": CT[-1],
    }
    grid = Grid(CT, 9)
    for k, (name, form) in enumerate(FORMS.items()):
        table = keys[name]
        for code, m in table.items():
            check(m, CT, pins(spell(int(code))), form)
        assert np.array_equal(np.isin(names, list(map(int, table))), raw[0, k])

        def valid(p, limit=form.limit):
            v = propagate(CT, p, limit)
            return v is not None and not pair_collision(CT, v)

        by_site = {i: {x for x in AZ if valid(PINS | {i: x})} for i in HOLES}
        missing = []
        for code in np.unique(names):
            if str(code) in table:
                continue
            s = spell(int(code))
            if all(x in by_site[i] for i, x in zip(HOLES, s, strict=True)) and valid(pins(s)):
                missing.append(s)
        print(name, len(table), "upper extra", len(missing), missing[:6], flush=True)
        assert not missing
        examples = {}
        for source in ("primary", "dictionary"):
            for title, row in doc[source]["real"].items():
                if not title.endswith("_" + name):
                    continue
                for part in [row, *[row[f] for f in ("inside", "break") if f in row]]:
                    choices = {x["text"][0] + x["text"][2:5] for x in part["joint"]}
                    choices.update(r["best35"] + r["letters"] for r in part["top"] + [part["reference"]])
                    for word in sorted(choices):
                        prior = table[str(names[encode(word)])]
                        order = "".join(dict.fromkeys(x for x in word if x in SPARE))
                        trans = str.maketrans(SPARE, order + "".join(x for x in SPARE if x not in order))
                        proof = grid.pack(
                            prior["pt"].translate(trans),
                            list(map(AZ.index, prior["d"])),
                        )
                        check(proof, CT, pins(word), form)
                        examples[proof["pt"][34:44]] = proof
        saved[name] = examples
    (HERE / "leaders.json").write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n", "utf8")


def forward(model, digits, start, end):
    # 分母では穴の英字も合算し、分子では候補を1文字ずつ固定する。
    prefix = "".join(PINS[i] for i in range(start, 34))
    h = model.visible(prefix)
    den = np.zeros(model.n)
    for idx, q in h.items():
        den[idx] = q
    for i in range(34, end):
        den = model.advance(den, PINS.get(i))
    total = den.sum()
    for text in digits:
        active = h
        for i in range(34, end):
            x = NUM[pins(text)[i]]
            updated = defaultdict(float)
            for z, amount in active.items():
                j = model.next[z, S]
                updated[model.next[z, x]] += amount * model.p[z, x]
                updated[model.next[j, x]] += amount * model.p[z, S] * model.p[j, x]
            active = updated
        yield encode(text), sum(active.values()) / total


def language(raw):
    data = json.loads((HERE / "results.json").read_text())
    masks = [1, parity(CT, PINS), *raw[0]]
    for name in ("primary", "dictionary"):
        model, _ = train(read_books(), name == "dictionary")
        for label, start, end in (
            ("whole", START, 44),
            ("through43", START, 43),
            ("last3", 31, 44),
        ):
            if name == "dictionary" and label != "whole":
                continue
            p = joint(model, PINS, start, end).sum(axis=0)
            forms = set()
            for mode, w in zip(("language", "parity", "small", "all"), masks, strict=True):
                row = data[name]["real"][f"{label}_{mode}"]
                y = p * w
                y /= y.sum()
                for word in row["joint"]:
                    text = word["text"]
                    digits = text[0] + text[2:5]
                    forms.add(digits)
                    assert abs(float(y[encode(digits)]) - word["p"]) < 1e-12
                for entry in row["top"] + [row["reference"]]:
                    v = entry["letters"]
                    forms.update(x + v for x in AZ)
                    assert abs(sum(float(y[encode(x + v)]) for x in AZ) - entry["p"]) < 1e-12
            for index, value in forward(model, sorted(forms), start, end):
                assert np.isclose(p[index], value, rtol=1e-11, atol=0)
            print(name, label, len(forms), "forward", flush=True)
        del model
        gc.collect()


def main():
    raw = np.unpackbits(
        np.frombuffer(gzip.decompress((HERE / "feasible.gz").read_bytes()), dtype=np.uint8)
    ).reshape(-1, 2, COUNT)
    controls(raw)
    check_all(raw, classes())
    language(raw)


if __name__ == "__main__":
    main()
