"""H253　IOが必須となる2方式で36・42・46字目を同時に指定する。"""

import json
from collections import Counter
from itertools import combinations, product

from experiments.width_io_periods.run import HERE, SEED, write
from experiments.width_linked_digraph.model import Problem, valid
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import STD_ALPHABET as AZ

TARGET = (36, 42, 46)
NAMES = set(PUBLIC.values())
FREE = "".join(x for x in AZ if x not in NAMES)
STYLES = [(20, "second"), (24, "both")]


def normal(word):
    order = dict.fromkeys(x for x in word if x not in NAMES)
    ren = dict(zip(order, FREE, strict=False))
    return "".join(ren.get(x, x) for x in word)


def project(word, indices):
    return "".join(word[i] for i in indices)


def stats(words):
    singles = ["".join(sorted({s[i] for s in words})) for i in range(3)]
    pairs = list(combinations(range(3), 2))
    joined = {ij: {project(s, ij) for s in words} for ij in pairs}
    cart = ["".join(x) for x in product(*singles)]
    pair_only = [
        s for s in cart if s not in words and all(project(s, ij) in pats for ij, pats in joined.items())
    ]
    return {
        "singles": singles,
        "cartesian": len(cart),
        "pairs": {f"{TARGET[i]}_{TARGET[j]}": len(joined[i, j]) for i, j in pairs},
        "three_only": len(pair_only),
        "allowed": len(words),
        "forbidden_pairs": {
            f"{TARGET[i]}_{TARGET[j]}": sorted(
                {normal(a + b) for a, b in product(singles[i], singles[j]) if a + b not in joined[i, j]}
            )
            for i, j in pairs
        },
        "forbidden_triples": sorted({normal(s) for s in pair_only}),
    }


def test(c, p, mode, classes, proofs):
    refs = {}
    for triple in classes:
        extra = {j - 1: x for j, x in zip(TARGET, triple, strict=True)}
        st = Problem(c, p, True, True, mode, PUBLIC | extra).prepare()
        if isinstance(st, str):
            refs[triple] = 0
            continue
        w = st.sample(f"{SEED}/{c}/{p}/{triple}", lambda text: True)
        assert w, (p, c, triple)
        w["starts"] = [s for s in (0, 1) if valid(c, w["pt"], s)]
        proofs.append(w)
        refs[triple] = len(proofs)
    return refs


def main():
    source = json.loads((HERE / "results.json").read_text(encoding="utf8"))["cases"]
    mapping = {"".join(word): normal(word) for word in product(AZ, repeat=3)}
    classes = Counter(mapping.values())
    results = {"target": TARGET, "other": FREE, "classes": len(classes), "cases": {}}
    all_refs = {}
    proofs = {}
    for label, d in source.items():
        bank = proofs[label] = []
        refs = all_refs[label] = {}
        row = results["cases"][label] = {}
        for p, mode in STYLES:
            values = refs[p] = test(d["cipher"], p, mode, classes, bank)
            allowed = {word for word, category in mapping.items() if values[category]}
            row[p] = stats(allowed)
        print(label, len(bank), flush=True)
    write("triple_keys", proofs)
    write("triple_tests", all_refs)
    (HERE / "triples.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
