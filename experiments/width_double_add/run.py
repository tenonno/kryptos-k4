"""H240　周期24の二つの番号表と、二字組の二つの区切りを同時に調べる。"""

import json
from itertools import product
from pathlib import Path

from experiments.position45_alphabets.run import alphabets
from experiments.width_linked_digraph.model import Problem
from k4.data import KRYPTOS_ALPHABET as KP

from . import fixed, residue, shared
from .keys import AZ, FRONT, HELD, PUBLIC, J, P, attempt, packet, projections, samples

HERE = Path(__file__).resolve().parent
PROBES = [(36, "O"), (36, "I"), (42, "N"), (45, "IN"), (45, "HA"), (45, "RA")]
EASY = {"STD": AZ, "KRYPTOS": KP}


def calls(known, expected):
    answer = {i + 1: v for i, v in sorted(expected.items()) if i not in known}
    result = {"fixed": answer}
    if known == FRONT:
        result["hits"] = [i for i, v in answer.items() if i - 1 in HELD and v == HELD[i - 1]]
        result["misses"] = [i for i, v in answer.items() if i - 1 in HELD and v != HELD[i - 1]]
    return result


def equalities(labels):
    return {(i, j) for j in J for i in range(j) if labels[i] == labels[j]}


class Witness:
    def __init__(self, st, save, expect, groups=None, rename=True):
        self.st = st
        self.known = st.source.known
        self.save = save
        self.renamable = "".join(v for v in AZ if v not in self.known.values()) if rename else ""
        self.expected = expect
        self.observed = self.same = None
        self.lower = groups
        self.refs = []

    def observe(self, w):
        p = w["pt"]
        assert all(p[i] == x for i, x in self.known.items())
        if self.observed is None:
            self.observed = dict(enumerate(p))
            self.same = equalities(p) if self.lower is not None else set()
        else:
            residual = {i: x for i, x in self.observed.items() if p[i] == x}
            pairs = {(i, j) for i, j in self.same if p[i] == p[j]}
            if residual == self.observed and pairs == self.same:
                return
            self.observed, self.same = residual, pairs
        self.save.append(w)
        self.refs.append(len(self.save))

    def accept(self, w):
        self.observe(w)
        if self.renamable and not set(self.renamable).isdisjoint(self.observed.values()):
            trans = str.maketrans(self.renamable, self.renamable[1:] + self.renamable[:1])
            self.observe(packet(self.st.source.c, w["x"].translate(trans), w["y"], w["k"]))
        return self.observed == self.expected and (self.lower is None or self.same == self.lower)

    def finish(self, how, **counts):
        result = {"how": how, "refs": self.refs, **counts}
        if self.refs:
            result["status"] = "yes"
            assert all(self.observed[i] == x for i, x in self.expected.items())
            complete = how in ("covered", "exhaustive")
            result.update(calls(self.known, self.observed if complete else self.expected))
            if self.lower is not None:
                assert self.lower <= self.same
                result["equal"] = [[i + 1, j + 1] for i, j in sorted(self.lower)]
                result["pending_equal"] = [[i + 1, j + 1] for i, j in sorted(self.same - self.lower)]
            if not complete:
                result["pending"] = [i + 1 for i in self.observed.keys() - self.expected.keys()]
        else:
            result["status"] = "pending" if how == "limit" else "no"
        return result


def named(st, y, x, save):
    parts = fixed.prepare(st, y, x)
    if isinstance(parts, str):
        return {"how": parts, "status": "no"}
    expected, components = parts
    pool = Witness(st, save, expected, rename=not x)
    how, nodes, count = fixed.search(st, y, x, components, pool.accept)
    return pool.finish(how, nodes=nodes, accepted_visits=count)


def general(st, save):
    labels = projections(st)
    assigned = {labels[i]: x for i, x in st.source.known.items()}
    expected = {i: assigned[t] for i, t in enumerate(labels) if t in assigned}
    pool = Witness(st, save, expected, equalities(labels))
    how, steps = attempt(st, pool.accept)
    return pool.finish(how, trials=steps)


def feasibility(st, save, same=False):
    if isinstance(st, str):
        return {"status": "no", "how": "latin_" + st}
    solutions = []
    how, steps = attempt(st, lambda w: solutions.append(w) is None, shared=same)
    details = {}
    if not solutions and same and how == "limit":
        how, details["nodes"], proof = residue.solve(st)
        if how == "units_no":
            details["certificate"] = proof
            proof = None
        if how == "limit":
            how, proof = shared.solve(st)
        if proof:
            solutions.append(proof)
    result = {"how": how, "trials": steps, "status": "pending" if how == "limit" else "no", **details}
    if solutions:
        w = solutions[0]
        assert all(w["pt"][i] == x for i, x in st.source.known.items())
        save.append(w)
        result.update(status="yes", refs=[len(save)])
    return result


def analyze(c, known, tables, save):
    def prep(extra):
        return Problem(c, P, True, True, "both", known | extra).prepare()

    st = prep({})
    if isinstance(st, str):
        return {"latin": st}
    result = {"free": general(st, save)}
    result["outputs"] = {name: named(st, a["output"], None, save) for name, a in tables.items()}
    result["locked"] = {
        x + "-" + y: named(st, EASY[y], EASY[x], save) for x, y in product(EASY, repeat=2)
    }
    result["shared"] = feasibility(st, save, True)
    if known == PUBLIC:
        result["tests"] = {
            f"{i}{text}": feasibility(prep(dict(enumerate(text, i - 1))), save) for i, text in PROBES
        }
    return result


def main():
    tables = alphabets()
    proofs = {}
    result = {"tables": tables, "cases": {}}
    for name, (c, secret) in samples().items():
        save = proofs[name] = []
        case = result["cases"][name] = {"cipher": c, "secret": secret}
        for phase, known in [("front", FRONT), ("all", PUBLIC)]:
            row = case[phase] = analyze(c, known, tables, save)
            print(
                name,
                phase,
                row["free"]["status"],
                row["free"].get("fixed"),
                [k for k, v in row["outputs"].items() if v["status"] == "yes"],
                row["shared"]["status"],
                len(save),
                flush=True,
            )
    for name, obj in [("results", result), ("examples", proofs)]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
