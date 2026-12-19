"""H241　同じ97字を全ての方式で説明できるか、成立と必要条件を区別して調べる。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from random import Random

from k4.data import CRIB_CHARS as PUBLIC

from .core import AZ, CHECKS, FRONT, HELD, HERE, POS, SEED, Engine, join, rules
from .trials import cases

SPARE = "".join(x for x in AZ if x not in PUBLIC.values())
LETTERS = "".join(sorted(set(PUBLIC.values()))) + SPARE[0]
UNKNOWN = [i for i in POS if i not in PUBLIC]
PAIR = (44, 45)
DOUBLE = (44, 45, 92, 93)


def normalize(word):
    names = {}
    return "".join(names.setdefault(x, SPARE[len(names)]) if x in SPARE else x for x in word)


COMBOS = sorted({normalize("".join(pair)) for pair in product(AZ, repeat=2)})
ALL_WORDS = ["".join(pair) for pair in product(AZ, repeat=2)]


def regroup(roots):
    groups = defaultdict(list)
    for i, r in enumerate(roots):
        groups[r].append(i)
    return groups.values()


def holds(text, fixed):
    expected = "".join(fixed.values())
    observed = "".join(text[i] for i in fixed)
    return normalize(observed) == normalize(expected)


class Task:
    def __init__(self, grid, known, rule, pool, rng):
        self.grid = grid
        self.known = known
        self.rule = rule
        self.pool = pool
        self.rng = rng
        self.texts = [record["pt"] for record in pool if rule.accepts(record)]
        self.state = grid.prepare(rule, known)

    def call(self, extra=None, ne=None, avoid=()):
        given = self.known if not extra else self.known | extra
        state = self.state if not extra and not ne else self.grid.prepare(self.rule, given, ne)
        result = self.grid.get(self.rule, state, self.rng, avoid=avoid, ne=ne)
        if isinstance(result, str):
            return result
        text = result["pt"]
        assert all(text[i] == x for i, x in given.items())
        assert not ne or text[ne[0]] != text[ne[1]]
        self.pool.append(result)
        self.texts.append(text)
        return None

    def prove(self, relations):
        roots = self.state[0].copy()
        first = next(iter(self.texts))
        reps = list(dict.fromkeys(roots))
        base = {v: i for i, v in self.known.items()}
        # 名前が既知か否かに限らず、列内外の同字関係を全て検査する場合。
        if relations:
            pending = [(i, j) for i, j in combinations(reps, 2) if first[i] == first[j]]
        else:
            pending = [
                (i, base[first[i]])
                for i in reps
                if first[i] in base and roots[i] != roots[base[first[i]]]
            ]
        for text in self.texts[1:]:
            pending = [(i, j) for i, j in pending if text[i] == text[j]]
            if not pending:
                break
        count = 0
        while pending:
            pair = pending[0]
            failure = self.call(ne=pair if count >= 2 else None, avoid=pending)
            if failure:
                assert count >= 2
                join(roots, *pair)
                pending = [(i, j) for i, j in pending if roots[i] != roots[j]]
            else:
                witness = self.texts[-1]
                pending = [(i, j) for i, j in pending if witness[i] == witness[j]]
            count += 1
        fixed = {}
        extra = []
        for group in regroup(roots):
            names = {self.known[i] for i in group if i in self.known}
            if names:
                assert len(names) == 1
                fixed.update({i + 1: next(iter(names)) for i in group if i not in self.known})
            elif len(group) > 1:
                extra.append([i + 1 for i in group])
        return fixed, extra

    def questions(self):
        possible = {}
        for name, request in CHECKS.items():
            if any(holds(t, request) for t in self.texts) or not self.call(request):
                possible[name] = True
            else:
                possible[name] = False
        return possible

    def domains(self, fixed):
        may = [set() for _ in POS]
        marker = SPARE[0]

        def insert(t):
            for i, x in enumerate(t):
                may[i].add(marker if x in SPARE else x)

        for text in self.texts:
            insert(text)
        for i in dict.fromkeys(self.state[0]):
            if i in self.known or i + 1 in fixed:
                continue
            for x in LETTERS:
                if x not in may[i] and not self.call({i: x}):
                    insert(self.texts[-1])
        return {
            i + 1: "".join(x for x in AZ if (marker if x in SPARE else x) in may[i]) for i in UNKNOWN
        }

    def pairs(self, together):
        result = set()
        for t in self.texts:
            if not together or t[44:46] == t[92:94]:
                result.add(normalize(t[44:46]))
        failed = {}
        for word in COMBOS:
            if word in result:
                continue
            fixed = dict(zip(DOUBLE if together else PAIR, word * 2 if together else word, strict=True))
            failure = self.call(fixed)
            if failure:
                failed[word] = failure
            else:
                result.add(word)
        return [word for word in ALL_WORDS if normalize(word) in result], failed

    def evaluate(self):
        if not self.texts:
            reason = self.call()
            if reason:
                return {"conflict": reason}
        assert not isinstance(self.state, str)
        nine = self.grid.w == 9
        full = self.known is PUBLIC
        joint = self.rule.view == "joint"
        relations = nine or (joint and full)
        fixed, extra = self.prove(relations)
        result = {"fixed": fixed}
        if relations:
            result["groups"] = extra
        if not full:
            result["held"] = {i: x for i, x in fixed.items() if i - 1 in HELD}
            return result
        if joint or nine:
            result["questions"] = self.questions()
        if nine:
            result["domains"] = self.domains(fixed)
            result["double"], d = self.pairs(True)
            result["pair"], p = self.pairs(False)
            result["excluded"] = {"double": d, "pair": p}
        return result


def test(cipher, index):
    trials = {}
    examples = {}
    counts = Counter()
    for stage, known in [("front", FRONT), ("full", PUBLIC)]:
        tests = {}
        proof = {}
        for w in range(1, 49):
            engine = Engine(cipher, w)
            pool = []
            rows = {}
            for rule in rules(w):
                seed = f"{SEED}/{index}/{stage}/{w}/{rule.name}"
                rows[rule.name] = Task(engine, known, rule, pool, Random(seed)).evaluate()
            counts.update(engine.sat)
            if w == 9:
                print(index, stage, "9列の例", len(pool), "CP", counts, flush=True)
            proof[w] = pool
            tests[w] = rows
        trials[stage] = tests
        examples[stage] = proof
        print(index, stage, "計", sum(map(len, proof.values())), "例", flush=True)
    return trials, examples, dict(counts)


def summarize(real):
    summary = {}
    for stage, family in real.items():
        short = {}
        for rule in rules(1):
            mode = rule.name
            fitting = {w: table[mode] for w, table in family.items() if "conflict" not in table[mode]}
            calls = defaultdict(list)
            for width, rec in fitting.items():
                for i, x in rec["fixed"].items():
                    calls[f"{i}{x}"].append(width)
            short[mode] = {"widths": list(fitting), "forced": dict(calls)}
            if stage == "full" and rule.view == "joint":
                short[mode]["questions"] = {
                    k: [w for w, v in fitting.items() if v["questions"][k]] for k in CHECKS
                }
        summary[stage] = short
    return summary


def write_gz(name, data):
    payload = json.dumps(data, separators=(",", ":")).encode()
    (HERE / name).write_bytes(gzip.compress(payload, mtime=0))


def main():
    summary = {
        "alphabet": AZ,
        "direction": "forward",
        "first_column": 1,
        "row": 0,
        "seed": SEED,
        "cases": {},
    }
    rows = {}
    keys = {}
    for index, (name, (cipher, truth)) in enumerate(cases().items()):
        record, pool, count = test(cipher, index)
        summary["cases"][name] = {
            "cipher": cipher,
            "truth": truth,
            "cp": count,
            "summary": summarize(record),
            "examples": sum(len(p) for group in pool.values() for p in group.values()),
        }
        rows[name] = record
        keys[name] = pool
        print(name, "完了", count, flush=True)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    write_gz("details.json.gz", rows)
    write_gz("examples.json.gz", keys)
    (HERE / "nine.json").write_text(
        json.dumps(rows["real"]["full"][9], indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
