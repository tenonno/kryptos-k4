"""H240補足　刻字番号の起点から、交換回数を一つずつ増やす。"""

import gzip
import json
from collections import Counter
from itertools import combinations

from experiments.width_linked_digraph.model import Problem

from . import fixed
from .keys import AZ, FRONT, PUBLIC, P
from .run import EASY, HERE, Witness, calls

LIMIT = 5_000_000


def orders(y, d):
    if not d:
        yield y
    if d == 1:
        for a, b in combinations(AZ, 2):
            yield y.translate(str.maketrans(a + b, b + a))
    if d == 2:
        for a, b, c in combinations(AZ, 3):
            for dst in [b + c + a, c + a + b]:
                yield y.translate(str.maketrans(a + b + c, dst))
        for a, b, c, e in combinations(AZ, 4):
            for dst in [b + a + e + c, c + e + a + b, e + c + b + a]:
                yield y.translate(str.maketrans(a + b + c + e, dst))


def summary(keys, known):
    names = set(known.values())
    missing = set(AZ) - names
    domains = {}
    pos = [*range(35, 48), *range(75, 80)]
    pairs = set()

    def letters(x):
        return {x} if x in names else missing

    for w in keys:
        for j in pos:
            domains.setdefault(j, set()).update(letters(w["pt"][j - 1]))
        a, b = w["pt"][44:46]
        pairs.update(x + y for x in letters(a) for y in letters(b) if (a == b) == (x == y))
    return {
        "domains": {j: "".join(sorted(letters)) for j, letters in domains.items()},
        "pairs": sorted(pairs),
    }


def sweep(c, known, y, save):
    st = Problem(c, P, True, True, "both", known).prepare()
    result = {"stages": [], "minimal": None}
    nodes = 0
    for d in range(2 if known == FRONT else 3):
        counts = Counter()
        good = {}
        limit = []
        for output in orders(y, d):
            prep = fixed.prepare(st, output)
            if isinstance(prep, str):
                counts[prep] += 1
                continue
            if nodes >= LIMIT:
                raise RuntimeError("部分配置の上限")
            expected, parts = prep
            if len(parts) <= 3:
                keys = {}

                def keep(w, keys=keys):
                    keys[tuple(w["k"])] = w
                    return False

                how, visits, _ = fixed.search(st, output, None, parts, keep)
                assert how == "exhaustive"
                proofs = list(keys.values())
                refs = []
                for w in proofs:
                    save.append(w)
                    refs.append(len(save))
                if proofs:
                    forced = {
                        i: a
                        for i, a in enumerate(proofs[0]["pt"])
                        if a in known.values() and all(w["pt"][i] == a for w in proofs)
                    }
                    good[output] = {"refs": refs, "keys": len(keys), **calls(known, forced)}
            else:
                pool = Witness(st, save, expected)

                def enough(w, pool=pool):
                    pool.accept(w)
                    return True

                how, visits, _ = fixed.search(st, output, None, parts, enough)
                if pool.refs:
                    good[output] = {"refs": pool.refs, **calls(known, expected)}
            nodes += visits
            if how == "limit":
                limit.append(output)
            counts["yes" if output in good else how] += 1
        assert sum(counts.values()) == [1, 325, 50050][d] and nodes <= LIMIT
        result["stages"].append({"swaps": d, "counts": dict(counts), "nodes": nodes})
        if limit:
            result["pending"] = limit
            break
        if not good:
            continue
        result["minimal"] = d
        result["orders"] = good
        forced = {
            i - 1: a
            for i, a in next(iter(good.values()))["fixed"].items()
            if all(data["fixed"].get(i) == a for data in good.values())
        }
        allkeys = [save[j - 1] for data in good.values() for j in data["refs"]]
        if all("keys" in data for data in good.values()):
            result["keys"] = len(allkeys)
            result.update(summary(allkeys, known))
        else:
            assert not any("keys" in data for data in good.values())
            if len(good) == 1:
                pool = Witness(st, save, known | forced)
                first = next(iter(good))
                _, parts = fixed.prepare(st, first)
                how, visits, _ = fixed.search(st, first, None, parts, pool.accept)
                assert how == "covered" and nodes + visits <= LIMIT
                good[first]["refs"].extend(pool.refs)
                result["stages"][-1]["nodes"] += visits
                allkeys.extend(save[j - 1] for j in pool.refs)
            residual = {
                i: v[0]
                for i, v in enumerate(zip(*(w["pt"] for w in allkeys)))
                if i not in known and len(set(v)) == 1
            }
            if residual != forced:
                result["unverified"] = {i + 1: a for i, a in residual.items() if i not in forced}
        result.update(calls(known, forced))
        break
    return result


def main():
    data = json.loads((HERE / "results.json").read_text("utf8"))
    trials = {}
    records = {}
    for name, case in data["cases"].items():
        records[name] = {}
        save = trials[name] = []
        for h, known in (("front", FRONT), ("all", PUBLIC)):
            stages = records[name][h] = {}
            for label, y in EASY.items():
                answer = sweep(case["cipher"], known, y, save)
                stages[label] = answer
                print(
                    name,
                    h,
                    label,
                    answer["minimal"],
                    len(answer.get("orders", {})),
                    answer.get("keys"),
                    answer.get("unverified"),
                    answer["stages"][-1]["nodes"],
                    flush=True,
                )
    (HERE / "swaps.json").write_text(json.dumps(records, indent=1) + "\n", encoding="utf8")
    (HERE / "swap_keys.json.gz").write_bytes(
        gzip.compress(json.dumps(trials, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
