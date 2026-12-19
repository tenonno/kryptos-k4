"""集合を1本ずつ縮める最小衝突の列挙と、9列の追加の候補。"""

import gzip
import json
from itertools import product
from random import Random

from k4.data import CRIB_CHARS as PUBLIC

from .core import AZ, FRONT, HERE, SEED, SIDES, Engine, Rule, rules
from .run import write_gz

OUR = dict(enumerate("OURPLANST", 35))
FIXED = set(PUBLIC.values()) | set(OUR.values())
SPARE = "".join(x for x in AZ if x not in FIXED)
WORDS = ["".join(word) for word in product(AZ, repeat=2)]


def renamed(word):
    names = {}
    return "".join(x if x in FIXED else names.setdefault(x, SPARE[len(names)]) for x in word)


def minimize(engine, given, mode, rng):
    # 各反復対の1文字目・2文字目を別々の要求とする。
    # 3字以上が反復すれば中央の等号を両方の側から得る。同じ位置対は1本と数える。
    edges = list(dict.fromkeys(item for side in SIDES for item in engine.links[side]))
    rule = Rule(mode.parity, mode.limit, "free")
    failures = {}
    successes = {}

    def fits(mask):
        for valid in successes:
            if not mask & ~valid:
                return True
        for invalid in failures:
            if invalid & mask == invalid:
                return False
        need = [e for i, e in enumerate(edges) if mask >> i & 1]
        key = engine.get(rule, engine.prepare(rule, given, extra=need), rng)
        if isinstance(key, str):
            failures[mask] = key
            return False
        text = key["pt"]
        actual = sum(1 << j for j, (a, b) in enumerate(edges) if text[a] == text[b])
        assert not mask & ~actual
        successes[actual] = key
        return True

    minimal = set()
    visited = set()

    def visit(mask):
        if mask in visited or fits(mask):
            return
        visited.add(mask)
        hit = next((x for x in sorted(minimal) if x & mask == x), 0)
        if not hit:
            hit = mask
            for j in range(len(edges)):
                if hit >> j & 1 and not fits(hit ^ (1 << j)):
                    hit ^= 1 << j
            assert hit
            minimal.add(hit)
        # ほかの極小矛盾は、この集合の少なくとも1本を含まない。
        for j in range(len(edges)):
            if hit >> j & 1:
                visit(mask ^ (1 << j))

    visit((1 << len(edges)) - 1)
    detail = [
        {"mask": k, "edges": [[i + 1, j + 1] for z, (i, j) in enumerate(edges) if k >> z & 1]}
        for k in sorted(minimal)
    ]
    return {"edges": [[i + 1, j + 1] for i, j in edges], "minimal": detail}, list(successes.values())


def additional(engine, rule, rng):
    state = engine.prepare(rule, PUBLIC, extra=[(34, 44)])
    probe = engine.get(rule, state, rng)
    keys = []
    out = {"equal": not isinstance(probe, str)}
    if out["equal"]:
        keys.append(probe)
    if rule.view == "joint":
        feasible = set()
        for word in sorted({renamed(k) for k in WORDS}):
            known = PUBLIC | OUR | {44: word[0], 45: word[1]}
            key = engine.get(rule, engine.prepare(rule, known), rng)
            if isinstance(key, str):
                continue
            feasible.add(word)
            keys.append(key)
        out["pairs"] = [word for word in WORDS if renamed(word) in feasible]
    return out, keys


def main():
    summary = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    rows = json.loads(gzip.decompress((HERE / "details.json.gz").read_bytes()))
    reports = {}
    examples = {}
    for case, stages in rows.items():
        cipher = summary["cases"][case]["cipher"]
        out = {}
        proofs = {}
        for stage, known in (("front", FRONT), ("full", PUBLIC)):
            for w in range(1, 49):
                trials = stages[stage][str(w)]
                for mode in rules(1):
                    if mode.view != "joint" or "conflict" not in trials[mode.name]:
                        continue
                    if any("conflict" in trials[mode.name[:3] + s] for s in ("first", "second")):
                        continue
                    tag = f"{stage}_{w}_{mode.name[:2]}"
                    out[tag], proofs[tag] = minimize(
                        Engine(cipher, w), known, mode, Random(f"{SEED}/{tag}")
                    )
        engine = Engine(cipher, 9)
        for rule in rules(9):
            out[rule.name], proofs[rule.name] = additional(engine, rule, Random(f"{SEED}/{rule.name}"))
        reports[case] = out
        examples[case] = proofs
        print(case, len(out), "条件", sum(map(len, proofs.values())), "例", flush=True)
    (HERE / "extras.json").write_text(json.dumps(reports, indent=1) + "\n", encoding="utf8")
    write_gz("additional.json.gz", examples)


if __name__ == "__main__":
    main()
