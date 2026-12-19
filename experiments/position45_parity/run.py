"""恒等行・公開対応・観測された偶奇の必要条件。対象4刻字には判定中にアクセスしない。"""

import json
import random
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path

from ortools.sat.python import cp_model

from k4.data import CRIB_CHARS, CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE, SEED = Path(__file__).parent, 17045
M, N = len(AZ), len(CT)
PERIODS = range(1, N // 2 + 1)
TARGET = (45, 46, 93, 94)
POSITIONS = [i for i in range(1, N + 1) if i not in TARGET]
PUBLIC = {i + 1: x for i, x in CRIB_CHARS.items()}
FIRST, SECOND = [{s + h + 1: x for h, x in enumerate(w)} for s, w in sorted(CRIBS.items())]


def masked(text):
    return {i: text[i - 1] for i in POSITIONS}


def bit(i, y):
    return (i + AZ.index(y)) % 2


def phases(p, visible, assigned):
    roots = list(range(p + 1))
    pairs = {}

    def join(a, b):
        x, y = roots[a], roots[b]
        if x != y:
            roots[:] = [y if v == x else v for v in roots]

    for i, x in assigned.items():
        y = visible[i]
        if x == y:
            join(i % p, p)
        join(i % p, pairs.setdefault((x, y), i % p))
    return {i: roots[i % p] for i in visible}, roots[-1]


def check(p, visible, known):
    ids, identity = phases(p, visible, known)
    cells = defaultdict(dict)
    for i, x in known.items():
        row, y = cells[ids[i]], visible[i]
        if ids[i] == identity and x != y:
            return "identity", {}
        if row.setdefault(y, x) != x or len(set(row.values())) != len(row):
            return "bijection", {}
    values, labels, forced = {}, {}, {}
    for i, y in visible.items():
        q = bit(i, y)
        if values.setdefault((ids[i], y), q) != q:
            return "repeated", {}
        x = y if ids[i] == identity else cells[ids[i]].get(y)
        if x is not None:
            if labels.setdefault(x, q) != q:
                return "parity", {}
            if i not in known:
                forced[i] = x
    if any(list(labels.values()).count(q) > M // 2 for q in (0, 1)):
        return "capacity", {}
    return "open", forced


def evaluate(visible):
    assert not set(visible).intersection(TARGET)
    public = {i: visible[i] for i in PUBLIC}
    early, base, final = {}, [], []
    for p in PERIODS:
        status, forced = check(p, visible, FIRST)
        if status == "open":
            hold = {i: x for i, x in forced.items() if i in SECOND}
            early[p] = {"hold": hold, "hits": sum(SECOND[i] == x for i, x in hold.items())}
        if check(p, public, PUBLIC)[0] == "open":
            base.append(p)
        if check(p, visible, PUBLIC)[0] == "open":
            final.append(p)
    assert set(final) <= set(early) & set(base)
    return {"front": early, "public": base, "remaining": final}


def reasons(p, visible):
    """列挙する証明形式は、位相の併合の後に1件の恒等性・単射性・偶奇違反を出すもの。"""
    activators = [(i,) for i, x in PUBLIC.items() if x == visible[i]]
    activators += [
        (i, j) for i, j in combinations(PUBLIC, 2) if (PUBLIC[i], visible[i]) == (PUBLIC[j], visible[j])
    ]
    all_proofs = {}

    def record(rule, *where):
        support = frozenset(required).union(where)
        all_proofs.setdefault(support, {"rule": rule, "links": required, "test": list(where)})

    for flags in product((False, True), repeat=len(activators)):
        required = sorted({i for on, link in zip(flags, activators) if on for i in link})
        ids, identity = phases(p, visible, {i: PUBLIC[i] for i in required})
        for i, value in PUBLIC.items():
            if ids[i] == identity and visible[i] != value:
                record("identity", i)
        for i, j in combinations(PUBLIC, 2):
            if ids[i] == ids[j] and (PUBLIC[i] == PUBLIC[j]) != (visible[i] == visible[j]):
                record("bijection", i, j)
        seen = defaultdict(list)
        for i, y in visible.items():
            for j in seen[ids[i], y]:
                if (i - j) % 2:
                    record("repeated", j, i)
            seen[ids[i], y].append(i)
            if ids[i] == identity:
                for j, x in PUBLIC.items():
                    if y == x and bit(i, y) != bit(j, visible[j]):
                        record("forced_parity", i, j)
    sort_key = lambda s: (len(s), len(s - set(PUBLIC)), sorted(s))
    minimal = {}
    for chosen in sorted(all_proofs, key=sort_key):
        if not any(s <= chosen for s in minimal):
            assert (
                check(p, {i: visible[i] for i in chosen}, {i: PUBLIC[i] for i in chosen if i in PUBLIC})[
                    0
                ]
                != "open"
            )
            minimal[chosen] = all_proofs[chosen] | {"positions": sorted(chosen)}
    return minimal


def cover(proofs, pay_for):
    """各周期でいずれかの反例の全位置を含むように、位置の和集合を最小化する。"""
    model = cp_model.CpModel()
    flag = {i: model.new_bool_var(f"u{i}") for i in POSITIONS}
    for p, choices in proofs.items():
        active = []
        for k, subset in enumerate(choices):
            selected = model.new_bool_var(f"s{p}_{k}")
            for i in subset:
                model.add_implication(selected, flag[i])
            active.append(selected)
        model.add_bool_or(active)
    if pay_for == "extra":
        charge = set(POSITIONS) - set(PUBLIC)
    elif pay_for == "public":
        charge = set(PUBLIC)
    else:
        charge = set(POSITIONS)
    # 料金が同じなら残りの使用位置を減らす。
    model.minimize(sum(v * (N + 1 if i in charge else 1) for i, v in flag.items()))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = SEED
    solver.parameters.max_time_in_seconds = 30.0
    status = solver.solve(model)
    assert status in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    used = {i for i, v in flag.items() if solver.value(v)}
    items = {p: next(rec for s, rec in choices.items() if s <= used) for p, choices in proofs.items()}
    return {
        "proof_optimal": status == cp_model.OPTIMAL,
        "public": sorted(used & set(PUBLIC)),
        "extra": sorted(used - set(PUBLIC)),
        "items": items,
    }


def synthetic(p, rng):
    # 奇数周期でも暗号化後の観測位置に限って偶奇の条件を満たすようにする。
    for _ in range(200000):
        if p % 2:
            alpha = "".join(rng.sample(AZ, M))
            key = rng.choices(range(M), k=p)
        else:
            a, b = [rng.sample(AZ[i::2], M // 2) for i in range(2)]
            alpha = "".join(x + y for x, y in zip(a, b))
            key = [rng.randrange(0, M, 2) + (j % 2) for j in range(p)]
        tags = {}
        for i, x in PUBLIC.items():
            y = alpha[(alpha.index(x) + key[(i - 1) % p]) % M]
            q = bit(i, y)
            if tags.setdefault(x, q) != q:
                break
        else:
            pool = [b for b in (0, 1) for _ in range(M // 2 - list(tags.values()).count(b))]
            rng.shuffle(pool)
            for x in AZ:
                if x not in tags:
                    tags[x] = pool.pop()
            text, out = "", ""
            for i in range(1, N + 1):
                k = key[(i - 1) % p]
                options = [x for x in AZ if tags[x] == bit(i, alpha[(alpha.index(x) + k) % M])]
                if not options:
                    break
                x = PUBLIC[i] if i in PUBLIC else rng.choice(options)
                assert x in options
                text += x
                out += alpha[(alpha.index(x) + k) % M]
            if len(text) == N:
                return out, {
                    "plaintext": text,
                    "period": p,
                    "input": alpha,
                    "output": alpha,
                    "key": key,
                    "first_phase": 1,
                    "direction": "forward",
                    "operation": "add",
                    "odd": "".join(x for x in AZ if tags[x]),
                }
    raise RuntimeError(p)


def reorder(ct, rng, keep):
    positions = [i - 1 for i in POSITIONS if not keep or i not in PUBLIC]
    out = list(ct)
    for i, j in zip(positions, rng.sample(positions, len(positions))):
        out[i] = ct[j]
    return "".join(out)


def controls():
    rng = random.Random(SEED)
    records = []
    for p in (2, 8, 12, 13, 16, 24, 27, 28, 29, 30, 32, 38, 41, 42, 46, 48):
        positive, truth = synthetic(p, rng)
        group = {}
        for category, code in [
            ("positive", positive),
            ("hidden", reorder(positive, rng, True)),
            ("all", reorder(positive, rng, False)),
        ]:
            assert sorted(code) == sorted(positive)
            answer = evaluate(masked(code))
            if category == "positive":
                assert p in answer["remaining"]
                assert all(SECOND[i] == x for i, x in answer["front"][p]["hold"].items())
            group[category] = dict(cipher=code, **answer)
        records.append({"truth": truth, "cases": group})
    return records


def main():
    visible = masked(CT)
    real = evaluate(visible)
    assert not real["remaining"]
    proofs = {p: reasons(p, visible) for p in PERIODS}
    print(real, flush=True)
    for p in real["public"]:
        print(p, list(map(sorted, proofs[p])), flush=True)
    covers = {name: cover(proofs, name) for name in ("extra", "total", "public")}
    for name, case in covers.items():
        print(name, case["proof_optimal"], case["public"], case["extra"], flush=True)
    short = {p: next(iter(choices.values())) for p, choices in proofs.items()}
    result = {
        "seed": SEED,
        "masked": TARGET,
        "real": real,
        "shortest": short,
        "covers": covers,
        "all_proofs": {p: list(x.values()) for p, x in proofs.items()},
    }
    short_extra = [3, 41, 82, 87, 89]
    result["readable"] = {
        p: next(rec for s, rec in proofs[p].items() if s <= set(PUBLIC) | set(short_extra))
        for p in real["public"]
    }
    data = controls()
    for name in ("positive", "hidden", "all"):
        print(name, sum(bool(trial["cases"][name]["remaining"]) for trial in data))
    rng = random.Random(SEED + 1)
    k4_shuffles = []
    for _ in range(199):
        c = masked(reorder(CT, rng, True))
        r = evaluate(c)
        assert r["public"] == real["public"]
        k4_shuffles.append({"visible": "".join(c.values()), "remaining": r["remaining"]})
    print("real shuffle reject", sum(not r["remaining"] for r in k4_shuffles))
    for stem, payload in [("results", result), ("controls", data), ("k4_shuffles", k4_shuffles)]:
        (HERE / (stem + ".json")).write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
