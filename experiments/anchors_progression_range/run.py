"""H186　幅別の独立進行表。要求された命題の実現例を条件間で再利用する。"""

import json
from collections import Counter
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT

from .columns import AZ, BLOCKS, MODES, NUM, POS, SEED, Grid, M, N

HERE = Path(__file__).resolve().parent
TRAIN, TEST = [{s + j: x for j, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
TARGET = (35, 39, 40, 41, 42, 43, 45, 77)
LINK = (45, 77)
NPAIR = {45: "N", 77: "N"}
OLAN = {35: "O", 39: "L", 40: "A", 41: "N"}
QUERIES = {
    "O+LAN+NN": (OLAN | NPAIR, None),
    "I+NN": ({35: "I"} | NPAIR, None),
    "O+LAN": (OLAN, None),
    "NN": (NPAIR, None),
    "36O": ({35: "O"}, None),
    "36I": ({35: "I"}, None),
    "78N": ({77: "N"}, None),
    "46=78": ({}, True),
    "46!=78": ({}, False),
}
WIDTHS = range(1, N // 2 + 1)


def applies(mode, sample):
    return (
        (not mode.parity or sample["odd"])
        and (not mode.pairs or sample["pairs"])
        and all(
            (x != AZ[0] or not mode.nonzero) and min(NUM[x], M - NUM[x]) <= mode.limit
            for x in sample["d"]
        )
    )


def holds(t, fixed, eq):
    return all(t[i] == x for i, x in fixed.items()) and (eq is None or (t[LINK[0]] == t[LINK[1]]) == eq)


def study(grid, front):
    rng = Random(SEED + grid.w + 100 * front)
    known = TRAIN if front else PUBLIC
    target = TARGET + tuple(TEST) if front else TARGET
    pool = []
    tests = {}
    reps = {x: i for i, x in known.items()}
    for mode in MODES:
        accepted = [s["pt"] for s in pool if applies(mode, s)]
        pending = []

        def run(fixed, eq=None, ne=None, *, mode=mode, accepted=accepted):
            sample = grid.solve(mode, known | fixed, rng, target, eq=eq, ne=ne)
            if not sample:
                return sample
            assert applies(mode, sample)
            text = sample["pt"]
            assert all(text[i] == x for i, x in (known | fixed).items())
            assert not eq or text[eq[0]] == text[eq[1]]
            assert not ne or text[ne[0]] != text[ne[1]]
            pool.append(sample)
            accepted.append(text)
            return True

        if not accepted:
            base = run({})
            if not base:
                tests[mode.label] = None if base is False else {"pending": ["base"]}
                continue
        possible = []
        if not front:
            for name, (fixed, eq) in QUERIES.items():
                yes = any(holds(t, fixed, eq) for t in accepted)
                if not yes:
                    yes = run(
                        fixed,
                        eq=LINK if eq is True else None,
                        ne=LINK if eq is False else None,
                    )
                if yes:
                    possible.append(name)
                if yes is None:
                    pending.append(name)
        forced = {}
        for i in target:
            x = accepted[0][i]
            # 探索に与えていない文字名は、他の未使用名と交換しても条件を保つ。
            if x not in reps or any(t[i] != x for t in accepted):
                continue
            other = run({}, ne=(i, reps[x]))
            if other is False:
                forced[i + 1] = x
            elif other is None:
                pending.append(i + 1)
        record = {"forced": forced}
        if not front:
            record["possible"] = possible
        if pending:
            record["pending"] = pending
        tests[mode.label] = record
    return tests, pool


def generate(w, rng):
    """2回の同じ平文対を強制する。生成した表は判定器に渡さない。"""
    mode = MODES[2]
    template = {35: "O", 45: "A", 77: "R"} if w == 9 else {35: "I", 45: "N", 77: "N"}
    template.update({44: "H" if w == 9 else "I", 92: "H" if w == 9 else "I", 93: template[45]})
    for _ in range(10000):
        t = "".join((PUBLIC | template).get(i, rng.choice(AZ)) for i in POS)
        if len({t[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 1:
            continue
        odd = set(rng.sample(AZ, M // 2))
        d = rng.choices(mode.steps(w), k=w)
        tables = []
        for j in range(w):
            values = [list(range((j + 1 + b) % 2, M, 2)) for b in (0, 1)]
            for arr in values:
                rng.shuffle(arr)
            tables.append({x: values[x in odd].pop() for x in AZ})
        for i in (44, 45):
            j = i + 48
            if i % w == j % w:
                d[i % w] = 0
                continue
            row = tables[j % w]
            x = t[i]
            value = (tables[i % w][x] + i // w * d[i % w] - j // w * d[j % w]) % M
            y = next(z for z in AZ if row[z] == value)
            assert (x in odd) == (y in odd)
            row[y], row[x] = row[x], row[y]
        c = "".join(AZ[(tables[i % w][x] + i // w * d[i % w]) % M] for i, x in enumerate(t))
        truth = Grid(c, w).pack(t, d)
        if truth["pairs"] and applies(mode, truth):
            return c, truth
    raise RuntimeError(w)


def inputs():
    rng = Random(SEED)
    cases = {"real": CT}
    truth = {}
    for w in (9, 16):
        name = f"positive{w}"
        cases[name], truth[name] = generate(w, rng)
    indices = sorted(set(POS) - set(PUBLIC))
    for name, c in list(cases.items()):
        out = list(c)
        for i, j in zip(indices, rng.sample(indices, len(indices)), strict=True):
            out[i] = c[j]
        cases[name + "_shuffled"] = "".join(out)
    return cases, truth


def evaluate(c):
    results = {}
    samples = {}
    for section in ("front", "public"):
        records = {}
        examples = {}
        calls = Counter()
        for w in WIDTHS:
            grid = Grid(c, w)
            records[w], examples[w] = study(grid, section == "front")
            calls.update(grid.sat)
        pending = [
            (w, key, rec["pending"])
            for w, tests in records.items()
            for key, rec in tests.items()
            if rec and "pending" in rec
        ]
        print(
            section,
            "sat",
            dict(calls),
            "examples",
            sum(map(len, examples.values())),
            "pending",
            pending[:5],
            flush=True,
        )
        results[section] = records
        samples[section] = examples
    samples["pair_outputs"] = "".join(dict.fromkeys(c[i : i + 2] for i in BLOCKS))
    samples["last"] = c[-1]
    for tests in results["front"].values():
        for rec in tests.values():
            if rec and "forced" in rec:
                pred = {i: x for i, x in rec["forced"].items() if i - 1 in TEST}
                rec.update(held=pred, hits=sum(TEST[i - 1] == x for i, x in pred.items()))
    return {"cipher": c, **results}, samples


def save(stem, metadata, results):
    # 1行1幅で長い出力を抑え、同じ鍵を複数の判定で共有する。
    def fmt(x):
        return json.dumps(x, separators=(",", ":"))

    with (HERE / (stem + ".json")).open("w", encoding="utf-8") as f:
        f.write('{"meta":' + fmt(metadata) + ',"cases":{\n')
        for j, (name, data) in enumerate(results.items()):
            if j:
                f.write(",\n")
            f.write(fmt(name) + ":{")
            for k, (tag, value) in enumerate(data.items()):
                if k:
                    f.write(",")
                f.write(fmt(tag) + ":")
                if tag not in ("public", "front"):
                    f.write(fmt(value))
                    continue
                f.write("{\n")
                f.write(",\n".join(fmt(str(w)) + ":" + fmt(data) for w, data in value.items()))
                f.write("}")
            f.write("}")
        f.write("}}\n")


def main():
    inputs_by_name, truth = inputs()
    cases = {}
    proofs = {}
    for name, c in inputs_by_name.items():
        print(name, flush=True)
        cases[name], proofs[name] = evaluate(c)
    save(
        "results",
        {
            "seed": SEED,
            "positions": [i + 1 for i in TARGET],
            "widths": list(WIDTHS),
            "conditions": [m.label for m in MODES],
            "queries": list(QUERIES),
        },
        cases,
    )
    save(
        "examples",
        {
            "truth": truth,
            "input": AZ,
            "output": AZ,
            "first_column": 1,
            "first_row_shift": 0,
            "direction": "forward",
            "digraph_start": 1,
            "completion": "lexical_within_tag",
            "steps": "alphabet_index",
        },
        proofs,
    )


if __name__ == "__main__":
    main()
