"""H209　列の送りの候補をマスの一致の仕方で分け、全てを照合する。"""

import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from random import Random

from experiments.anchors_progression_range.columns import (
    AZ,
    BLOCKS,
    NUM,
    POS,
    Grid,
    Mode,
    members,
)
from experiments.anchors_shared_columns.run import (
    ALT,
    CT,
    FIRST,
    LINKS,
    PROTECTED,
    SECOND,
    SINGLE,
    synthetic,
)
from k4.data import CRIB_CHARS as PUBLIC

HERE = Path(__file__).resolve().parent
SEED = 20937
FOCUS = range(34, 43)
GAP = range(36, 39)
STRETCH = range(35, 42)
FREE = sorted(set(POS) - set(PUBLIC))


class OddMode(Mode):
    def steps(self, width):
        return tuple(d for d in super().steps(width) if d % 2)


MODES = [OddMode(q, b, s) for q, b, s in product((True, False), (True, False), (3, 13))]
SPARE = "".join(sorted(set(AZ) - set(PUBLIC.values())))


def positive(rng, mask, word):
    given = [[x for i, x in PUBLIC.items() if i % 9 == k % 9] for k in STRETCH]
    for _ in range(500):
        _, key = synthetic(rng, mask, word)
        pt = list(key["pt"])
        for i, candidates in zip(STRETCH, given, strict=True):
            pt[i] = rng.choice(candidates)
        text = "".join(pt)
        if len({text[i : i + 2] for i in BLOCKS}) != 45:
            continue
        c = "".join(
            AZ[
                (
                    key["alphabet"][int(mask[i % 9])].index(x)
                    + NUM[key["b"][i % 9]]
                    + i // 9 * NUM[key["d"][i % 9]]
                )
                % 26
            ]
            for i, x in enumerate(text)
        )
        assert all(c[i] == c[j] and text[i] == text[j] for i, j in LINKS)
        if len({c[i : i + 2] for i in BLOCKS}) != 45:
            continue
        return c, key | {"pt": text}
    raise RuntimeError(mask)


def inputs():
    data = {"real": CT}
    truth = {}
    rng = Random(SEED)
    for name, mask, word in (("one", SINGLE, "HA"), ("two", ALT, "IN")):
        data[name], truth[name] = positive(rng, mask, word)
    for name, c in list(data.items()):
        target = list(c)
        for bit in (0, 1):
            idx = [i for i in FREE if i not in PROTECTED and NUM[c[i]] % 2 == bit]
            for i, j in zip(idx, rng.sample(idx, len(idx)), strict=True):
                target[i] = c[j]
        data[name + "_shuffle"] = "".join(target)
    return data, truth


def possibilities(grid, known):
    lookup = []
    for i in POS:
        groups = defaultdict(int)
        for d in range(1, 26, 2):
            found = next(
                (
                    x
                    for k, x in known.items()
                    if k % 9 == i % 9 and (grid.code[i] - grid.code[k] - ((i - k) // 9) * d) % 26 == 0
                ),
                ".",
            )
            groups[found] |= 1 << d
        lookup.append(dict(groups))
    return lookup


def initial(grid, mode, known):
    return grid.state(mode, known, None, None)


def holdout(grid, mode, front):
    st = initial(grid, mode, FIRST)
    pred = {}
    if st:
        for i in SECOND:
            opts = [x for x, d in front[i].items() if st[3][i % 9] & d]
            if len(opts) == 1 and opts[0] != ".":
                pred[i + 1] = opts[0]
    return {"pred": pred, "hits": sum(x == SECOND[i - 1] for i, x in pred.items())}


class Trial:
    def __init__(self, grid, lookup, mode, samples):
        self.g = grid
        self.mode = mode
        self.table = lookup
        self.rng = Random(SEED)
        self.samples = samples
        self.state = initial(grid, mode, PUBLIC)
        self.cache = {}
        self.pending = []
        self.results = {}

    def accept(self, forced=None, fixed=None):
        known = PUBLIC | fixed if fixed else PUBLIC
        original = initial(self.g, self.mode, known) if fixed else self.state
        if not original:
            return False
        masks = original[3].copy()
        if forced:
            for i, bits in forced.items():
                masks[i % 9] &= bits
        if not all(masks):
            return False
        key = (tuple(masks), tuple(sorted((fixed or {}).items())))
        if key in self.cache:
            return self.cache[key]
        state = (*original[:3], masks)
        for _ in range(48):
            sample = self.g.fill(self.mode, state, None, self.rng, GAP)
            if sample:
                break
        else:
            sample = self.g.exact(self.mode, state, None)
        if sample:
            idx = len(self.samples)
            self.samples.append(sample)
        elif sample is None:
            self.pending.append(key)
            idx = None
        else:
            idx = False
        self.cache[key] = idx
        return idx

    def patterns(self):
        patterns = {}
        for word in product(*(self.table[i] for i in FOCUS)):
            bits = {i: self.table[i][x] for i, x in zip(FOCUS, word, strict=True)}
            idx = self.accept(bits)
            if type(idx) is int:
                patterns["".join(word)] = idx
        self.results["patterns"] = patterns
        return patterns

    def by_step(self):
        steps = {}
        for j in range(9):
            opts = {}
            for d in members(self.state[3][j]):
                idx = self.accept({j: 1 << d})
                if type(idx) is int:
                    opts[AZ[d]] = idx
            steps[j + 1] = opts
        self.results["steps"] = steps
        self.results["sites"] = {
            i + 1: "".join(
                sorted(
                    x
                    for x, bits in self.table[i].items()
                    if any((1 << NUM[d]) & bits for d in steps[i % 9 + 1])
                )
            )
            for i in FREE
        }

    def longest(self):
        candidates = []
        for i in FREE:
            masks = self.state[3].copy()
            for j in range(i, len(POS)):
                if j in PUBLIC:
                    break
                masks[j % 9] &= ~self.table[j].get(".", 0)
                if not masks[j % 9]:
                    break
                candidates.append((j - i + 1, i, j))
        windows = {}
        limit = 0
        for length, i, j in sorted(candidates, reverse=True):
            if length < limit:
                break
            idx = self.accept({u: ~self.table[u].get(".", 0) for u in range(i, j + 1)})
            if type(idx) is int:
                windows[i + 1] = idx
                limit = length
        self.results["longest"] = {"length": limit, "starts": windows}

    def gap(self, patterns):
        spans = sorted({s[2:5] for s in patterns})
        misses = min(s.count(".") for s in spans)
        domain = {}
        for s in spans:
            if s.count(".") != misses:
                continue
            required = {i: self.table[i][x] for i, x in zip(GAP, s, strict=True)}
            extra = {}
            for i, x in zip(GAP, s, strict=True):
                if x != ".":
                    continue
                opts = {}
                for z in AZ:
                    if z in SPARE and z != SPARE[0]:
                        continue
                    idx = self.accept(required, {i: z})
                    if type(idx) is int:
                        opts[z] = idx
                extra[i + 1] = opts
            domain[s] = extra
        self.results["gap"] = {"all": spans, "best": domain, "misses": misses}
        self.results["middle_max"] = max(len(part) for p in patterns for part in p[1:8].split("."))

    def run(self, front):
        self.results["holdout"] = holdout(self.g, self.mode, front)
        patterns = self.patterns()
        if patterns:
            self.by_step()
            self.longest()
            self.gap(patterns)
        self.results["pending"] = self.pending
        return self.results


def main():
    data, truth = inputs()
    results = {"seed": SEED, "cases": {}}
    keys = {
        "direction": "左から右、先頭行の送り0。Bは各列の使用した平文字を辞書順に並べたときの基本出力。dはAを0とする送り。二字組の出力は平文対の初出順。",
        "truth": truth,
        "cases": {},
    }
    for name, c in data.items():
        grid = Grid(c, 9)
        front = possibilities(grid, FIRST)
        lookup = possibilities(grid, PUBLIC)
        samples = []
        case = {"cipher": c, "conditions": {}}
        for mode in MODES:
            obj = Trial(grid, lookup, mode, samples).run(front)
            case["conditions"][mode.label] = obj
            print(
                name,
                mode.label,
                len(obj["patterns"]),
                list(obj.get("gap", {}).get("best", {})),
                obj.get("middle_max"),
                obj.get("longest"),
                len(obj["pending"]),
                flush=True,
            )
        print(name, len(samples), grid.sat[:6], len(grid.sat), flush=True)
        keys["cases"][name] = {
            "samples": samples,
            "pair_outputs": "".join(grid.reps),
            "last": c[-1],
        }
        results["cases"][name] = case
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
    text = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).replace('{"pt":', '\n{"pt":')
    (HERE / "examples.json").write_text(text + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
