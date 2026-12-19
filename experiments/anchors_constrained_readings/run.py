"""H229　9列による同じ得点で、先頭と2字目のそれぞれに二字組での構成を求める。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.anchors_long_readings.run import (
    AZ,
    CAP,
    NAMES,
    PINS,
    TOP,
    Grid,
    Mode,
    Search,
    continuation,
    language,
    np,
    render,
    samples,
    scores,
)
from experiments.anchors_our_plan.language import spell
from experiments.anchors_second.run import invert, pack

HERE = Path(__file__).resolve().parent
SEED = 22935
LIMIT = 5000


def limits(ct, start, x):
    # 同じ刻字対が既知側にあれば、同じ半分に同じ文字を要求する。
    value = {}
    for i, ch in (PINS | {34: x}).items():
        j = i - (i - start) % 2
        if j < 0 or j >= 96:
            continue
        key = (ct[j : j + 2], i - j)
        if value.setdefault(key, ch) != ch:
            return np.zeros(676, dtype=bool)
    allowed = np.ones(676, dtype=bool)
    for i in (42, 43):
        j = i - (i - start) % 2
        letter = value.get((ct[j : j + 2], i - j))
        if letter:
            target = np.arange(676) // 26 if i == 42 else np.arange(676) % 26
            allowed &= target == AZ.index(letter)
    return allowed


class Candidate:
    def __init__(self, ct, start, k, bank, rng):
        self.ct = ct
        self.grid = Grid(ct[::-1] if start else ct, 9)
        self.start = start
        self.mode = Mode(True, True, 3 if k == 1 else 13)
        self.keys = {}
        self.bank = bank
        self.rng = rng
        self.single = {}
        for x in AZ:
            self.single[x] = self.solve(x)
        self.mask = np.stack(
            [
                limits(ct, start, x) if isinstance(self.single[x], int) else np.zeros(676, bool)
                for x in AZ
            ]
        )

    def solve(self, word):
        if word in self.keys:
            return self.keys[word]
        pins = PINS | dict(enumerate(word, 34))
        result = self.grid.solve(self.mode, invert(pins) if self.start else pins, self.rng, [])
        if result is None:
            ref = "pending"
        elif not result:
            ref = "no"
        else:
            ref = len(self.bank)
            self.bank.append(pack(self.ct, result) if self.start else result)
        self.keys[word] = ref
        return ref


def suffix_bound(model):
    # 40〜44で5記号以上。観測前の履歴は次の2文字の分布に影響しない。
    limits = np.zeros((676, 676))
    for pair in range(676):
        suffix = "".join(PINS[i] for i in range(39, 42)) + spell(pair, 2)
        for mask in range(16):
            h = 0
            for j, x in enumerate(suffix):
                if j and (mask >> (j - 1)) & 1:
                    h = model.next[h, 26]
                h = model.next[h, AZ.index(x)]
            b = model.next[h, 26]
            dist = model.p[h, :26, None] * model.future[1][model.next[h, :26]]
            dist += model.p[h, 26] * model.p[b, :26, None] * model.future[1][model.next[b, :26]]
            np.maximum(limits[pair], dist.ravel(), out=limits[pair])
    return limits


class WithPairs(Search):
    def __init__(self, code, extend, start, bank, rng, bounds):
        super().__init__(code, extend)
        self.tighter = np.zeros((3, 26, 676))
        envelope = bounds[:, self.right].copy()
        for k in (1, 2):
            for x in range(26):
                self.tighter[k, x] = np.max(envelope * self.rates[k, x, self.right], axis=1)
        ct = "".join(AZ[y] for y in code)
        self.targets = {k: Candidate(ct, start, k, bank, rng) for k in (1, 2)}

    def visit(self, x, left, right, probs, rows, cols):
        for k, item in self.targets.items():
            keep = item.mask[x, right]
            if not keep.any():
                continue
            raw = probs * rows[k, :, None] * (cols[k] * keep)
            bound = raw * self.tighter[k, (left // 676)[:, None], right]
            bar = self.best[k][:, 0].min() if len(self.best[k]) > self.capacity else 0.0
            i, j = np.nonzero(bound > bar)
            key = (x * 26**3 + left[i].astype(np.int64)) * 676 + right[j]
            self.insert(k, bound[i, j], key, raw[i, j])

    def rank(self, k, words):
        item = self.targets[k]
        recovered = [w for w in words if isinstance(item.solve(w), int)]
        top = []
        checked = 0
        n = 0
        bound = 0.0
        hit = False
        for upper, key, mass in sorted(self.best[k].tolist(), reverse=True):
            if n >= self.capacity or (len(top) == TOP and -top[-1][0] > upper * (1 + 1e-11)):
                bound = upper
                break
            head, pair = divmod(int(key), 676)
            x, tri = divmod(head, 26**3)
            word = render(x, tri, pair)
            n += 1
            if not isinstance(item.solve(word), int):
                continue
            trial = self.extend_word(k, word, mass, 676)
            assert not trial or -trial[0][0] <= upper * (1 + 1e-11)
            for score, w in trial:
                if len(top) == TOP and -top[-1][0] > -score * (1 + 1e-11):
                    break
                if checked >= LIMIT:
                    hit = True
                    break
                if isinstance(item.solve(w), int):
                    top = sorted(top + [(score, w)])[:TOP]
                checked += 1
            if hit:
                bound = upper
                break
        done = (
            not hit
            and "pending" not in item.keys.values()
            and (bound == 0 or (len(top) == TOP and -top[-1][0] > bound * (1 + 1e-11)))
        )
        return {
            "leaders": {w: -v for v, w in top},
            "old": recovered,
            "keys": item.keys,
            "checked": n,
            "requests": checked,
            "bound": bound,
            "decided": done,
        }


def study(folder=HERE, corpus_model=None, capacity=CAP):
    rng = Random(SEED)
    trials = []
    bank = []
    front, back, model = language(context=True, model=corpus_model)
    extend = continuation(model)
    bounds = suffix_bound(model)
    source = json.loads((HERE.parent / "anchors_long_readings/results.json").read_text())
    for (origin, code, truth, idx), case in zip(samples(), source["trials"], strict=True):
        ct = "".join(AZ[y] for y in code)
        assert ct == case["cipher"] and origin == case["origin"]
        words = sorted(
            {w for s in case["scores"].values() for key in ("leaders", "old_best") for w in s[key]}
        )
        tests = [WithPairs(code, extend, start, bank, rng, bounds) for start in (0, 1)]
        for test in tests:
            test.capacity = capacity

        def visit(*args, tests=tests):
            for ex in tests:
                ex.visit(*args)

        scores(front, back, code, truth, visit)
        result = {}
        for stage, ex in zip(("first", "second"), tests, strict=True):
            for k in (1, 2):
                row = ex.rank(k, words)
                label = stage + "_" + NAMES[k]
                if origin == "actual":
                    print(label, len(row["old"]), list(row["leaders"].items())[:3], flush=True)
                result[label] = row
        trials.append({"origin": origin, "cipher": ct, "words": words, "index": idx, "scores": result})
        print(
            origin,
            [(v["checked"], v["requests"], v["decided"]) for v in result.values()],
            len(bank),
            flush=True,
        )
    obj = {
        "trials": trials,
        "alphabet": AZ,
        "width": 9,
        "first_position": 1,
        "initial_row": 0,
        "direction": "forward",
        "seed": SEED,
    }
    (folder / "results.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")
    (folder / "witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(bank, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    study()
