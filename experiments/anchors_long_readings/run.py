"""H227　44までの周辺重みから上限を作り、45〜46の全継続を必要な分だけ試す。"""

import gzip
import json
from functools import lru_cache
from pathlib import Path
from random import Random

from experiments.anchors_joint_readings.run import (
    AZ,
    NAMES,
    PINS,
    TOP,
    Grid,
    Mode,
    independent,
    np,
    render,
)
from experiments.anchors_our_plan.language import START, S, spell
from experiments.anchors_six.run import (
    COUNTS,
    END,
    column,
    joint_table,
    language,
    options,
    samples,
    scores,
)

HERE = Path(__file__).resolve().parent
SEED = 22745
CAP = 8192


def continuation(model):
    prefix = "".join(PINS[i] for i in range(START, 34))

    @lru_cache(8192)
    def extend(word):
        weights = model.visible(prefix + word)
        dist = np.zeros((26, 26))
        for h, mass in weights.items():
            s = model.next[h, S]
            for u, factor in ((h, mass), (s, mass * model.p[h, S])):
                dist += factor * model.p[u, :26, None] * model.future[1][model.next[u, :26]]
        assert abs(dist.sum() - 1) < 1e-11
        return dist.ravel()

    return extend


def rate(code):
    # 新しい2文字の表の重み。第9列は公開語で36 O が必ず成立する。
    # 第1列は37の指定を含む条件付き確率に変換して2回数えない。
    out = np.ones((3, 26, 676))
    for k in (0, 1):
        left = np.array(column(k, 44, code[44]))
        right = joint_table(code, k, 36)
        prev = np.array(column(k, 36, code[36]))[:, None]
        assert np.max(right - prev) < 1e-12
        right = np.divide(right, prev, where=prev > 0, out=np.zeros_like(right))
        out[k + 1] = left[END[0]] * right[:, END[1]]
    return out


class Search:
    capacity = CAP

    def __init__(self, code, extend):
        self.code = code
        self.extend = extend
        self.rates = rate(code)
        self.right, self.rightmask = options(END, [44, 45], code)
        self.ceiling = self.rates[:, :, self.right].max(axis=2)
        self.best = [np.empty((0, 3)) for _ in range(3)]

    def insert(self, k, a, keys, weights):
        mat = np.concatenate([self.best[k], np.column_stack((a, keys, weights))])
        if len(mat) > self.capacity + 1:
            idx = np.argpartition(-mat[:, 0], self.capacity)[: self.capacity + 1]
            mat = mat[idx]
        self.best[k] = mat

    def visit(self, x, left, right, probs, rows, cols):
        for k in range(3):
            raw = probs * rows[k, :, None] * cols[k]
            bound = raw * self.ceiling[k, left // 676, None]
            bar = self.best[k][:, 0].min() if len(self.best[k]) > CAP else 0.0
            i, j = np.nonzero(bound > bar)
            key = (x * 26**3 + left[i].astype(np.int64)) * 676 + right[j]
            self.insert(k, bound[i, j], key, raw[i, j])

    def extend_word(self, k, word, score, limit=TOP):
        values = np.array([AZ.index(x) for x in word]).reshape(10, 1)
        ids, masks = options(values, range(34, 44), self.code)
        assert len(ids) == 1
        prior = COUNTS[int(masks[0, 0]).bit_count(), int(masks[1, 0]).bit_count()]
        mix = masks | self.rightmask
        factors = COUNTS[np.bitwise_count(mix[0]), np.bitwise_count(mix[1])] / prior
        factors[mix[0] & mix[1] != 0] = 0
        assert max(factors) <= 1
        weights = self.extend(word)[self.right] * self.rates[k, values[2, 0], self.right] * factors
        return sorted(
            [
                (-float(weights[j] * score), word + spell(int(self.right[j]), 2))
                for j in np.argsort(-weights, kind="stable")[:limit]
                if weights[j] > 0
            ]
        )

    def finish(self, k, previous):
        old, share = next(iter(previous["leaders"].items()))
        saved = self.extend_word(k, old, share * previous["mass"])
        top = []
        n = 0
        bound = 0.0
        for upper, key, mass in sorted(self.best[k].tolist(), reverse=True):
            if n >= CAP or (len(top) == TOP and -top[-1][0] > upper * (1 + 1e-11)):
                bound = upper
                break
            head, pair = divmod(int(key), 676)
            x, tri = divmod(head, 26**3)
            word = render(x, tri, pair)
            trial = self.extend_word(k, word, mass)
            assert not trial or -trial[0][0] <= upper * (1 + 1e-11)
            top = sorted(top + trial)[:TOP]
            n += 1
        decided = len(top) == TOP and -top[-1][0] > bound * (1 + 1e-11)
        return {
            "leaders": {word: -v for v, word in top},
            "checked": n,
            "bound": bound,
            "decided": decided,
            "old": old,
            "old_best": {word: -v for v, word in saved[:3]},
        }


def main():
    rng = Random(SEED)
    previous = json.loads((HERE.parent / "anchors_joint_readings/results.json").read_text())
    front, back, model = language(context=True)
    extend = continuation(model)
    trials = []
    witnesses = []
    for (origin, code, truth, idx), case in zip(samples(), previous["trials"], strict=True):
        ct = "".join(AZ[y] for y in code)
        assert ct == case["cipher"] and origin == case["origin"]
        experiment = Search(code, extend)
        scores(front, back, code, truth, experiment.visit)
        grid = Grid(ct, 9)
        result = {}
        for k, name in enumerate(NAMES):
            row = experiment.finish(k, case["scores"][name])
            refs = {}
            for word in dict.fromkeys([*row["leaders"], *row["old_best"]]):
                pins = PINS | dict(enumerate(word, 34))
                w = (
                    independent(ct, pins)
                    if k == 0
                    else grid.solve(Mode(True, False, 3 if k == 1 else 13), pins, rng, [])
                )
                if w is None:
                    refs[word] = None
                else:
                    assert w
                    refs[word] = len(witnesses)
                    witnesses.append(w)
            row["keys"] = refs
            result[name] = row
            if origin == "actual":
                print(name, list(row["leaders"].items())[:4], row["old_best"], row["bound"], flush=True)
        trials.append({"origin": origin, "cipher": ct, "index": idx, "scores": result})
        print(
            origin, [(s["checked"], s["decided"]) for s in result.values()], len(witnesses), flush=True
        )
    d = {
        "trials": trials,
        "alphabet": AZ,
        "width": 9,
        "first_position": 1,
        "initial_row": 0,
        "direction": "forward",
        "seed": SEED,
    }
    (HERE / "results.json").write_text(json.dumps(d, indent=2) + "\n", encoding="utf8")
    (HERE / "witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(witnesses, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
