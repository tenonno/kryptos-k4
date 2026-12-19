"""H251　共有する平文字の変数、禁則、隣接位置を作り、観測した部分表を補完する。"""

import gzip
import json
import os
import subprocess
from pathlib import Path
from random import Random
from time import perf_counter

import numpy as np

from experiments.position36_parity.run import fill_rows
from experiments.width_domains.filters import (
    AZ,
    CT,
    FULL,
    OTHER,
    PUBLIC,
    STYLES,
    N,
    U,
    domains,
    moves,
)
from experiments.width_linked_digraph.model import Problem, valid
from experiments.width_markov.constraints import material

HERE = Path(__file__).resolve().parent
BIN = HERE.parents[1] / "target" / ("h251.exe" if os.name == "nt" else "h251")
SEED = 25141
EXTRA = 12


def compile_engine():
    BIN.parent.mkdir(exist_ok=True)
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2021",
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            str(HERE / "engine.rs"),
            "-o",
            str(BIN),
        ],
        check=True,
    )


def fixtures():
    items = []
    with gzip.open(HERE.parent / "width_contacts" / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    for style in STYLES:
        seen = set()
        for k, t in enumerate(bank):
            if t["style"] != style or t["regime"] != "distinct" or t["pg_id"] in seen:
                continue
            seen.add(t["pg_id"])
            items.append((k, t))
            if len(seen) == EXTRA:
                break
        assert len(seen) == EXTRA
    return items


def mask(a):
    return sum(1 << AZ.index(x) for x in a)


class Design:
    def __init__(self, code, style, model):
        self.code = code
        self.style = style
        w, starts = STYLES[style]
        self.w = w
        self.starts = starts
        state = Problem(code, w, True, True, style.rstrip("0123456789"), PUBLIC).prepare()
        assert not isinstance(state, str)
        self.state = state
        labels, allowed, _ = domains(code, style)
        self.bins = moves(code, style, labels)
        self.labels = labels
        self.allowed = allowed
        self.roots = sorted(set(labels))
        self.idx = [self.roots.index(i) for i in labels]
        self.q = [(i + 1 + AZ.index(code[i])) % 2 for i in range(N)]
        self.prefix = " ".join(str(v) for v in np.log(model.ravel() * 26))
        self.seeds = {}
        self.key = [state.key[i % w] for i in range(N)]
        self.used = {
            i: [j for j in self.roots if i != j and (code[i] == code[j] or self.key[i] == self.key[j])]
            for i in self.roots
        }
        pairs = []
        for s in starts:
            seen = set()
            for i in range(s, N - 1, 2):
                y = code[i : i + 2]
                if y not in seen:
                    pairs.append((s, self.idx[i], self.idx[i + 1]))
                seen.add(y)
        self.pairs = pairs
        self.model = model
        self.fields = [self.header(False), self.header(True)]

    def header(self, relaxed):
        fields = [len(self.roots), self.prefix, *self.idx, len(OTHER), *(AZ.index(x) for x in OTHER)]
        for i in self.roots:
            neighbours = [] if relaxed else self.used[i]
            fields.extend(
                [self.q[i], mask(self.allowed[i]), len(neighbours), *(self.idx[j] for j in neighbours)]
            )
        pairs = [] if relaxed else self.pairs
        fields.append(len(pairs))
        for row in pairs:
            fields.extend(row)
        return " ".join(map(str, fields))

    def begin(self, seed, n):
        if (seed, n) in self.seeds:
            return self.seeds[seed, n]
        rng = Random(seed)
        out = []
        for trial in range(10000):
            u = self.state.construct(rng)
            if not u:
                continue
            text, key, _, _, odd = u
            assert key == self.state.key
            out.append(" ".join(map(str, [mask(odd), *(AZ.index(text[i]) for i in self.roots)])))
            if len(out) == n:
                self.seeds[seed, n] = " ".join(out)
                return self.seeds[seed, n]
        raise ValueError(("initial", self.style, len(out), n))

    def inputs(self, seed, steps, burn, count, order=FULL, relaxed=False):
        fields = [seed, steps, burn, count, self.fields[int(relaxed)], len(U)]
        for i in U:
            fields.extend([self.idx[order[i - 1]] if i - 1 in U else N, self.idx[order[i]]])
        fields.append(self.begin(seed, steps + 1))
        return " ".join(map(str, fields))

    def encrypt(self, text, odd, salt=0):
        partial = [{} for _ in self.state.rows]
        for k, y, x in zip(self.key, self.code, text, strict=True):
            assert partial[k].setdefault(y, x) == x
        for trial in range(1000):
            if fill_rows(partial, [], {}, True, Random(salt + trial)) is not None:
                tab = "".join("".join(sorted(row, key=row.get)) for row in partial)
                starts = [s for s in (0, 1) if valid(self.code, text, s)]
                assert set(starts) >= set(self.starts)
                return {
                    "pt": text,
                    "tab": tab,
                    "key": "".join(AZ[k] for k in self.state.key),
                    "starts": starts,
                    "odd": "".join(x for j, x in enumerate(AZ) if odd >> j & 1),
                    "trial": 1,
                    "salt": salt + trial,
                }
        raise ValueError("fill failed")

    def sample(self, seed, steps, burn, count, order=FULL, relaxed=False):
        assert count % 8 == 0 and steps % 4 == 0
        arg = self.inputs(seed, steps, burn, count, order, relaxed)
        out = subprocess.run(
            [str(BIN)], input=arg, text=True, stdout=subprocess.PIPE, check=True
        ).stdout.splitlines()
        text, odd, best = out[0].split()
        mean, sq, swaps, blocks, dist, pairs = map(json.loads, out[1:])
        mean = np.array(mean) / count
        sd = np.sqrt(np.maximum(np.array(sq) / count - mean**2, 0))

        def simpson(t):
            return float((t[0] + t[-1] + 4 * t[1::2].sum() + 2 * t[2:-1:2].sum()) / (3 * (len(t) - 1)))

        probs = np.array(dist) / count
        assert np.allclose(probs.sum(axis=1), 1) and sum(pairs) == count
        stats = {
            "seed": seed,
            "logZ": simpson(mean),
            "coarse": simpson(mean[::2]),
            "means": mean.tolist(),
            "sd": sd.tolist(),
            "exchange": (2 * np.array(swaps) / count).tolist(),
            "blocks": (8 * np.array(blocks) / count).tolist(),
            "best41": AZ[int(probs[40].argmax())],
            "A": probs[40, 0],
            "peak": float(best),
            "marginals": probs[U].tolist(),
            "pairs": pairs,
        }
        # 検算用の緩和条件は全長の表に対応しないので平文候補にはしない。
        if not relaxed:
            stats["example"] = self.encrypt(text, int(odd), seed)
        return stats


def main():
    compile_engine()
    model, _ = material()
    for s in STYLES:
        z = Design(CT, s, model)
        for relaxed in (False, True):
            t = perf_counter()
            r = z.sample(SEED, 12, 96, 512, relaxed=relaxed)
            print(
                s,
                relaxed,
                round(perf_counter() - t, 3),
                r["logZ"],
                r["coarse"],
                r["A"],
                min(r["exchange"]),
                flush=True,
            )
    print("fixtures", len(fixtures()))


if __name__ == "__main__":
    main()
