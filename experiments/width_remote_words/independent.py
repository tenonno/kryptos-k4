"""事後診断。H221の独立二字組の尤度を同じ観測位置・試料で計算する。"""

import gzip
import json
import math
from collections import Counter
from functools import cache
from hashlib import sha256

from experiments.anchors_pair_weight.likelihood import PADS, code, data, models
from experiments.width_remote_words.run import HERE, RUNS, panels, summarize
from k4.data import CRIB_CHARS, STD_ALPHABET


class Exact:
    def __init__(self, model):
        self.m = model
        self.mass = cache(self.mass)

    def mass(self, ordinary, halves, kind, old):
        # 2個目の片側観測に1種類を追加した後の多重度にする。
        if kind in (0, 1):
            halves = (halves[0] + int(kind == 0), halves[1] + int(kind == 1))
        elif kind == 2:
            counts = list(ordinary)
            if old:
                counts.remove(old)
            counts.append(old + 1)
            ordinary = tuple(sorted(counts, reverse=True))
        return self.m.sum(ordinary, halves) * PADS[len(ordinary) + self.m.labels]

    def likelihood(self, ct):
        names = {}
        slots = []
        missing = 0
        for i in self.m.positions:
            t = ct[i : i + 2]
            if t == "??":
                missing += 1
            elif "?" in t:
                slots.append((i, [code(t.replace("?", x)) for x in STD_ALPHABET]))
            else:
                names[i] = code(t)
        assert len(slots) in (0, 2)
        reps = len(names) - len(set(names.values()))
        # 公開に重なる欠損は最初の対で補完する。残り1組は多重度だけでまとめる。
        first, second = slots if slots else ((None, [None]), (None, [None]))
        total = 0
        fixed = self.m.fixed
        for x in first[1]:
            if x is not None:
                names[first[0]] = x
            a, b = [names[k] for k, _, _ in self.m.halves]
            if a in fixed or b in fixed or a == b:
                continue
            freq = Counter(names.values())
            weight = math.prod(
                self.m.counts[p] ** (freq.pop(c) - 1) for c, p in fixed.items()
            )
            hs = (freq.pop(a), freq.pop(b))
            ordinary = tuple(sorted(freq.values(), reverse=True))
            rest = 0
            for y in second[1]:
                if y is None:
                    rest += self.mass(ordinary, hs, -1, 0)
                elif y in fixed:
                    rest += self.m.counts[fixed[y]] * self.mass(ordinary, hs, -1, 0)
                elif y == a or y == b:
                    rest += self.mass(ordinary, hs, int(y == b), 0)
                else:
                    rest += self.mass(ordinary, hs, 2, freq[y])
            total += rest * weight
        if not total:
            return "structural", -math.inf, reps, 0, []
        free = len(ct) - len(CRIB_CHARS) - ct.count("?")
        scaled = (
            total
            * self.m.total**missing
            * len(STD_ALPHABET) ** (free - 1)
            / self.m.conditional
        )
        return "ok", math.log(scaled), reps, 0, []


def main():
    counts, _, _ = data()
    engines = [Exact(m) for m in models(counts)["full"]]
    cases = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))[
        "trials"
    ]
    main_result = json.loads((HERE / "results.json").read_text("utf8"))
    out = {}
    for name in RUNS:
        groups = panels(cases, name)
        hashes = {k: sha256("".join(v).encode()).hexdigest() for k, v in groups.items()}
        assert hashes == main_result["runs"][name]["sha256"]
        scores = {
            k: [tuple(m.likelihood(ct) for m in engines) for ct in rows]
            for k, rows in groups.items()
        }
        out[name] = summarize(scores, cases, hashes)
        for k, stats in out[name]["groups"].items():
            prior = main_result["runs"][name]["groups"][k]
            for field in (
                "status_by_alignment",
                "repeats_total",
                "repeats_by_alignment",
            ):
                assert json.loads(json.dumps(stats[field])) == prior[field]
        print(
            name,
            out[name]["actual"],
            out[name]["ratio"],
            out[name]["tails"],
            flush=True,
        )
    (HERE / "independent.json").write_text(
        json.dumps(out, indent=1, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    main()
