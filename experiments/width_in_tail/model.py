"""H254　候補を暗号の表に入れ、未使用の平文字の一括改名でまとめる。"""

from collections import Counter
from math import comb

from experiments.width_linked_digraph.model import Problem, valid

from .common import AZ, BOTH, KNOWN, NUM, POS, PUBLIC, SEED, TAIL

SPARE = "".join(x for x in AZ if x not in PUBLIC.values())
LIMIT = {2: 26**2, len(TAIL): 5000, len(BOTH): 20000}


def canonical(text):
    fixed = {x: x for x in PUBLIC.values()}
    spare = iter(SPARE)
    result = []
    for x in text:
        if x not in fixed:
            fixed[x] = next(spare)
        result.append(fixed[x])
    return "".join(result)


def pins(text):
    return dict(zip(POS[len(text)], text, strict=True))


class Solver:
    def __init__(self, c, mode):
        self.c, self.mode = c, mode
        self.bits = [(i + 1 + NUM[x]) % 2 for i, x in enumerate(c)]
        self.tags = {x: self.bits[i] for i, x in PUBLIC.items()}
        self.checked = {}
        self.witness = {}
        self.attempts = Counter()
        self.opts = {}
        state = self.prepare({})
        self.reason = state if isinstance(state, str) else None
        if self.reason:
            return
        assert (
            state.roots[44] == state.roots[92]
            and state.roots[45] == state.roots[77] == state.roots[93]
        )
        assert state.roots[46] == state.roots[78]
        for i in (*TAIL, 42):
            allowed = KNOWN[mode].get(i, AZ)
            self.opts[i] = "".join(
                x for x in allowed if not isinstance(self.prepare({i: x}), str)
            )

    def prepare(self, extra):
        assert all(KNOWN[self.mode].get(i, x) == x for i, x in extra.items())
        return Problem(
            self.c, 16, True, True, self.mode, KNOWN[self.mode] | extra
        ).prepare()

    def splits(self, s):
        colors = self.tags.copy()
        for i, x in pins(s).items():
            if colors.setdefault(x, self.bits[i]) != self.bits[i]:
                return 0
        need = 13 - sum(colors.values())
        return comb(26 - len(colors), need) if need >= 0 else 0

    def check(self, s):
        key = canonical(s)
        if key in self.checked:
            return self.checked[key]
        state = self.prepare(pins(key))
        if isinstance(state, str):
            label = state
        elif self.attempts[len(key)] >= LIMIT[len(key)]:
            label = "budget"
        else:
            self.attempts[len(key)] += 1
            w = state.sample(SEED, lambda _: True)
            if w is None:
                label = "pending"
            else:
                label = "ok"
                w["starts"] = [s for s in (0, 1) if valid(self.c, w["pt"], s)]
                assert int(self.mode == "second") in w["starts"]
                self.witness[key] = w
        self.checked[key] = label
        return label

    def proof(self):
        c = self.c
        return {
            "codes": [
                "".join(dict.fromkeys(c[i : i + 2] for i in range(s, 96, 2)))
                for s in (0, 1)
            ],
            "single": [c[-1], c[0]],
            "checks": self.checked,
            "examples": self.witness,
        }
