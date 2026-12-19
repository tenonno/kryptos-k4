"""H234の必要条件と全長の構成を、英文の上位に限定して使う。"""

from collections import Counter

from .common import AREAS, AZ, BLANKS, KNOWN, SEED, P, Problem, np, unpack
from .language import MAX_LATIN, TOP


class Latin:
    def __init__(self, c):
        self.c = c
        self.cache = {}
        self.witnesses = []
        model = Problem(c, P, True, True, "both", KNOWN).prepare()
        self.base = not isinstance(model, str)
        self.singles = {}
        self.columns = {}
        if not self.base:
            return
        self.links = tuple(
            next(
                (i - 34 for i in range(34, 47) if model.roots[i] == model.roots[j]), 99
            )
            for j in BLANKS["last"]
        )
        for i in sorted(set(BLANKS["long"]) | set(BLANKS["last"])):
            self.columns[i + 1] = {x: self.check({i: x}) for x in AZ}
            self.singles[i] = "".join(
                x
                for x, v in self.columns[i + 1].items()
                if v == "pending" or not isinstance(v, str)
            )

    def check(self, added):
        if not self.base:
            return "base"
        assert all(i not in KNOWN or KNOWN[i] == x for i, x in added.items())
        key = tuple(sorted((i, x) for i, x in added.items() if i not in KNOWN))
        if key in self.cache:
            return self.cache[key]
        state = Problem(self.c, P, True, True, "both", KNOWN | added).prepare()
        if isinstance(state, str):
            self.cache[key] = state
            return state
        w = state.sample(SEED + len(self.cache), lambda t: True)
        if w is None:
            ans = "pending"
        else:
            ans = len(self.witnesses)
            w["starts"] = [0, 1]
            w["given"] = {i + 1: x for i, x in key}
            self.witnesses.append(w)
        self.cache[key] = ans
        return ans

    def pick(self, area, values, given=None):
        if not self.base:
            return {"reason": "impossible", "top": []}
        a, _b, _ = AREAS[area]
        required = given or {}
        alphabet = [self.singles[i] for i in BLANKS[area]]
        state = Problem(self.c, P, True, True, "both", KNOWN | required).prepare()
        assert not isinstance(state, str)
        for j, i in enumerate(BLANKS[area]):
            t = state.roots[i]
            if t in state.fixed:
                alphabet[j] = state.fixed[t]
        codes = np.array([0], dtype=np.int64)
        for chars in alphabet:
            codes = (
                codes[:, None] * 26 + np.array([AZ.index(x) for x in chars])
            ).ravel()
        order = codes[np.argsort(-values[codes], kind="stable")]
        records = []
        pending = []
        rejected = Counter()
        tested = 0
        for code in order[:MAX_LATIN]:
            tested += 1
            text = unpack(code, area)
            key = self.check(required | dict(enumerate(text, a)))
            if isinstance(key, str):
                rejected[key] += 1
                if key == "pending":
                    pending.append(text)
                continue
            records.append(
                {"text": text, "english": float(values[code]), "witness": key}
            )
            if len(records) == (1 if given else TOP):
                break
        return {
            "top": records,
            "tested": tested,
            "rejected": dict(rejected),
            "pending": pending,
            "finished": not pending
            and (tested == len(order) or len(records) == (1 if given else TOP)),
        }

    def info(self):
        return {
            "base": self.base,
            "single": self.columns,
            "states": len(self.cache),
            "confirmed": len(self.witnesses),
            "pending": [k for k, v in self.cache.items() if v == "pending"],
        }
