"""列ごとの一定送り。候補送りによる等号の伝播と全長の鍵の構成。"""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations

from ortools.sat.python import cp_model

from k4.data import K4_CIPHERTEXT, STD_ALPHABET

AZ = STD_ALPHABET
N, M = len(K4_CIPHERTEXT), len(AZ)
POS = range(N)
BLOCKS = range(0, N - 1, 2)
NUM = {x: i for i, x in enumerate(AZ)}
SEED = 18636


@dataclass(frozen=True)
class Mode:
    parity: bool
    pairs: bool
    limit: int
    nonzero: bool = False

    @property
    def label(self):
        prefix = (
            ("both" if self.pairs else "parity") if self.parity else ("pairs" if self.pairs else "base")
        )
        scope = "small" if self.limit == 3 else "all"
        return prefix + "_" + scope + ("_nz" if self.nonzero else "")

    def steps(self, width):
        return tuple(
            d
            for d in range(M)
            if (not self.parity or d % 2 == width % 2)
            and (not self.nonzero or d)
            and min(d, M - d) <= self.limit
        )


MODES = [
    Mode(q, b, limit, nz)
    for q, b, nz in [
        (True, True, True),
        (True, True, False),
        (True, False, False),
        (False, True, False),
        (False, False, False),
    ]
    for limit in (3, M // 2)
]


def duplicate_positions(c):
    first = {}
    for i in BLOCKS:
        j = first.setdefault(c[i : i + 2], i)
        if i != j:
            yield i, j
            yield i + 1, j + 1


@lru_cache(None)
def equal_steps(gap, delta):
    return sum(1 << d for d in range(M) if (gap * d - delta) % M == 0)


@lru_cache(None)
def members(mask):
    return tuple(d for d in range(M) if mask >> d & 1)


def join(roots, i, j):
    u, v = roots[i], roots[j]
    if u == v:
        return False
    roots[:] = [u if x == v else x for x in roots]
    return True


class Grid:
    def __init__(self, c, w):
        self.c, self.w = c, w
        self.code = tuple(map(NUM.__getitem__, c))
        self.q = tuple((y + i + 1) % 2 for i, y in enumerate(self.code))
        self.matches = [
            [
                (i, j, equal_steps((j - i) // w, self.code[j] - self.code[i]))
                for i, j in combinations(range(k, N, w), 2)
            ]
            for k in range(w)
        ]
        self.duplicates = tuple(duplicate_positions(c))
        self.reps = list(dict.fromkeys(c[i : i + 2] for i in BLOCKS))
        self.sat = []

    def state(self, mode, given, eq, ne):
        w = self.w
        roots = list(POS)
        fixed = {}
        labels = {}
        by_x = {}
        for i, x in given.items():
            if mode.parity and labels.setdefault(x, self.q[i]) != self.q[i]:
                return None
            join(roots, i, by_x.setdefault(x, i))
        if mode.parity and max(list(labels.values()).count(b) for b in (0, 1)) > M // 2:
            return None
        if mode.pairs:
            for i, j in self.duplicates:
                join(roots, i, j)
        if eq:
            join(roots, *eq)
        masks = [sum(1 << d for d in mode.steps(w))] * w
        while True:
            fixed = {}
            for i, x in given.items():
                if fixed.setdefault(roots[i], x) != x:
                    return None
            if mode.parity and any(self.q[i] != self.q[roots[i]] for i in POS):
                return None
            diff = set()
            if ne:
                a, b = (roots[j] for j in ne)
                if a == b:
                    return None
                diff.update([(a, b), (b, a)])
            if mode.pairs:
                # 異なる刻字対の片方だけが同じ平文字ならもう片方は異なる。
                for h in (0, 1):
                    pairs = defaultdict(dict)
                    for i in BLOCKS:
                        a, b = roots[i + h], roots[i + 1 - h]
                        symbol = self.c[i : i + 2]
                        if pairs[a].setdefault(b, symbol) != symbol:
                            return None
                    for pool in pairs.values():
                        for a, b in combinations(pool, 2):
                            diff.update([(a, b), (b, a)])
            links = []
            for k, col in enumerate(self.matches):
                mask = masks[k]
                for i, j, ok in col:
                    a, b = roots[i], roots[j]
                    if a == b:
                        mask &= ok
                    elif (a in fixed and b in fixed) or (a, b) in diff:
                        mask &= ~ok
                if not mask:
                    return None
                masks[k] = mask
                for i, j, ok in col:
                    if roots[i] != roots[j] and not mask & ~ok:
                        links.append((i, j))
            if not links:
                return roots, fixed, labels, masks
            for i, j in links:
                join(roots, i, j)

    def odd(self, labels):
        need = M // 2 - sum(labels.values())
        names = [x for x in AZ if x not in labels]
        return {x for x, b in labels.items() if b} | set(names[:need])

    def fill(self, mode, state, ne, rng, prefer):
        parent, fixed, labels, masks = state
        roots = parent.copy()
        w = self.w
        ds = [rng.choice(members(mask)) for mask in masks]
        seen = {}
        ranks = []
        for i, y in enumerate(self.code):
            k = i % w
            v = (y - i // w * ds[k]) % M
            ranks.append(v)
            join(roots, i, seen.setdefault((k, v), i))
        mandatory = {}
        for j, x in fixed.items():
            if mandatory.setdefault(roots[j], x) != x:
                return None
        if ne and roots[ne[0]] == roots[ne[1]]:
            return None
        cells = defaultdict(list)
        cols = defaultdict(dict)
        for i, u in enumerate(roots):
            if cols[u].setdefault(i % w, ranks[i]) != ranks[i]:
                return None
            cells[u].append(i)
        odd = self.odd(labels) if mode.parity else set()
        pools = [[x for x in AZ if not mode.parity or (x in odd) == b] for b in (0, 1)]
        order = list(cells)
        rng.shuffle(order)
        priority = {roots[i] for i in prefer}
        order.sort(key=lambda u: (u not in mandatory, -len(cols[u]), u not in priority))
        used = [set() for _ in range(w)]
        plain = [""] * N
        enc = {}
        for u in order:
            if u in mandatory:
                choices = [mandatory[u]]
            else:
                choices = pools[self.q[u]].copy()
                rng.shuffle(choices)
                if u in priority:
                    choices.sort(key=set(fixed.values()).__contains__)
            for x in choices:
                if any(x in used[k] for k in cols[u]):
                    continue
                if ne and (
                    (u == roots[ne[0]] and plain[ne[1]] == x)
                    or (u == roots[ne[1]] and plain[ne[0]] == x)
                ):
                    continue
                if mode.pairs:
                    extra = {}
                    for i in cells[u]:
                        if i == N - 1:
                            continue
                        j = i ^ 1
                        y = x if roots[j] == u else plain[j]
                        if not y:
                            continue
                        token = x + y if i < j else y + x
                        h = min(i, j)
                        ct = self.c[h : h + 2]
                        if enc.get(token, ct) != ct or extra.setdefault(token, ct) != ct:
                            break
                    else:
                        enc.update(extra)
                        for i in cells[u]:
                            plain[i] = x
                        for k in cols[u]:
                            used[k].add(x)
                        break
                    continue
                for i in cells[u]:
                    plain[i] = x
                for k in cols[u]:
                    used[k].add(x)
                break
            else:
                return None
        return self.pack("".join(plain), ds)

    def pack(self, t, ds):
        """基本表の使用欄を各列の平文字の辞書順で保存する。"""
        cols = [{} for _ in ds]
        labels = {}
        q_ok = all((d - self.w) % 2 == 0 for d in ds)
        for i, x in enumerate(t):
            k = i % self.w
            v = (self.code[i] - i // self.w * ds[k]) % M
            assert cols[k].setdefault(x, v) == v
            if labels.setdefault(x, self.q[i]) != self.q[i]:
                q_ok = False
        assert all(len(set(row.values())) == len(row) for row in cols)
        q_ok &= all(list(labels.values()).count(b) <= M // 2 for b in (0, 1))
        pairs = {t[i : i + 2]: self.c[i : i + 2] for i in BLOCKS}
        pair_ok = len(pairs) == len(set(pairs.values())) == len(self.reps) and all(
            pairs[t[i : i + 2]] == self.c[i : i + 2] for i in BLOCKS
        )
        return {
            "pt": t,
            "d": "".join(AZ[d] for d in ds),
            "B": "".join(AZ[row[x]] for row in cols for x in sorted(row)),
            "odd": "".join(sorted(self.odd(labels))) if q_ok else "",
            "pairs": pair_ok,
        }

    def exact(self, mode, state, ne):
        """構成できなかった場合の検査。列内の全位置対を双方向に拘束する。"""
        roots, fixed, labels, masks = state
        odd = self.odd(labels)
        model = cp_model.CpModel()
        var = {}
        for u in sorted(set(roots)):
            choices = [
                j
                for j, x in enumerate(AZ)
                if (not mode.parity or (x in odd) == self.q[u]) and fixed.get(u, x) == x
            ]
            if not choices:
                return False
            var[u] = model.new_int_var_from_domain(cp_model.Domain.from_values(choices), "")
        text = [var[u] for u in roots]
        if ne:
            model.add(text[ne[0]] != text[ne[1]])
        switches = []
        for col, mask in zip(self.matches, masks, strict=True):
            bits = {d: model.new_bool_var("") for d in members(mask)}
            switches.append(bits)
            model.add_exactly_one(bits.values())
            options = {}
            for i, j, ok in col:
                if roots[i] == roots[j]:
                    continue
                sub = ok & mask
                if not sub:
                    model.add(text[i] != text[j])
                    continue
                if sub not in options:
                    options[sub] = model.new_bool_var("")
                    model.add(sum(bits[d] for d in members(sub)) == options[sub])
                active = options[sub]
                model.add(text[i] == text[j]).only_enforce_if(active)
                model.add(text[i] != text[j]).only_enforce_if(~active)
        if mode.pairs:
            symbols = {}
            for i in BLOCKS:
                token = self.c[i : i + 2]
                if token not in symbols:
                    v = model.new_int_var(0, M * M - 1, "")
                    symbols[token] = v
                    model.add(v == M * text[i] + text[i + 1])
            model.add_all_different(list(symbols.values()))
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.max_time_in_seconds = 5
        solver.parameters.random_seed = SEED
        status = solver.solve(model)
        self.sat.append(solver.status_name(status))
        if status == cp_model.INFEASIBLE:
            return False
        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
            return None
        ds = [next(d for d, b in bits.items() if solver.value(b)) for bits in switches]
        return self.pack("".join(AZ[solver.value(v)] for v in text), ds)

    def solve(self, mode, given, rng, prefer, eq=None, ne=None, fast=False):
        state = self.state(mode, given, eq, ne)
        if state is None:
            return False
        for _ in range(4 if fast else 128):
            answer = self.fill(mode, state, ne, rng, prefer)
            if answer is not None:
                return answer
        return None if fast else self.exact(mode, state, ne)
