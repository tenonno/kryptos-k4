"""H241　列の送りと、二つの異なる区切りから必要になる等号・不等号を伝播する。"""

from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from experiments.anchors_progression_range.columns import Grid, join, members
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 24114
N, M = len(CT), len(AZ)
POS = range(N)
FRONT, HELD = [dict(enumerate(text, i)) for i, text in sorted(CRIBS.items())]
SIDES = (1, 2)
PAIRS = {s: tuple(range(s - 1, N - 1, 2)) for s in SIDES}
VIEWS = {
    "joint": (3, 3),
    "first_plus": (3, 1),
    "second_plus": (3, 2),
    "repeat": (3, 0),
    "first": (1, 1),
    "second": (2, 2),
    "free": (0, 0),
}
CHECKS = {
    "36O": {35: "O"},
    "36I": {35: "I"},
    "78N": {77: "N"},
    "LAN": dict(enumerate("LAN", 39)),
    "URP": dict(enumerate("URP", 36)),
    "OURPLANS": dict(enumerate("OURPLANS", 35)),
    "IO": {37: "I", 38: "O"},
    "both_L": {46: "L", 78: "L"},
}


@dataclass(frozen=True)
class Rule:
    parity: bool
    limit: int
    view: str

    @property
    def name(self):
        return ("p" if self.parity else "n") + ("3" if self.limit == 3 else "a") + "_" + self.view

    def accepts(self, key):
        equal, unique = VIEWS[self.view]
        return (
            key["max"] <= self.limit
            and (key["odd"] or not self.parity)
            and (key["eq"] & equal) == equal
            and (key["bij"] & unique) == unique
        )

    def shifts(self, width):
        return [
            d
            for d in range(M)
            if min(d, M - d) <= self.limit and (not self.parity or (d - width) % 2 == 0)
        ]


def rules(w):
    for even, limit in ((True, 3), (True, 13), (False, 3), (False, 13)):
        for view in VIEWS:
            if (w == 9 and view != "free") or view in ("first", "second", "joint"):
                yield Rule(even, limit, view)


def repeats(cipher, s):
    seen = {}
    for i in PAIRS[s]:
        k = seen.setdefault(cipher[i : i + 2], i)
        if i != k:
            yield k, i
            yield k + 1, i + 1


def quality(pt, cipher):
    eq = bij = 0
    for s in SIDES:
        edges = {(pt[i : i + 2], cipher[i : i + 2]) for i in PAIRS[s]}
        if len({y for _, y in edges}) == len(edges):
            eq += s
            if len({x for x, _ in edges}) == len(edges):
                bij += s
    return eq, bij


def anchors(given):
    first = {}
    for i, x in given.items():
        yield i, first.setdefault(x, i)


class Engine(Grid):
    def __init__(self, c, w):
        super().__init__(c, w)
        self.links = {s: list(repeats(c, s)) for s in SIDES}
        self.representatives = {s: list({c[i : i + 2]: i for i in PAIRS[s]}.values()) for s in SIDES}

    def prepare(self, rule, given, ne=None, extra=()):
        eq, bij = VIEWS[rule.view]
        roots = list(POS)
        for i, k in anchors(given):
            join(roots, i, k)
        for i, k in extra:
            join(roots, i, k)
        for s in SIDES:
            if eq & s:
                for i, k in self.links[s]:
                    join(roots, i, k)
        labels = {x: self.q[i] for i, x in given.items()}
        if rule.parity and any(list(labels.values()).count(k) > 13 for k in (0, 1)):
            return "capacity"
        masks = [sum(1 << d for d in rule.shifts(self.w))] * self.w
        while True:
            fixed = {}
            for i, x in given.items():
                if fixed.setdefault(roots[i], x) != x:
                    return f"fixed_{i + 1}"
            if rule.parity and any(self.q[i] != self.q[roots[i]] for i in POS):
                return "parity"
            diff = set()
            if ne:
                a, b = (roots[i] for i in ne)
                if a == b:
                    return "equal"
                diff.add((a, b))
                diff.add((b, a))
            # 一方の表に現れる異なる刻字対だけを比べる。二表の間には制約を置かない。
            for s in SIDES:
                if not (bij & s):
                    continue
                for off in (0, 1):
                    pools = defaultdict(dict)
                    for i in self.representatives[s]:
                        left, right = roots[i + off], roots[i + 1 - off]
                        a = pools[left].setdefault(right, i)
                        if a != i:
                            return f"collision_{s}_{a + 1}_{i + 1}"
                    for pool in pools.values():
                        for a, b in combinations(pool, 2):
                            diff.add((a, b))
                            diff.add((b, a))
            merged = []
            for k, tests in enumerate(self.matches):
                mask = masks[k]
                for i, j, allow in tests:
                    a, b = roots[i], roots[j]
                    if a == b:
                        mask &= allow
                    elif (a in fixed and b in fixed) or (a, b) in diff:
                        mask &= ~allow
                    if not mask:
                        return f"column_{k + 1}_{i + 1}_{j + 1}"
                masks[k] = mask
                for i, j, allow in tests:
                    if roots[i] != roots[j] and mask & ~allow == 0:
                        merged.append((i, j))
            if not merged:
                return roots, fixed, labels, masks
            for i, j in merged:
                join(roots, i, j)

    def witness(self, rule, state, rng, avoid=(), ne=None):
        parent, known, labels, masks = state
        roots = parent.copy()
        shifts = []
        for j, mask in enumerate(masks):
            picks = members(mask)
            if avoid and len(picks) > 1:
                scores = [0] * M
                for i, k in avoid:
                    if i % self.w == k % self.w == j:
                        for d in picks:
                            scores[d] += int(
                                (self.code[k] - self.code[i] - (k - i) // self.w * d) % M == 0
                            )
                minimum = min(scores[d] for d in picks)
                picks = [d for d in picks if scores[d] == minimum]
            shifts.append(rng.choice(picks))
        locations = {}
        cells = []
        for i, y in enumerate(self.code):
            col = i % self.w
            cell = (y - i // self.w * shifts[col]) % M
            cells.append(cell)
            join(roots, i, locations.setdefault((col, cell), i))
        fixed = {}
        for r, x in known.items():
            if fixed.setdefault(roots[r], x) != x:
                return None
        places = defaultdict(dict)
        for i, r in enumerate(roots):
            if places[r].setdefault(i % self.w, cells[i]) != cells[i]:
                return None
        if ne and roots[ne[0]] == roots[ne[1]]:
            return None
        discourage = defaultdict(set)
        for i, j in avoid:
            discourage[roots[i]].add(roots[j])
            discourage[roots[j]].add(roots[i])
        words = defaultdict(list)
        for s in SIDES:
            if VIEWS[rule.view][1] & s:
                for i in self.representatives[s]:
                    a, b = roots[i], roots[i + 1]
                    words[a].append((s, a, b))
                    if b != a:
                        words[b].append((s, a, b))
        odd = self.odd(labels) if rule.parity else set()
        pools = [[x for x in AZ if not rule.parity or (x in odd) == g] for g in (0, 1)]
        order = list(places)
        rng.shuffle(order)
        order.sort(key=lambda u: (u not in fixed, -len(places[u]), -len(words[u])))
        used = [set() for _ in masks]
        filled = {}
        read = set()
        forbidden = tuple(roots[i] for i in ne) if ne else ()
        for r in order:
            if r in fixed:
                choices = [fixed[r]]
            else:
                choices = pools[self.q[r]].copy()
                rng.shuffle(choices)
                if r in discourage:
                    unwanted = {filled.get(u) for u in discourage[r]}
                    choices.sort(key=unwanted.__contains__)
            for x in choices:
                if any(x in used[j] for j in places[r]):
                    continue
                if r in forbidden and any(x == filled.get(u) for u in forbidden):
                    continue
                filled[r] = x
                new = set()
                for side, a, b in words[r]:
                    if a not in filled or b not in filled:
                        continue
                    token = (side, filled[a], filled[b])
                    if token in new or token in read:
                        break
                    new.add(token)
                else:
                    read.update(new)
                    for j in places[r]:
                        used[j].add(x)
                    break
            else:
                return None
        return self.encode("".join(filled[u] for u in roots), shifts)

    def encode(self, pt, d):
        proof = self.pack(pt, d)
        eq, bij = quality(pt, self.c)
        assert bool(bij & 1) == proof.pop("pairs")
        # 使用する平文対を辞書順に並べ、対応する刻字対の列と単字の加算量を残す。
        for side in SIDES:
            if bij & side:
                pairs = {pt[i : i + 2]: self.c[i : i + 2] for i in PAIRS[side]}
                edge = N - 1 if side == 1 else 0
                delta = (self.code[edge] - AZ.index(pt[edge])) % M
                proof[str(side)] = AZ[delta] + "".join(pairs[k] for k in sorted(pairs))
        return proof | {"max": max(min(v, M - v) for v in d), "eq": eq, "bij": bij}

    def exact_witness(self, rule, state, ne):
        # 構成に失敗した場合の探索。反復同士は既に同じ変数を共有する。
        from ortools.sat.python import cp_model

        roots, fixed, labels, masks = state
        odd = self.odd(labels)
        m = cp_model.CpModel()
        variables = {}
        for u in sorted(set(roots)):
            names = [
                i
                for i, x in enumerate(AZ)
                if fixed.get(u, x) == x and (not rule.parity or (x in odd) == self.q[u])
            ]
            assert names
            variables[u] = m.new_int_var_from_domain(cp_model.Domain.from_values(names), "")
        text = [variables[u] for u in roots]
        if ne:
            m.add(text[ne[0]] != text[ne[1]])
        switches = []
        for tests, mask in zip(self.matches, masks, strict=True):
            chosen = {d: m.new_bool_var("") for d in members(mask)}
            m.add_exactly_one(chosen.values())
            switches.append(chosen)
            for i, k, yes in tests:
                if roots[i] == roots[k]:
                    continue
                both = yes & mask
                if not both:
                    m.add(text[i] != text[k])
                else:
                    flag = m.new_bool_var("")
                    m.add(flag == sum(chosen[d] for d in members(both)))
                    m.add(text[i] == text[k]).only_enforce_if(flag)
                    m.add(text[i] != text[k]).only_enforce_if(~flag)
        for s in SIDES:
            if VIEWS[rule.view][1] & s:
                m.add_all_different([M * text[i] + text[i + 1] for i in self.representatives[s]])
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = SEED
        solver.parameters.max_time_in_seconds = 5
        status = solver.solve(m)
        self.sat.append(solver.status_name(status))
        if status in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            d = [next(i for i, b in group.items() if solver.value(b)) for group in switches]
            return self.encode("".join(AZ[solver.value(v)] for v in text), d)
        if status == cp_model.INFEASIBLE:
            return "unsat"
        raise RuntimeError(self.w, rule, ne, self.sat[-1])

    def get(self, rule, state, rng, avoid=(), ne=None):
        if isinstance(state, str):
            return state
        for turn in range(128):
            sample = self.witness(rule, state, rng, avoid if turn < 20 else (), ne)
            if sample is not None:
                assert rule.accepts(sample)
                return sample
        return self.exact_witness(rule, state, ne)
