"""同じ順位表を使う列の間で法13の等式を解く。"""

from collections import defaultdict
from itertools import combinations

from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

M, N, W = len(AZ), len(CT), 9
R = M // 2
BLOCKS = range(0, N - 1, 2)
POS = range(N)
COL = [i % W for i in POS]
ROW = [i // W for i in POS]
PHASE = [(j + 1) % 2 for j in range(W)]
NUM = {x: i for i, x in enumerate(AZ)}
PAIRS = (44, 45, 92, 93)
ALL = tuple(range(R))
SMALL = (0, 1, R - 2, R - 1)
DIM = 2 * W
SEED = 19145


def assignments():
    return ["0" + f"{m:08b}" for m in range(1 << (W - 1))]


def expression(i, constant):
    # 変数は b の半分、送りの半分。最後の成分は定数項。
    v = [0] * (DIM + 1)
    v[COL[i]] = R - 1
    v[W + COL[i]] = (-ROW[i]) % R
    v[-1] = constant % R
    return v


def subtract(v, u, k=1):
    return [(a - k * b) % R for a, b in zip(v, u, strict=True)]


def solve(equations):
    rows = {}
    for line in equations:
        for j, row in rows.items():
            if line[j]:
                line = subtract(line, row, line[j])
        lead = next((j for j, x in enumerate(line) if x), None)
        if lead is None:
            continue
        if lead == DIM:
            return None
        f = pow(line[lead], -1, R)
        line = [v * f % R for v in line]
        for j, row in rows.items():
            if row[lead]:
                rows[j] = subtract(row, line, row[lead])
        rows[lead] = line
    return rows


def reduce_line(line, rows):
    for j, row in rows.items():
        if line[j]:
            line = subtract(line, row, line[j])
    return tuple(line)


def fixed(a, b):
    v = [0] * (DIM + 1)
    v[a] = 1
    v[-1] = (-b) % R
    return v


class Problem:
    def __init__(self, c, given, extra=()):
        self.c = c
        self.code = [NUM[x] for x in c]
        self.bits = [(y + i + 1) % 2 for i, y in enumerate(self.code)]
        self.constants = [
            (y - ROW[i] - PHASE[COL[i]] - self.bits[i]) // 2 % R for i, y in enumerate(self.code)
        ]
        self.forms = [expression(i, self.constants[i]) for i in POS]
        self.given = given
        self.labels = {}
        self.links = list(extra)
        by = {}
        for i in BLOCKS:
            j = by.setdefault(c[i : i + 2], i)
            if i != j:
                self.links.extend([(i, j), (i + 1, j + 1)])
        for i, x in given.items():
            self.labels[x] = self.bits[i]
            k = by.setdefault(x, i)
            if i != k:
                self.links.append((i, k))
        self.pair_count = len({c[i : i + 2] for i in BLOCKS})
        self.q = dict(self.labels)
        spare = [b for b in (0, 1) for _ in range(R - list(self.q.values()).count(b))]
        for x in AZ:
            if x not in self.q and spare:
                self.q[x] = spare.pop()
        self.odd = "".join(x for x in AZ if self.q.get(x))
        self.signature = {i: NUM[x] for i, x in given.items()}


def groups(tokens):
    out = defaultdict(list)
    for i, u in enumerate(tokens):
        out[u].append(i)
    return out


def combine(roots, i, j):
    a, b = roots[i], roots[j]
    if a == b:
        return False
    roots[:] = [a if x == b else x for x in roots]
    return True


def build(problem, mask, small, pins=()):
    """伝播で矛盾を検出。返した線形系に対してのみ順列を実際に構成する。"""
    p = problem
    index = list(map(int, mask))
    g = [index[j] for j in COL]
    roots = list(POS)
    for i, j in p.links:
        combine(roots, i, j)
    if len(p.q) != M or sum(p.q.values()) != R:
        return "parity"
    dsets = [SMALL if small else ALL for _ in range(W)]
    while True:
        if any(p.bits[i] != p.bits[roots[i]] for i in POS):
            return "parity"
        named = {}
        for i, x in p.signature.items():
            if named.setdefault(roots[i], x) != x:
                return "letters"
        pairs = {}
        for i in BLOCKS:
            token = roots[i], roots[i + 1]
            if pairs.setdefault(token, p.c[i : i + 2]) != p.c[i : i + 2]:
                return "pair"
        eqs = [fixed(index.index(h), 0) for h in sorted(set(index))]
        eqs.extend(fixed(j, v) for j, v in pins)
        seen = {}
        for i, r in enumerate(roots):
            k = seen.setdefault((g[i], r), i)
            if i != k:
                eqs.append(subtract(p.forms[i], p.forms[k]))
        for j in range(W):
            for i, k in combinations(range(j, N, W), 2):
                if p.bits[i] != p.bits[k]:
                    continue
                same = roots[i] == roots[k]
                if not same and (roots[i] not in named or roots[k] not in named):
                    continue
                delta = p.constants[k] - p.constants[i]
                gap = ROW[k] - ROW[i]
                dsets[j] = tuple(d for d in dsets[j] if ((d * gap - delta) % R == 0) == same)
            if not dsets[j]:
                return "column"
            if len(dsets[j]) == 1:
                eqs.append(fixed(W + j, dsets[j][0]))
        rows = solve(eqs)
        if rows is None:
            return "equations"
        for j in range(W):
            if (
                W + j in rows
                and sum(1 for x in rows[W + j][:-1] if x) == 1
                and (-rows[W + j][-1]) % R not in dsets[j]
            ):
                return "step"
        seen = {}
        changed = False
        for i, v in enumerate(p.forms):
            key = g[i], p.bits[i], reduce_line(v, rows)
            k = seen.setdefault(key, i)
            if k != i:
                changed |= combine(roots, k, i)
        if not changed:
            break
    contacts = []
    fixed_cells = []
    for r, block in groups(roots).items():
        by = {g[i]: i for i in block}
        if r in named:
            fixed_cells.extend((i, named[r]) for i in by.values())
        elif len(by) > 1:
            contacts.append((by[0], by[1]))
    return State(p, mask, g, named, roots, rows, dsets, contacts, fixed_cells)


class State:
    def __init__(self, problem, mask, g, named, roots, rows, dsets, contacts, fixed_cells):
        self.p = problem
        self.mask = mask
        self.g = g
        self.num = max(g) + 1
        self.forced = {i: AZ[named[r]] for i, r in enumerate(roots) if r in named}
        self.dsets = dsets
        self.contacts = contacts
        self.fixed_cells = fixed_cells
        self.roots = roots
        self.rows = rows
        self.open = [(j, ALL if j < W else dsets[j - W]) for j in range(DIM) if j not in rows]
        self.computed = [
            (i, -row[-1], [(j, v) for j, v in enumerate(row[:-1]) if j != i and v])
            for i, row in rows.items()
        ]
        self.colours = [[NUM[x] for x in AZ if problem.q[x] == b] for b in (0, 1)]

    def random_values(self, rng):
        vec = [0] * DIM
        for j, options in self.open:
            vec[j] = rng.choice(options)
        for i, c, entries in self.computed:
            vec[i] = (c - sum(v * vec[j] for j, v in entries)) % R
            if i >= W and vec[i] not in self.dsets[i - W]:
                return None
        return vec

    def materialize(self, vec, rng):
        p = self.p
        b, d = vec[:W], vec[W:]
        ranks = [
            p.bits[i] + 2 * ((p.constants[i] - b[j] - ROW[i] * d[j]) % R) for i, j in enumerate(COL)
        ]
        inv = [[-1] * M for _ in range(self.num)]
        used = [set() for _ in range(self.num)]
        for i, x in self.fixed_cells:
            h, u = self.g[i], ranks[i]
            if inv[h][u] != -1:
                return None
            inv[h][u] = x
            used[h].add(x)
        # 2枚の未決定の欄を同じ平文字にする。両表の既知欄を尊重する。
        for i, k in self.contacts:
            a, beta = ranks[i], ranks[k]
            x, y = inv[0][a], inv[1][beta]
            if x != -1 and y != -1:
                if x != y:
                    return None
                continue
            if x != -1 or y != -1:
                z = max(x, y)
                if z in used[int(x != -1)]:
                    return None
            else:
                options = [z for z in self.colours[a % 2] if z not in used[0] and z not in used[1]]
                if not options:
                    return None
                z = rng.choice(options)
            inv[0][a] = inv[1][beta] = z
            used[0].add(z)
            used[1].add(z)
        for h, row in enumerate(inv):
            for bit in (0, 1):
                options = [z for z in self.colours[bit] if z not in used[h]]
                rng.shuffle(options)
                for j in range(bit, M, 2):
                    if row[j] == -1:
                        row[j] = options.pop()
        t = "".join(AZ[inv[h][ranks[i]]] for i, h in enumerate(self.g))
        if len({t[i : i + 2] for i in BLOCKS}) != p.pair_count:
            return None
        assert all(t[i] == x for i, x in p.given.items())
        assert all(t[i] == t[j] for i, j in p.links)
        return {
            "mask": self.mask,
            "pt": t,
            "odd": p.odd,
            "alphabet": ["".join(AZ[x] for x in row) for row in inv],
            "b": "".join(AZ[2 * v + PHASE[j]] for j, v in enumerate(b)),
            "d": "".join(AZ[2 * v + 1] for v in d),
        }

    def sample(self, rng, limit):
        for _ in range(limit):
            vec = self.random_values(rng)
            if vec is not None:
                m = self.materialize(vec, rng)
                if m:
                    return m
        return None


def split(p, mask, small, rng, st, budget=5000):
    """代数条件の未確定成分を枝分かれさせ、矛盾だけの部分木を取り除く。"""
    nodes = 0

    def visit(pins, state):
        nonlocal nodes
        if isinstance(state, str):
            return False
        if nodes >= budget:
            return None
        if not state.open:
            return state.sample(rng, 4)
        j, options = min(state.open, key=lambda t: (t[0] < W, len(t[1]), t[0]))
        pending = False
        for d in options:
            nodes += 1
            new = [*pins, (j, d)]
            res = visit(new, build(p, mask, small, new))
            if res:
                return res
            pending |= res is None
            if nodes >= budget:
                return None
        return None if pending else False

    answer = visit([], st)
    return answer, nodes
