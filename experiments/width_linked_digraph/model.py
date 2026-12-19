"""H234　位置ごとの平文字と鍵の位相を別々に統合し、全長の実現例を構成する。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from experiments.position36_parity.run import fill_rows
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

N = len(CT)
M = len(AZ)
POS = range(N)
PERIODS = range(1, N)
SEED = 23414
MAX_TRIES = 256
FRONT, HELD = [dict(enumerate(s, k)) for k, s in sorted(CRIBS.items())]
STARTS = {"both": (0, 1), "first": (0,), "second": (1,), "none": ()}
FAMILIES = {
    "latin_q": (True, True),
    "latin": (True, False),
    "free_q": (False, True),
    "free": (False, False),
}
TARGETS = (((33, 43), (45, 93), (51, 81)), ((14, 34), (18, 62), (46, 78), (56, 84)))
OTHER = ((4, 49), (6, 51), (7, 79), (13, 94), (60, 78), (88, 97))
# 36 O、40〜42 LAN は公開位置と同じ文字という条件で指定する。
LAN = ((36, 27), (40, 67), (41, 23), (42, 26))


def queries():
    result = {}
    for start, blocks in enumerate(TARGETS, 1):
        repeated = []
        for i, j in blocks:
            sides = [(i, j), (i + 1, j + 1)]
            repeated.extend(sides)
            for a, b in sides:
                result[f"{a}={b}"] = [(a, b)]
            result[f"block{i}"] = sides
        result[f"repeat{start}"] = repeated
        result[f"links{start}"] = repeated + list(OTHER)
        result[f"letters{start}"] = repeated + list(OTHER + LAN)
    for i, j in (*OTHER, (7, 47), (46, 60)):
        result[f"{i}={j}"] = [(i, j)]
    result["7=47=79"] = [(7, 47), (47, 79)]
    result["46=60=78"] = [(46, 60), (60, 78)]
    return {k: [(i - 1, j - 1) for i, j in v] for k, v in result.items()}


QUESTIONS = queries()


def unify(labels, i, j):
    a, b = labels[i], labels[j]
    if a == b:
        return False
    labels[:] = [a if x == b else x for x in labels]
    return True


def blocks(c, start):
    first = {}
    for i in range(start, N - 1, 2):
        yield i, first.setdefault(c[i : i + 2], i)


@dataclass
class Problem:
    c: str
    p: int
    latin: bool
    parity: bool
    mode: str
    known: dict

    def prepare(self, links=()):
        phase = list(range(self.p))
        roots = list(POS)
        bits = [(i + 1 + AZ.index(z)) % 2 for i, z in enumerate(self.c)]
        for i, j in links:
            unify(roots, i, j)
        head = {}
        for i, x in self.known.items():
            unify(roots, i, head.setdefault(x, i))
        for start in STARTS[self.mode]:
            for i, j in blocks(self.c, start):
                unify(roots, i, j)
                unify(roots, i + 1, j + 1)
        # ラテン方格の列の単射性により、平文字も刻字も同じなら行も同じ。
        while True:
            changed = False
            inverse = {}
            columns = {}
            for i, y in enumerate(self.c):
                r = i % self.p
                k = inverse.setdefault((phase[r], y), i)
                changed |= unify(roots, i, k)
                if self.latin:
                    h = columns.setdefault((roots[i], y), r)
                    changed |= unify(phase, r, h)
            if not changed:
                break
        ids = {r: i for i, r in enumerate(dict.fromkeys(phase))}
        key = [ids[r] for r in phase]
        required = {}
        for i, x in self.known.items():
            if required.setdefault(roots[i], x) != x:
                return "labels"
        tags = {}
        rows = [{} for _ in ids]
        for i, y in enumerate(self.c):
            t = roots[i]
            if self.parity and tags.setdefault(t, bits[i]) != bits[i]:
                return "parity"
            if rows[key[i % self.p]].setdefault(t, y) != y:
                return "row"
        if self.parity:
            pools = [required, *rows]
            if any(max(Counter(tags[t] for t in group).values(), default=0) > M // 2 for group in pools):
                return "capacity"
        pairs = []
        for start in STARTS[self.mode]:
            seen = set()
            for i, j in blocks(self.c, start):
                if j != i:
                    continue
                pair = roots[i], roots[i + 1]
                if pair in seen:
                    return "pair"
                seen.add(pair)
                pairs.append((start, *pair))
        return State(self, roots, required, tags, key, rows, pairs)


@dataclass
class State:
    source: Problem
    roots: list
    fixed: dict
    tags: dict
    key: list
    rows: list
    pairs: list

    def pack(self, rng):
        # 任意の位相別換字なら行を合わせる必要がない。
        if not self.source.latin or len(self.rows) <= 16:
            return self.key, self.rows
        # 刻字・平文字群が互いに重ならない位相だけを相乗りさせる。必要条件にはしない。
        order = list(range(len(self.rows)))
        rng.shuffle(order)
        order.sort(key=lambda j: len(self.rows[j]), reverse=True)
        limit = rng.randrange(13, 17)
        labels = {}
        occupied = []
        rows = []
        for j in order:
            group = self.rows[j]
            options = []
            if len(rows) >= limit:
                options = [
                    k
                    for k, r in enumerate(rows)
                    if occupied[k].isdisjoint(group.values()) and r.keys().isdisjoint(group)
                ]
            if not options:
                if len(rows) == M:
                    return None
                labels[j] = len(rows)
                rows.append(group.copy())
                occupied.append(set(group.values()))
            else:
                rng.shuffle(options)
                k = min(options, key=lambda z: len(rows[z]))
                labels[j] = k
                rows[k].update(group)
                occupied[k].update(group.values())
        return [labels[k] for k in self.key], rows

    def construct(self, rng):
        """同じマスの平文字を一度だけ選択する。衝突した試行は不成立の証明には使わない。"""
        model = self.source
        packed = self.pack(rng)
        if not packed:
            return None
        key, rows = packed
        pool = {None: AZ}
        odd = None
        if model.parity:
            colors = {x: self.tags[t] for t, x in self.fixed.items()}
            remaining = [x for x in AZ if x not in colors]
            rng.shuffle(remaining)
            need = M // 2 - sum(colors.values())
            colors.update({x: int(i < need) for i, x in enumerate(remaining)})
            pool = {q: "".join(x for x in AZ if colors[x] == q) for q in (0, 1)}
            odd = pool[1]
        in_rows = defaultdict(list)
        in_cols = defaultdict(list)
        for j, row in enumerate(rows):
            for t, y in row.items():
                in_rows[t].append(j)
                if model.latin:
                    in_cols[t].append(y)
        order = list(in_rows)
        rng.shuffle(order)
        order.sort(key=lambda t: (t in self.fixed, len(in_rows[t])), reverse=True)
        index = {x: i for i, x in enumerate(order)}
        terminate = defaultdict(list)
        for start, u, v in self.pairs:
            terminate[max((u, v), key=index.get)].append((start, u, v))
        assigned = {}
        used = [set() for _ in rows]
        reserved = defaultdict(set)
        finished = set()
        for t in order:
            options = [self.fixed[t]] if t in self.fixed else list(pool[self.tags.get(t)])
            rng.shuffle(options)
            for x in options:
                if any(x in used[j] for j in in_rows[t]) or any(x in reserved[y] for y in in_cols[t]):
                    continue
                assigned[t] = x
                pairs = {(s, assigned[a], assigned[b]) for s, a, b in terminate[t]}
                if len(pairs) != len(terminate[t]) or not pairs.isdisjoint(finished):
                    continue
                finished.update(pairs)
                for j in in_rows[t]:
                    used[j].add(x)
                for y in in_cols[t]:
                    reserved[y].add(x)
                break
            else:
                return None
        text = "".join(assigned[t] for t in self.roots)
        partial = [{y: assigned[t] for t, y in row.items()} for row in rows]
        # 鍵の記録は各行の使用平文字をA順に並べたときの刻字。未使用欄は常に同じ規則で補う。
        tab = "".join("".join(sorted(row, key=row.get)) for row in partial)
        return text, key, partial, tab, odd

    def sample(self, seed, accept):
        rng = Random(seed)
        for trial in range(1, MAX_TRIES + 1):
            sample = self.construct(rng)
            if sample is None:
                continue
            text, key, partial, tab, odd = sample
            if not accept(text):
                continue
            record = {"pt": text, "tab": tab, "odd": odd, "trial": trial}
            if self.source.latin:
                # 未使用欄を決定する乱数種と、使用した位相の順を保存する。
                salt = rng.randrange(65536)
                complete = fill_rows(partial, [], {}, True, Random(salt))
                if complete is None:
                    continue
                record.update(key="".join(AZ[k] for k in key), salt=salt)
            return record
        return None


def matched(text, links):
    return all(text[i] == text[j] for i, j in links)


def valid(c, text, start):
    forward = {}
    backward = {}
    for i in range(start, N - 1, 2):
        x, y = text[i : i + 2], c[i : i + 2]
        if forward.setdefault(x, y) != y or backward.setdefault(y, x) != x:
            return False
    return True
