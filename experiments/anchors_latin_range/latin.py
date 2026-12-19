"""必ず同じ行になる位相を先にまとめ、肯定例に限って行の再使用を選ぶ。"""

from collections import Counter, defaultdict
from dataclasses import dataclass
from random import Random

from experiments.position36_parity.run import encode_words, fill_rows
from k4.data import STD_ALPHABET as AZ

MODES = ("both", "pair", "parity", "plain")
LIMIT = 128
LEFT, RIGHT = 45, 77


@dataclass
class State:
    phase: list
    observed: list
    filled: list
    colors: dict
    forced: dict


class Model:
    def __init__(self, cipher, period, mode):
        self.ct, self.p, self.mode = cipher, period, mode
        self.color = mode in ("parity", "both")
        self.pair = mode in ("pair", "both")
        self.bits = [(i + AZ.index(x)) % 2 for i, x in enumerate(cipher, 1)]
        self.blocks = defaultdict(list)
        if self.pair:
            for i in range(0, len(cipher), 2):
                self.blocks[cipher[i : i + 2]].append(i)

    def prepare(self, fixed, equal=False):
        """矛盾を返すのは必要な条件を満たせないときだけ。"""
        ct, p = self.ct, self.p
        phase = list(range(p))

        def link(i, j):
            a, b = phase[i % p], phase[j % p]
            if a != b:
                phase[:] = [a if x == b else x for x in phase]

        if equal:
            assert ct[LEFT] == ct[RIGHT]
            link(LEFT, RIGHT)
        first = {}
        for i, x in fixed.items():
            link(i, first.setdefault((ct[i], x), i))
        for starts in self.blocks.values():
            for j in starts[1:]:
                link(j, starts[0])
                link(j + 1, starts[0] + 1)
        ids = {a: j for j, a in enumerate(dict.fromkeys(phase))}
        phase = [ids[a] for a in phase]
        observed = [{} for _ in ids]
        filled = [{} for _ in ids]
        for i, c in enumerate(ct):
            j = phase[i % p]
            bit = self.bits[i] if self.color else None
            if observed[j].setdefault(c, bit) != bit:
                return "cell_parity"
            if i in fixed and filled[j].setdefault(c, fixed[i]) != fixed[i]:
                return "one_output_two_inputs"
        colors = {}
        for seen, row in zip(observed, filled):
            if len(set(row.values())) != len(row):
                return "one_input_two_outputs"
            if self.color:
                if max(Counter(seen.values()).values(), default=0) > 13:
                    return "row_parity_capacity"
                for c, x in row.items():
                    if colors.setdefault(x, seen[c]) != seen[c]:
                        return "letter_parity"
        if max(Counter(colors.values()).values(), default=0) > 13:
            return "parity_capacity"
        forced = {i: row[c] for i, c in enumerate(ct) if c in (row := filled[phase[i % p]])}
        if self.pair:
            # 同じ未指定セルを二度読む場合にも、同一平文字になることを利用。
            patterns = set()
            for code, starts in self.blocks.items():
                i = starts[0]
                word = tuple(forced.get(j, (phase[j % p], ct[j])) for j in range(i, i + len(code)))
                if word in patterns:
                    return "pair_injection"
                patterns.add(word)
        return State(phase, observed, filled, colors, forced)

    def request(self, fixed, question):
        """単字の指定か、刻字の異なる2位置への同字指定。"""
        if question == "same":
            if self.ct[LEFT] == self.ct[RIGHT]:
                yield self.prepare(fixed, equal=True)
            else:
                # 未指定の平文字は名前を入れ替えられる。
                used = set(fixed.values())
                free = next(x for x in AZ if x not in used)
                for x in [free, *sorted(used)]:
                    yield self.prepare(fixed | {LEFT: x, RIGHT: x})
        else:
            i, x = int(question[:-1]) - 1, question[-1]
            yield self.prepare(fixed | {i: x})

    @staticmethod
    def pack(state, rng):
        """構成の便法。別の行を強制せず、刻字の集合が交わらない群を相乗りさせる。"""
        order = list(range(len(state.filled)))
        rng.shuffle(order)
        order.sort(key=lambda j: (bool(state.filled[j]), len(state.observed[j])), reverse=True)
        groups, used, rows = {}, [], []
        # 末尾に未使用行があれば、部分表を保ったまま残りをマッチングで埋めやすい。
        width = rng.randrange(13, 18)
        for j in order:
            seen = state.observed[j]
            fixed = state.filled[j]
            choices = []
            if len(used) >= width:
                letters = set(fixed.values())
                choices = [
                    r
                    for r, already in enumerate(used)
                    if already.keys().isdisjoint(seen) and letters.isdisjoint(rows[r].values())
                ]
            if not choices:
                if len(used) == len(AZ):
                    return None
                groups[j] = len(used)
                used.append(dict(seen))
                rows.append(dict(fixed))
            else:
                rng.shuffle(choices)
                r = min(choices, key=lambda k: len(used[k]))
                groups[j] = r
                used[r].update(seen)
                rows[r].update(fixed)
        return [groups[g] for g in state.phase], used, rows

    def sample(self, state, seed, accept):
        """97字の観測セルを埋め、最後に二部マッチングで26行全体を埋める。"""
        rng = Random(seed)
        ct = self.ct
        for trial in range(1, LIMIT + 1):
            packed = self.pack(state, rng)
            if packed is None:
                continue
            key, cells, rows = packed
            labels = dict(state.colors)
            if self.color:
                free = [x for x in AZ if x not in labels]
                rng.shuffle(free)
                need = 13 - sum(labels.values())
                labels.update({x: int(i < need) for i, x in enumerate(free)})
            reserved = {y: {r[y] for r in rows if y in r} for y in AZ}
            pending = [
                (j, y, bit)
                for j, seen in enumerate(cells)
                for y, bit in seen.items()
                if y not in rows[j]
            ]
            rng.shuffle(pending)
            taken = [set(row.values()) for row in rows]
            for j, c, bit in pending:
                opts = [
                    x
                    for x in AZ
                    if x not in taken[j]
                    and x not in reserved[c]
                    and (not self.color or labels[x] == bit)
                ]
                if not opts:
                    break
                x = rng.choice(opts)
                rows[j][c] = x
                taken[j].add(x)
                reserved[c].add(x)
            else:
                plain = "".join(rows[key[i % self.p]][c] for i, c in enumerate(ct))
                if not accept(plain):
                    continue
                if self.pair:
                    words = encode_words(self.blocks, plain)
                    if not words:
                        continue
                complete = fill_rows(rows, [], {}, True, rng)
                if complete is None:
                    continue
                assert all(plain[i] == x for i, x in state.forced.items())
                return {
                    "plaintext": plain,
                    "key": [r + 1 for r in key],
                    "mode": self.mode,
                    "rows": ["".join(sorted(AZ, key=row.get)) for row in complete],
                    "odd": "".join(x for x in AZ if labels.get(x)) if self.color else None,
                    "words": words if self.pair else None,
                    "trial": trial,
                }
        return None
