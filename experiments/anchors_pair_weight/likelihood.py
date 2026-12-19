"""隣接二文字の整数度数を使い、全単射の下での全ての逆像を足し合わせる。"""

import os
from collections import Counter
from fractions import Fraction
from functools import cache
from math import perm, prod
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
K, N, B = 48, len(CT), len(AZ)
M = B**2
FRONT, HELD = [dict(enumerate(text, i)) for i, text in sorted(CRIBS.items())]
PADS = [perm(M - d, K - d) for d in range(K + 1)]
NAMES = ["first", "second"]


def code(word):
    return B * AZ.index(word[0]) + AZ.index(word[1])


def word(n):
    return AZ[n // B] + AZ[n % B]


def data():
    sources = {str(book): "".join(words) for book, words in read_books().items()}
    names = list(sources)
    hist = np.ones(M, dtype=np.int64)
    for book in names[:6]:
        chars = np.frombuffer(sources[book].encode(), dtype=np.uint8).astype(np.int32) - ord("A")
        hist += np.bincount(chars[:-1] * B + chars[1:], minlength=M)
    return hist.tolist(), names[:6], {key: sources[key] for key in names[6:]}


def assignment_sum(counts, allowed, partial_groups):
    @cache
    def powers(which, degree):
        ids = allowed if which == -1 else partial_groups[which]
        return sum(counts[i] ** degree for i in ids)

    @cache
    def injective(ordinary, partial):
        # 度数が最大の組に任意の文字を付け、残りの一つとの衝突を個別に引く。
        if not ordinary:
            return prod(powers(i, a) for i, a in enumerate(partial))
        a, rest = ordinary[0], ordinary[1:]
        value = powers(-1, a) * injective(rest, partial)
        for b, copies in Counter(rest).items():
            i = rest.index(b)
            merged = (a + b,) + rest[:i] + rest[i + 1 :]
            value -= copies * injective(merged, partial)
        for j, b in enumerate(partial):
            merged = partial[:j] + (a + b,) + partial[j + 1 :]
            value -= injective(rest, merged)
        assert value > 0
        return value

    return injective


class PairModel:
    def __init__(self, start, pins, counts):
        self.start = start
        self.pt = pins
        self.counts = counts
        self.total = sum(counts)
        self.positions = list(range(start, N - 1, 2))
        self.known = {}
        self.halves = []
        self.empty = []
        for i in self.positions:
            places = [k for k in (i, i + 1) if k in pins]
            if len(places) == 2:
                self.known[i] = code(pins[i] + pins[i + 1])
            elif places:
                j = places[0]

                def allowed(x, column=j - i):
                    return [g for g in range(M) if word(g)[column] == x]

                self.halves.append((i, allowed(pins[j]), allowed(CT[j])))
            else:
                self.empty.append(i)
        fixed = {code(CT[i : i + 2]): x for i, x in self.known.items()}
        self.fixed = fixed
        assert len(fixed) == len(self.known) == len(set(fixed.values()))
        assert len(set(fixed.values()).union(*(e for _, e, _ in self.halves))) == len(fixed) + B * len(
            self.halves
        )
        assert len(set().union(*(y for _, _, y in self.halves))) == B * len(self.halves)
        self.available = [[y for y in c if y not in fixed] for _, _, c in self.halves]
        self.choices = prod(map(len, self.available))
        self.labels = len(fixed) + len(self.halves)
        self.allowed = [x for x in range(M) if x not in fixed.values()]
        self.partial = [x for _, x, _ in self.halves]
        self.base = self.total ** (K - self.labels) * prod(
            sum(counts[x] for x in g) for g in self.partial
        )
        self.conditional = self.base * perm(M - self.labels, K - self.labels) * self.choices
        self.pinned = Fraction(self.choices, perm(M, self.labels))
        self.full_factor = Fraction(B ** (N - 1 - len(pins)), self.conditional)
        self.masked_factor = self.full_factor / M

        self.sum = assignment_sum(counts, self.allowed, self.partial)

    def numerator(self, ct, masked=False):
        """K組分の共通分母を持つ整数値。2文字を隠すときは全補完の和。"""
        remove = ((42,) if self.start == 0 else (41, 43)) if masked else ()
        count = Counter(code(ct[i : i + 2]) for i in self.positions if i not in remove)
        partial = [code(ct[i : i + 2]) for i, _, _ in self.halves]
        if len(set(partial) | self.fixed.keys()) != self.labels:
            return 0
        multiple = prod(self.counts[p] ** (count.pop(c) - 1) for c, p in self.fixed.items())
        h = tuple(count.pop(x) for x in partial)
        multi = tuple(sorted(count.values(), reverse=True))
        d = self.labels + len(multi)
        if not masked:
            return multiple * PADS[d] * self.sum(multi, h)
        if not self.start:
            # 先頭開始では1組全体が見えない。47組の式を48組の分母に直す。
            return multiple * PADS[d] * self.total * self.sum(multi, h)

        # 2字目開始では42・45の刻字が観測される。異なる既存の出力でも、
        # 公開に触れず多重度が同じなら寄与が等しいので種類ごとに足す。
        slots = {x: j for j, x in enumerate(partial)}

        def tag(c):
            if c in self.fixed:
                return (1, self.counts[self.fixed[c]])
            if c in slots:
                return (2, slots[c])
            return (0, count.get(c, 0))

        def add(*items):
            q, given, weights = 1, list(h), list(multi)
            for (kind, idx), increase in items:
                if kind == 1:
                    q *= idx**increase
                elif kind == 2:
                    given[idx] += increase
                else:
                    if idx:
                        weights.remove(idx)
                    weights.append(idx + increase)
            return (
                q
                * PADS[self.labels + len(weights)]
                * self.sum(tuple(sorted(weights, reverse=True)), tuple(given))
            )

        left, right = AZ.index(ct[41]) * B, AZ.index(ct[44])
        a = Counter(tag(left + i) for i in range(B))
        b = Counter(tag(i * B + right) for i in range(B))
        common = tag(left + right)
        total = add((common, 2))
        for x, nx in a.items():
            for y, ny in b.items():
                number = nx * ny - int(x == y == common)
                if number:
                    total += number * add((x, 1), (y, 1))
        return multiple * total

    def repeat_map(self, ct):
        groups = {}
        for i in self.positions:
            groups.setdefault(ct[i : i + 2], []).append(i + 1)
        return {k: v for k, v in groups.items() if len(v) > 1}


def models(weights):
    return {
        stage: [PairModel(j, pins, weights) for j in range(2)]
        for stage, pins in (("front", FRONT), ("full", PUBLIC))
    }
