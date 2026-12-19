"""9列の進行鍵に偶奇規則を課し、同値な平行移動を一つにまとめる。"""

from dataclasses import dataclass
from itertools import product
from math import prod, factorial
from pathlib import Path
import os

for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'
import numpy as np

from k4.data import (K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, CRIB_CHARS as PUBLIC,
                     check_cribs)
from experiments.position41_progression.run import W, TRAIN, TEST, admissible, domain, members
from experiments.parity_period16.run import KNOWN, OTHER, enumerate_keys, model, numbers

HERE = Path(__file__).resolve().parent
N, M, SEED = len(CT), len(AZ), 15536
CODE = numbers(CT)
HIDDEN = [i for i in range(N) if i not in PUBLIC]
TARGET = [36-1, *range(39-1, 46)]
SCORE = [i for i in HIDDEN if i not in TARGET]
assert len(SCORE) == 64 and W == 9


def labels(ct, known):
    """平文字の群。内部で位置を0から数えるため報告の奇数群を0とする。"""
    tags = {}
    for i, x in known.items():
        bit = (AZ.index(ct[i])+i) % 2
        if tags.setdefault(x, bit) != bit:
            raise ValueError('公開位置の偶奇矛盾')
    return tags


def independent(ct, known, bound):
    """列別の自由表に偶奇を課した各位置の厳密集合。"""
    code = [AZ.index(c) for c in ct]
    group = labels(ct, known)
    assert all(list(group.values()).count(b) < M//2 for b in (0, 1))
    cols, masks = admissible(code, known, W)
    keep = sum(1 << d for d in range(1, M, 2) if min(d, M-d) <= bound)
    masks = [m & keep for m in masks]
    choices = {}
    if all(masks):
        for i in range(N):
            if i in known:
                continue
            q = (code[i]+i) % 2
            options = domain(code, W, (cols, masks), i)
            choices[i+1] = ''.join(x for x in options if group.get(x, q) == q)
            assert choices[i+1]
    return dict(steps=[members(m) for m in masks],
                vectors=prod(m.bit_count() for m in masks), domains=choices,
                fixed={i: s for i, s in choices.items() if len(s) == 1})


def free_sample(position, ch, bound):
    """位置は1始まり。公開されていない文字の群を補い、9枚の表を構成。"""
    known = PUBLIC | {position-1: ch}
    tags = labels(CT, known)
    remaining = iter([b for b in (0, 1) for _ in range(M//2-list(tags.values()).count(b))])
    for x in AZ:
        if x not in tags:
            tags[x] = next(remaining)
    _, masks = admissible(CODE, known, W)
    steps, table = [], []
    for j, mask in enumerate(masks):
        d = next(d for d in members(mask) if d % 2 and min(d, M-d) <= bound)
        row = {x: int(CODE[i]-(i//W)*d) % M for i, x in known.items() if i % W == j}
        for x in AZ:
            if x not in row:
                row[x] = next(v for v in range(M) if v not in row.values() and (v+j) % 2 == tags[x])
        steps.append(d)
        table.append(''.join(AZ[row[x]] for x in AZ))
    text = ''.join(AZ[table[i % W].index(AZ[(int(y)-(i//W)*steps[i % W]) % M])]
                   for i, y in enumerate(CODE))
    assert text[position-1] == ch and check_cribs(text) == (len(PUBLIC),)*2
    return dict(plaintext=text, columns=AZ, output=AZ, tables=table, steps=steps, direction='forward',
                first_column=1, first_row_shift=0)


@dataclass
class Family:
    name: str
    key: np.ndarray        # 各行の先頭シフト（周期16の場合は周期鍵）
    steps: np.ndarray      # 9列の場合の送り
    inv: np.ndarray        # 未確定の文字は公開文字数を番兵にする

    def __len__(self):
        return len(self.inv)

    def shifts(self):
        indices = np.arange(N)
        j = indices % self.key.shape[1]
        result = self.key[:, j]
        if self.steps.shape[1]:
            result = (result + (indices//W).astype(np.int16)*self.steps[:, j]) % M
        return result.astype(np.uint8)

    def projection(self, ct, positions):
        shifts = self.shifts()
        code = numbers(ct)
        result = np.empty((len(self), len(positions)), dtype=np.uint8)
        indexes = np.arange(len(self))
        for k, i in enumerate(positions):
            rank = (int(code[i])+M-shifts[:, i]) % M
            result[:, k] = self.inv[indexes, rank]
        return result

    def describe(self):
        shifts = self.shifts()
        assert np.all(shifts % 2 == np.arange(N) % 2)
        for i, x in PUBLIC.items():
            assert np.all(self.inv[np.arange(len(self)), (int(CODE[i])+M-shifts[:, i]) % M]
                          == KNOWN.index(x))
        options = {}
        for i, col in zip(HIDDEN, self.projection(CT, HIDDEN).T):
            allowed = set()
            for letter in np.unique(col):
                allowed.update(OTHER if letter == len(KNOWN) else KNOWN[letter])
            options[i+1] = ''.join(sorted(allowed))
        vec = len(np.unique(self.steps, axis=0)) if self.steps.shape[1] else None
        return dict(normalized_keys=len(self), step_vectors=vec,
                    completed=len(self)*factorial(len(OTHER)), domains=options,
                    fixed={i: s for i, s in options.items() if len(s) == 1})

    def sample(self, index, ct=CT, fill=OTHER):
        unseen = iter(fill)
        table = ''.join(KNOWN[u] if u < len(KNOWN) else next(unseen) for u in self.inv[index])
        b, d = self.key[index].tolist(), self.steps[index].tolist()
        text = ''.join(table[(AZ.index(y)-b[i % len(b)]-(i//W*d[i % W] if d else 0)) % M]
                       for i, y in enumerate(ct))
        assert check_cribs(text) == (len(PUBLIC),)*2
        return dict(plaintext=text, input=table, output=AZ, starts=b, steps=d, first_column=1,
                    first_row_shift=0, operation='add', direction='forward')


def rank_equations(steps):
    """同じ列では平文字番号の差が決まる。連結成分ごとに根を一つ置く。"""
    edges = {x: [] for x in KNOWN}
    first = {}
    for i, x in PUBLIC.items():
        j = i % W
        k = first.setdefault(j, i)
        y = PUBLIC[k]
        diff = (int(CODE[i]-CODE[k])-((i-k)//W)*steps[:, j]) % M
        if x == y:
            assert not diff.any()
        else:
            edges[y].append((x, diff))
            edges[x].append((y, -diff))
    result, seen = [], set()
    for root in dict.fromkeys(PUBLIC.values()):
        if root in seen:
            continue
        active = [root]
        rows = {root: np.zeros(len(steps), dtype=np.int16)}
        while active:
            x = active.pop()
            seen.add(x)
            for y, diff in edges[x]:
                new = (rows[x]+diff) % M
                if y not in rows:
                    rows[y] = new
                    active.append(y)
                else:
                    assert np.array_equal(rows[y], new)
        result.append(rows)
    return result


def progressive():
    opts = independent(CT, PUBLIC, M//2)['steps']
    steps = np.array(list(product(*opts)), dtype=np.int16)
    forest = rank_equations(steps)
    tags = labels(CT, PUBLIC)
    indexes = np.arange(len(steps))
    ranks = np.empty((len(steps), 0), dtype=np.int16)
    letters = []
    for depth, component in enumerate(forest):
        root = next(iter(component))
        shifts = np.array([tags[root]] if depth == 0 else range(tags[root], M, 2))
        part = np.stack(list(component.values()), axis=1)[indexes]
        source = np.repeat(np.arange(len(indexes)), len(shifts))
        added = (part[source] + np.tile(shifts, len(indexes))[:, None]) % M
        whole = np.concatenate((ranks[source], added), axis=1).astype(np.int16)
        ok = np.all(np.diff(np.sort(whole, axis=1), axis=1) != 0, axis=1)
        ranks, indexes = whole[ok], indexes[source[ok]]
        letters.extend(component)
    assert sorted(letters) == KNOWN
    ranks = ranks[:, [letters.index(x) for x in KNOWN]]
    steps = steps[indexes]
    inv = np.full((len(ranks), M), len(KNOWN), dtype=np.uint8)
    inv[np.arange(len(ranks))[:, None], ranks] = np.arange(len(KNOWN))
    starts = np.empty_like(steps)
    for j in range(W):
        i = next(i for i in PUBLIC if i % W == j)
        starts[:, j] = (CODE[i]-ranks[:, KNOWN.index(PUBLIC[i])]-i//W*steps[:, j]) % M
    # 小さい送りを先に並べて、包含する全奇数範囲と採点を共用する。
    small = np.minimum(steps, M-steps).max(axis=1) <= 3
    order = np.concatenate([np.where(small)[0], np.where(~small)[0]])
    k = int(small.sum())
    assert k
    full = Family('nine', starts[order], steps[order], inv[order])
    return Family('small', full.key[:k], full.steps[:k], full.inv[:k]), full


def banks():
    small, full = progressive()
    key, inv = enumerate_keys(CODE)[1]
    alt = Family('sixteen', key, np.empty((len(key), 0), dtype=np.int16), inv.astype(np.uint8))
    return {bank.name: bank for bank in (small, full, alt)}
