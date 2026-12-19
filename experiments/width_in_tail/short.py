"""事後比較。窓を短くしたときの位置別制約、共通分割、対の成立。"""

from collections import Counter
from math import comb

import numpy as np

from .common import AZ, NUM, TAIL
from .model import SPARE

FOUR = (91, 92, 93, 94)
SEVEN = FOUR + (76, 77, 78)
GRID = np.indices((26,) * 4, dtype=np.uint8).reshape(4, -1)
BITS = np.array([1 << SPARE.index(x) if x in SPARE else 0 for x in AZ], dtype=np.uint16)


def shorten(solver, pair, books, extra):
    ids = SEVEN if extra else FOUR
    cols = [books.tail[:, TAIL.index(j)] for j in ids] if extra else GRID
    good = np.ones(len(cols[0]), dtype=bool) if extra else books.context > 0
    for j, arr in zip(ids, cols, strict=True):
        mask = np.array([x in solver.opts[j] for x in AZ])
        good &= mask[arr]
    indices = np.flatnonzero(good)
    if not len(indices):
        return Counter()
    values = [v[indices] for v in cols]
    rows = [np.zeros(len(indices), dtype=np.uint16) for _ in range(2)]
    for j, v in zip(ids, values, strict=True):
        rows[solver.bits[j]] |= BITS[v]
    # 未公開文字を指定する位置が多重にあっても、必要な割り当ては1文字につき1個。
    sizes = np.zeros((14, 14), dtype=np.int32)
    ones = 13 - sum(solver.tags.values())
    for i in range(14):
        for j in range(min(13 - i, ones) + 1):
            sizes[i, j] = comb(13 - i - j, ones - j)
    mix = sizes[np.bitwise_count(rows[0]), np.bitwise_count(rows[1])]
    mix[(rows[0] & rows[1]) != 0] = 0
    if not extra:
        mix = mix.astype(np.int64) * books.context[indices]
    xy = values[1].astype(np.int32) * 26 + values[2]
    mass = np.bincount(xy, weights=mix, minlength=676)
    return Counter(
        {
            k: int(mass[NUM[k[0]] * 26 + NUM[k[1]]])
            for k in pair
            if mass[NUM[k[0]] * 26 + NUM[k[1]]] > 0
        }
    )
