"""H222　42文字目で残る言語履歴と4文字の同時分布をまとめる。"""

from collections import defaultdict
from functools import cache
from pathlib import Path

from experiments.anchors_our_plan.language import (
    GRID,
    HOLES,
    NUM,
    START,
    S,
    encode,
    np,
    parity,
    train,
)
from experiments.anchors_passages.run import AZ, CT, MATCH, PUBLIC
from experiments.anchors_unseen.run import plan
from experiments.anchors_words.run import read_books

HERE = Path(__file__).resolve().parent
SEED = 22239
PINS = PUBLIC | MATCH
BASIC = {k: AZ.index(v) for k, v in PINS.items()}
assert set(HOLES) == set(range(34, 42)) - set(MATCH)
COLUMNS = [plan(k, []) for k in range(2)]
PAIR = encode("ST")
TRIPLE = encode("URP")
LETTER = NUM["P"]
NAMES = ("english", "parity", "small", "all")


def language(context=False, model=None, state_ids=False):
    m = train(read_books(), False)[0] if model is None else model
    p, t = m.p, m.next
    left = m.visible("".join(PINS[i] for i in range(START, 34)))
    # 35を横軸とし、36までに到達する全履歴に対応する重みを作る。
    base = defaultdict(lambda: np.zeros(26))
    for before, v in left.items():
        for a, ma in [(before, v), (t[before, S], v * p[before, S])]:
            for x in range(26):
                b = t[a, x]
                for h, mass in [(b, 1), (t[b, S], p[b, S])]:
                    y = BASIC[35]
                    base[t[h, y]][x] += ma * p[a, x] * mass * p[h, y]
    root = np.stack(list(base.values()), axis=1)
    # 各段で到達可能な履歴と、空白あり・なしで遷移する行先の番号。
    states = np.array(list(base))
    steps = []
    for i in range(36, 42):
        out = np.arange(26) if i in HOLES else np.array([BASIC[i]])
        a = states[:, None]
        b = t[a, S]
        ids, targets = np.unique(np.stack((t[a, out], t[b, out])), return_inverse=True)
        raw = np.stack((p[a, out], p[a, S] * p[b, out]))
        steps.append((raw, targets.reshape(raw.shape)))
        states = ids
    # 最後の履歴を分けて逆順に足し、空白の割当を全て含める。
    front = np.empty((len(states), 26**4))
    for k in range(len(states)):
        data = (np.arange(len(states)) == k)[:, None].astype(float)
        for edges, dest in reversed(steps):
            data = (edges[0, :, :, None] * data[dest[0]] + edges[1, :, :, None] * data[dest[1]]).reshape(
                dest.shape[1], -1
            )
        front[k] = (root @ data).ravel()
    front /= front.sum()
    next_two = np.zeros((len(states), 26, 26))
    for k, h in enumerate(states):
        for a, mass in ((h, 1.0), (t[h, S], p[h, S])):
            next_two[k] += mass * p[a, :26, None] * m.future[1][t[a, :26]]
    assert np.allclose(next_two.sum(axis=(1, 2)), 1.0)
    values = front, next_two.reshape(len(states), -1)
    if state_ids:
        return (*values, states)
    return (*values, m) if context else values


@cache
def parts(bits):
    fake = list(CT)
    for i, q in zip(HOLES, bits, strict=True):
        fake[i] = AZ[(i + 1 + q) % 2]
    return parity(fake, PINS)


@cache
def column(mode, i, y):
    # 与えた平文字がこの出力に移る比率。平文字の偶奇の判定は別計算。
    _, excluded, options = COLUMNS[mode][i % 9]
    bit = (i + 1 + y) % 2
    a = np.zeros(26)
    for d, reverse in options:
        z = (y - d * (i // 9)) % 26
        if z in reverse:
            a[reverse[z]] += 1
        else:
            row = np.full(26, 1.0 / (13 - len(excluded[bit])))
            row[list(reverse.values())] = 0
            a += row
    return tuple(a / len(options))


def solver():
    front, back = language()
    all_mass = front.sum(axis=0)
    p_st = back[:, PAIR] @ front
    print("histories", len(front), flush=True)

    @cache
    def calc(bits, cols):
        weight = np.ones(len(all_mass)) if bits is None else parts(bits).copy()
        if cols:
            for j, row in enumerate(cols):
                weight *= np.array(row)[GRID[j]]
        v = all_mass * weight
        total = v.sum()
        if total == 0:
            return None
        v = v / total
        future = ((front @ weight) / total) @ back
        past = v.reshape(26, -1)
        tri = past.sum(axis=0)
        letter = tri.reshape(-1, 26).sum(axis=0)
        st = (weight * p_st / total).reshape(26, -1).sum(axis=0)
        ps = st[LETTER::26].sum()
        assert abs(st.sum() - future[PAIR]) < 1e-10 and abs(future.sum() - 1) < 1e-10
        return {
            "35": past.sum(axis=1),
            "37-39": tri,
            "39": letter,
            "43-44": future,
            "43": future.reshape(26, 26).sum(axis=1),
            "44": future.reshape(26, 26).sum(axis=0),
            "p_st": float(ps),
            "urp_st": float(st[TRIPLE]),
        }

    def predict(code):
        bits = tuple((i + 1 + code[i]) % 2 for i in HOLES)
        results = [calc(None, None), calc(bits, None)]
        for k in (0, 1):
            cols = tuple(column(k, i, code[i]) for i in HOLES)
            results.append(calc(bits, cols))
        return dict(zip(NAMES, results, strict=True))

    return predict
