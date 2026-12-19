"""40〜44の両側から連鎖を縮約し、全候補を調べる。"""

from collections import Counter
from itertools import product

import numpy as np

from experiments.width_41.run import Local, reduce_rows
from experiments.width_markov.constraints import U

from .common import AZ, BLANKS, EXTRA, A, I, bit, canonical


def weights(c, model):
    # H244と同じ外側の制限に加え、合成でも36,42,44を開示する。
    chain = Local(model, c)
    allowed = reduce_rows(c, list(range(len(c))), "second16")
    assert allowed
    for i, x in EXTRA.items():
        assert x in allowed[i]
        allowed[i] = x
    mask = {i: chain.mask(bit(c, i), allowed[i]) for i in U}
    t, pi = chain.t, chain.pi
    left = None
    for i in U:
        if left is None:
            left = pi
        elif i - 1 in mask:
            left = left @ t
        else:
            left = left.sum(1, keepdims=True) * pi
        left = left * mask[i]
        if i == 39:
            break
    right = 1.0
    for i in reversed(U):
        right = right * mask[i]
        if i == 43:
            break
        right = right @ (t.T if i - 1 in mask else pi[:, None])
    n, last = (I[EXTRA[i]] for i in (41, 43))
    f = left * (mask[41][:, n] * right[:, last])[:, None]
    bc = mask[40][:, :, None] & mask[42][:, None, :]
    v = (f.T @ bc.reshape(len(f), -1)).reshape((26,) * 3)
    v *= t[:, :, None] * t[None, :, n, None] * (t[n, :] * t[:, last])[None, None, :]
    assert v.sum() > 0
    chain.mask.cache_clear()
    return v / v.sum()


def word(x):
    return x[0] + x[1] + EXTRA[41] + x[2] + EXTRA[43]


def summarize(values, top=5):
    total = float(values.sum())
    if not total:
        return {"mass": total, "count": 0, "prob": {}, "best": []}
    x = values / total
    prob = {}
    for j, i in enumerate(BLANKS):
        v = np.moveaxis(x, j, 0).reshape(26, -1).sum(1)
        prob[i + 1] = dict(zip(AZ, v.tolist(), strict=True))
    best = []
    for ix in np.argsort(-x.ravel(), kind="stable")[:top]:
        p = x.ravel()[ix]
        if not p:
            break
        best.append(
            [word("".join(AZ[i] for i in np.unravel_index(ix, x.shape))), float(p)]
        )
    return {"mass": total, "count": int((x > 0).sum()), "prob": prob, "best": best}


def explore(latin, model):
    raw = weights(latin.c, model)
    on = np.zeros_like(raw)
    ok = np.zeros_like(raw)
    pending = np.zeros_like(raw)
    counts = Counter()
    checks = {}
    for x in product(*(latin.opts[i] for i in BLANKS)):
        k = tuple(I[ch] for ch in x)
        s = canonical(word(x))
        if s not in checks:
            checks[s] = latin.solve(s, 39)
        result = checks[s]
        counts[result] += 1
        on[k] = raw[k]
        if result == "ok":
            ok[k] = raw[k]
            assert ok[k] > 0
        elif result == "pending":
            pending[k] = raw[k]
    result = summarize(ok)
    for text, _ in result["best"]:
        assert latin.solve(text, 39) == "ok"
    low = float(ok[:, I[A]].sum())
    possible = float(pending[:, I[A]].sum())
    lower = low / (ok.sum() + pending.sum() - possible) if ok.sum() else 0
    upper = (low + possible) / (ok.sum() + possible) if ok.sum() else 1
    return {
        "raw": summarize(raw),
        "individual": summarize(on),
        "complete": result,
        "A_bounds": [float(lower), float(upper)],
        "outcomes": dict(counts),
        "excluded_by_single": 26**3 - sum(counts.values()),
        "representatives": dict(Counter(checks.values())),
    }
