"""公開語を読んだ後の空白配置を合計し、局所の4空欄と連続する8空欄を評価する。"""

import heapq
from collections import defaultdict

from .common import AREAS, AZ, BLANKS, KNOWN, LENGTH, I, bit, np, tags, unpack

S = 26
TOP = 5
MAX_PREFIX = 30000
MAX_LATIN = 2048


def start(model, area, pins):
    a, _, p = AREAS[area]
    return model.visible("".join(pins[i] for i in range(p, a)))


def merge(ids, mass):
    keys, ix = np.unique(ids, return_inverse=True)
    return keys, np.bincount(ix.ravel(), weights=mass.ravel())


def joint(model, area, pins):
    # 最後の空欄直前まで、綴りとモデル内の末尾履歴が同じものを統合する。
    a, b, _ = AREAS[area]
    last = BLANKS[area][-1]
    dist = start(model, area, pins)
    h = np.array(list(dist), dtype=np.int64)
    prefix = np.zeros_like(h)
    wt = np.array(list(dist.values()))
    p, go, n = model.p, model.next, model.n
    for i in range(a, last):
        free = i not in pins
        if free:
            cols = np.arange(26)[None, :]
            token = (prefix[:, None] * 26 + cols) * n
        else:
            cols = I[pins[i]]
            token = prefix * n
        gap = go[h, S]
        u, v = h, gap
        left, right = wt, wt * p[h, S]
        if free:
            u, v, left, right = (z[:, None] for z in (u, v, left, right))
        ids, mass = merge(
            np.stack((token + go[u, cols], token + go[v, cols])),
            np.stack((left * p[u, cols], right * p[v, cols])),
        )
        prefix, h = np.divmod(ids, n)
        wt = mass
    suffix = np.ones(n)
    for i in range(b - 1, last, -1):
        x = I[pins[i]]
        take = p[:, x] * suffix[go[:, x]]
        suffix = take + p[:, S] * take[go[:, S]]
    result = np.zeros((26**3, 26))
    for j in range(0, len(wt), 8192):
        idx = slice(j, j + 8192)
        u = h[idx]
        v = go[u, S]
        x = p[u, :26] * suffix[go[u, :26]]
        x += p[u, S, None] * p[v, :26] * suffix[go[v, :26]]
        np.add.at(result, prefix[idx], wt[idx, None] * x)
    assert result.size == LENGTH and np.all(result > 0)
    return result.ravel()


def marginal(values, area, limit=TOP):
    out = {}
    den = float(values.sum())
    for k, i in enumerate(BLANKS[area]):
        marginal = values.reshape(26**k, 26, -1).sum(axis=(0, 2)) / den
        out[i + 1] = dict(zip(AZ, marginal.tolist(), strict=True))
    top = np.argpartition(-values, limit)[:limit]
    return {
        "total": den,
        "positions": out,
        "top": [
            [unpack(j, area), float(values[j] / den)]
            for j in sorted(top, key=lambda x: (-values[x], x))
        ],
    }


def step(model, dist, x):
    p, go = model.p, model.next
    after = defaultdict(float)
    x = I[x]
    for h, w in dist.items():
        g = go[h, S]
        after[go[h, x]] += w * p[h, x]
        after[go[g, x]] += w * p[h, S] * p[g, x]
    return after


def bound(model, opts):
    # 接頭辞を固定した後、空白履歴ごとに別々の次の文字を選べるよう緩める。
    p, go = model.p, model.next
    values = [np.ones(model.n)]
    for letters in reversed(opts):
        v = np.zeros(model.n)
        for ch in letters:
            x = I[ch]
            z = p[:, x] * values[-1][go[:, x]]
            np.maximum(v, z + p[:, S] * z[go[:, S]], out=v)
        values.append(v)
    return values[::-1]


def long_search(model, c, mode, latin=None, tail=None):
    a, b, _ = AREAS["long"]
    if mode == "latin" and not latin.base:
        return {"reason": "impossible", "top": []}
    known = tags(c, KNOWN) if mode != "english" else {}
    opts = []
    for i in range(a, b):
        if i in KNOWN:
            opts.append(KNOWN[i])
        elif mode == "latin":
            opts.append(latin.singles[i])
        else:
            opts.append(
                "".join(ch for ch in AZ if ch not in known or known[ch] == bit(c, i))
            )
    if mode == "latin" and (not latin.base or not all(opts)):
        return {"reason": "impossible", "top": []}
    ub = bound(model, opts)
    if tail is not None:
        assert mode == "latin"
        # 各位置の許される文字と前半の接頭辞との同字だけで上から抑える。
        # 26は未指定で、その軸の最大値を置く。
        mass = np.zeros((27,) * 4)
        mass[:26, :26, :26, :26] = tail.reshape((26,) * 4)
        for j, k in enumerate(BLANKS["last"]):
            view = np.moveaxis(mass, j, 0)
            for x in AZ:
                if x not in latin.singles[k]:
                    view[I[x]] = 0
        for j in range(4):
            view = np.moveaxis(mass, j, 0)
            view[26] = view[:26].max(axis=0)

    def put(prefix, dist, factor, used):
        vmax = ub[len(prefix)]
        score = factor * sum(vmax[h] * p for h, p in dist.items())
        if tail is not None:
            index = tuple(I[prefix[k]] if k < len(prefix) else S for k in latin.links)
            score *= mass[index]
        if score > 0:
            heapq.heappush(queue, (-score, prefix, dist, factor, used))

    queue = []
    put("", start(model, "long", KNOWN), 1.0, known)
    cases = []
    pending = []
    total = complete = 0
    while (
        queue
        and len(queue) <= 60000
        and (len(cases) < TOP or -queue[0][0] > cases[-1]["score"])
        and total < MAX_PREFIX
        and (mode != "latin" or complete < MAX_LATIN)
    ):
        neg, t, dist, factor, used = heapq.heappop(queue)
        total += 1
        i = a + len(t)
        if i == b:
            complete += 1
            record = {
                "text": t,
                "score": float(-neg),
                "english": float(sum(dist.values())),
            }
            if mode == "latin":
                why = latin.check(dict(enumerate(t, a)))
                if isinstance(why, str):
                    if why == "pending":
                        pending.append(record)
                    continue
                record["witness"] = why
                if tail is not None:
                    continuation = latin.pick("last", tail, dict(enumerate(t, a)))
                    if not continuation["finished"]:
                        pending.append(record)
                    if not continuation["top"]:
                        continue
                    record["tail"] = continuation["top"][0]
                    record["score"] = record["english"] * record["tail"]["english"]
                    assert record["score"] <= -neg * (1 + 1e-12)
            cases.append(record)
            cases.sort(key=lambda r: (-r["score"], r["text"]))
            del cases[TOP:]
            continue
        for x in opts[len(t)]:
            newprob, newused = factor, used
            if mode != "english":
                k = bit(c, i)
                if x in used and used[x] != k:
                    continue
                if x not in used:
                    left = 13 - sum(z == k for z in used.values())
                    if not left:
                        continue
                    newused = used | {x: k}
                    if mode == "parity":
                        newprob *= left / (26 - len(used))
            put(t + x, step(model, dist, x), newprob, newused)
    return {
        "top": cases,
        "popped": total,
        "tested": complete,
        "pending": pending,
        "unseen_bound": float(-queue[0][0]) if queue else 0,
        "finished": bool(
            not pending
            and (
                not queue or (len(cases) == TOP and -queue[0][0] <= cases[-1]["score"])
            )
        ),
    }


def spaced(model, area, seq):
    base = start(model, area, KNOWN)
    p, go = model.p, model.next
    h = np.array([list(base)])
    w = np.array([list(base.values())])
    for ch in seq:
        x = I[ch]
        g = go[h, S]
        w = np.concatenate((w * p[h, x], w * p[h, S] * p[g, x]), axis=0)
        h = np.concatenate((go[h, x], go[g, x]), axis=0)
    index = int(w.sum(axis=1).argmax())
    return "".join((" " if (index >> j) & 1 else "") + x for j, x in enumerate(seq))
