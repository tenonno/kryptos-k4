"""H242の接頭辞上界を使い、公開語に続く35〜46の読みを探索する。"""

import heapq
from collections import Counter, defaultdict

import numpy as np

from experiments.width_ion.language import bound, step

from .common import FRONT, SLOTS, A, I, bit, fraction, tags

MAX_POP = 30000
MAX_QUEUE = 60000
MAX_LATIN = 2048
TOP = 5
SPACE = 26


def segment(model, seq):
    init = model.visible(FRONT)
    h = np.array([list(init)])
    w = np.array([list(init.values())])
    for ch in seq:
        x = I[ch]
        g = model.next[h, SPACE]
        w = np.concatenate(
            (w * model.p[h, x], w * model.p[h, SPACE] * model.p[g, x]), axis=0
        )
        h = np.concatenate((model.next[h, x], model.next[g, x]), axis=0)
    prob = w.sum(axis=1)
    k = int(prob.argmax())
    spaced = "".join((" " if k & (1 << j) else "") + x for j, x in enumerate(seq))
    return spaced, float(prob[k] / prob.sum())


def search(model, latin, want_a):
    opts = [
        latin.opts[i]
        if i != 40
        else "".join(x for x in latin.opts[i] if (x == A) == want_a)
        for i in SLOTS
    ]
    if not all(opts):
        return {
            "impossible_by_single": True,
            "top": [],
            "finished": True,
            "certified": 0,
        }
    c = latin.c
    ub = bound(model, opts)
    queue = []

    def push(text, dist, prior, used):
        values = ub[len(text)]
        limit = prior * sum(w * values[h] for h, w in dist.items())
        if limit:
            heapq.heappush(queue, (-limit, text, dist, prior, used))

    push("", model.visible(FRONT), 1.0, tags(c))
    popped = tested = 0
    top = []
    pending = []
    counts = Counter()
    while (
        queue
        and len(queue) <= MAX_QUEUE
        and popped < MAX_POP
        and tested < MAX_LATIN
        and (len(top) < TOP or -queue[0][0] >= top[-1]["score"] * (1 - 1e-12))
    ):
        neg, s, dist, prior, used = heapq.heappop(queue)
        popped += 1
        if len(s) == len(SLOTS):
            tested += 1
            reason = latin.solve(s)
            counts[reason] += 1
            if reason not in ("ok", "pending"):
                continue
            record = {
                "text": s,
                "score": float(-neg),
                "english": float(sum(dist.values())),
                "fraction": prior,
            }
            if reason == "pending":
                pending.append(record)
            else:
                top.append(record)
                top.sort(key=lambda r: (-r["score"], r["text"]))
                del top[TOP:]
            continue
        b = bit(c, SLOTS[len(s)])
        for x in opts[len(s)]:
            if x in used:
                if used[x] == b:
                    push(s + x, step(model, dist, x), prior, used)
            else:
                left = 13 - sum(k == b for k in used.values())
                if left:
                    push(
                        s + x,
                        step(model, dist, x),
                        prior * (left / (26 - len(used))),
                        used | {x: b},
                    )
    unopened = float(-queue[0][0]) if queue else 0.0
    thresh = max([unopened] + [r["score"] for r in pending])
    for t in top:
        t["spaced"], t["space_share"] = segment(model, t["text"])
    n = sum(t["score"] > thresh * (1 + 1e-12) for t in top)
    return {
        "top": top,
        "popped": popped,
        "remaining": len(queue),
        "tested": tested,
        "counts": dict(counts),
        "pending": pending,
        "unseen_bound": unopened,
        "certified": n,
        "finished": (n == TOP or not (pending or queue)),
    }


def printed(records, latin):
    stats = defaultdict(Counter)
    examples = []
    reasons = Counter()
    for group, book, j, word in records:
        t = word[34:46]
        data = stats[group]
        data["all"] += 1
        if not all(x in latin.opts[i] for i, x in enumerate(t, 34)):
            continue
        data["single"] += 1
        f = fraction(latin.c, t)
        if not f:
            continue
        data["parity"] += 1
        status = latin.solve(t)
        reasons[status] += 1
        if status == "ok":
            data["ok"] += 1
            data["mass"] += f
            if t[6] == A:
                data["count_A"] += 1
                data["mass_A"] += f
        examples.append([group, book, j, t, f, status])
    return {"by_group": stats, "outcomes": reasons, "examples": examples}
