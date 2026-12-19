"""H196　語末を固定せず公開語から後続英字と語の境界を予測する。"""

import os

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[name] = "1"

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
from random import Random

import numpy as np

from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SEED = 19635
S = 26
A = AZ + " "
NUM = {x: i for i, x in enumerate(A)}
PUBLIC_ENDS = [(i + len(w), w) for i, w in sorted(CRIBS.items())]
PROBES = [(stop, w, d) for (stop, w), d in zip(PUBLIC_ENDS, (2, 4))]
TARGET = [stop + d - 1 for stop, _, d in PROBES]
IDS = np.arange(26)


class Model:
    def __init__(self, books):
        texts = [" ".join(words) for words in books]
        self.base = sum(t.count(" ") for t in texts) / sum(len(t) - t.count(" ") - 1 for t in texts)
        histories = []
        counts = []
        for k in range(6):
            hist = Counter()
            for text in texts:
                hist.update(text[i : i + k + 1] for i in range(len(text) - k))
            rows = {}
            for segment, value in hist.items():
                prefix = segment[:-1]
                if prefix not in rows:
                    rows[prefix] = [0] * 27
                rows[prefix][NUM[segment[-1]]] = value
            histories.extend(rows)
            counts.extend(rows.values())
        del rows, hist
        idx = {h: i for i, h in enumerate(histories)}
        n = len(idx)
        self.n = n
        nxt = self.next = np.empty((n, 27), dtype=np.int32)
        p = self.p = np.array(counts, dtype=float)
        for j, h in enumerate(histories):
            if j == 0:
                p[0] += 0.5
                nxt[0] = [idx.get(x, 0) for x in A]
            else:
                prev = idx[h[1:]]
                p[j] += 10 * p[prev]
                if h.endswith(" "):
                    p[j, S] = 0
                nxt[j] = nxt[prev]
                if len(h) < 5:
                    for letter, x in enumerate(A):
                        if h + x in idx:
                            nxt[j, letter] = idx[h + x]
            p[j] /= p[j].sum()
        assert np.allclose(p.sum(axis=1), 1)
        self.future = [None]
        # future[d] は空白を数えず d 文字後を予測する全履歴の分布。
        for d in range(1, 4):
            if d == 1:
                first = p[:, :26].copy()
            else:
                first = np.empty((n, 26))
                for a in range(0, n, 512):
                    b = min(a + 512, n)
                    first[a:b] = np.einsum("ij,ijk->ik", p[a:b, :26], self.future[d - 1][nxt[a:b, :26]])
            future = first + p[:, S, None] * first[nxt[:, S]]
            assert np.allclose(future.sum(axis=1), 1)
            self.future.append(future)

    def visible(self, word, track=False):
        """既知の英字の間の全ての空白配置を、共通の末尾ごとにまとめる。"""
        weights = {int(self.next[0, NUM[word[0]]]): 1.0}
        if track:
            weights = {h: np.zeros(len(word)) for h in weights}
            next(iter(weights.values()))[0] = 1.0
        for j, ch in enumerate(word[1:], 1):
            x = NUM[ch]
            z = defaultdict(float)
            for h, q in weights.items():
                b = self.next[h, S]
                z[self.next[h, x]] += q * self.p[h, x]
                z[self.next[b, x]] += q * self.p[h, S] * self.p[b, x]
                if track:
                    z[self.next[b, x]][j] += q[0] * self.p[h, S] * self.p[b, x]
            if track:
                total = sum(v[0] for v in z.values())
                weights = {i: v / total for i, v in z.items() if v[0] > 0}
            else:
                total = sum(z.values())
                weights = {i: v / total for i, v in z.items() if v > 0}
        return weights

    def joint(self, word, d):
        """境界の有無、直後1文字、d文字後の同時確率。"""
        active = self.visible(word)
        h = np.array(list(active))
        scale = np.array(list(active.values()))
        out = []
        for source, weight in [(h, scale), (self.next[h, S], scale * self.p[h, S])]:
            rows = weight[:, None] * self.p[source, :26]
            next_letters = self.future[d - 1][self.next[source, :26]]
            out.append(np.einsum("ij,ijk->jk", rows, next_letters))
        joint = np.array(out)
        assert abs(joint.sum() - 1) < 1e-11
        return joint

    def advance(self, dist, letter=None):
        """進む英字を指定するか未知のままにし、履歴の重みを一つ進める。"""
        raw = dist + np.bincount(self.next[:, S], weights=dist * self.p[:, S], minlength=self.n)
        if letter is None:
            return np.bincount(
                self.next[:, :26].ravel(),
                weights=(raw[:, None] * self.p[:, :26]).ravel(),
                minlength=self.n,
            )
        x = NUM[letter]
        return np.bincount(self.next[:, x], weights=raw * self.p[:, x], minlength=self.n)

    def phrase(self, word, gap, seq):
        w = np.zeros(self.n)
        for i, x in self.visible(word).items():
            w[i] = x
        for _ in range(gap):
            w = self.advance(w)
        assert abs(w.sum() - 1) < 1e-10
        for letter in seq:
            w = self.advance(w, letter)
        return {"weight": float(w.sum()), "next_O": float(self.advance(w, "O").sum() / w.sum())}


def bit(ct, i):
    return (i + 1 + NUM[ct[i]]) % 2


def group_mask(ct, pins, i, j):
    """各英字対に許される分割の割合を、未定の群に残る文字数から求める。"""
    known = np.full(26, -1, dtype=int)
    for k, x in pins.items():
        b = bit(ct, k)
        assert known[NUM[x]] in (-1, b)
        known[NUM[x]] = b
    x, y = bit(ct, i), bit(ct, j)
    free = known < 0
    n = int(free.sum())
    rx, ry = 13 - int((known == x).sum()), 13 - int((known == y).sum())
    one = np.where(free, rx / max(1, n), known == x)
    two = np.where(free, ry / max(1, n), known == y)
    out = one[:, None] * two[None, :]
    out[free[:, None] & free[None, :]] = rx * (ry - int(x == y)) / max(1, n * (n - 1))
    np.fill_diagonal(out, one * int(x == y))
    return out


def describe(joint):
    a = joint.sum(axis=1)
    a /= a.sum()
    result = {"break": float(a[1].sum())}
    for name, vector in [("any", a.sum(axis=0)), ("start", a[1]), ("inside", a[0])]:
        q = vector / vector.sum()
        result[name] = {
            "A_to_Z": q.tolist(),
            "order": "".join(AZ[k] for k in np.argsort(-q, kind="stable")),
        }
    return result


def main_case(model):
    actual, held = {}, {}
    for stop, word, d in PROBES:
        joint = model.joint(word, d)
        target = stop + d - 1
        updated = joint * group_mask(CT, PUBLIC, stop, target)
        space = sum(model.visible(word, track=True).values())[1:]
        actual[stop] = {
            "word": word,
            "target": target + 1,
            "english": describe(joint),
            "parity": describe(updated),
            "following": {
                "english": describe(joint.swapaxes(1, 2)),
                "parity": describe(updated.swapaxes(1, 2)),
            },
            "internal": {stop - len(word) + 1 + j: float(x) for j, x in enumerate(space)},
        }
        for k in (2, 4):
            hidden = stop - 4 + k - 1
            forecast = describe(model.joint(word[:-4], k))
            held[hidden + 1] = {"prefix": word[:-4], "answer": PUBLIC[hidden], "prediction": forecast}
    return {"real": actual, "held": held}


def artificial(text, pins, targets, num):
    rng = Random(SEED * 10000 + num)
    order = rng.sample(AZ, len(AZ))
    code = []
    for i, x in enumerate(text):
        group, rank = divmod(order.index(x), 13)
        index = 2 * ((rank + rng.randrange(13)) % 13) + (group + i + 1) % 2
        code.append(AZ[index])
    expanded = "".join(code)
    loose = [j for j in range(len(text)) if j not in pins and j not in targets]
    shuffled = [code[j] for j in loose]
    rng.shuffle(shuffled)
    for j, y in zip(loose, shuffled):
        code[j] = y
    return expanded, "".join(code)


def pack(model, pt, ct, neg, pins, stop, width, d, end):
    joint = model.joint(pt[stop - width : stop], d)
    target = stop + d - 1
    truth = NUM[pt[target]]
    values = {}
    for name, c in [("english", None), ("parity", ct), ("shuffle", neg)]:
        v = joint if c is None else joint * group_mask(c, pins, stop, target)
        mass = v.sum(axis=1)
        probability = mass[1].sum() / mass.sum()
        row = [probability]
        for q in (mass.sum(axis=0), mass[1], mass[0]):
            scaled = q / q.sum()
            row.extend([scaled[truth], np.count_nonzero(scaled >= scaled[truth] - 1e-12)])
        values[name] = row
    return bool(end), values


def summary(rows, baseline):
    state = np.array([x[0] for x in rows], dtype=bool)
    ref = np.where(state, baseline, 1 - baseline)
    result = {"n": len(rows), "ends": int(state.sum()), "baseline_log": float(np.log(ref).mean())}
    for name in ("english", "parity", "shuffle"):
        v = np.array([x[1][name] for x in rows])
        p = v[:, 0]
        assert (p > 0).all() and (p < 1).all()
        good, bad = np.round(p[state], 10), np.round(p[~state], 10)
        auc = ((good[:, None] > bad) + 0.5 * (good[:, None] == bad)).mean()
        bins = []
        for t in range(10):
            subset = (p >= t / 10) & (p < (t + 1) / 10)
            bins.append(
                {
                    "n": int(subset.sum()),
                    "true": int(state[subset].sum()),
                    "mean": float(p[subset].mean()) if subset.any() else None,
                }
            )
        res = {
            "correct": int(((p > 0.5) == state).sum()),
            "auc": float(auc),
            "log": float(np.log(np.where(state, p, 1 - p)).mean()),
            "bins": bins,
        }
        for k, condition in enumerate(("any", "start", "inside")):
            assigned = v[:, 1 + 2 * k]
            ranks = v[:, 2 + 2 * k]
            res[condition] = {
                "top1": int((ranks == 1).sum()),
                "top3": int((ranks <= 3).sum()),
                "log": float(np.log(assigned).mean()),
            }
        result[name] = res
    return result


def language_details(books):
    totals = Counter()
    patterns = {seq: Counter() for seq in ("LANST", "NST")}
    for words in books:
        text = "".join(words)
        edges = set(accumulate(map(len, words)))
        totals["letters"] += len(text)
        totals["tokens"] += len(words)
        for _, word, _ in PROBES:
            prefix = word[-5:]
            for m in re.finditer(prefix, text):
                if m.end() < len(text):
                    totals[prefix] += 1
                    totals[prefix + "_end"] += int(m.end() in edges)
        for seq, vals in patterns.items():
            for m in re.finditer(seq, text):
                if m.end() < len(text):
                    vals[text[m.end()]] += 1
    return {
        "counts": dict(totals),
        "continuations": {k: dict(sorted(v.items())) for k, v in patterns.items()},
    }


def evaluate(model, held, plaques):
    results = {}
    serial = 0
    digest = sha256()
    for ident, words in held.items():
        text = "".join(words)
        ends = set(accumulate(map(len, words)))
        pool = range(0, len(text) - len(CT) + 1, len(CT))
        starts = sorted(Random(SEED + ident).sample(pool, min(1024, len(pool))))
        rows = {j: [] for j, _, _ in PROBES}
        for a in starts:
            pt = text[a : a + len(CT)]
            pins = {i: pt[i] for i in PUBLIC}
            ct, neg = artificial(pt, pins, TARGET, serial)
            digest.update((pt + ct + neg).encode())
            serial += 1
            for j, word, d in PROBES:
                rows[j].append(pack(model, pt, ct, neg, pins, j, len(word), d, a + j in ends))
        results[ident] = {
            "offsets": starts,
            "probes": {j: summary(x, model.base) for j, x in rows.items()},
        }
        print(ident, len(starts), flush=True)
    for ident, words in plaques.items():
        text = "".join(words)
        ends = set(accumulate(map(len, words)))
        details = {}
        for j, word, d in PROBES:
            rows = []
            width = len(word)
            for stop in range(width, len(text) - d + 1):
                pins = {i: text[i] for i in range(stop - width, stop)}
                ct, neg = artificial(text, pins, [stop + d - 1], serial)
                digest.update((text + ct + neg).encode())
                serial += 1
                rows.append(pack(model, text, ct, neg, pins, stop, width, d, stop in ends))
            details[j] = summary(rows, model.base)
        results[ident] = {"probes": details}
        print(ident, len(rows), flush=True)
    return {"samples": results, "synthetic_hash": digest.hexdigest(), "synthetic_n": serial}


def main():
    data = read_books()
    training = dict(list(data.items())[:6])
    held = dict(list(data.items())[6:])
    payload = build_k123_payload()
    plaques = {}
    for name in ("k1", "k2", "k3"):
        words = re.findall("[A-Z]+", payload[name]["readable_plaintext"])
        assert "".join(words) == payload[name]["plaintext"]
        plaques[name] = words
    model = Model(training.values())
    print("model", model.n, model.base, flush=True)
    out = main_case(model)
    out.update(contexts=model.n, baseline=model.base, training=list(training))
    out["texts"] = {
        name: language_details(group.values())
        for name, group in [("train", training), ("held", held), ("k123", plaques)]
    }
    out["phrases"] = {
        seq: model.phrase(PROBES[0][1], gap, seq) for seq, gap in [("LANST", 5), ("NST", 7)]
    }
    out.update(evaluate(model, held, plaques))
    (HERE / "results.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
