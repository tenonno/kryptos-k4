"""H256　偶奇群別の二字組の一様換字と、強制等号の下での条件付き抽出。"""

from collections import Counter
from math import exp, log
from pathlib import Path

import numpy as np

from experiments.width_joint.engine import (
    FULL,
    Joint,
    arrange,
    multiply,
    schedule,
)
from experiments.width_markov.constraints import AZ, CT, PUBLIC, N, U
from experiments.width_markov.run import Chain

HERE = Path(__file__).resolve().parent
SEED = 25643
TARGETS = [14, 41, 42, 43, 44, 45, 46, 78]


def symbols(code, start, omitted=(), known_letters=PUBLIC):
    labels = FULL.copy()
    paired = []
    counts = Counter()
    first = {}
    for i in range(start, N - 1, 2):
        if i in omitted or i + 1 in omitted:
            continue
        v = code[i : i + 2]
        if v in first:
            labels[i] = first[v]
            labels[i + 1] = first[v] + 1
        else:
            counts[tuple(AZ.index(x) % 2 for x in v)] += 1
            paired.append((i, i + 1))
            first[v] = i
    fixed = {}
    for i, x in known_letters.items():
        if fixed.setdefault(labels[i], x) != x:
            return None
    known = [(fixed[i], fixed[j]) for i, j in paired if i in fixed and j in fixed]
    if len(set(known)) != len(known):
        return None
    allowed = [fixed.get(r, AZ) for r in labels]
    return labels, paired, counts, fixed, allowed


def normalize(counts, base, score, n, positions=None):
    if positions is None:
        positions = len(U)
    return (
        log(score / base)
        + (n - positions) * log(13)
        + 48 * log(169)
        - sum(log(169 - j) for d in counts.values() for j in range(d))
    )


class Sample:
    def __init__(self, eng, spec, alternate=False, targets=TARGETS):
        self.targets = targets
        labels, paired, _counts, fixed, allowed = spec
        nodes, alpha = arrange(labels, allowed, FULL, eng.active)
        order, width = schedule(nodes, alpha, alternate, eng.edges)
        self.width = width
        self.eng = eng
        self.labels = labels
        self.fixed = fixed
        self.order = [i for i in order if labels[i] not in fixed]
        self.n = len(self.order)
        self.idx = {labels[i]: j for j, i in enumerate(self.order)}
        self.dom = [eng.domain(eng.q[i], AZ) for i in self.order]
        self.perm = {i: self.idx[labels[i]] for i in eng.active if labels[i] not in fixed}
        self.known = {i: AZ.index(fixed[labels[i]]) for i in range(N) if labels[i] in fixed}
        self.board = np.zeros(676, bool)
        self.final = {}
        for left, right in paired:
            if left in fixed and right in fixed:
                self.board[self.known[left] * 26 + self.known[right]] = True
                continue
            a = self.idx.get(left, self.n)
            b = self.idx.get(right, self.n)
            assert min(a, b) not in self.final
            self.final[min(a, b)] = (left, right)
        self.links = [[] for _ in range(self.n)]
        self.unary = [np.ones(26) for _ in range(self.n)]
        self.constant = 1.0
        for i in eng.begins:
            if i in self.perm:
                self.unary[self.perm[i]] *= eng.start
            else:
                self.constant *= eng.start[self.known[i]]
        for i, j in eng.edges:
            a, b = self.perm.get(i), self.perm.get(j)
            t = eng.matrix
            if a is None and b is None:
                self.constant *= t[self.known[i], self.known[j]]
            elif a is None:
                self.unary[b] *= t[self.known[i]]
            elif b is None:
                self.unary[a] *= t[:, self.known[j]]
            elif a == b:
                self.unary[a] *= np.diag(t)
            elif a < b:
                self.links[a].append((b, t))
            else:
                self.links[b].append((a, t.T))

    def messages(self, idx):
        domains = [d[idx] for d in self.dom]
        terms = [[] for _ in range(self.n)]
        trace = []
        score = np.full(len(idx), self.constant)
        for k, d in enumerate(domains):
            f = terms[k]
            f.append(((k,), self.unary[k][d] / d.shape[1]))
            for j, t in self.links[k]:
                f.append(((k, j), t[d[:, :, None], domains[j][:, None, :]]))
            scope = tuple(sorted({a for u, _ in f for a in u}))
            joint = multiply(f, scope)
            marginal = joint.sum(1)
            joint /= marginal[:, None]
            trace.append((scope[1:], joint.swapaxes(0, 1)))
            if len(scope) > 1:
                terms[scope[1]].append((scope[1:], marginal))
            else:
                score *= marginal
            terms[k] = None
        return score, trace

    def draw(self, idx, post, trace, rng, prune=True):
        # 逆の順で1変数を得る。1変数はせいぜい異なる刻字対の一つにしか含まれない。
        m = len(post)
        rr = np.arange(m)
        weights = np.ones(m)
        board = np.broadcast_to(self.board, (m, 676)).copy()
        choices = [None] * self.n
        chars = [None] * N
        for i, x in self.known.items():
            chars[i] = x
        for k in range(self.n - 1, -1, -1):
            parents, prob = trace[k]
            pdf = prob[(slice(None), post, *(choices[j] for j in parents))].T
            alphabet = self.dom[k][idx[post]]
            if k in self.final:
                a, b = self.final[k]
                if self.idx.get(a) == k:
                    other = chars[b]
                    seq = 26 * alphabet + (other if isinstance(other, int) else other[:, None])
                else:
                    other = chars[a]
                    seq = alphabet + 26 * (other if isinstance(other, int) else other[:, None])
                if prune:
                    pdf = np.where(board[rr[:, None], seq], 0.0, pdf)
            accum = pdf.cumsum(axis=1)
            sums = accum[:, -1]
            weights *= sums
            pick = (accum < rng.random((m, 1)) * sums[:, None]).sum(1)
            choices[k] = pick
            x = alphabet[rr, pick]
            chars[self.labels[self.order[k]]] = x
            if k in self.final:
                chosen = seq[rr, pick]
                if not prune:
                    weights[board[rr, chosen]] = 0.0
                board[rr, chosen] = True
        weights = self.adjust(weights, chars, idx[post])
        return weights, np.column_stack(
            [np.broadcast_to(chars[self.labels[i - 1]], m) for i in self.targets]
        )

    def adjust(self, weights, chars, part_ids):
        return weights

    def estimate(self, scores, rng, num, prune=True):
        ids = rng.choice(len(scores), size=num, p=scores / scores.sum())
        ids.sort()
        uniq, first = np.unique(ids, return_index=True)
        first = np.append(first, num)
        chunks = {0: 2048, 1: 2048, 2: 384, 3: 40, 4: 4}
        cap = chunks[self.width]
        hist = np.zeros((len(self.targets), 26))
        sum1 = sum2 = 0.0
        check = 0.0
        for i in range(0, len(uniq), cap):
            j = min(i + cap, len(uniq))
            idx = uniq[i:j]
            post = np.repeat(np.arange(j - i), np.diff(first[i : j + 1]))
            values, trace = self.messages(idx)
            check = max(check, float(np.abs(values / scores[idx] - 1).max()))
            for offset in range(0, len(post), 8192):
                weight, trials = self.draw(idx, post[offset : offset + 8192], trace, rng, prune)
                sum1 += float(weight.sum())
                sum2 += float(weight @ weight)
                for k, y in enumerate(trials.T):
                    hist[k] += np.bincount(y, weights=weight, minlength=26)
            del trace
        assert check < 1e-9
        return sum1 / num, sum2 / num, hist / num, check


def evaluate(code, start, eng, base, seed, num, alt=False, prune=True):
    spec = symbols(code, start)
    if spec is None:
        return {"status": "impossible", "ratio": 0.0}
    labels, _, counts, _, allowed = spec
    result = eng.compute(labels, allowed)
    if not result["done"]:
        return {"status": "width", "width": result["width"]}
    sampler = Sample(eng, spec, alt)
    if sampler.width > 4:
        return {"status": "width", "width": sampler.width}
    scale = exp(normalize(counts, base, result["score"], sampler.n))
    m, s, h, error = sampler.estimate(result["per_part"], np.random.default_rng(seed), num, prune)
    if not m:
        return {"status": "empty", "estimate": 0.0}
    err = (max(0.0, s / m**2 - 1) / (num - 1)) ** 0.5
    return {
        "status": "ok",
        "ratio": m * scale,
        "mass": m,
        "pre": scale,
        "se": err * scale * m,
        "ess": num * m * m / s,
        "width": result["width"],
        "classes": list(counts.values()),
        "variables": sampler.n,
        "check": error,
        "marginal": {
            str(i): dict(zip(AZ, (v / m).tolist(), strict=True)) for i, v in zip(TARGETS, h, strict=True)
        },
    }


def compare(code, model, seed, num, alt=False, prune=True):
    eng = Joint(code, model)
    base = Chain(model, code)
    r = [evaluate(code, s, eng, base.reference, seed + s, num, alt, prune) for s in (0, 1)]
    eng.domain.cache_clear()
    base.masks.cache_clear()
    return r


if __name__ == "__main__":
    from time import perf_counter

    from experiments.width_markov.constraints import material

    m, _ = material()
    for n in [2048, 8192]:
        t = perf_counter()
        x = compare(CT, m, SEED, n)
        print(
            n,
            round(perf_counter() - t, 3),
            [{k: v for k, v in r.items() if k != "marginal"} for r in x],
            flush=True,
        )
