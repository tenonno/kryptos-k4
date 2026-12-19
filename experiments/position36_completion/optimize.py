"""最大4変数の整数値関数を足し、平文番号の全単射について最大化する。"""

from collections import Counter
from math import factorial

from experiments.position36_holdout.run import AZ, LM, OTHER, np

SCALE = 1_000_000
NAMES = [AZ.index(x) for x in OTHER]


def coefficients():
    with np.load(LM) as model:
        return [np.rint(model[f'll{k}']*SCALE).astype(np.int64) for k in range(1, 5)]


def windows(positions):
    start = 0
    for j, i in enumerate(positions):
        if not j or i != positions[j-1]+1:
            start = i
        yield list(range(max(i-3, start), i+1))


def score(arr, positions, weights):
    data = np.atleast_2d(arr)
    total = np.zeros(len(data), dtype=np.int64)
    for w in windows(positions):
        total += weights[len(w)-1][tuple(data[:, w].T)]
    return total


def terms(plain, positions, weights, alphabet=OTHER):
    """平文字列のうち alphabet 内の文字を番号の仮名とする。"""
    factors = {}
    choices = np.array([AZ.index(x) for x in alphabet])
    for w in windows(positions):
        name = ''.join(plain[i] for i in w)
        variables = tuple(sorted({alphabet.index(x) for x in name if x in alphabet}))
        axes = np.ix_(*(choices for v in variables))
        ix = tuple(axes[variables.index(alphabet.index(x))] if x in alphabet else AZ.index(x)
                   for x in name)
        factors[variables] = factors.get(variables, 0)+weights[len(w)-1][ix]
    return factors


def solve(factors, n=len(OTHER)):
    """表を埋める順に各項の上界の減少量を求め、残る上界で枝を切る。"""
    impact = Counter()
    for group, table in factors.items():
        for axis, v in enumerate(group):
            impact[v] += float(np.ptp(table, axis=axis).mean())/len(group)
    order = [v for v, _ in impact.most_common()]
    blanks = sorted(set(range(n))-set(order))
    costs = [{} for v in order]
    bound = 0
    for group, table in factors.items():
        ordered = sorted(group, key=order.index)
        partial = np.asarray(table).transpose(tuple(group.index(v) for v in ordered))
        while ordered:
            v = ordered.pop()
            before = partial.max(axis=-1)
            delta = partial-before[..., None]
            row = costs[order.index(v)]
            dep = tuple(ordered)
            row[dep] = row.get(dep, 0)+delta
            partial = before
        bound += int(partial)

    values = [-1]*n
    best = -10**18
    best_key = None
    nodes = checked = ties = 0
    # 上界が各項で同時に達成できなくても減少分を差し引けば常に安全。
    def search(level, available, upper):
        nonlocal best, best_key, nodes, checked, ties
        nodes += 1
        if level == len(order):
            for v, x in zip(blanks, sorted(available)):
                values[v] = x
            current = tuple(values)
            if upper > best:
                best, best_key, ties = upper, current, 0
            if upper == best:
                best_key = min(best_key, current)
                ties += factorial(len(available))
            checked += factorial(len(available))
            return
        row = costs[level]
        delta = sum(t[tuple(values[v] for v in dep)] for dep, t in row.items())
        v = order[level]
        for x in sorted(available, key=delta.__getitem__, reverse=True):
            limit = upper+int(delta[x])
            if limit < best:
                checked += factorial(len(available)-1)
                continue
            values[v] = x
            search(level+1, available-{x}, limit)

    search(0, set(range(n)), bound)
    assert checked == factorial(n)
    assert sorted(best_key) == list(range(n)) and ties > 0
    return dict(score=best, key=best_key, ties=ties, absent=blanks, nodes=nodes, bound=bound)
