"""H159の独立検算。保存した対照得点は再集計し、実物は全鍵を再採点する。"""

from collections import Counter
from math import isclose
import json
import os
from pathlib import Path
import random
from statistics import median

for variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[variable] = '1'
import numpy as np

from k4.data import CRIB_CHARS as PUBLIC, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, check_cribs
from experiments.parity_period16.verify import tables

HERE = Path(__file__).resolve().parent
DATA = HERE.parent/'running_key_followup'/'identification'
M, W = len(AZ), 9
Y = [AZ.index(c) for c in CT]
KNOWN = ''.join(sorted(set(PUBLIC.values())))
OTHER = ''.join(c for c in AZ if c not in KNOWN)
MASK = [36, *range(39, 47)]
HIDDEN = [i for i in range(len(Y)) if i not in PUBLIC]
SCORE = [i for i in HIDDEN if i+1 not in MASK]
assert len(SCORE) == 64


def nine(saved):
    """H155の差の経路に従い、平文字番号を直接求める。独立な4列を26の4乗通り試す。"""
    def delta(a, b, d):
        assert (a-b) % W == 0
        return (Y[b-1]-Y[a-1]-(b-a)//W*d) % M

    fixed = {}
    for a, b in ((22, 31), (23, 32), (24, 33), (25, 34), (27, 72)):
        assert PUBLIC[a-1] == PUBLIC[b-1]
        fixed[(a-1) % W], = [d for d in range(M) if delta(a, b, d) == 0]
    free = [j for j in range(W) if j not in fixed]
    assert len(free) == 4
    d = np.empty((W, M**4), dtype=np.int16)
    d[free] = np.indices((M,)*4, dtype=np.int16).reshape(4, -1)
    for j, value in fixed.items():
        d[j] = value
    ranks = {PUBLIC[22-1]: np.zeros(d.shape[1], dtype=np.int16)}
    for a, b in ((22, 67), (65, 29), (29, 74), (25, 70), (73, 28),
                 (28, 64), (66, 30), (71, 26), (69, 24)):
        ranks[PUBLIC[b-1]] = (ranks[PUBLIC[a-1]] + delta(a, b, d[(a-1) % W])) % M
    x, y, z = (PUBLIC[j-1] for j in (23, 68, 27))
    assert set(KNOWN) - ranks.keys() == {x, y, z}
    # 10文字が占める番号を除く。次の2文字には同じ列から求めた差だけを使う。
    vacant = np.ones((d.shape[1], M), bool)
    for values in ranks.values():
        vacant[np.arange(len(vacant)), values] = False
    gap = delta(23, 68, fixed[(23-1) % W])
    assert gap != 0
    ok = (vacant.sum(axis=1) == M-len(ranks))
    vx, a = np.nonzero(vacant & vacant[:, (np.arange(M)+gap) % M] & ok[:, None])
    small = (np.minimum(d, M-d) <= 3).all(axis=0)
    assert saved['shift_vectors'] == dict(small=len(np.unique(vx[small[vx]])), nine=len(np.unique(vx)))
    for narrow in (True, False):
        take = np.flatnonzero(small[vx] == narrow)
        for start in range(0, len(take), 4096):
            h = take[start:start+4096]
            ids = vx[h]
            part = {c: row[ids] for c, row in ranks.items()}
            part[x], part[y] = a[h], (a[h]+gap) % M
            blanks = vacant[ids].copy()
            for c in (x, y):
                blanks[np.arange(len(ids)), part[c]] = False
            # 最後の1字はまだ空いている各番号に置く。
            src, last = np.nonzero(blanks)
            full = {c: row[src] for c, row in part.items()} | {z: last}
            table = np.asarray([full[c] for c in KNOWN], dtype=np.int16)
            steps = d[:, ids[src]]
            starts = np.empty_like(steps)
            for i, c in PUBLIC.items():
                r, j = divmod(i, W)
                starts[j] = (Y[i]-full[c]-r*steps[j]) % M
            yield narrow, table, starts, steps


def sixteen():
    """H149の別実装から平文字番号と全16位相を取る。"""
    records = sorted(tables(16), key=lambda t: t[0])
    starts = np.asarray([k for k, _ in records], dtype=np.int16).T.copy()
    ranks = np.asarray([[t[c] for c in KNOWN] for _, t in records], dtype=np.int16).T.copy()
    return ranks, starts, None


def weights():
    """文字別の定常確率と同時確率を14群に足し上げて対数比を求める。"""
    with np.load(DATA/'lm_bigram.npz') as f:
        prob, trans = f['pi'], f['T']
    classes = [KNOWN.index(c) if c in KNOWN else len(KNOWN) for c in AZ]
    size = len(KNOWN)+1
    joint = np.zeros((size, size))
    for i, a in enumerate(classes):
        for j, b in enumerate(classes):
            joint[a, b] += prob[i]*trans[i, j]
    freq = joint.sum(axis=1)
    uniform = np.bincount(classes)/M
    return np.log(np.vstack((joint/freq[:, None], freq))/uniform)


LOSS = weights()


def score_plain(pt):
    total = 0.
    for i in SCORE:
        x = KNOWN.index(pt[i]) if pt[i] in KNOWN else len(KNOWN)
        total += LOSS[prev if i-1 in SCORE else -1, x]
        prev = x
    return total


def evaluate(table, starts, steps):
    n = table.shape[1]
    cols = np.arange(n)
    inverse = np.full((M, n), len(KNOWN), dtype=np.uint8)
    for char, ranks in enumerate(table):
        assert np.all(inverse[ranks, cols] == len(KNOWN))
        inverse[ranks, cols] = char
    width = len(starts)
    base = (starts % 2 == np.arange(width)[:, None] % 2).all(axis=0)
    if steps is not None:
        base &= (steps % 2 == 1).all(axis=0)
    # 各番号が実物の奇数群・偶数群のどちらに現れたかを記録する。
    seen = np.zeros((M, n), dtype=np.uint8)
    symbols = np.empty((len(Y), n), dtype=np.uint8)
    scores = np.zeros(n)
    for i, y in enumerate(Y):
        row, col = divmod(i, width)
        shift = starts[col] if steps is None else starts[col]+row*steps[col]
        rank = (y-shift) % M
        seen[rank, cols] |= 1 + (i+1+y) % 2
        symbols[i] = inverse[rank, cols]
        if i in PUBLIC:
            assert np.all(symbols[i] == KNOWN.index(PUBLIC[i]))
        elif i in SCORE:
            scores += LOSS[symbols[i-1] if i-1 in SCORE else -1, symbols[i]]
    valid = (seen != 3).all(axis=0)
    for bit in (1, 2):
        valid &= (seen == bit).sum(axis=0) <= M//2
    assert np.array_equal(valid, base)
    return scores, symbols, valid


class Summary:
    def __init__(self):
        self.total = self.valid = self.ties = 0
        self.maximum = -np.inf
        self.domains = np.zeros((2, len(Y), len(KNOWN)+1), dtype=bool)

    def add(self, scores, symbols, valid):
        best = scores.max()
        if best > self.maximum:
            self.maximum = best
            self.index = self.total+int(scores.argmax())
            self.ties = 0
        if best == self.maximum:
            self.ties += int((scores == best).sum())
        self.total += len(scores)
        self.valid += int(valid.sum())
        for i in HIDDEN:
            self.domains[0, i] |= np.bincount(symbols[i], minlength=len(KNOWN)+1) > 0
            self.domains[1, i] |= np.bincount(symbols[i, valid], minlength=len(KNOWN)+1) > 0

    def check(self, name, rec):
        assert self.total == rec['keys'] and self.valid == rec['structural'] == rec['observed']
        assert rec['extra_case'] is None
        assert isclose(self.maximum, rec['value'], abs_tol=1e-10)
        assert self.ties == rec['ties'] and self.index == rec['index']
        for mode, field in enumerate(('domains', 'empirical_domains')):
            choices = {}
            for i in HIDDEN:
                bits = self.domains[mode, i]
                letters = ''.join(x for x, yes in zip(KNOWN, bits) if yes)
                choices[str(i+1)] = ''.join(sorted(letters+(OTHER if bits[-1] else '')))
            assert choices == rec[field]
        assert rec['forced'] == {i: v for i, v in rec['domains'].items() if len(v) == 1}
        print(name, self.total, self.valid, self.index, self.maximum, 'p', rec['p'], flush=True)


def encrypt(name, rec):
    item = rec['sample']
    pt, rank, out = item['plaintext'], item['input'], item['output']
    assert out == AZ and sorted(rank) == list(AZ)
    assert item['direction'] == 'forward' and item['operation'] == 'add'
    assert item['first_column'] == 1 and item['first_row_shift'] == 0
    assert len(pt) == len(CT) and check_cribs(pt) == (len(PUBLIC),)*2
    rows = [out[k:]+out[:k] for k in item['starts']]
    steps = item['steps']
    if name == 'sixteen':
        assert len(rows) == 16 and not steps and item['starts'][0] == 0
        steps = [0]*16
    else:
        assert len(rows) == len(steps) == W and rank[0] == PUBLIC[22-1]
        if name == 'small':
            assert max(min(v, M-v) for v in steps) <= 3
    check = []
    for i, x in enumerate(pt):
        j = i % len(rows)
        check.append(rows[j][rank.index(x)])
        v = steps[j]
        rows[j] = rows[j][v:] + rows[j][:v]
    assert ''.join(check) == CT and isclose(score_plain(pt), rec['value'], abs_tol=1e-10)


def validate_statistics(saved):
    real, null = saved['real'], saved['null']
    assert set(null) == set(real) == {'small', 'nine', 'sixteen'}
    assert all(len(v) == 199 for v in null.values())
    assert all(x <= y for x, y in zip(null['small'], null['nine']))
    merged = [max(row) for row in zip(*null.values())]
    assert saved['combined']['value'] == max(v['value'] for v in real.values())
    for name, rec in (real | {'combined': saved['combined']}).items():
        scores = merged if name == 'combined' else null[name]
        ge = sum(s >= rec['value'] for s in scores)
        assert rec['median'] == median(scores) and rec['ge'] == ge
        assert rec['threshold'] == sorted(scores, reverse=True)[1]
        assert rec['p'] == (ge+1)/(len(scores)+1)
    extracts = {row['pair_id']: row['plaintext_97']
                for row in json.loads((DATA/'dataset/truth.json').read_text('utf-8'))}
    rng = random.Random(saved['seed'])
    checklist = {name: Counter() for name in real}
    assert len(extracts) == 48
    assert [(r['source'], r['excerpt']) for r in saved['positives']] == [
        (n, x) for n in ('small', 'nine', 'sixteen') for x in sorted(extracts)]
    for record in saved['positives']:
        name = record['source']
        assert rng.randrange(real[name]['keys']) == record['key']
        rng.sample(OTHER, len(OTHER))
        value = score_plain(extracts[record['excerpt']])
        assert isclose(value, record['value'], abs_tol=1e-10)
        maxima = record['maxima']
        assert maxima['small'] <= maxima['nine'] and maxima[name] >= value-1e-9
        if record['key_hit']:
            assert isclose(maxima[name], value, abs_tol=1e-10)
        above = sum(s >= max(maxima.values()) for s in merged) <= 1
        assert record['above'] == above
        u, v = maxima['nine'], maxima['sixteen']
        correct = u < v if name == 'sixteen' else u > v
        checklist[name].update(key=int(record['key_hit']), above=int(above), family=int(correct))
    assert checklist == saved['summary']
    print('combined', saved['combined'], 'controls', len(merged), len(saved['positives']), flush=True)


def main():
    saved = json.loads((HERE/'results.json').read_text('utf-8'))
    assert saved['masks'] == MASK
    for name, rec in saved['real'].items():
        encrypt(name, rec)
    validate_statistics(saved)
    summary = {name: Summary() for name in saved['real']}
    summary['sixteen'].add(*evaluate(*sixteen()))
    summary['sixteen'].check('sixteen', saved['real']['sixteen'])
    for narrow, *batch in nine(saved):
        result = evaluate(*batch)
        summary['nine'].add(*result)
        if narrow:
            summary['small'].add(*result)
    for name in ('small', 'nine'):
        summary[name].check(name, saved['real'][name])


if __name__ == '__main__':
    main()
