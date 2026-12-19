"""縮小した全順列を直接採点し、保存した2つの実物補完と対照集計を検算する。"""

from collections import Counter
from hashlib import sha256
from itertools import combinations, permutations
import json
from math import factorial, isclose
import os
from pathlib import Path
import random
from statistics import median
import sys

for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

from k4.data import CRIB_CHARS, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, check_cribs
from . import optimize

HERE = Path(__file__).parent
H160 = HERE.parent/'position36_holdout'
LM = HERE.parent/'running_key_followup'
KNOWN = ''.join(sorted(set(CRIB_CHARS.values())))
OTHER = ''.join(c for c in AZ if c not in KNOWN)
MIDDLE = list(range(34, 63))
ALL = [i for i in range(len(CT)) if i not in CRIB_CHARS]
OUTSIDE = [i for i in ALL if i not in MIDDLE]
FOCUS = [36, *range(39, 47)]
SCALE = 1_000_000


def read(path):
    return json.loads(path.read_text('utf-8'))


def language():
    path = LM/'audit/train_lm.npz'
    assert sha256(path.read_bytes()).hexdigest() == (
        'b6101e4a23546648817dfec8f5635e0386edaf1b76b78055c073ee0b2a2ee746')
    with np.load(path) as f:
        return [f[f'll{k}'] for k in range(1, 5)]


def raw_score(text, positions, coeff):
    """位置を左から読み、区間の開始で履歴を捨てる。1項ごとに整数へ丸める。"""
    total, last, context = 0, -2, ''
    for i in positions:
        context = (context[-3:] if i == last+1 else '') + text[i]
        cell = tuple(AZ.index(c) for c in context)
        total += round(float(coeff[len(cell)-1][cell])*SCALE)
        last = i
    return total


def compare_small(original, coeff):
    """条件付き上界を使わず、縮小文字表の全順列を平文に適用する。"""
    weights = optimize.coefficients()
    assert optimize.OTHER == OTHER
    rng = random.Random(16136)
    tests = [(original, mask, OTHER[:7]) for mask in (MIDDLE, OUTSIDE, ALL)]
    # 一切出ない変数、同じ文字が繰り返される窓、途中に穴のある区間。
    tests.extend([(KNOWN, list(range(len(KNOWN))), OTHER[:5]),
                  (OTHER[2]*6, [0, 1, 2, 3, 4, 5], OTHER[:6]),
                  (OTHER[:6]*2, [0, 1, 2, 6, 7, 9, 10], OTHER[:6])])
    for n in range(2, 7):
        for _ in range(6):
            choices = OTHER[:n]
            plain = ''.join(rng.choices(choices+KNOWN[:3], k=21))
            mask = sorted(rng.sample(range(len(plain)), 16))
            tests.append((plain, mask, choices))
    total = tied = 0
    for text, mask, alphabet in tests:
        maximum, first, ties = None, None, 0
        for word in permutations(alphabet):
            candidate = text.translate(str.maketrans(alphabet, ''.join(word)))
            value = raw_score(candidate, mask, coeff)
            if maximum is None or value > maximum:
                maximum, first, ties = value, word, 0
            ties += value == maximum
            total += 1
        result = optimize.solve(optimize.terms(text, mask, weights, alphabet), len(alphabet))
        assert result['score'] == maximum <= result['bound']
        assert result['ties'] == ties
        assert tuple(alphabet[v] for v in result['key']) == first
        assert result['absent'] == [i for i, x in enumerate(alphabet)
                                    if all(text[j] != x for j in mask)]
        tied += ties > 1
    # 出現する2変数にも複数の最大解を置き、探索順と辞書順が異なる場合を検査。
    cost = np.zeros((5, 5), dtype=np.int64)
    cost[3, 1] = cost[0, 2] = 8
    cost[4, 4] = 9  # 全単射では到達できない緩い上界
    result = optimize.solve({(0, 1): cost, (1,): np.array([0, 3, 3, 0, -100])}, 5)
    brute = [(int(cost[k[0], k[1]])+[0, 3, 3, 0, -100][k[1]], k)
             for k in permutations(range(5))]
    best = max(x for x, _ in brute)
    winners = [k for x, k in brute if x == best]
    assert (result['score'], result['ties'], result['key']) == (best, len(winners), min(winners))
    print('permutation tests', len(tests)+1, 'permutations', total+factorial(5),
          'with ties', tied+1, flush=True)


def reencrypt(item):
    """平文字の番号と位置だけから刻字を計算する。"""
    assert item['operation'] == 'add' and item['direction'] == 'forward'
    assert item['first_row_shift'] == 0 and item['first_column'] == 1
    starts, steps = item['starts'], item['steps']
    assert len(starts) == len(steps) == 9
    assert all(0 <= k < len(AZ) for k in starts+steps)
    assert sorted(item['input']) == list(AZ) and item['output'] == AZ
    assert check_cribs(item['plaintext']) == (len(CRIB_CHARS),)*2
    code = []
    for i, x in enumerate(item['plaintext']):
        r, j = divmod(i, len(starts))
        v = item['input'].index(x) + starts[j] + r*steps[j]
        code.append(AZ[v % len(AZ)])
    assert ''.join(code) == CT


def selected():
    match = read(H160/'selected.json')['center'][0]
    real = read(H160/'results.json')['center']['real']
    assert match['family'] == 'nine' and match['ties'] == 1
    assert all(real[k] == v for k, v in match.items())
    sample = real['sample']
    assert ''.join(x for x in sample['input'] if x in OTHER) == OTHER
    reencrypt(sample)
    # H160の鍵選びに使った14記号の2文字モデルも、26文字の同時確率から再計算。
    with np.load(LM/'identification/lm_bigram.npz') as f:
        pi, step = f['pi'], f['T']
    labels = {x: KNOWN.index(x) if x in KNOWN else len(KNOWN) for x in AZ}
    tags = [labels[x] for x in AZ]
    freq = np.bincount(tags, weights=pi)
    uniform = np.bincount(tags)/len(AZ)
    joint = np.zeros((len(freq), len(freq)))
    for i, a in enumerate(tags):
        for j, b in enumerate(tags):
            joint[a, b] += pi[i]*step[i, j]
    ll = 0.
    text = sample['plaintext']
    for i in OUTSIDE:
        cur = labels[text[i]]
        prob = freq[cur]
        if i-1 in OUTSIDE:
            prev = labels[text[i-1]]
            prob = joint[prev, cur]/freq[prev]
        ll += np.log(prob/uniform[cur])
    assert isclose(ll, match['score'], abs_tol=1e-10)
    return sample


def verify_item(original, item, fit, info, coeff):
    reencrypt(item)
    assert all(v == item[k] for k, v in original.items() if k not in ('plaintext', 'input'))
    table = str.maketrans(original['input'], item['input'])
    assert KNOWN.translate(table) == KNOWN
    assert original['plaintext'].translate(table) == item['plaintext']
    assert raw_score(item['plaintext'], fit, coeff)/SCALE == info['value']
    absent = [x for x in OTHER if all(original['plaintext'][i] != x for i in fit)]
    assert info['untrained'] == [i+1 for i in MIDDLE if original['plaintext'][i] in absent]
    assert info['ties'] % factorial(len(absent)) == 0
    # 最適解の中では採点区間に現れない番号を辞書順で補う。
    remainder = ''.join(absent).translate(table)
    assert ''.join(sorted(remainder)) == remainder
    # 未使用番号の並べ替えと1組の入れ替えで、報告された全同点を説明できるか。
    # 順列のうち採点に出現した変数への割り当てだけを同一視せず区別する。
    mappings = {OTHER.translate(table)}
    for a, b in combinations(OTHER, 2):
        if a in remainder and b in remainder:
            continue
        swap = str.maketrans(a+b, b+a)
        pt = item['plaintext'].translate(swap)
        if raw_score(pt, fit, coeff)/SCALE != info['value']:
            continue
        reencrypt(item | dict(input=item['input'].translate(swap), plaintext=pt))
        rem = iter(sorted(remainder.translate(swap)))
        key = ''.join(next(rem) if x in absent else x.translate(table).translate(swap)
                      for x in OTHER)
        mappings.add(key)
    assert len(mappings)*factorial(len(absent)) == info['ties']
    assert min(mappings) == OTHER.translate(table)
    changed = [i+1 for i, x in enumerate(original['plaintext']) if x in OTHER and x not in absent
               and len({key[OTHER.index(x)] for key in mappings}) > 1]
    assert not set(changed).intersection(i+1 for i in MIDDLE)
    print('ties', info['ties'], 'trained assignments', len(mappings), 'absent', len(absent),
          'changed among trained positions', changed)


def shuffled_scores(saved, coeff):
    item = saved['real']['trained']
    cipher = np.array([AZ.index(CT[i]) for i in MIDDLE], dtype=np.uint8)
    rng = np.random.default_rng(saved['seed'])
    shuffled = rng.permuted(np.tile(cipher, (saved['shuffles'], 1)), axis=1)
    # 位置別の復号表を平文字から作ってから、中央29字の転記だけに使う。
    lookup = []
    for i in MIDDLE:
        r, j = divmod(i, 9)
        off = item['starts'][j]+r*item['steps'][j]
        lookup.append({(v+off) % len(AZ): ch for v, ch in enumerate(item['input'])})
    scores = []
    for row in shuffled:
        text = ''.join(tab[int(c)] for c, tab in zip(row, lookup, strict=True))
        scores.append(raw_score(text, range(len(text)), coeff))
    obs = raw_score(item['plaintext'], MIDDLE, coeff)
    metrics = saved['real']
    assert metrics['center'] == obs/SCALE
    assert metrics['median'] == median(scores)/SCALE
    assert metrics['rank'] == 1 + sum(v >= obs for v in scores)
    assert metrics['p'] == metrics['rank']/(len(scores)+1)


def validate(saved, original, coeff):
    assert saved['seed'] == 16136 and saved['shuffles'] == 9999
    real = saved['real']
    for name, fit, meta in [('trained', OUTSIDE, 'outer'), ('upper', ALL, 'all')]:
        verify_item(original, real[name], fit, real[meta], coeff)
    assert real['forecast'] == ''.join('?' if j in real['outer']['untrained']
                                      else real['trained']['plaintext'][j-1] for j in FOCUS)
    assert real['all']['value'] >= raw_score(real['trained']['plaintext'], ALL, coeff)/SCALE
    shuffled_scores(saved, coeff)
    assert len(saved['refitted']) == 99
    assert saved['ge'] == sum(v >= real['all']['value'] for v in saved['refitted'])
    assert saved['p'] == (saved['ge']+1)/100
    extracts = {x['pair_id']: x['plaintext_97'] for x in
                read(LM/'identification/dataset/truth.json')}
    assert len(extracts) == 48
    for tag, positions in [('center', MIDDLE), ('all', ALL)]:
        truth = [raw_score(text, positions, coeff)/SCALE for _, text in sorted(extracts.items())]
        assert truth == saved['reference'][tag]
    min_c, min_all = (min(saved['reference'][tag]) for tag in ('center', 'all'))
    totals = {k: Counter() for k in ('small', 'nine', 'sixteen')}
    assert [(c['source'], c['excerpt']) for c in saved['controls']] == [
        (name, k) for name in totals for k in sorted(extracts)]
    for row in [real]+saved['controls']:
        assert row['p'] == row['rank']/10000
        assert row['passed'] == (row['rank'] <= 100 and row['center'] >= min_c)
        if 'source' in row:
            emitted = len(MIDDLE)-len(row['outer']['untrained'])
            assert 0 <= row['hits'] <= emitted
            totals[row['source']].update(hits=row['hits'], passed=int(row['passed']),
                                         emitted=emitted, above_min=int(row['all']['value'] >= min_all))
    assert totals == saved['summary']
    print('real', real['outer']['value'], real['center'], real['all']['value'],
          'rank', real['rank'], 'p', real['p'], 'forecast', real['forecast'])


def main():
    coeff = language()
    original = selected()
    compare_small(original['plaintext'], coeff)
    if '--reduced-only' not in sys.argv:
        validate(read(HERE/'results.json'), original, coeff)


if __name__ == '__main__':
    main()
