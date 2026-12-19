"""K2から作った境界試料、文字度数、実物・対照の到達例を検算する。"""

from math import factorial
from pathlib import Path
from random import Random

from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps
from experiments.position36_global.verify import (
    AZ, CT, HIDDEN, KNOWN, M, N, PUBLIC, UNUSED, check_cribs,
    key_at, language, load, np, plain_score, relaxed_limits,
)
from experiments.position36_relax.run import Plan, sixteen

HERE = Path(__file__).resolve().parent


def rebuild(key, pt):
    table, starts, steps = key
    assert len(starts) in (13, 16, 9)
    assert len(steps) == (9 if len(starts) == 9 else 0)
    assert sorted(table) == list(AZ)
    assert check_cribs(pt) == (24, 24)
    output = ['']*N
    for j, start in enumerate(starts):
        row = AZ[start:]+AZ[:start]
        step = steps[j] if steps else 0
        for i in range(j, N, len(starts)):
            output[i] = row[table.index(pt[i])]
            row = row[step:]+row[:step]
    return ''.join(output)


def main():
    saved = load(HERE/'results.json')
    w = language()
    source = decrypt_k1()+decrypt_k2()+decrypt_k3_steps()['plaintext']
    windows = [''.join(PUBLIC.get(i, ch) for i, ch in enumerate(source[j:j+N]))
               for j in range(len(source)-N+1)]
    values = [plain_score(pt, w) for pt in windows]
    assert min(values) == saved['target'] == 36111500
    assert values.index(min(values))+1 == saved['start'] == 117
    pt = windows[saved['start']-1]
    assert saved['seed'] == 16436
    rng = Random(saved['seed'])
    neg = list(CT)
    idx = np.random.default_rng(saved['seed']).permuted(np.array(HIDDEN))
    for i, j in zip(HIDDEN, idx):
        neg[i] = CT[j]
    p13 = load(HERE.parent/'parity_period16/shorter.json')['real']['13']['examples']
    plan, p16 = Plan(), sixteen()
    counts = {'thirteen': len(p13), 'sixteen': len(p16), 'nine': plan.total}

    def lookup(family, pos, filler):
        if family != 'thirteen':
            return key_at(plan, p16, family, pos, filler)
        free = iter(filler)
        alpha = ''.join(ch if ch in KNOWN else next(free) for ch in p13[pos]['rank_order'])
        return alpha, p13[pos]['key'], []

    for family, size in counts.items():
        record = saved['results'][family]
        assert record['keys'] == size and record['completions'] == size*factorial(len(UNUSED))
        pos = rng.randrange(size)
        assert record['planted'] == pos
        original = lookup(family, pos, rng.sample(UNUSED, len(UNUSED)))
        positive = rebuild(original, pt)
        assert all(positive[j] == CT[j] for j in PUBLIC)
        ciphers = dict(real=CT, positive=positive, shuffle=''.join(neg))
        for name, cipher in ciphers.items():
            result = record['trials'][name]
            assert result['cipher'] == cipher
            assert 0 <= result['paths'] <= result['tested'] <= size
            assert result['paths'] <= result['nodes']
            hit = result['hit']
            assert result['decided'] == (bool(hit) or result['tested'] == size)
            if name == 'positive':
                assert hit and hit['index'] <= pos
            if hit:
                assert hit['index']+1 == result['tested']
                ex = hit['sample']
                fill = [x for x in ex['input'] if x in UNUSED]
                key = lookup(family, hit['index'], fill)
                assert key == (ex['input'], ex['starts'], ex['steps'])
                assert ex['operation'] == 'add' and ex['direction'] == 'forward'
                assert ex['first_column'] == 1 and ex['first_row_shift'] == 0
                assert ex['output'] == AZ and rebuild(key, ex['plaintext']) == cipher
                assert plain_score(ex['plaintext'], w) == hit['value'] >= saved['target']
                print(family, name, 'score', hit['value'], 'true plaintext', ex['plaintext'] == pt)
            else:
                print(family, name, result['tested'], 'decided', result['decided'])
    # 実物の周期13は制約を緩めた経路の最高点だけでも全5件で届かない。
    for ex in p13:
        raw = [AZ.index(x) if x in KNOWN else M for x in ex['plaintext']]
        _, upper = relaxed_limits(raw, [AZ.index(x) for x in UNUSED], w)
        assert upper < saved['target']


if __name__ == '__main__':
    main()
