"""彫刻全窓の得点、13周期の上界、陽性対照の再暗号化を照合する。"""

from pathlib import Path
from random import Random
from statistics import median

from experiments.position36_global.verify import (
    AZ, CT, HIDDEN, KNOWN, M, N, PUBLIC, UNUSED, language, load, np, plain_score, relaxed_limits,
)

HERE = Path(__file__).resolve().parent


def masked(window):
    return ''.join(PUBLIC.get(i, ch) for i, ch in enumerate(window))


def summary(values, threshold):
    return dict(size=len(values), minimum=min(values), median=median(values),
                above=sum(v >= threshold for v in values))


def inspect_book(saved, weights, rng, threshold):
    raw = {}
    for name in ('carved', 'intended'):
        path = HERE.parent/f'sculpture_text_rk/streams/k123_pt_{name}.alpha'
        text = raw[name] = path.read_text().strip()
        record = saved[name]
        windows = [text[i:i+N] for i in range(len(text)-N+1)]
        noise = rng.permuted(np.array([[p[j] for j in HIDDEN] for p in windows]), axis=1)
        ignored = [''.join(PUBLIC.get(i, '?') for i in range(N)) for _ in windows]
        shuffled = []
        for init, row in zip(ignored, noise):
            chars = list(init)
            for pos, v in zip(HIDDEN, row):
                chars[pos] = v
            shuffled.append(''.join(chars))
        data = dict(real=[plain_score(masked(p), weights) for p in windows],
                    shuffled=[plain_score(p, weights) for p in shuffled])
        assert data['real'] == record['scores'] and data['shuffled'] == record['noise']
        for label, group in data.items():
            assert record[label] == summary(group, threshold)
            for part in record['parts'].values():
                assert part[label] == summary(group[part['first']-1:part['last']], threshold)
    return raw['carved']


def main():
    weights = language()
    saved = load(HERE/'results.json')
    old = load(HERE.parent/'parity_period16/shorter.json')['real']
    limit = saved['threshold']
    assert limit == 39270081
    carved = inspect_book(saved['calibration'], weights, np.random.default_rng(saved['seed']), limit)
    assert saved['count'] == {p: x['keys'] for p, x in old.items()}
    assert saved['fixed'] == old['13']['forced']
    keys = old['13']['examples']
    options = [AZ.index(x) for x in UNUSED]
    bounds = []
    for ex, stats in zip(keys, saved['individual'], strict=True):
        text = ex['plaintext']
        raw = [AZ.index(x) if x in KNOWN else M for x in text]
        top, linked = relaxed_limits(raw, options, weights)
        assert stats['upper'] == top and linked < limit and not stats['witness']
        bounds.append(linked)
    print('independent path limits', bounds)
    gen = Random(saved['seed'])
    key_hits = plain_hits = 0
    for planted, outcome in zip(saved['truth'], saved['trials']['planted'], strict=True):
        offset = (63 if planted['source'] == 'K2' else len(carved)-336)+planted['start']-1
        pt = masked(carved[offset:offset+N])
        assert plain_score(pt, weights) == planted['truth_score'] >= limit
        idx = gen.randrange(len(keys))
        assert planted['key'] == idx
        spare = iter(gen.sample(UNUSED, len(UNUSED)))
        old_table = keys[idx]['rank_order']
        table = ''.join(x if x in KNOWN else next(spare) for x in old_table)
        base = keys[idx]['key']
        expected = ''.join(AZ[(table.index(x)+base[i%13]) % M] for i,x in enumerate(pt))
        assert all(CT[i] == expected[i] for i in PUBLIC)
        hit = outcome['witness']
        sample = hit['sample']
        assert hit['value'] == plain_score(sample['plaintext'], weights) >= limit
        assert sample['starts'] == keys[outcome['tested']-1]['key'] and not sample['steps']
        assert sorted(sample['input']) == list(AZ) and sample['output'] == AZ
        rows = [AZ[j:]+AZ[:j] for j in sample['starts']]
        rebuilt = ''.join(rows[i%13][sample['input'].index(x)] for i,x in enumerate(sample['plaintext']))
        assert rebuilt == expected
        key_hits += outcome['tested'] == idx+1
        plain_hits += pt == sample['plaintext']
    for label, group in saved['trials'].items():
        assert sum(r['witness'] is not None for r in group) == saved['hits'][label]
        assert all(r['tested'] == len(keys) or r['witness'] for r in group)
    print('positive controls, original key and full text', key_hits, plain_hits)


if __name__ == '__main__':
    main()
