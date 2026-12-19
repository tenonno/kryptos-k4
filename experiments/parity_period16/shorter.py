"""交替を仮定しない周期1〜15の追加比較。"""

import json
import random

from .run import (AZ, CRIB_CHARS, HELD, HERE, K4_CIPHERTEXT, N, TRAIN, TRIALS, UNK,
                  domains, encrypt, enumerate_keys, np, numbers, phases, score,
                  singles, witness)

SEED = 14913
PERIODS = range(1, 16)


def transfer(ct, p):
    """前半だけの局所的な必要条件。同じ位相と刻字の組を転記する。"""
    lookup = {}
    for i, ch in TRAIN.items():
        v = (i % p, ct[i])
        if lookup.setdefault(v, ch) != ch:
            return None
    return {j+1: lookup[j % p, ch] for j, ch in enumerate(ct)
            if j not in TRAIN and (j % p, ch) in lookup}


def evaluate(ct, rng, truth=None, save=False):
    c = numbers(ct)
    rows = {}
    for p in PERIODS:
        direct = transfer(ct, p)
        test = {i: ch for i, ch in (direct or {}).items() if i-1 in HELD}
        rec = dict(direct=direct, held=len(test),
                   hits=sum(HELD[i-1] == ch for i, ch in test.items()), keys=0)
        rows[p] = rec
        if phases(c, p) is None:
            rec['failure'] = 'cycle'
            continue
        keys, inv = enumerate_keys(c, p)[0]
        if not len(keys):
            rec['failure'] = 'collision'
            continue
        d = domains(c, keys, inv)
        assert direct is not None and rec['hits'] == len(test)
        assert all(d[i] == ch for i, ch in direct.items() if i-1 in UNK)
        rec.update(keys=len(keys), forced=singles(d))
        if truth is not None and p == len(truth[1]):
            text, secret = truth
            assert (keys == secret).all(axis=1).any()
            assert all(text[i-1] in choices for i, choices in d.items())
        if save:
            rec['domains'] = d
            rec['examples'] = [witness(ct, k.tolist(), t) for k, t in zip(keys, inv)]
        if p == 13:  # 実物で方程式に適合した唯一の短い周期
            which, rec['english'] = score(c, keys, inv, rng, preserve_parity=False)
            rec['best_key'] = keys[which].tolist()
    if truth is not None:
        assert rows[len(truth[1])]['keys'] > 0
    return rows


def main():
    rng, shuffles = random.Random(SEED), np.random.default_rng(SEED)
    real = evaluate(K4_CIPHERTEXT, shuffles, save=True)
    assert [p for p, r in real.items() if r['keys']] == [13]
    src = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    offsets = iter(rng.sample(range(len(src)-N+1), 4*len(PERIODS)))
    controls = []
    for p in PERIODS:
        for _ in range(4):
            start = next(offsets)
            text = ''.join(CRIB_CHARS.get(i, src[start+i]) for i in range(N))
            table = ''.join(rng.sample(AZ, 26))
            key = [0] + [rng.randrange(26) for _ in range(p-1)]
            ct = encrypt(text, table, key)
            neg = list(ct)
            for i, j in zip(UNK, rng.sample(UNK, len(UNK))):
                neg[i] = ct[j]
            pos = evaluate(ct, shuffles, (text, key))
            null = evaluate(''.join(neg), shuffles)
            sizes = [r['keys'] for r in pos.values()]
            assert sizes == [r['keys'] for r in null.values()]
            item = dict(period=p, start=start+1, key_counts=sizes,
                        forced=len(pos[p]['forced']), shuffled_forced=len(null[p]['forced']))
            if pos[13]['keys']:
                item.update(english=pos[13]['english'], shuffled_english=null[13]['english'])
                if p == 13:
                    item['recovered_key'] = pos[13]['best_key'] == key
            controls.append(item)
    out = dict(seed=SEED, shuffles=TRIALS, real=real, controls=controls)
    (HERE/'shorter.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    print(real[13]['english'], real[13]['forced'])
    print([r for r in controls if r['period'] == 13])


if __name__ == '__main__':
    main()
