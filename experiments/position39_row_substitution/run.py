"""一定周期の表、またはK3省略語が指定する表で39字目を検査する。"""

from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import random

from experiments.carter_omitted_word_rows.run import indicator
from experiments.position40_periodic_permutations.run import forward_encrypt
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ, check_cribs

HERE = Path(__file__).resolve().parent
TARGET = 39 - 1
LENGTH = len(K4_CIPHERTEXT)
FIRST, SECOND = sorted(CRIBS)
TRAIN = {FIRST + i: c for i, c in enumerate(CRIBS[FIRST])}
TEST = {SECOND + i: c for i, c in enumerate(CRIBS[SECOND])}
LAYOUTS = {str(p): [i % p for i in range(LENGTH)] for p in range(1, LENGTH+1)}
LAYOUTS['Carter'] = list(indicator())


def mappings(ct, layout, known):
    rows = {k: {} for k in set(layout)}
    for i, plain in known.items():
        row = rows[layout[i]]
        cipher = ct[i]
        if cipher in row:
            if row[cipher] != plain:
                return None
        elif plain in row.values():
            return None
        row[cipher] = plain
    return rows


def possible(ct, i, rows, layout):
    row = rows[layout[i]]
    return row[ct[i]] if ct[i] in row else ''.join(c for c in AZ if c not in row.values())


def evaluate(ct):
    result = {}
    for name, layout in LAYOUTS.items():
        train = mappings(ct, layout, TRAIN)
        full = mappings(ct, layout, CRIB_CHARS)
        out = {'training': None, 'all': None}
        if train is not None:
            out['training'] = possible(ct, TARGET, train, layout)
            out['test_domains'] = {i+1: possible(ct, i, train, layout) for i in TEST}
        if full is not None:
            out['all'] = possible(ct, TARGET, full, layout)
        result[name] = out
    return result


def conflicts(ct, layout, known):
    return [[i+1,j+1] for i,j in combinations(sorted(known), 2)
            if layout[i] == layout[j] and (ct[i] == ct[j]) != (known[i] == known[j])]


def complete(ct, layout, ch):
    rows = mappings(ct, layout, {**CRIB_CHARS, TARGET: ch})
    alphabets = {}
    for k, row in rows.items():
        row.update(zip([c for c in AZ if c not in row], [p for p in AZ if p not in row.values()], strict=True))
        alphabets[k] = ''.join(sorted(row, key=row.get))
    pt = ''.join(rows[k][c] for k,c in zip(layout, ct, strict=True))
    assert pt[TARGET] == ch and check_cribs(pt) == (len(CRIB_CHARS),)*2
    assert forward_encrypt(pt, [alphabets[k] for k in layout]) == ct
    return {'plaintext': pt, 'cipher_alphabets_in_plain_AZ_order': alphabets}


def classify(domain):
    if not domain:
        return 'contradiction'
    if domain == 'N':
        return 'forced_N'
    return 'optional_N' if 'N' in domain else 'excluded_N'


def main():
    ct = K4_CIPHERTEXT
    result = evaluate(ct)
    for name, layout in LAYOUTS.items():
        d = result[name]['all'] or ''
        for c in AZ:
            assert (not conflicts(ct, layout, {**CRIB_CHARS, TARGET: c})) == (c in d)
    periods = list(LAYOUTS)[:-1]
    checks = {}
    for family, names in [('periodic', periods), ('Carter',['Carter'])]:
        checks[family] = {}
        for ch in AZ:
            name = next((s for s in names if ch in (result[s]['all'] or '')), None)
            if name is not None:
                checks[family][ch] = dict(layout=name, **complete(ct, LAYOUTS[name], ch))
    counts = Counter(classify(result[s]['all']) for s in periods)
    checks['forced_periods'] = {
        name: complete(ct, LAYOUTS[name], row['all']) for name, row in result.items()
        if row['all'] and len(row['all']) == 1
    }
    rng = random.Random(146)
    controls = []
    for typ in ('periodic','Carter'):
        for ch in AZ:
            name = str(rng.randint(2,26)) if typ == 'periodic' else 'Carter'
            layout = LAYOUTS[name]
            keys = {k: ''.join(rng.sample(AZ,26)) for k in sorted(set(layout))}
            plain = [CRIB_CHARS.get(i, rng.choice(AZ)) for i in range(LENGTH)]
            plain[TARGET] = ch
            planted = forward_encrypt(plain, [keys[k] for k in layout])
            pos = evaluate(planted)
            neg = evaluate(''.join(rng.sample(ct, LENGTH)))
            true_domain = pos[name]['all']
            assert ch in true_domain
            controls.append(dict(layout=name, planted=ch, recovered_domain=true_domain,
                                 positive_counts=dict(Counter(classify(v['all']) for v in pos.values())),
                                 shuffle_counts=dict(Counter(classify(v['all']) for v in neg.values())),
                                 shuffle_Carter=classify(neg['Carter']['all'])))
    actual = dict(position=TARGET+1, direction='forward', phase_at_first=0, initial_state='fixed',
                  alphabet=AZ, carter_indicator=''.join(LAYOUTS['Carter']), domains=result,
                  conflicts_period13=conflicts(ct,LAYOUTS['13'],CRIB_CHARS), periodic_counts=counts,
                  witnesses=checks, controls=controls)
    (HERE/'results.json').write_text(json.dumps(actual,indent=2)+'\n', encoding='utf-8')
    print(counts, 'periods forcing/excluding N', [(s,result[s]['all']) for s in periods if classify(result[s]['all']) in ('forced_N','excluded_N')])
    for name in ['8','13','Carter']:
        print(name,result[name])
    print('period13 conflicts:', actual['conflicts_period13'])
    print('Carter control:', Counter(r['shuffle_Carter'] for r in controls))
    print('examples:', [(c,checks['periodic'][c]['layout']) for c in ('N','O')])


if __name__ == '__main__':
    main()
