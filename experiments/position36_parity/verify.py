"""実物の再暗号化と上限の独立検算。探索側の関数は呼ばない。"""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

from k4.data import CRIB_CHARS, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, check_cribs
from k4.sculpture_layout import CIPHER_PANEL_ROWS

HERE, N = Path(__file__).parent, len(CT)
END = N
CUTS = [N]
for line in reversed(CIPHER_PANEL_ROWS):
    END -= len(line)
    if END <= 0:
        break
    CUTS.append(END)
CUTS = [0] + CUTS[::-1]
Q = [(AZ.index(y) + i) & 1 for i, y in enumerate(CT, 1)]


def parameters(name):
    p = {'p8': 8, 'p13': 13, 'p16': 16}.get(name.partition('+')[0])
    if p:
        phases = [i % p for i in range(N)]
    elif name == 'panel7':
        phases = [(len(''.join(CIPHER_PANEL_ROWS))-N+i) for i in range(N)]
        cols = [j for r in CIPHER_PANEL_ROWS for j in range(len(r))]
        phases = [cols[k] % 7 for k in phases]
    elif name == 'W':
        phases = []
        pos = 0
        for ch in CT:
            phases.append(pos)
            pos = 0 if ch == name else pos+1
    else:
        phases = None
    cuts = {'first': [0, N], 'second': [0, 1, N], 'panel_pairs': CUTS}.get(name.split('+')[-1], [])
    pairs = []
    for a, end in zip(cuts, cuts[1:]):
        while a < end:
            stop = min(a+2, end)
            pairs.append(list(range(a, stop)))
            a = stop
    return p, phases, pairs


def compatible(par, fixed):
    """隣接リスト上で同じ行の関係を伝播し、必須の制約だけを照合する。"""
    p, phases, pairs = par
    heads = defaultdict(list)
    for block in pairs:
        heads[''.join(CT[i] for i in block)].append(block)
    groups = [list(col) for occurrences in heads.values() for col in zip(*occurrences)]
    known = dict(fixed)
    if phases:
        if p:
            links = {v: {v} for v in range(p)}
            labels = defaultdict(list)
            for i, x in known.items():
                labels[x, CT[i]].append(i)
            for group in list(labels.values())+groups:
                for a, b in combinations(group, 2):
                    links[phases[a]].add(phases[b])
                    links[phases[b]].add(phases[a])
            for v in links:
                for near in links.values():
                    if v in near:
                        near.update(links[v])
            keys = [min(links[s]) for s in phases]
        else:
            keys = phases
        repeated = defaultdict(list)
        for i in range(N):
            repeated[keys[i], CT[i]].append(i)
        groups.extend(repeated.values())
    for cluster in groups:
        if len({Q[i] for i in cluster}) > 1:
            return False
        letters = {known[i] for i in cluster if i in known}
        if len(letters) > 1:
            return False
        if letters:
            known.update(dict.fromkeys(cluster, next(iter(letters))))
    colors = [{x for i, x in known.items() if Q[i] == bit} for bit in (0, 1)]
    if colors[0] & colors[1] or any(len(c) > 13 for c in colors):
        return False
    if phases:
        triples = {(keys[i], x, CT[i]) for i, x in known.items()}
        if len(triples) != len({(s, x) for s, x, y in triples}):
            return False
    complete = {(''.join(known[i] for i in b), ''.join(CT[i] for i in b))
                for b in pairs if all(i in known for i in b)}
    return len(complete) == len({x for x, _ in complete})


def encrypt(par, witness):
    p, phases, pairs = par
    pt = witness['plaintext']
    assert witness['direction'] == 'forward' and witness['first'] == 1
    assert witness['alphabet'] == AZ and check_cribs(pt) == (len(CRIB_CHARS),)*2
    assert len(set(witness['odd'])) == 13 and set(witness['odd']) <= set(AZ)
    assert all((x in witness['odd']) == bit for x, bit in zip(pt, Q, strict=True))
    if phases:
        table, key = witness['rows'], witness['key']
        assert p and len(key) == p or not p and key == list(range(1, len(table)+1))
        assert all(sorted(r) == list(AZ) for r in table)
        if p:
            assert len(table) == len(AZ)
            assert all(sorted(col) == list(AZ) for col in zip(*table))
        result = []
        for i, x in enumerate(pt):
            s = phases[i] if par[0] or len(table) == 7 else i-1-''.join(result).rfind('W')
            result.append(table[key[s]-1][AZ.index(x)])
        assert ''.join(result) == CT
    if pairs:
        out = []
        for size in (1, 2):
            text = witness['words'][str(size)]
            words = [text[k:k+size] for k in range(0, len(text), size)]
            assert len(words) == len(set(words)) == 26**size and set(text) == set(AZ)
        for block in pairs:
            k = 0
            for i in block:
                k = 26*k+AZ.index(pt[i])
            n = len(block)
            out.append(witness['words'][str(n)][n*k:n*(k+1)])
        assert ''.join(out) == CT


def main():
    real = json.loads((HERE/'results.json').read_text('utf-8'))['real']
    examples = json.loads((HERE/'witnesses.json').read_text('utf-8'))
    count = justified = total = 0
    for stage, rows in real.items():
        known = dict(CRIB_CHARS)
        if 'LANST' in stage:
            known.update(dict(enumerate('LANST', 39)))
        for name, row in rows.items():
            par = parameters(name)
            bank = examples[stage][name]
            for witness in bank:
                encrypt(par, witness)
                assert all(witness['plaintext'][i] == x for i, x in known.items())
            count += len(bank)
            assert not row['unresolved'] and row['witnesses'] == len(bank)
            for pos, options in row['domains'].items():
                i = int(pos)-1
                lower = ''.join(sorted({w['plaintext'][i] for w in bank}))
                upper = ''.join(x for x in AZ if compatible(par, known | {i: x}))
                assert lower == upper == options, (stage, name, pos, lower, upper, options)
                total += len(AZ)
                justified += len(options)
            print(stage, name, {j: len(xs) for j, xs in row['domains'].items()},
                  row.get('early'), len(bank))
    print(dict(witnesses=count, positive=justified, trials=total))


if __name__ == '__main__':
    main()
