"""実物の全鍵の独立検査。平文字ごとに求めた差から表を再構成する。"""

import json
from itertools import product
from .families import (AZ, CODE, CT, HERE, KNOWN, M, N, OTHER, PUBLIC, TARGET, TEST,
                       TRAIN, W, banks, check_cribs, free_sample, independent, labels, np)
from experiments.parity_period16.verify import verify as period_verify
from experiments.position41_progression.run import encrypt as rotate_encrypt


def reference(bank):
    """H154実物で得られる独立な4つの送りを全列挙する。先頭のEで平行移動を固定。"""
    # 先頭・末尾の対応の差。位置はこの関数内では1始まりで記述する。
    def delta(first, last, d):
        assert (last-first) % W == 0
        return (int(CODE[last-1])-int(CODE[first-1])-(last-first)//W*d) % M

    fixed = {}
    for i, j in ((22, 31), (23, 32), (24, 33), (25, 34), (27, 72)):
        assert PUBLIC[i-1] == PUBLIC[j-1]
        fixed[(i-1) % W], = [v for v in range(M) if delta(i, j, v) == 0]
    groups = labels(CT, PUBLIC)
    reference = set()
    for p, q, r, s in product(range(1, M, 2), repeat=4):
        D = {0: p, 1: q, 2: r, 7: s} | fixed
        table = {'E': 0}
        for i, j in ((22, 67), (65, 29), (29, 74), (25, 70), (73, 28),
                     (28, 64), (66, 30), (71, 26), (69, 24)):
            table[PUBLIC[j-1]] = (table[PUBLIC[i-1]] + delta(i, j, D[(i-1) % W])) % M
        used = set(table.values())
        if len(used) != len(table):
            continue
        for a in range(groups['A'], M, 2):
            ii = (a+delta(23, 68, D[4])) % M
            if a in used or ii in used or a == ii:
                continue
            for o in range(groups['O'], M, 2):
                if o in used or o in (a, ii):
                    continue
                part = table | {'A': a, 'I': ii, 'O': o}
                reference.add(bytes([D[j] for j in range(W)] + [part[x] for x in KNOWN]))
    actual = np.column_stack([bank.steps, np.argsort(bank.inv, axis=1)[:, :len(KNOWN)]]).astype('u1')
    assert len(reference) == len(bank) and all(row.tobytes() in reference for row in actual)
    assert len(set(map(bytes, actual))) == len(reference)


def audit(sample):
    pt = sample['plaintext']
    assert len(pt) == N and check_cribs(pt) == (len(PUBLIC),)*2
    if 'tables' in sample:
        assert rotate_encrypt(sample) == CT
    else:
        table = sample['input']
        assert sorted(table) == list(AZ)
        rows = [AZ[k:]+AZ[:k] for k in sample['starts']]
        steps = sample['steps'] or [0]*len(rows)
        out = []
        for i, x in enumerate(pt):
            j = i % len(rows)
            out.append(rows[j][table.index(x)])
            d = steps[j]
            rows[j] = rows[j][d:]+rows[j][:d]
        assert ''.join(out) == CT
    labels(CT, dict(enumerate(pt)))


def witness_for(f, projected, position_index, ch):
    target = KNOWN.index(ch) if ch in KNOWN else len(KNOWN)
    idx = int(np.flatnonzero(projected[:, position_index] == target)[0])
    sample = f.sample(idx)
    pos = TARGET[position_index]
    if ch not in KNOWN and sample['plaintext'][pos] != ch:
        old = sample['plaintext'][pos]
        fill = OTHER.translate(str.maketrans(old+ch, ch+old))
        sample = f.sample(idx, fill=fill)
    return sample


def main():
    families = banks()
    reference(families['nine'])
    results = {k: f.describe() for k, f in families.items()}
    other = period_verify()['alternating']
    assert other['possible'] == results['sixteen']['domains']
    assert other['key_count'] == len(families['sixteen'])
    examples = {}
    for name, f in families.items():
        projected = f.projection(CT, TARGET)
        examples[name] = {i+1: {x: witness_for(f, projected, j, x)
                                for x in results[name]['domains'][i+1]}
                          for j, i in enumerate(TARGET)}
    front = {}
    for limit in (3, M//2):
        name = f'independent_{limit}'
        results[name] = independent(CT, PUBLIC, limit)
        early = independent(CT, TRAIN, limit)
        held = {i: x for i, x in early['fixed'].items() if i-1 in TEST}
        front[name] = dict(predicted=early['fixed'], held=held, hits=sum(TEST[i-1] == x
                           for i, x in held.items()), contradict=[i+1 for i, x in TEST.items()
                           if x not in early['domains'][i+1]])
        examples[name] = {i+1: {x: free_sample(i+1, x, limit) for x in results[name]['domains'][i+1]}
                          for i in TARGET}
    path = HERE/'examples.json'
    library = {}
    index = {}
    for name, group in examples.items():
        index[name] = {}
        for pos, letters in group.items():
            index[name][pos] = {x: library.setdefault(json.dumps(ex), len(library))
                                for x, ex in letters.items()}
    payload = dict(index=index, samples=list(map(json.loads, library)))
    path.write_text(json.dumps(payload, indent=2)+'\n', encoding='utf-8')
    saved = json.loads(path.read_text('utf-8'))
    for sample in saved['samples']:
        audit(sample)
    count = 0
    for name, group in saved['index'].items():
        for pos, letters in group.items():
            assert set(letters) == set(results[name]['domains'][int(pos)])
            for ch, idx in letters.items():
                assert saved['samples'][idx]['plaintext'][int(pos)-1] == ch
                count += 1
    scores = json.loads((HERE/'english.json').read_text('utf-8'))
    for record in scores['real'].values():
        audit(record['example'])
    report = dict(front=front, families=results, checks=count, unique_samples=len(library))
    (HERE/'results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(front, count, len(library))
    for name, r in results.items():
        print(name, r.get('normalized_keys', r.get('vectors')), r['fixed'])


if __name__ == '__main__':
    main()
