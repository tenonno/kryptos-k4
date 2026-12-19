"""鍵と平文の二分法は入力生成だけに使う。確認するのは97字の制約、英文性は採点しない。"""

from collections import defaultdict
import random

from .run import (AZ, BASE, CT, N, PANEL, PUBLIC, SEED, TARGETS, WORDS, blocks,
                  evaluate, fill_rows, write)


def draw(name, rng):
    p = int(name[1:]) if name in ('p8', 'p13', 'p16') else None
    grid = blocks(name)
    for _ in range(4096):
        odd = set(rng.sample(AZ, len(AZ)//2))
        letters = dict(PUBLIC)
        # 同じ表に同じ平文字を置くなら位置の偶奇も一致させる。
        if p or name == 'panel7':
            seen = defaultdict(set)
            phases = [j % p for j in range(N)] if p else PANEL
            for j, x in letters.items():
                seen[phases[j], j % 2].add(x)
            for i in range(N):
                if i not in letters:
                    opts = [x for x in AZ if x not in seen[phases[i], (i+1) % 2]]
                    letters[i] = rng.choice(opts)
                    seen[phases[i], i % 2].add(letters[i])
        pt = ''.join(letters.get(i, rng.choice(AZ)) for i in range(N))
        # この平文と分割を持つ場合の、各刻字番号に必要な偶奇
        bits = [(i+1+(x in odd)) % 2 for i, x in enumerate(pt)]
        out = []
        if grid:
            book = {}
            for a, b in grid:
                word = pt[a:b]
                if word not in book:
                    opts = [w for w in WORDS[b-a] if w not in book.values()
                            and all(AZ.index(c) % 2 == bits[a+j] for j, c in enumerate(w))]
                    if not opts:
                        break
                    book[word] = rng.choice(opts)
                out.extend(book[word])
        else:
            book = defaultdict(dict)
            marked = defaultdict(set)
            k = 0
            for i, x in enumerate(pt):
                if p:
                    k = i % p
                if name == 'panel7':
                    k = PANEL[i]
                row = book[k]
                if x not in row:
                    avail = [c for c in AZ[bits[i]::2] if c not in row.values()
                             and (not p or c not in marked[x])]
                    if not avail:
                        break
                    row[x] = rng.choice(avail)
                    marked[x].add(row[x])
                out.append(row[x])
                if name == 'W':
                    k = 0 if out[-1] == name else k+1
            if p:
                # 秘密の部分鍵をラテン方格に補完可能であることも確認
                full = fill_rows([book[k] for k in range(p)], [], {}, True, rng)
                if full is None:
                    continue
                assert all(set(line) == set(AZ) for line in zip(*[[r[x] for x in AZ] for r in full]))
        if len(out) == N and [AZ.index(c) % 2 for c in out] == bits:
            return ''.join(out), pt
    raise RuntimeError(name)


def digest(data):
    return {stage: {name: dict(fits=bool(d['witnesses']),
                               direct=d.get('early', {}).get('predicted', {}).get(36),
                               count36=len(d['domains'][36]),
                               held=d.get('early', {}).get('held', 0),
                               hits=d.get('early', {}).get('hits', 0),
                               unresolved=d['unresolved'])
                    for name, d in row.items()} for stage, row in data.items()}


def main():
    rng = random.Random(SEED)
    trials = []
    for name in BASE:
        for mode in ('whole', 'hidden'):
            ct, text = draw(name, rng)
            trials.append(('positive', name, ct, text))
            free = [i for i in range(N) if mode == 'whole' or i not in PUBLIC]
            shuffled = list(CT)
            for i, j in zip(free, rng.sample(free, len(free))):
                shuffled[i] = CT[j]
            assert sorted(shuffled) == sorted(CT)
            trials.append((mode, None, ''.join(shuffled), None))

    summaries = []
    for category, name, ct, truth in trials:
        result, _ = evaluate(ct)
        if truth:
            row = result['main'][name]
            assert all(truth[j-1] in row['domains'][j] for j in TARGETS)
            assert all(truth[j-1] == x for j, x in row['early']['predicted'].items())
        summaries.append(dict(category=category, source=name, ciphertext=ct, stages=digest(result)))
    write('controls.json', summaries)
    for group in ('positive', 'whole', 'hidden'):
        cases = [d for d in summaries if d['category'] == group]
        print(group, len(cases))
        for name in BASE:
            selected = [d['stages']['main'][name] for d in cases]
            print(name, sum(d['fits'] for d in selected), sum(d['held'] for d in selected),
                  sum(d['hits'] for d in selected))
    print('pending', sum(len(d['unresolved']) for case in summaries
                         for stage in case['stages'].values() for d in stage.values()))


if __name__ == '__main__':
    main()
