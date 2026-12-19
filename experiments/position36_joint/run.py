"""9列独立表の進行鍵・偶奇・二字組のすべてで説明できる同一平文を調べる。"""

from collections import defaultdict
from itertools import product
import json
from math import prod
from pathlib import Path
import random

from experiments.position41_progression.run import (
    AZ, CT, M, N, PUBLIC, TRAIN, TEST, W, admissible, domain, members, encrypt,
)

HERE, SEED = Path(__file__).resolve().parent, 16536
TARGET = [35, *range(38, 46)]
BLOCKS = [(i, min(i+2, N)) for i in range(0, N, 2)]
WORDS = {n: [''.join(p) for p in product(AZ, repeat=n)] for n in (1, 2)}


def duplicates(ct):
    first, pairs = {}, []
    for i, end in BLOCKS:
        k = first.setdefault(ct[i:end], i)
        if i != k:
            pairs.extend((i+h, k+h) for h in range(end-i))
    return pairs


def propagate(ct, given, limit):
    """必要条件だけを用い、候補が1個の箇所を順に埋める。"""
    code = [AZ.index(c) for c in ct]
    known, pairs = given.copy(), duplicates(ct)
    while True:
        groups = {}
        for i, x in known.items():
            bit = (i+code[i]) % 2
            if groups.setdefault(x, bit) != bit:
                return None
        used = [list(groups.values()).count(q) for q in range(2)]
        if max(used) > M//2:
            return None
        cols, masks = admissible(code, known, W)
        odd = sum(1 << d for d in range(1, M, 2) if min(d, M-d) <= limit)
        masks = [b & odd for b in masks]
        if not all(masks):
            return None
        options = {}
        for i, y in enumerate(code):
            q = (i+y) % 2
            if i in known:
                options[i] = {known[i]}
            else:
                options[i] = {x for x in domain(code, W, (cols, masks), i)
                              if (groups[x] == q if x in groups else used[q] < M//2)}
        for i, j in pairs:
            options[i] = options[j] = options[i] & options[j]
        if not all(options.values()):
            return None
        fixed = {i: next(iter(s)) for i, s in options.items() if len(s) == 1}
        rows = {}
        for i, end in BLOCKS:
            if all(j in fixed for j in range(i, end)):
                pt = ''.join(fixed[j] for j in range(i, end))
                if rows.setdefault(pt, ct[i:end]) != ct[i:end]:
                    return None
        if fixed == known:
            return known, options, groups, [members(b) for b in masks]
        known = fixed


def cells(ct, steps):
    bases = [(AZ.index(ch)-(i//W)*steps[i % W]) % M for i, ch in enumerate(ct)]
    parent = list(range(N))

    def top(i):
        while parent[i] != i:
            i = parent[i]
        return i

    seen = {}
    for i, y in enumerate(bases):
        j = seen.setdefault((i % W, y), i)
        parent[top(i)] = top(j)
    for i, j in duplicates(ct):
        parent[top(i)] = top(j)
    blocks = defaultdict(list)
    for i in range(N):
        blocks[top(i)].append(i)
    return bases, list(blocks.values())


def fill(ct, state, steps, rng):
    fixed, domains, groups, _ = state
    bases, blocks = cells(ct, steps)
    sets = []
    for positions in blocks:
        colors = set.intersection(*(domains[i] for i in positions))
        bits = {(AZ.index(ct[i])+i) % 2 for i in positions}
        if not colors or len(bits) != 1:
            return None
        sets.append((positions, colors, bits.pop()))
    sets.sort(key=lambda r: (len(r[1]), -len(r[0])))
    for _ in range(8):
        tags = groups.copy()
        free = [b for b in (0, 1) for _ in range(M//2-list(tags.values()).count(b))]
        rng.shuffle(free)
        tags.update({x: free.pop() for x in AZ if x not in tags})
        rows = [{} for _ in range(W)]
        plain = [None]*N
        for positions, colors, bit in sets:
            usable = [x for x in AZ if x in colors and tags[x] == bit
                      and all(x not in rows[i % W] for i in positions)]
            if not usable:
                break
            x = rng.choice(usable)
            for i in positions:
                rows[i % W][x] = bases[i]
                plain[i] = x
        else:
            pt = ''.join(plain)
            if any(pt[i] != x for i, x in fixed.items()):
                continue
            if any(rows[i % W][pt[i]] != y for i, y in enumerate(bases)):
                continue
            enc = {pt[i:j]: ct[i:j] for i, j in BLOCKS}
            if any(enc[pt[i:j]] != ct[i:j] for i, j in BLOCKS) or len(set(enc.values())) != len(enc):
                continue
            for j, row in enumerate(rows):
                for x in AZ:
                    if x not in row:
                        row[x] = next(k for k in range(M) if k not in row.values()
                                      and (k+j) % 2 == tags[x])
            tables = [''.join(AZ[r[x]] for x in AZ) for r in rows]
            dg = {}
            for n, words in WORDS.items():
                spare = iter(y for y in words if y not in enc.values())
                dg[str(n)] = ''.join(enc[word] if word in enc else next(spare) for word in words)
            sample = dict(plaintext=pt, columns=AZ, output=AZ, steps=steps, tables=tables,
                          first_column=1, first_row_shift=0, direction='forward', digraph_start=1,
                          encrypt_in_lexical_order=dg, zero_group=''.join(x for x in AZ if tags[x]==0))
            assert encrypt(sample) == ct
            return sample
    return None


def attempt(ct, state, rng):
    if not state:
        return None
    vectors = state[-1]
    count = prod(map(len, vectors))
    for idx in rng.sample(range(count), min(256, count)):
        steps = []
        for options in vectors:
            idx, digit = divmod(idx, len(options))
            steps.append(options[digit])
        answer = fill(ct, state, steps, rng)
        if answer:
            return answer
    return None


def pair_collision(ct, state):
    """列別に同じなら必ず同じ平文字となる、送り全通りでの逆引き値。"""
    fixed, _, _, steps = state
    ids = []
    for i, x in enumerate(ct):
        j, r = i % W, i//W
        ids.append(fixed.get(i, (j, tuple((AZ.index(x)-r*d) % M for d in steps[j]))))
    mapping = {}
    for i, end in BLOCKS:
        pair = tuple(ids[i:end])
        before = mapping.setdefault(pair, i)
        if ct[before:before+end-i] != ct[i:end]:
            return [before+1, i+1]
    return None


def study(ct, limit, rng, examples=None):
    early = propagate(ct, TRAIN, limit)
    later = {} if not early else {i+1: x for i, x in early[0].items() if i not in TRAIN}
    hold = {i: x for i, x in later.items() if i-1 in TEST}
    base = propagate(ct, PUBLIC, limit)
    possible, pending, index, conflicts = {}, [], {}, []
    for i in TARGET:
        allowed = ''
        index[i+1] = {}
        for x in AZ:
            if not base or x not in base[1][i]:
                continue
            state = propagate(ct, PUBLIC | {i: x}, limit)
            if not state:
                continue
            case = attempt(ct, state, rng)
            if not case:
                proof = pair_collision(ct, state)
                if proof:
                    conflicts.append([i+1, x, proof])
                else:
                    pending.append([i+1, x])
                continue
            allowed += x
            if examples is not None:
                index[i+1][x] = len(examples)
                examples.append(case)
        possible[i+1] = allowed
    return dict(possible=possible, pending=pending, conflicts=conflicts, front=later, held=hold,
                hits=sum(TEST[i-1] == x for i, x in hold.items()),
                index=index if examples is not None else None)


def positive(rng):
    for _ in range(100000):
        pt = ''.join(PUBLIC.get(i, rng.choice(AZ)) for i in range(N))
        if len({pt[i:j] for i, j in BLOCKS}) < len(BLOCKS):
            continue
        tags = set(rng.sample(AZ, M//2))
        rows = []
        for j in range(W):
            pools = [list(range((b+j) % 2, M, 2)) for b in range(2)]
            for pool in pools:
                rng.shuffle(pool)
            rows.append({x: pools[int(x in tags)].pop() for x in AZ})
        steps = rng.choices([1, -1, 3, -3], k=W)
        ct = ''.join(AZ[(rows[i%W][x]+(i//W)*steps[i%W]) % M] for i, x in enumerate(pt))
        if len({ct[i:j] for i, j in BLOCKS}) == len(BLOCKS):
            return ct, pt
    raise AssertionError('合成暗号の生成回数を超過')


def main():
    rng = random.Random(SEED)
    hidden = [i for i in range(N) if i not in PUBLIC]

    def reorder(ct):
        data = list(ct)
        for i, j in zip(hidden, rng.sample(hidden, len(hidden))):
            data[i] = ct[j]
        return ''.join(data)

    examples, real = [], {}
    for limit in (3, M//2):
        r = real[limit] = study(CT, limit, rng, examples)
        print(limit, r['possible'], r['front'], r['pending'][:8], flush=True)
    controls = []
    for _ in range(4):
        ct, pt = positive(rng)
        for label, code in [('planted', ct), ('shuffled', reorder(ct)), ('real_shuffle', reorder(CT))]:
            for limit in (3, M//2):
                record = study(code, limit, rng)
                if label == 'planted':
                    assert all(pt[i] in record['possible'][i+1] or [i+1, pt[i]] in record['pending']
                               for i in TARGET)
                controls.append(dict(name=label, limit=limit, cipher=code, **record))
    print('witnesses', len(examples), 'control pending', sum(len(x['pending']) for x in controls))
    report = dict(seed=SEED, real=real, controls=controls)
    for path, data in [('results', report), ('examples', examples)]:
        (HERE/f'{path}.json').write_text(json.dumps(data, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
