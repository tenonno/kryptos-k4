"""周期鍵で行を選ぶ任意の26次ラテン方格の、1位置ごとの正確な可能集合。"""

import json
from pathlib import Path
import random

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET as AZ, check_cribs

HERE = Path(__file__).resolve().parent
N = len(K4_CIPHERTEXT)
TRAIN, TEST = [{i+j: c for j, c in enumerate(s)} for i, s in sorted(CRIBS.items())]
UNKNOWN = [i for i in range(N) if i not in CRIB_CHARS]
PERIODS = range(1, 17)
SEED = 15044


def compatible(pairs):
    return len({x for x, _ in pairs}) == len({y for _, y in pairs}) == len(pairs)


def group(ct, known, period):
    """各群は同じ行を使う必要がある位相の集合。"""
    ids = list(range(period))
    seen = {}
    for i, letter in known.items():
        pair = (letter, ct[i])
        a = ids[i % period]
        b = ids[seen.setdefault(pair, i % period)]
        if a != b:
            ids = [b if x == a else x for x in ids]
    rows = {g: set() for g in sorted(set(ids))}
    for i, letter in known.items():
        rows[ids[i % period]].add((letter, ct[i]))
    if not all(compatible(row) for row in rows.values()):
        return None
    return ids, rows


def domains(ct, known, period, audit=False):
    state = group(ct, known, period)
    if state is None:
        return {}
    ids, rows = state
    owner = {pair: g for g, row in rows.items() for pair in row}
    # 新しい対応は1組だけ。既存の対応を再利用するときだけ2群を結ぶ。
    join = {(a, b): compatible(rows[a] | rows[b]) for a in rows for b in rows}
    result = {}
    for i in range(N):
        if i in known:
            continue
        g = ids[i % period]
        options = []
        for ch in AZ:
            pair = (ch, ct[i])
            ok = join[g, owner[pair]] if pair in owner else compatible(rows[g] | {pair})
            if audit:
                assert ok == (group(ct, known | {i: ch}, period) is not None)
            if ok:
                options.append(ch)
        assert options
        result[i+1] = ''.join(options)
    return result


def complete(ct, period):
    """各行の空欄を二部マッチングで埋め、後の行の指定セルを予約する。"""
    ids, groups = group(ct, CRIB_CHARS, period)
    ordered = sorted(groups, key=lambda g: -len(groups[g]))
    key = [ordered.index(g) for g in ids]
    presets = [dict(groups[g]) for g in ordered]
    presets.extend({} for _ in range(len(AZ)-len(presets)))
    used = {x: {row[x] for row in presets if x in row} for x in AZ}
    table = []
    for row in presets:
        assigned = {}
        def match(x, seen):
            for y in AZ:
                if y in used[x] or y in row.values() or y in seen:
                    continue
                seen.add(y)
                if y not in assigned or match(assigned[y], seen):
                    assigned[y] = x
                    return True
            return False
        for x in AZ:
            if x not in row and not match(x, set()):
                raise RuntimeError("指定セルを保った行の補完に失敗")
        for y, x in assigned.items():
            used[x].add(y)
            row[x] = y
        table.append(''.join(row[x] for x in AZ))
    assert all(set(line) == set(AZ) for line in table + list(zip(*table)))
    pt = ''.join(AZ[table[key[i % period]].index(y)] for i, y in enumerate(ct))
    assert check_cribs(pt) == (len(CRIB_CHARS),)*2
    assert forward(pt, table, key) == ct
    return dict(plaintext=pt, rows=table, columns=AZ, key_rows=[j+1 for j in key],
                first_phase=1, direction='forward')


def forward(pt, table, key):
    maps = [dict(zip(AZ, row)) for row in table]
    return ''.join(maps[key[i % len(key)]][x] for i, x in enumerate(pt))


def fixed(d):
    return {i: choices for i, choices in d.items() if len(choices) == 1}


def evaluate(ct, truth=None, details=False):
    result = {}
    for p in PERIODS:
        early = domains(ct, TRAIN, p, details)
        direct = fixed(early)
        held = {i: ch for i, ch in direct.items() if i-1 in TEST}
        full = domains(ct, CRIB_CHARS, p, details)
        result[p] = rec = dict(early=bool(early), held=len(held),
                               hits=sum(ch == TEST[i-1] for i, ch in held.items()),
                               fits=bool(full), forced=fixed(full))
        if full:
            assert all(set(s) <= set(early[i]) for i, s in full.items())
            assert len(full) == len(UNKNOWN) and rec['hits'] == len(held)
            example = complete(ct, p)
            assert all(example['plaintext'][i-1] in v for i, v in full.items())
            if details:
                rec['example'] = example
        if details:
            rec.update(train_forced=direct, domains=full)
        if truth and truth[0] == p:
            assert full and all(truth[1][i-1] in v for i, v in (early | full).items())
    return result


def digest(result):
    return dict(fits=[p for p, r in result.items() if r['fits']],
                held=sum(r['held'] for r in result.values()),
                correct=sum(r['hits'] for r in result.values()),
                counts=[len(r['forced']) for r in result.values()])


def main():
    rng = random.Random(SEED)
    real = evaluate(K4_CIPHERTEXT, details=True)
    union = {i+1: ''.join(sorted(set(''.join(r['domains'][i+1] for r in real.values()
                                           if r['fits'])))) for i in UNKNOWN}
    # 周期8の表は行を2回繰り返せば周期16としても使える。
    assert all(set(v) <= set(real[16]['domains'][i]) for i, v in real[8]['domains'].items())
    disjoint = [i for i in union if set(real[13]['domains'][i]).isdisjoint(real[16]['domains'][i])]
    forbidden = {i: ''.join(x for x in AZ if x not in s) for i, s in union.items() if len(s) < 26}
    positive, negative = [], []
    for p in PERIODS:
        a, b, c = [rng.sample(range(26), 26) for _ in range(3)]
        table = [''.join(AZ[c[(x+y) % 26]] for x in b) for y in a]
        key = rng.choices(range(26), k=p)
        text = ''.join(CRIB_CHARS.get(i, rng.choice(AZ)) for i in range(N))
        positive.append(digest(evaluate(forward(text, table, key), (p, text))))
        negative.append(digest(evaluate(''.join(rng.sample(K4_CIPHERTEXT, N)))))
    out = dict(seed=SEED, real=real, union=union, disjoint_13_16=disjoint,
               forbidden=forbidden, positive=positive, negative=negative)
    (HERE/'results.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    for p, r in real.items():
        if r['fits']:
            print(p, r['train_forced'], r['forced'], r['domains'][44])
    print('union', fixed(union), 'disjoint', disjoint, 'negative', sum(bool(d['fits']) for d in negative))


if __name__ == '__main__':
    main()
