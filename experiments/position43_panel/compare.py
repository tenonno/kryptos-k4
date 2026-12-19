"""保存済みの実例を再検算し、先頭からの二字組と同一平文で両立するか調べる。"""

from itertools import combinations
import json
import random

from k4.sculpture_layout import CIPHER_PANEL_ROWS
from experiments.position44_digraph.run import LAYOUTS, WORDS, forward, repeated
from experiments.position44_digraph.compare import check_saved
from .run import (AZ, COL, CRIB_CHARS, CT, HERE, N, PHASE, SEED, TARGET, WIDTH,
                  check_cribs, save_example)


BLOCKS = LAYOUTS['first']
REPEATS = repeated(CT, BLOCKS)
# K4 は末尾の97マス。各行の長さから列を復元する。
COLUMNS = [j for line in CIPHER_PANEL_ROWS for j in range(len(line))][-N:]
assert COLUMNS == COL


def verify(example, mode):
    pt = example['plaintext']
    key, rows = example['key_rows'], example['encryption_rows']
    assert len(pt) == N and check_cribs(pt) == (len(CRIB_CHARS),)*2
    assert all(sorted(s) == list(AZ) for s in rows)
    if mode != 'free':
        assert all(len(set(col)) == len(rows) for col in zip(*rows))
    if mode in ('distinct', 'additive'):
        assert len(key) == len(set(key))
    ct = ''.join(rows[key[j % len(key)]-1][AZ.index(ch)] for j, ch in zip(COLUMNS, pt))
    assert ct == CT
    if mode == 'additive':
        a, b, k = (example[x] for x in ('input', 'output', 'offsets'))
        assert sorted(a) == sorted(b) == list(AZ) and len(set(k)) == WIDTH
        assert ''.join(b[(a.index(ch)+k[j % WIDTH]) % len(AZ)]
                       for j, ch in zip(COLUMNS, pt)) == CT


def masked_widths():
    """公開位置の対ごとに照合する。34・44字目は使わない。"""
    known = {i: ch for i, ch in CRIB_CHARS.items() if i not in (33, 43)}
    possible = {}
    for w in range(1, len(AZ)+1):
        allowed = []
        for ch in AZ:
            plain = known | {TARGET: ch}
            for i, j in combinations(plain, 2):
                same_row = (COLUMNS[i]-COLUMNS[j]) % w == 0
                same_plain, same_code = plain[i] == plain[j], CT[i] == CT[j]
                # ラテン方格では、行・平文・刻字のうち二つが同じなら三つとも同じ。
                if sum((same_row, same_plain, same_code)) == 2:
                    break
            else:
                allowed.append(ch)
        if allowed:
            possible[w] = ''.join(allowed)
    return possible


def equalities():
    for starts in REPEATS.values():
        for a, b in combinations(starts, 2):
            for d in (-1, 0):
                yield a+d, b+d


def conflicts():
    merged = list(range(WIDTH))
    different = []
    for i, j in equalities():
        a, b = PHASE[i], PHASE[j]
        if a != b:
            different.append([i+1, j+1])
        # 同じ平文かつ同じ刻字にはラテン方格の同じ行が必要。
        u, v = merged[a], merged[b]
        merged = [u if x == v else x for x in merged]
    impossible = [[i+1, j+1] for i, j in combinations(CRIB_CHARS, 2)
                  if merged[PHASE[i]] == merged[PHASE[j]]
                  and (CT[i] == CT[j]) != (CRIB_CHARS[i] == CRIB_CHARS[j])]
    return dict(distinct_rows=different, reuse_public_conflicts=impossible)


def joint():
    """7枚の独立な順列と、二字表の両方で暗号化できる同一平文の例を作る。"""
    rng = random.Random(SEED)
    for trial in range(1, 101):
        inverse = [{} for _ in range(WIDTH)]
        for i, x in CRIB_CHARS.items():
            inverse[PHASE[i]][CT[i]] = x
        for i, j in equalities():
            c = CT[i]
            assert c == CT[j]
            a, b = inverse[PHASE[i]], inverse[PHASE[j]]
            choices = [x for x in AZ if all(row.get(c) == x if c in row else
                       x not in row.values() for row in (a, b))]
            if not choices:
                break
            a[c] = b[c] = rng.choice(choices)
        else:
            for row in inverse:
                unused = [x for x in AZ if x not in row.values()]
                rng.shuffle(unused)
                row.update(zip([c for c in AZ if c not in row], unused, strict=True))
            pt = ''.join(inverse[PHASE[i]][c] for i, c in enumerate(CT))
            pairs = {(pt[i:j], CT[i:j]) for i, j in BLOCKS}
            enc = dict(pairs)
            if len(enc) != len(pairs) or len(set(enc.values())) != len(pairs):
                continue
            tables = {}
            for n, words in WORDS.items():
                rest = iter([s for s in words if s not in enc.values()])
                tables[n] = ''.join(enc[w] if w in enc else next(rest) for w in words)
            rows = [''.join(sorted(AZ, key=r.get)) for r in inverse]
            sample = save_example(CT, rows, list(range(WIDTH)))
            assert sample['plaintext'] == pt and forward(pt, BLOCKS, tables) == CT
            return dict(**sample, trial=trial, digraph_start=1, encrypt_in_lexical_order=tables)
    raise ValueError('100回以内に共通例を構成できなかった')


def main():
    real = json.loads((HERE/'results.json').read_text(encoding='utf-8'))['real']
    for mode, bank in real['examples'].items():
        assert set(bank) == set(''.join(real['domains'][mode].values()))
        for ch, example in bank.items():
            verify(example, mode)
            assert example['plaintext'][TARGET] == ch
    verify(real['additive'], 'additive')
    out = dict(masked=masked_widths(), repeats=REPEATS, **conflicts())
    assert {str(w): x for w, x in out['masked'].items()} == real['domains']['distinct']
    print(out)
    path = HERE/'comparison.json'
    path.write_text(json.dumps(dict(**out, common_free=joint()), indent=2)+'\n', encoding='utf-8')
    sample = json.loads(path.read_text(encoding='utf-8'))['common_free']
    verify(sample, 'free')
    check_saved('first', sample)
    print('common', sample['trial'], sample['plaintext'][TARGET:TARGET+2])


if __name__ == '__main__':
    main()
