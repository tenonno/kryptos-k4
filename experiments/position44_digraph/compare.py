"""同一の97文字を二通りの方法で刻字に戻せるか調べる。"""

from itertools import combinations
import json
import random

from .run import (AZ, CT, CRIB_CHARS, HERE, LAYOUTS, N, SEED, TARGET, WORDS,
                  check_cribs, forward, repeated)
from experiments.latin_periods.run import forward as latin_encrypt, group


def merge(blocks, period):
    ids, _ = group(CT, CRIB_CHARS, period)
    for positions in repeated(CT, blocks).values():
        for i, j in combinations(positions, 2):
            for off in (-1, 0):
                a, b = ids[(i+off) % period], ids[(j+off) % period]
                ids = [b if r == a else r for r in ids]
    conflicts = [[i+1, j+1] for i, j in combinations(CRIB_CHARS, 2)
                 if ids[i % period] == ids[j % period] and
                 (CT[i] == CT[j]) != (CRIB_CHARS[i] == CRIB_CHARS[j])]
    return ids, conflicts


def fill(ids, rng):
    # 各行で、刻字に対する平文字の割り当てを二部マッチングで求める。
    rows = [dict() for _ in AZ]
    for i, x in CRIB_CHARS.items():
        rows[ids[i % len(ids)]][CT[i]] = x
    reserved = {c: {row[c] for row in rows if c in row} for c in AZ}
    for r in sorted(range(len(rows)), key=lambda j: -len(rows[j])):
        row = rows[r]
        available = [x for x in AZ if x not in row.values()]
        rng.shuffle(available)
        owner = {}

        def assign(c, seen):
            for x in available:
                if x in seen or x in reserved[c]:
                    continue
                seen.add(x)
                if x not in owner or assign(owner[x], seen):
                    owner[x] = c
                    return True
            return False

        for c in AZ:
            if c not in row and not assign(c, set()):
                return None
        for x, c in owner.items():
            row[c] = x
            reserved[c].add(x)
    return rows


def common(blocks, p):
    ids, conflicts = merge(blocks, p)
    if conflicts:
        return dict(status='contradiction', public_conflicts=conflicts)
    rng = random.Random(SEED+p)
    for trial in range(1, 101):
        rows = fill(ids, rng)
        if rows is None:
            continue
        text = ''.join(rows[ids[i % p]][ch] for i, ch in enumerate(CT))
        # 二字表・単字表をすべての位置から復元。対応が単射でない試行は使えない。
        pairs = {(text[i:j], CT[i:j]) for i, j in blocks}
        enc = dict(pairs)
        if len(enc) != len(pairs) or len(set(enc.values())) != len(pairs):
            continue
        tables = {}
        used = set(enc.values())
        for n, words in WORDS.items():
            rest = iter(w for w in words if w not in used)
            tables[n] = ''.join(enc[w] if w in enc else next(rest) for w in words)
        matrix = [''.join(sorted(AZ, key=row.get)) for row in rows]
        assert all(set(line) == set(AZ) for line in matrix + list(zip(*matrix)))
        assert check_cribs(text) == (len(CRIB_CHARS),)*2
        assert latin_encrypt(text, matrix, ids) == forward(text, blocks, tables) == CT
        return dict(status='witness', trial=trial, letter44=text[TARGET], plaintext=text,
                    direction='forward', first_phase=1, columns=AZ,
                    key_rows=[v+1 for v in ids], latin_table=matrix,
                    encrypt_in_lexical_order=tables)
    return dict(status='undetermined')


def check_saved(name, sample):
    """別の表参照実装による公開24字・全97字の検算。"""
    text = sample['plaintext']
    assert len(text) == N and check_cribs(text) == (len(CRIB_CHARS),)*2
    enc = {}
    for size, domain in WORDS.items():
        s = sample['encrypt_in_lexical_order'][str(size)]
        words = [s[i:i+size] for i in range(0, len(s), size)]
        assert sorted(words) == domain
        enc.update(zip(domain, words))
    assert ''.join(enc[text[i:j]] for i, j in LAYOUTS[name]) == CT
    if 'latin_table' in sample:
        key, tab = sample['key_rows'], sample['latin_table']
        assert ''.join(tab[key[i % len(key)]-1][AZ.index(c)] for i, c in enumerate(text)) == CT


def main():
    src = json.loads((HERE/'results.json').read_text(encoding='utf-8'))
    for name, data in src['real'].items():
        for ch, example in data['witnesses'].items():
            check_saved(name, example)
            assert example['plaintext'][TARGET] == ch
    cases = {name: {p: common(blocks, p) for p in (8, 13, 16)} for name, blocks in LAYOUTS.items()}
    path = HERE/'comparison.json'
    path.write_text(json.dumps(cases, indent=2)+'\n', encoding='utf-8')
    for name, variants in json.loads(path.read_text(encoding='utf-8')).items():
        for p, sample in variants.items():
            if sample['status'] == 'witness':
                check_saved(name, sample)
            print(name, p, sample['status'], sample.get('public_conflicts'), sample.get('letter44'))


if __name__ == '__main__':
    main()
