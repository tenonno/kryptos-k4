"""K3から作った鍵の各文字に任意の置換を許し、別々の公開区間で検算する。"""

import json
import random
from itertools import combinations
from pathlib import Path

from experiments.k3_widening_key.run import extract_key
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET, check_cribs
from k4.k123 import decrypt_k3_steps

FIRST, LAST = sorted(CRIBS)
TRAIN = list(range(FIRST, FIRST + len(CRIBS[FIRST])))
TEST = list(range(LAST, LAST + len(CRIBS[LAST])))
HERE = Path(__file__).resolve().parent


def conflicts(cipher, key, known):
    return [[i + 1, j + 1] for i, j in combinations(known, 2)
            if key[i] == key[j] and
            (cipher[i] == cipher[j]) != (CRIB_CHARS[i] == CRIB_CHARS[j])]


def partial_tables(cipher, key, known):
    tables = {k: {} for k in set(key)}
    for i in known:
        table = tables[key[i]]
        source, target = cipher[i], CRIB_CHARS[i]
        if source in table and table[source] != target:
            return None
        if source not in table and target in table.values():
            return None
        table[source] = target
    return tables


def encrypt(message, key, tables):
    return ''.join(tables[k][STD_ALPHABET.index(p)] for k, p in zip(key, message, strict=True))


def evaluate(cipher, key):
    domains = {}
    flags = []
    for known in (TRAIN, TRAIN + TEST):
        tables = partial_tables(cipher, key, known)
        contradictions = conflicts(cipher, key, known)
        assert bool(contradictions) == (tables is None)
        flags.append(contradictions)
        if tables is not None and known == TRAIN:
            for i, (k, c) in enumerate(zip(key, cipher)):
                table = tables[k]
                domains[i + 1] = table.get(c, ''.join(p for p in STD_ALPHABET if p not in table.values()))
    witness = None
    if tables is not None:
        # 公開対応を辞書順に全単射へ補完する。一通りの存在証人に限る。
        for table in tables.values():
            vacant = [p for p in STD_ALPHABET if p not in table.values()]
            table.update(zip([c for c in STD_ALPHABET if c not in table], vacant, strict=True))
        reverse = {k: ''.join(sorted(t, key=t.get)) for k, t in sorted(tables.items())}
        msg = ''.join(tables[k][c] for k, c in zip(key, cipher))
        assert check_cribs(msg) == (len(CRIB_CHARS), len(CRIB_CHARS))
        assert encrypt(msg, key, reverse) == cipher
        witness = dict(encryption_tables=reverse, message=msg)
    return dict(train_conflicts=flags[0], all_conflicts=flags[1], train_domains=domains,
                completion=witness)


def main():
    key = extract_key()
    grid = decrypt_k3_steps()['steps'][0]['grid']
    rebuilt = ''.join(cell['ch'] for r, row in enumerate(grid) for c, cell in enumerate(row) if c <= r)
    assert key == rebuilt[:len(K4_CIPHERTEXT)]
    real = evaluate(K4_CIPHERTEXT, key)
    rng = random.Random(145)
    controls = []
    for _ in range(26):
        tables = {k: ''.join(rng.sample(STD_ALPHABET, 26)) for k in sorted(set(key))}
        msg = ''.join(CRIB_CHARS.get(i, rng.choice(STD_ALPHABET)) for i in range(len(key)))
        cipher = encrypt(msg, key, tables)
        positive = evaluate(cipher, key)
        assert positive['completion'] and all(msg[pos - 1] in d for pos, d in positive['train_domains'].items())
        shuffled = ''.join(rng.sample(K4_CIPHERTEXT, len(key)))
        negative = evaluate(shuffled, key)
        controls.append(dict(positive=dict(cipher=cipher, secret=tables, plaintext=msg, result=positive),
                             negative=dict(cipher=shuffled, result=negative)))
    result = dict(key=key, direction='top-down, left-to-right; individual substitutions',
                  offset=0, alphabet=STD_ALPHABET, real=real, controls=controls)
    (HERE / 'results.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print('all conflicts', real['all_conflicts'], 'held-out forced',
          [(i + 1, real['train_domains'][i + 1]) for i in TEST if len(real['train_domains'][i + 1]) == 1])
    print('unknown forced', [(i, d) for i, d in real['train_domains'].items() if i - 1 not in CRIB_CHARS and len(d) == 1])
    print('negative pass', sum(not c['negative']['result']['all_conflicts'] for c in controls))


if __name__ == '__main__':
    main()
