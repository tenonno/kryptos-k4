"""合成対照と実K4に同一の全初期値検査をかける。"""

import json
import random
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np

from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET

HERE = Path(__file__).resolve().parent
TRAIN_START = min(CRIBS)
TRAIN = list(range(TRAIN_START, TRAIN_START + len(CRIBS[TRAIN_START])))
N = len(K4_CIPHERTEXT)


def streams(base):
    keys = np.empty((base**5, N), dtype=np.uint8)
    numbers = np.arange(len(keys))
    for i in range(5):
        keys[:, i] = (numbers // base**(4-i)) % base
    for i in range(5, N):
        keys[:, i] = (keys[:, i-5] + keys[:, i-4]) % base
    return keys


def public_filter(keys, cipher, plain, positions):
    ok = np.ones(len(keys), dtype=bool)
    for i, j in combinations(positions, 2):
        if cipher[i] == cipher[j] or plain[i] == plain[j]:
            same = cipher[i] == cipher[j] and plain[i] == plain[j]
            ok &= (keys[:, i] == keys[:, j]) == same
    return ok


def evaluate(keys, cipher, plain):
    front = public_filter(keys, cipher, plain, TRAIN)
    both = public_filter(keys, cipher, plain, sorted(plain))
    parity = np.ones(len(keys), dtype=bool)
    for i, j in combinations(range(N), 2):
        if cipher[i] == cipher[j] and (j-i) % 2:
            parity &= keys[:, i] != keys[:, j]
    flags = dict(front=front, both=both, parity=parity, front_and_parity=front & parity,
                 both_and_parity=both & parity)
    return {name: int(np.count_nonzero(f[1:])) for name, f in flags.items()}, flags


def reference_digits(seed, base):
    queue = [int(s) for s in seed]
    out = []
    while len(out) < N:
        value = (queue[0] + queue[1]) % base
        out.append(queue.pop(0))
        queue.append(value)
    return out


def witnesses(base, previous):
    certificates = []
    for row in previous:
        seed = row['primer']
        digits = reference_digits(seed, base)
        pairs = []
        for i in range(N):
            for j in range(i+1, N):
                if i in CRIB_CHARS or j in CRIB_CHARS:
                    continue
                if (digits[i], K4_CIPHERTEXT[i]) != (digits[j], K4_CIPHERTEXT[j]):
                    continue
                a = STD_ALPHABET.index(K4_CIPHERTEXT[i])
                if (a+i+1) % 2 != (a+j+1) % 2:
                    pairs.append([i+1, j+1, K4_CIPHERTEXT[i], digits[i]])
        assert pairs
        certificates.append(dict(base=base, seed=seed, pairs=pairs))
    return certificates


def cover(rows):
    remaining = list(rows)
    cover_rows = []
    while remaining:
        counts = Counter((p[0], p[1]) for row in remaining for p in row['pairs'])
        pair = min(counts, key=lambda p: (-counts[p], p))
        eliminated = [r for r in remaining if any(tuple(p[:2]) == pair for p in r['pairs'])]
        cover_rows.append(dict(positions=pair, seeds=[(r['base'], r['seed']) for r in eliminated]))
        remaining = [r for r in remaining if r not in eliminated]
    return cover_rows


def plant(base, rng):
    abc = STD_ALPHABET
    ptab, ctab = (''.join(rng.sample(abc, 26)) for _ in range(2))
    odd_letters = set(rng.sample(abc, 13))
    while True:
        seed = ''.join(str(rng.randrange(base)) for _ in range(5))
        if int(seed):
            break
    msg, ct = [], []
    for i, k in enumerate(reference_digits(seed, base), 1):
        pairs = [(p, ctab[(j+k) % 26]) for j, p in enumerate(ptab)]
        allowed = [(p,c) for p,c in pairs if ((abc.index(c)+i) % 2) == (p in odd_letters)]
        if not allowed:
            return plant(base, rng)
        p, c = rng.choice(allowed)
        msg.append(p)
        ct.append(c)
    return seed, ptab, ctab, ''.join(msg), ''.join(ct)


def main():
    prior = json.loads((HERE.parent / 'gromark_plaintext_recovery/primers_exact_audit.json').read_text())
    matrices = {base: streams(base) for base in (8,10)}
    output = dict(real={}, witnesses=[], controls=[])
    for base, keys in matrices.items():
        counts, flags = evaluate(keys, K4_CIPHERTEXT, CRIB_CHARS)
        assert not flags['both'][0] and counts['both_and_parity'] == 0
        rows = witnesses(base, prior[f'base{base}']['survivors'])
        for row in rows:
            n = int(row['seed'], base)
            assert flags['both'][n] and not flags['parity'][n]
            assert list(keys[n]) == reference_digits(row['seed'], base)
        output['real'][base] = counts
        output['witnesses'].extend(rows)
    output['cover'] = cover(output['witnesses'])
    rng = random.Random(144)
    for trial in range(8):
        base = (8, 10)[trial % 2]
        seed, ptab, ctab, plain, cipher = plant(base, rng)
        known = {i:plain[i] for i in CRIB_CHARS}
        shuffled = ''.join(rng.sample(cipher, N))
        row = dict(base=base, seed=seed, ptab=ptab, ctab=ctab, plain=plain, cipher=cipher,
                   shuffled=shuffled, positive={}, negative={})
        for b, keys in matrices.items():
            row['positive'][b], flags = evaluate(keys, cipher, known)
            row['negative'][b], _ = evaluate(keys, shuffled, known)
            if b == base:
                n = int(seed, b)
                assert flags['both_and_parity'][n]
                assert ''.join(ptab[(ctab.index(c)-k)%26] for c,k in zip(cipher, keys[n].tolist())) == plain
        output['controls'].append(row)
    (HERE / 'results.json').write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(output['real'])
    print([(r['positions'],len(r['seeds'])) for r in output['cover']])
    print('shuffles', [sum(c['both_and_parity'] for c in r['negative'].values()) for r in output['controls']])


if __name__ == '__main__':
    main()
