"""39字目と両公開区間を除き、二つの周期の一致率を比較する。"""

import hashlib
import json
from pathlib import Path
import random
import tempfile

import numpy as np

from experiments.position39_row_substitution.run import HERE, LENGTH, TARGET
from experiments.position40_periodic_permutations.run import forward_encrypt
from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET as AZ

POSITIONS = np.array([i for i in range(LENGTH) if i not in CRIB_CHARS and i != TARGET])
PAIRS = {p: np.array([(a,b) for b,j in enumerate(POSITIONS) for a,i in enumerate(POSITIONS[:b])
                      if (j-i) % p == 0]).T for p in (12,13)}


def compare(cipher, orders):
    x = np.frombuffer(cipher.encode('ascii'), dtype=np.uint8)[POSITIONS]
    shuffled = x[orders].T.copy()
    hits = {}
    for p, (left, right) in PAIRS.items():
        hits[p] = np.sum(shuffled[left] == shuffled[right], axis=0, dtype=np.int32)
    n12, n13 = (PAIRS[p].shape[1] for p in (12,13))
    diff = hits[13] * n12 - hits[12] * n13
    tail = int(np.count_nonzero(abs(diff) >= abs(diff[0])))
    return dict(pairs={12:n12,13:n13}, hits={p:int(n[0]) for p,n in hits.items()},
                delta=float(diff[0]/(n12*n13)), two_sided_p=tail/len(diff))


def main():
    seeds = np.random.default_rng(1461)
    orders = np.tile(np.arange(len(POSITIONS),dtype=np.uint8),(10000,1))
    orders[1:] = seeds.permuted(orders[1:],axis=1)
    real = compare(K4_CIPHERTEXT, orders)
    reference = {p:sum(K4_CIPHERTEXT[i] == K4_CIPHERTEXT[j] for i in POSITIONS for j in POSITIONS
                       if j > i and i % p == j % p) for p in PAIRS}
    assert reference == real['hits']
    rng = random.Random(1462)
    folder = Path(tempfile.gettempdir())/'running_key_followup_corpus'/'alpha'
    books = [(folder / f'pg{i}.alpha').read_text().strip() for i in (120,36)]
    signatures = [hashlib.sha256(book.encode()).hexdigest() for book in books]
    controls = {}
    for p, letter in [(12,'O'),(13,'N')]:
        records = []
        for i in range(200):
            text = books[i%2]
            start = rng.randrange(len(text)-LENGTH+1)
            msg = list(text[start:start+LENGTH])
            for pos, ch in CRIB_CHARS.items():
                msg[pos] = ch
            msg[TARGET] = letter
            key = [''.join(rng.sample(AZ,26)) for _ in range(p)]
            cipher = forward_encrypt(msg, key)
            r = compare(cipher, orders)
            right = r['delta'] > 0 if p == 13 else r['delta'] < 0
            records.append(dict(book=(120,36)[i%2], offset=start, **r, correct=right))
        controls[p] = dict(correct=sum(r['correct'] for r in records),
                           detected=sum(r['correct'] and r['two_sided_p']<=0.01 for r in records),
                           samples=records)
    out = dict(real=real,seed_permutations=1461,seed_controls=1462,book_hashes=signatures,
               kept_positions=(POSITIONS+1).tolist(),controls=controls)
    (HERE/'heldout.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8')
    print(real, {p:(v['correct'],v['detected']) for p,v in controls.items()})


if __name__ == '__main__':
    main()
