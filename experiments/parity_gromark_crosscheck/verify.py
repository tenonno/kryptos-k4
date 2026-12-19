"""全初期値を直積で作り、位置対の列挙を使わずに必要条件を独立検算する。"""

import json
from itertools import product
from pathlib import Path

from k4.data import CRIB_CHARS, K4_CIPHERTEXT, STD_ALPHABET


def inspect(base):
    letters = [STD_ALPHABET.index(c) for c in K4_CIPHERTEXT]
    parity_count = compatible_count = 0
    for seed in product(range(base), repeat=5):
        if not any(seed):
            continue
        stream = list(seed)
        signs = {}
        for i, c in enumerate(letters):
            if i >= 5:
                stream.append((stream[i-4] + stream[i-5]) % base)
            token = (c, stream[i])
            bit = (i+1+c) % 2
            if signs.setdefault(token, bit) != bit:
                break
        else:
            parity_count += 1
            plain_by_cipher, cipher_by_plain, digit_by_pair = {}, {}, {}
            for i, p in CRIB_CHARS.items():
                c, k = letters[i], stream[i]
                if plain_by_cipher.setdefault((c,k),p) != p:
                    break
                if cipher_by_plain.setdefault((p,k),c) != c:
                    break
                if digit_by_pair.setdefault((p,c),k) != k:
                    break
            else:
                compatible_count += 1
    return parity_count, compatible_count


if __name__ == '__main__':
    results = json.loads(Path(__file__).with_name('results.json').read_text())
    for base in (8,10):
        ref = results['real'][str(base)]
        counts = inspect(base)
        assert counts == (ref['parity'], ref['both_and_parity'])
        print(base, counts)
