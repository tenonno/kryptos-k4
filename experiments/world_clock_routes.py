"""World-clock traversal and book-key addressing. Run: python -m experiments.world_clock_routes"""

from collections import Counter
from itertools import product
import json

import numpy as np

from experiments.world_clock_compass import BLOCKS, WORDS, permutation_comparison
from k4.ciphers import quagmire3_decrypt
from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import K1_KEY, K2_KEY, K2_CIPHERTEXT_RAW, decrypt_k1, decrypt_k2, decrypt_k3_steps


POS = np.array(BLOCKS[0] + BLOCKS[1])
SLICES = (slice(0, len(WORDS[0])), slice(len(WORDS[0]), None))
PLAIN = np.frombuffer(''.join(WORDS).encode(), dtype=np.uint8)
CT = np.frombuffer(K4_CIPHERTEXT.encode(), dtype=np.uint8)
FULL = np.arange(len(CT))
ALPHABETS = (STD_ALPHABET, KRYPTOS_ALPHABET)


def faces(start, hour, direction):
    """Inclusive count, midnight counts as 24. Resume at the next remaining face."""
    ring = [(start + direction*j) % 24 for j in range(24)]
    order = []
    while ring:
        count = (hour + ring[0]) % 24 or 24
        at = (count - 1) % len(ring)
        order.append(ring[at])
        ring = ring[at+1:] + ring[:at]
    return order


def routes(start, hour, direction):
    # Deal 97 characters across 24 faces; face 0 receives the 97th character.
    order = faces(start, hour, direction)
    packets = [i for z in order for i in range(z, len(CT), 24)]
    layers = [24*r+z for r in range(5) for z in faces(start, hour+r, direction)
              if 24*r+z < len(CT)]
    for seq in (packets, layers):
        sequence = np.array(seq)
        yield sequence
        yield np.argsort(sequence)


def clock_cells(positions, start, hour, direction):
    zone = (start + direction * positions) % 24
    local = (hour + positions // 24 + zone) % 24
    return zone, local


def addresses(positions, start, hour, direction):
    zone, local = clock_cells(positions, start, hour, direction)
    return np.stack((24*zone + local, 24*local + zone))


def books():
    cut = K2_CIPHERTEXT_RAW.replace('?', '')
    corrected = quagmire3_decrypt(cut[:-8] + 'S' + cut[-8:], K2_KEY, KRYPTOS_ALPHABET)
    assert corrected.endswith('XLAYERTWO') and decrypt_k2().endswith('IDBYROWS')
    k1, k3 = decrypt_k1(), decrypt_k3_steps()['plaintext']
    return dict(K1=k1, K2_cut=decrypt_k2(), K2_corrected=corrected, K3=k3,
                K123=k1+corrected+k3, PALIMPSEST=K1_KEY, ABSCISSA=K2_KEY)


def add_keys(cipher, key, alphabet):
    # cipher (1,24); key (...,24); both represented as alphabet indices.
    numbers = np.stack(((cipher-key) % 26, (cipher+key) % 26, (key-cipher) % 26))
    return alphabet[numbers].reshape(-1, cipher.shape[-1])


class Scores:
    """Keep all tied training winners and only observable held-out predictions."""

    def __init__(self):
        self.count = self.exact = self.joint_max = 0
        self.best = [-1, -1]
        self.predictions = [set(), set()]

    def add(self, rows):
        self.count += len(rows)
        hits = rows == PLAIN
        joint = hits.sum(axis=1)
        self.joint_max = max(self.joint_max, int(joint.max()))
        self.exact += int((joint == len(PLAIN)).sum())
        for i, segment in enumerate(SLICES):
            scores = hits[:, segment].sum(axis=1)
            high = int(scores.max())
            if high < self.best[i]:
                continue
            if high > self.best[i]:
                self.predictions[i].clear()
                self.best[i] = high
            other = rows[scores == high, SLICES[1-i]]
            self.predictions[i].update(row.tobytes().decode() for row in other)

    def report(self, nulls):
        return {
            'settings': self.count, 'joint_best': self.joint_max, 'joint_exact': self.exact,
            'folds': [dict(train=WORDS[i], train_best=self.best[i],
                           holdout=permutation_comparison(self.predictions[i], WORDS[1-i],
                                                          nulls[1-i], False)) for i in range(2)]
        }


def fit_substitution(cipher, plain):
    mapping = dict(zip(cipher, plain))
    if len(mapping) != len(set(plain)) or any(mapping[c] != p for c, p in zip(cipher, plain)):
        return None
    return mapping


def exact_offsets(book, addresses_, required, train):
    """Test every cyclic offset. Eliminate offsets on training letters only."""
    offsets = np.arange(len(book))
    first, *rest = train
    row, off = np.nonzero(book[(addresses_[:, first, None]+offsets) % len(book)]
                          == required[:, first, None])
    for j in rest:
        good = book[(addresses_[row, j]+off) % len(book)] == required[row, j]
        row, off = row[good], off[good]
        if not len(row):
            break
    return row, off


def all_book_offsets(geometries, sources):
    # Here each row retains its physical clock settings, including equivalent ones.
    src = np.array([s for s, a in geometries], dtype=np.int16)
    addr = np.array([a for s, a in geometries], dtype=np.int16)
    sample = CT[src]
    counts = [0, 0]
    exact = [0, 0]
    for alpha in ALPHABETS:
        rank = np.zeros(256, dtype=np.int16)
        rank[list(alpha.encode())] = np.arange(26)
        cipher, plain = rank[sample], rank[PLAIN]
        for required in ((cipher-plain) % 26, (plain-cipher) % 26, (cipher+plain) % 26):
            for text in sources.values():
                book = rank[list(text.encode())]
                for i, seg in enumerate(SLICES):
                    train = list(range(len(PLAIN)))[seg]
                    for begin in range(0, len(addr), 256):
                        stop = begin+256
                        row, off = exact_offsets(book, addr[begin:stop], required[begin:stop], train)
                        if len(row):
                            row += begin
                            counts[i] += len(row)
                            other = SLICES[1-i]
                            key = book[(addr[row, other]+off[:, None]) % len(book)]
                            exact[i] += int((key == required[row, other]).all(axis=1).sum())
    assert exact[0] == exact[1]
    return dict(settings=len(addr)*6*sum(map(len, sources.values())),
                train_exact=counts, joint_exact=exact[0])


class FaceKey:
    """Allow an arbitrary shift in each of 24 slots. Score only forced predictions."""

    def __init__(self):
        self.seen = set()
        self.settings = self.exact = 0
        self.train_exact = [0, 0]
        self.partial = [set(), set()]
        self.exact_coverage = [Counter(), Counter()]

    def add(self, src, indices, conversions):
        # Relabeling slots cannot affect a freely chosen table. Work once per
        # distinct set of observed ciphertext positions and equality constraints.
        labels = {}
        slots = [labels.setdefault(z, len(labels)) for z in indices.tolist()]
        signature = (bytes(src.tolist()), bytes(slots))
        if signature in self.seen:
            return
        self.seen.add(signature)
        for alphabet, cipher, plain_value in conversions:
            for sign in (1, -1):
                self.settings += 1
                base = sign*cipher[src]
                shifts = ((plain_value-base) % 26).tolist()
                full = dict(zip(slots, shifts))
                exact = all(full[z] == k for z, k in zip(slots, shifts))
                self.exact += int(exact)
                for i, seg in enumerate(SLICES):
                    key = dict(zip(slots[seg], shifts[seg]))
                    if any(key[z] != k for z, k in zip(slots[seg], shifts[seg])):
                        continue
                    self.train_exact[i] += 1
                    other = SLICES[1-i]
                    text = ''.join(alphabet[(v+key[z]) % 26] if z in key else '?'
                                   for v, z in zip(base[other], slots[other]))
                    self.partial[i].add(text)
                    if exact:
                        self.exact_coverage[i][len(text)-text.count('?')] += 1

    def report(self, nulls):
        return dict(observed_patterns=len(self.seen), settings=self.settings, joint_exact=self.exact,
                    folds=[dict(train=WORDS[i], train_exact=self.train_exact[i],
                                forced_letters_among_joint_fits=dict(sorted(self.exact_coverage[i].items())),
                                holdout=permutation_comparison(self.partial[i], WORDS[1-i], nulls[1-i], True))
                           for i in range(2)])


def check_models():
    assert sorted(faces(0, 0, 1)) == list(range(24))
    assert faces(0, 0, 1)[:3] == [23, 0, 1]  # 24th, then 24th of 23, then 1st
    for route in routes(5, 8, -1):
        assert np.array_equal(np.sort(route), FULL)
        assert np.array_equal(CT[route][np.argsort(route)], CT)
    assert addresses(np.array([0, 1, 24]), 0, 0, 1).tolist() == [[0, 25, 1], [0, 25, 24]]
    assert fit_substitution('ABA', 'XYX') and fit_substitution('AB', 'XX') is None
    assert fit_substitution('AA', 'XY') is None
    # Encrypt a planted plaintext with a separate scalar calculation, including
    # the 97th cell, a nonzero clock setting and an address in ciphertext order.
    route = next(routes(5, 8, -1))
    message = list('Z'*97)
    for block, word in zip(BLOCKS, WORDS):
        message[block[0]:block[-1]+1] = word
    book = books()['K1']
    ciphertext = np.empty(97, dtype=int)
    for i, j in enumerate(route):
        z = (5-int(j)) % 24
        local = (8+int(j)//24+z) % 24
        key = STD_ALPHABET.index(book[(24*local+z) % len(book)])
        ciphertext[j] = (STD_ALPHABET.index(message[i])+key) % 26
    keyed = np.array([STD_ALPHABET.index(c) for c in book])[addresses(route, 5, 8, -1) % len(book)]
    alphabet = np.frombuffer(STD_ALPHABET.encode(), dtype=np.uint8)
    recovered = add_keys(ciphertext[route], keyed, alphabet)
    assert recovered[1].tobytes().decode() == ''.join(message)
    planted = Scores()
    planted.add(recovered[:, POS])
    assert planted.exact >= 1 and WORDS[1] in planted.predictions[0]
    # Nonzero offset crossing the end of the book, recovered independently
    # for both training blocks. Scalar exhaustive comparison also checks ties.
    raw = np.array([STD_ALPHABET.index(c) for c in book])
    addr = addresses(POS, 5, 8, -1)
    wanted = raw[(addr + len(raw)-3) % len(raw)]
    for seg in SLICES:
        train = list(range(len(PLAIN)))[seg]
        row, off = exact_offsets(raw, addr, wanted, train)
        brute = {(r, o) for r in range(len(addr)) for o in range(len(raw))
                 if all(raw[(addr[r, j]+o) % len(raw)] == wanted[r, j] for j in train)}
        assert set(zip(row, off)) == brute and (0, len(raw)-3) in brute
    # A repeated face forces a held-out letter; an unseen face must stay unknown.
    groups = np.arange(len(POS)) % 3
    groups[-1] = 3
    plain_values = PLAIN.astype(int) - ord('A')
    sample = np.zeros(97, dtype=int)
    sample[POS] = (plain_values - (groups+2)) % 26
    face_key = FaceKey()
    face_key.add(POS, groups, [(STD_ALPHABET, sample, plain_values)])
    assert face_key.exact and WORDS[1][:-1]+'?' in face_key.partial[0]


def run():
    direct, lookup, paired = Scores(), Scores(), Scores()
    unknown_direct, unknown_paired = FaceKey(), FaceKey()
    sources = books()
    converted = []
    face_alphabets = []
    for alpha in ALPHABETS:
        alphabet = np.frombuffer(alpha.encode(), dtype=np.uint8)
        cipher = np.array([alpha.index(c) for c in K4_CIPHERTEXT])
        # Two address orders and seven public source texts. Repeat each if needed.
        table = np.array([[alpha.index(book[j % len(book)]) for j in range(24*24)]
                          for book in sources.values()])
        converted.append((alphabet, cipher, table))
        face_alphabets.append((alpha, cipher, np.array([alpha.index(c) for c in ''.join(WORDS)])))
    seen = set()
    full_mono = 0
    train_mono = [0, 0]
    partial = [set(), set()]
    book_direct, book_paired = [], []
    for start, hour, direction in product(range(24), range(24), (1, -1)):
        index = addresses(POS, start, hour, direction)
        book_direct.extend((POS, a) for a in index)
        output_cells = clock_cells(POS, start, hour, direction)
        for cell in output_cells:
            unknown_direct.add(POS, cell, face_alphabets)
        for alphabet, cipher, table in converted:
            lookup.add(add_keys(cipher[POS], table[:, index], alphabet))
        for route in routes(start, hour, direction):
            src = route[POS]
            signature = route.tobytes()
            if signature not in seen:
                seen.add(signature)
                row = CT[src]
                direct.add(row[None, :])
                full_mono += int(fit_substitution(row, PLAIN) is not None)
                for i, segment in enumerate(SLICES):
                    mapping = fit_substitution(row[segment], PLAIN[segment])
                    if mapping is not None:
                        train_mono[i] += 1
                        partial[i].add(bytes(mapping.get(c, ord('?')) for c in row[SLICES[1-i]]).decode())
            # Couple the same start, reference hour and direction in the two layers.
            # Lookup based on the original or the gathered position tests both orders.
            index_pair = np.stack((index, addresses(src, start, hour, direction)))
            book_paired.extend((src, a) for a in index_pair.reshape(-1, len(POS)))
            for cell in (*output_cells, *clock_cells(src, start, hour, direction)):
                unknown_paired.add(src, cell, face_alphabets)
            for alphabet, cipher, table in converted:
                paired.add(add_keys(cipher[src], table[:, index_pair], alphabet))
    rng = np.random.default_rng(241697)
    nulls = [rng.permuted(np.tile(np.frombuffer(w.encode(), dtype=np.uint8), (9999, 1)), axis=1)
             for w in WORDS]
    return {
        'sources': list(sources),
        'pure_transposition_letter_deficit': dict(Counter(''.join(WORDS))-Counter(K4_CIPHERTEXT)),
        'clock_readout': direct.report(nulls), 'addressed_keys': lookup.report(nulls),
        'readout_and_addressed_keys': paired.report(nulls),
        'all_book_offsets_direct': all_book_offsets(book_direct, sources),
        'all_book_offsets_paired': all_book_offsets(book_paired, sources),
        'unknown_24_slot_key': unknown_direct.report(nulls),
        'readout_and_unknown_24_slot_key': unknown_paired.report(nulls),
        'readout_and_arbitrary_simple_substitution': {
            'distinct_permutations': len(seen), 'joint_exact': full_mono,
            'folds': [dict(train=WORDS[i], train_exact=train_mono[i],
                           holdout=permutation_comparison(partial[i], WORDS[1-i], nulls[1-i], True))
                      for i in range(2)]
        }
    }


if __name__ == '__main__':
    check_models()
    print(json.dumps(run(), indent=2))
