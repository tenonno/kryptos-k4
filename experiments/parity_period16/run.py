"""周期16の全鍵を検査し、未知区間に限って英文との整合を測る。"""

from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
import numpy as np

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET as AZ, check_cribs

HERE = Path(__file__).resolve().parent
N, PERIOD = len(K4_CIPHERTEXT), 16
TRAIN, HELD = [{start + j: ch for j, ch in enumerate(word)}
               for start, word in sorted(CRIBS.items())]
UNK = [i for i in range(N) if i not in CRIB_CHARS]
KNOWN = sorted(set(CRIB_CHARS.values()))
OTHER = ''.join(ch for ch in AZ if ch not in KNOWN)
SEED, TRIALS = 14916, 199


def numbers(text):
    return np.array([AZ.index(ch) for ch in text], dtype=np.int16)


def predict(cipher, train, alternate):
    """前半には位相の重複がない。各公開文字の番号は偶奇以外は自由。"""
    at = {i % PERIOD: i for i in train}
    assert len(at) == len(train)
    group = {}
    for i, ch in train.items():
        bit = (int(cipher[i]) - i) % 2
        if alternate and group.setdefault(ch, bit) != bit:
            return {}
    result = {}
    for i in range(N):
        if i in train:
            continue
        j = at.get(i % PERIOD)
        if j is not None and cipher[i] == cipher[j]:
            result[i+1] = train[j]
            continue
        bit = (int(cipher[i]) - i) % 2
        result[i+1] = ''.join(ch for ch in AZ
                              if (j is None or ch != train[j]) and group.get(ch, bit) == bit)
    return result


def phases(cipher, period):
    """同じ平文字の位置対から鍵の差を求め、成分ごとに根との差を固定。"""
    links = defaultdict(list)
    first = {}
    for i, ch in CRIB_CHARS.items():
        j = first.setdefault(ch, i)
        delta = int(cipher[i] - cipher[j])
        links[j % period].append((i % period, delta))
        links[i % period].append((j % period, -delta))
    offsets = [None] * period
    ids = [-1] * period
    roots = []
    for r in range(period):
        if offsets[r] is not None:
            continue
        todo = [r]
        roots.append(r)
        offsets[r] = 0
        while todo:
            a = todo.pop()
            ids[a] = len(roots)-1
            for b, delta in links[a]:
                val = (offsets[a] + delta) % 26
                if offsets[b] is None:
                    offsets[b] = val
                    todo.append(b)
                elif offsets[b] != val:
                    return None
    return np.array(offsets), np.array(ids), roots


def enumerate_keys(cipher, period=PERIOD):
    """全シフトを調べ、13種類の平文字の番号がすべて異なる行だけ残す。"""
    offsets, ids, roots = phases(cipher, period)
    assert roots[0] == 0 and len(roots) <= 5
    dimension = len(roots)-1
    free = np.indices((26,) * dimension, dtype=np.int16).reshape(dimension, 26**dimension)
    shifts = np.vstack((np.zeros(free.shape[1], dtype=np.int16), free))
    keys = ((offsets[:, None] + shifts[ids]) % 26).T.astype(np.int16)
    reps = [next(i for i, v in CRIB_CHARS.items() if v == c) for c in KNOWN]
    ranks = (cipher[reps] - keys[:, np.array(reps) % period]) % 26
    ok = (np.diff(np.sort(ranks, axis=1), axis=1) != 0).all(axis=1)
    keys, ranks = keys[ok], ranks[ok]
    inv = np.full((len(keys), 26), len(KNOWN), dtype=np.int16)
    inv[np.arange(len(keys))[:, None], ranks] = np.arange(len(KNOWN))
    for i, ch in CRIB_CHARS.items():
        assert (inv[np.arange(len(keys)), (cipher[i]-keys[:, i % period]) % 26]
                == KNOWN.index(ch)).all()
    alt = (period % 2 == 0) & (keys % 2 == np.arange(period) % 2).all(axis=1)
    return (keys, inv), (keys[alt], inv[alt])


def decode(cipher, keys, inv):
    rank = (cipher[UNK] - keys[:, np.array(UNK) % keys.shape[1]]) % 26
    return inv[np.arange(len(keys))[:, None], rank]


def domains(cipher, keys, inv):
    if not len(keys):
        return {}
    allowed = {}
    for i, col in zip(UNK, decode(cipher, keys, inv).T):
        present = np.bincount(col, minlength=len(KNOWN)+1)
        possible = [ch for k, ch in enumerate(KNOWN) if present[k]]
        if present[-1]:
            possible.extend(OTHER)
        allowed[i+1] = ''.join(sorted(possible))
    return allowed


def encrypt(text, table, key):
    """正方向。table の並び順が各文字の番号を定める。"""
    return ''.join(AZ[(table.index(ch) + key[j % len(key)]) % len(AZ)]
                   for j, ch in enumerate(text))


def witness(ct, key, inv):
    unused = iter(OTHER)
    table = ''.join(KNOWN[idx] if idx < len(KNOWN) else next(unused) for idx in inv)
    pt = ''.join(table[(AZ.index(ch)-key[i % len(key)]) % 26] for i, ch in enumerate(ct))
    assert check_cribs(pt) == (len(CRIB_CHARS),)*2 and encrypt(pt, table, key) == ct
    return dict(plaintext=pt, key=key, rank_order=table, output=AZ,
                operation="add", direction="forward", first_phase=1)


def model():
    with np.load(HERE.parent/'running_key_followup/identification/lm_bigram.npz') as data:
        pi, trans = data['pi'], data['T']
    group = np.array([KNOWN.index(c) if c in KNOWN else len(KNOWN) for c in AZ])
    projection = np.eye(len(KNOWN)+1)[group]
    freq = pi @ projection
    uniform = projection.mean(axis=0)
    joint = projection.T @ (pi[:, None]*trans) @ projection
    assert np.allclose(joint.sum(axis=1), freq)
    return np.log(freq/uniform), np.log(joint/freq[:, None]/uniform)


def score(cipher, keys, inv, rng, preserve_parity=True):
    """各試料で同じ適合鍵の全件を再採点。シャッフルは公開位置を動かさない。"""
    init, step = model()
    first = [j for j, i in enumerate(UNK) if i-1 not in UNK]
    later = [j for j, i in enumerate(UNK) if i-1 in UNK]
    tests = np.tile(cipher, (TRIALS+1, 1))
    modulus = 2 if preserve_parity else 1
    period = keys.shape[1]
    for bit in range(modulus):
        idx = [i for i in UNK if cipher[i] % modulus == bit]
        tests[1:, idx] = rng.permuted(tests[1:, idx], axis=1)
    assert np.all(tests % modulus == cipher % modulus) and np.all(np.sort(tests) == np.sort(cipher))
    # 各鍵・各位置で、候補を14種類の記号に変換する。
    vals = np.zeros((len(tests), len(keys)))
    for j in first + later:
        i = UNK[j]
        rank = (tests[:, i, None]-keys[:, i % period]) % 26
        ids = inv[np.arange(len(keys)), rank]
        if j in first:
            vals += init[ids]
        else:
            prev = (tests[:, i-1, None]-keys[:, (i-1) % period]) % 26
            vals += step[inv[np.arange(len(keys)), prev], ids]
    best = vals.max(axis=1)
    which = int(np.argmax(vals[0]))
    assert list(keys[which]) == min(list(k) for k in keys[vals[0] == best[0]])
    # 1件は列ごとに復号する別の経路でも採点。
    decoded = decode(cipher, keys, inv)
    ref = init[decoded[:, first]].sum(axis=1)
    ref += step[decoded[:, np.array(later)-1], decoded[:, later]].sum(axis=1)
    assert np.allclose(vals[0], ref)
    count = int(np.count_nonzero(best[1:] >= best[0]))
    return which, dict(max_llr=float(best[0]), shuffle_median=float(np.median(best[1:])),
                       equal_or_higher=count, p=(1+count)/len(best))


def singles(d):
    return {i: s for i, s in d.items() if len(s) == 1}


def evaluate(ct, rng, truth=None):
    c = numbers(ct)
    pre = {name: predict(c, TRAIN, alt) for name, alt in [('free', False), ('alternate', True)]}
    out = {}
    for name, (keys, inv) in zip(('free', 'alternate'), enumerate_keys(c)):
        d = domains(c, keys, inv)
        before = pre[name]
        assert all(ch in before[i+1] for i, ch in HELD.items())
        assert all(set(s) <= set(before[i]) for i, s in d.items())
        record = dict(keys=len(keys), forced=singles(d), train_forced=singles(before),
                      held_predictions={i: s for i, s in singles(before).items() if i-1 in HELD})
        if truth is None:
            record.update(domains=d, train_domains=before,
                          table_key_pairs=len(keys)*math.factorial(len(OTHER)))
        else:
            plain, secret = truth
            assert np.any((keys == secret).all(axis=1))
            assert all(plain[i-1] in s for i, s in d.items()) and len(d) == len(UNK)
            assert all(plain[i-1] in s for i, s in before.items())
        winner = 0
        if name == 'alternate' and len(keys):
            winner, record['english'] = score(c, keys, inv, rng)
            if truth is not None:
                record['recovered_key'] = keys[winner].tolist() == secret
        if len(keys):
            sample = witness(ct, keys[winner].tolist(), inv[winner])
            if truth is None:
                record['example'] = sample
        out[name] = record
    return out


def main():
    rng, shuffles = random.Random(SEED), np.random.default_rng(SEED)
    real = evaluate(K4_CIPHERTEXT, shuffles)
    controls = []
    src = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    for offset in rng.sample(range(len(src)-N+1), 48):
        plain = ''.join(CRIB_CHARS.get(i, src[offset+i]) for i in range(N))
        table = ''.join(rng.sample(AZ, len(AZ)))
        key = [0] + [2*rng.randrange(13) + i % 2 for i in range(1, PERIOD)]
        ct = encrypt(plain, table, key)
        result = evaluate(ct, shuffles, (plain, key))
        controls.append(dict(start=offset+1, **result))
    summary = dict(detected=sum(r['alternate']['english']['p'] <= .01 for r in controls),
                   recovered_key=sum(r['alternate']['recovered_key'] for r in controls))
    out = dict(seed=SEED, shuffles=TRIALS, real=real, controls=controls, summary=summary)
    (HERE/'results.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    print(summary)
    for name, r in real.items():
        print(name, r['keys'], r['forced'], r['train_forced'], r.get('english'))


if __name__ == '__main__':
    main()
