"""K1〜K3の刻字版と訂正版で閾値を点検し、13周期の残り5鍵を検査する。"""

import json
from pathlib import Path
import random
import tempfile

from k4.data import CRIB_CHARS as PUBLIC, K4_CIPHERTEXT as CT, check_cribs
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps
from experiments.parity_period16.run import domains, encrypt, enumerate_keys, numbers, phases
from experiments.position36_relax.run import Family
from experiments.position36_global.run import (
    AZ, CODE, HIDDEN, KNOWN, OTHER, TARGET, check_hit, coefficients, encode, np, prepare, query, score,
)

HERE = Path(__file__).resolve().parent
N, SEED = len(CT), 16336


def sources():
    a, b, c = decrypt_k1(), decrypt_k2(), decrypt_k3_steps()['plaintext']
    folder = HERE.parent/'sculpture_text_rk/streams'
    carved = (folder/'k123_pt_carved.alpha').read_text().strip()
    intended = (folder/'k123_pt_intended.alpha').read_text().strip()
    assert carved == a+b+c and intended.startswith(a) and intended.endswith(c)
    return dict(carved=(a, b, c), intended=(a, intended[len(a):-len(c)], c))


def reorder(arr, rng):
    out = arr.copy()
    out[:, HIDDEN] = rng.permuted(out[:, HIDDEN], axis=1)
    assert np.array_equal(np.sort(out, axis=1), np.sort(arr, axis=1))
    return out


def figures(x):
    return dict(size=len(x), minimum=int(x.min()), median=float(np.median(x)),
                above=int((x >= TARGET).sum()))


def calibration(w, streams, rng):
    result = {}
    for edition, (a, b, c) in streams.items():
        chars = numbers(a+b+c)
        blocks = np.lib.stride_tricks.sliding_window_view(chars, N)
        original = score(blocks, HIDDEN, w)
        shuffled = score(reorder(blocks, rng), HIDDEN, w)
        ranges = [0, len(a), len(a+b)-N+1, len(a+b), len(blocks)]
        parts = {k: dict(first=i+1, last=j, real=figures(original[i:j]),
                         shuffled=figures(shuffled[i:j]))
                 for k, i, j in zip(('K1_K2', 'K2', 'K2_K3', 'K3'), ranges, ranges[1:])}
        result[edition] = dict(real=figures(original), shuffled=figures(shuffled), parts=parts,
                               scores=original.tolist(), noise=shuffled.tolist())
    return result


def bank():
    counts = {}
    for p in range(1, 16):
        counts[p] = 0 if phases(CODE, p) is None else len(enumerate_keys(CODE, p)[0][0])
    assert sum(counts.values()) == counts[13] == 5
    keys, inv = enumerate_keys(CODE, 13)[0]
    domain = domains(CODE, keys, inv)
    return (Family('p13', keys, np.empty((len(keys), 0), dtype=np.int16), inv.astype('u1')),
            counts, {i: x for i, x in domain.items() if len(x) == 1})


def positives(f, streams, w):
    local = random.Random(SEED)
    planted, metadata = [], []
    for name, source in zip(('K2','K3'), streams['carved'][1:]):
        for i in np.linspace(0, len(source)-N, 24).round().astype(int):
            pt = ''.join(PUBLIC.get(j, x) for j, x in enumerate(source[i:i+N]))
            key = local.randrange(len(f))
            extra = iter(local.sample(OTHER, len(OTHER)))
            table = ''.join(KNOWN[num] if num < len(KNOWN) else next(extra) for num in f.inv[key])
            code = encrypt(pt, table, f.key[key])
            assert all(code[j] == CT[j] for j in PUBLIC)
            assert f.sample(key, code, ''.join(x for x in table if x in OTHER))['plaintext'] == pt
            planted.append(numbers(code))
            metadata.append(dict(source=name, start=int(i+1), key=key,
                                 truth_score=int(score(numbers(pt), HIDDEN, w)[0])))
    return np.vstack(planted), metadata


def evaluate(tmp, exe, f, data, w):
    encode(f, tmp)
    lines = query(tmp, exe, data)
    records = []
    for (n, passed, bound, nodes, paths, hit, *order), cipher in zip(lines, data, strict=True):
        assert 0 < n <= len(f) and (hit or n == len(f))
        witness = check_hit(f, n-1, cipher, order, w) if hit else None
        records.append(dict(tested=n, upper=bound, passed=passed, paths=paths,
                            nodes=nodes, witness=witness))
    return records


def main():
    w, streams, rng = coefficients(), sources(), np.random.default_rng(SEED)
    calib = calibration(w, streams, rng)
    for name, book in calib.items():
        print(name, book['real'], book['shuffled'], flush=True)
    f, counts, forced = bank()
    examples, meta = positives(f, streams, w)
    data = dict(real=CODE[None, :], planted=examples, control=reorder(examples, rng),
                shuffled=reorder(np.tile(CODE, (len(examples), 1)), rng))
    with tempfile.TemporaryDirectory(prefix='k4_h163_') as folder:
        tmp = Path(folder)
        exe = prepare(tmp, w)
        trials = {k: evaluate(tmp, exe, f, arr, w) for k, arr in data.items()}
        separate = [evaluate(tmp, exe, Family('p13', f.key[j:j+1], f.steps[j:j+1], f.inv[j:j+1]),
                             data['real'], w)[0] for j in range(len(f))]
    hits = {k: sum(r['witness'] is not None for r in trials[k]) for k in trials}
    assert bool(hits['real']) == any(r['witness'] for r in separate)
    for d, r in zip(meta, trials['planted'], strict=True):
        assert r['witness'] or d['truth_score'] < TARGET
    print(hits, 'truth above', sum(d['truth_score'] >= TARGET for d in meta), forced)
    result = dict(seed=SEED, threshold=TARGET, calibration=calib, count=counts, fixed=forced,
                  truth=meta, trials=trials, hits=hits, individual=separate)
    (HERE/'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
