"""全正規化鍵とその補完に対して、英文点の閾値を判定する。"""

import json
from math import factorial
import os
from pathlib import Path
import subprocess
import tempfile
import time

from experiments.position36_holdout.run import Plan, heldout_texts, reencrypt, samples, sixteen
from experiments.position36_relax.run import AZ, CODE, HIDDEN, KNOWN, OTHER, np
from experiments.position36_completion.optimize import coefficients, score

HERE = Path(__file__).resolve().parent
SEED, TARGET, BATCH = 16236, 39270081, 120000
M = len(AZ)


def prepare(tmp, weights, alphabet=OTHER):
    exe = tmp/('decision.exe' if os.name == 'nt' else 'decision')
    subprocess.run(['rustc', '--edition=2021', '-O', '-C', 'target-cpu=native',
                    str(HERE/'decision.rs'), '-o', str(exe)],
                   check=True)
    choices = np.array([AZ.index(x) for x in alphabet], dtype='u1')
    choices.tofile(tmp/'choices.bin')
    np.asarray(HIDDEN, dtype='u1').tofile(tmp/'hidden.bin')
    upper = []
    for block in weights:
        for axis in range(block.ndim):
            best = np.take(block, choices, axis=axis).max(axis=axis, keepdims=True)
            block = np.concatenate((block, best), axis=axis)
        upper.append(block.ravel())
    np.concatenate(upper).astype('<i4').tofile(tmp/'upper.bin')
    return exe


def encode(f, tmp):
    table = f.inv.copy()
    missing = table == len(KNOWN)
    table[missing] = 0
    decoded = np.array([AZ.index(x) for x in KNOWN], dtype='u1')[table]
    decoded[missing] = np.tile(np.arange(M, M+len(OTHER)), len(f))
    np.column_stack([decoded, f.shifts()]).astype('u1').tofile(tmp/'keys.bin')


def query(tmp, exe, tests, goal=TARGET, limit=600):
    np.asarray(tests, dtype='u1').tofile(tmp/'cipher.bin')
    output = subprocess.check_output([str(exe), str(tmp), str(goal)], timeout=limit)
    lines = [list(map(int, s.split())) for s in output.splitlines()]
    assert len(lines) == len(tests)
    return lines


def inputs(plan, p16):
    data, truth = samples(plan, p16)
    negatives = np.tile(CODE, (2, 1))
    negatives[:, HIDDEN] = np.random.default_rng(SEED).permuted(negatives[:, HIDDEN], axis=1)
    assert np.all(np.sort(negatives, axis=1) == np.sort(CODE))
    assert truth[48]['source'] == 'nine' and truth[96]['source'] == 'sixteen'
    assert truth[48]['excerpt'] == truth[96]['excerpt']
    return dict(real=data[0], planted9=data[49], planted16=data[97],
                null1=negatives[0], null2=negatives[1])


def check_hit(f, selected, x, order, w):
    assert sorted(order) == list(range(len(OTHER)))
    cipher = ''.join(AZ[n] for n in x)
    example = f.sample(selected, ct=cipher, fill=''.join(OTHER[i] for i in order))
    reencrypt(example, cipher)
    value = int(score([AZ.index(ch) for ch in example['plaintext']], HIDDEN, w)[0])
    assert value >= TARGET
    return dict(value=value, sample=example)


def main():
    w = coefficients()
    texts = np.array([[AZ.index(x) for x in s] for s in heldout_texts().values()])
    english = score(texts, HIDDEN, w)
    assert int(english.min()) == TARGET
    plan, p16 = Plan(), sixteen()
    tests = inputs(plan, p16)
    results = {}
    elapsed = {name: 0. for name in tests}
    with tempfile.TemporaryDirectory(prefix='k4_h162_') as name:
        tmp = Path(name)
        exe = prepare(tmp, w)
        for family, count in [('sixteen', len(p16)), ('nine', plan.total)]:
            out = {name: dict(tested=0, passed=0, max_bound=-10**9, nodes=0, paths=0, hit=None)
                   for name in tests}
            for start in range(0, count, BATCH):
                begin = time.perf_counter()
                bank = p16 if family == 'sixteen' else plan.expand(np.arange(start, min(count, start+BATCH)))
                encode(bank, tmp)
                prep = time.perf_counter()-begin
                for name, codes in tests.items():
                    row = out[name]
                    if row['hit'] or elapsed[name] >= 600:
                        continue
                    elapsed[name] += prep
                    t0 = time.perf_counter()
                    try:
                        line, = query(tmp, exe, [codes], limit=max(0.01, 600-elapsed[name]))
                    except subprocess.TimeoutExpired:
                        elapsed[name] = 600.
                        continue
                    elapsed[name] += time.perf_counter()-t0
                    n, passed, upper, nodes, paths, hit, *order = line
                    assert 0 < n <= len(bank) and (hit or n == len(bank))
                    row['tested'] += n
                    row['passed'] += passed
                    row['paths'] += paths
                    row['max_bound'] = max(row['max_bound'], upper)
                    row['nodes'] += nodes
                    if hit:
                        row['hit'] = dict(index=start+n-1, **check_hit(bank, n-1, codes, order, w))
                if start % (BATCH*8) == 0 or start+len(bank) == count:
                    print(family, start+len(bank), [(k, r['passed'], r['nodes'], bool(r['hit']),
                          round(elapsed[k], 1)) for k, r in out.items()], flush=True)
            for row in out.values():
                row['decided'] = bool(row['hit']) or row['tested'] == count
            results[family] = dict(normalized=count, completions=count*factorial(len(OTHER)),
                                   trials=out)
    report = dict(seed=SEED, target=TARGET, references=english.tolist(), results=results)
    (HERE/'results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    assert all(results[f]['trials'][p]['hit'] for f, p in
               [('nine', 'planted9'), ('sixteen', 'planted16')])


if __name__ == '__main__':
    main()
