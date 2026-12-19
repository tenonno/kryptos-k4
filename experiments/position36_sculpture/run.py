"""K1〜K3の最低点を境界にした全鍵検査。検査側には刻字だけを渡す。"""

from concurrent.futures import ThreadPoolExecutor
import json
from math import factorial
from pathlib import Path
import random
from shutil import copyfile
import subprocess
import tempfile
import time

from experiments.position36_calibration.run import (
    HERE as H163, PUBLIC, bank, numbers, reorder, sources,
)
from experiments.position36_global.run import (
    AZ, BATCH, CODE, HIDDEN, KNOWN, OTHER, Plan, coefficients, encode, np, prepare, query,
    reencrypt, score, sixteen,
)

HERE = Path(__file__).resolve().parent
SEED, TARGET, LIMIT = 16436, 36111500, 900
TESTS = ['real', 'positive', 'shuffle']


def boundary(w):
    editions = json.loads((H163/'results.json').read_text('utf-8'))['calibration']
    for name, chunks in sources().items():
        data = np.lib.stride_tricks.sliding_window_view(numbers(''.join(chunks)), len(CODE))
        scores = score(data, HIDDEN, w)
        assert scores.tolist() == editions[name]['scores'] and int(scores.min()) == TARGET
        if name == 'carved':
            start = int(scores.argmin())
            pt = ''.join(PUBLIC.get(i, AZ[x]) for i, x in enumerate(data[start]))
    assert score(numbers(pt), HIDDEN, w)[0] == TARGET
    return start, pt


def prepare_cipher(f, i, pt, rng):
    spare = iter(rng.sample(OTHER, len(OTHER)))
    table = ''.join(KNOWN[x] if x < len(KNOWN) else next(spare) for x in f.inv[i])
    offsets = f.shifts()[i]
    code = np.array([(table.index(x)+int(b)) % len(AZ) for x, b in zip(pt, offsets, strict=True)])
    assert all(CODE[j] == code[j] for j in PUBLIC)
    return code


def confirm(f, ix, code, choices, w):
    assert sorted(choices) == list(range(len(OTHER)))
    ct = ''.join(AZ[x] for x in code)
    item = f.sample(ix, ct, ''.join(OTHER[i] for i in choices))
    reencrypt(item, ct)
    value = int(score(numbers(item['plaintext']), HIDDEN, w)[0])
    assert value >= TARGET
    return dict(value=value, sample=item)


def main():
    w = coefficients()
    start, pt = boundary(w)
    rng = random.Random(SEED)
    neg = reorder(CODE[None, :], np.random.default_rng(SEED))[0]
    plan = Plan()
    families = {'thirteen': bank()[0], 'sixteen': sixteen(), 'nine': None}
    results = {}
    used = {t: 0. for t in TESTS}
    with tempfile.TemporaryDirectory(prefix='k4_h164_') as folder, ThreadPoolExecutor(3) as pool:
        tmp = Path(folder)
        exe = prepare(tmp, w)
        for name in TESTS:
            (tmp/name).mkdir()
            for part in ('upper.bin', 'choices.bin', 'hidden.bin'):
                copyfile(tmp/part, tmp/name/part)
        for kind, small in families.items():
            count = plan.total if small is None else len(small)
            key = rng.randrange(count)
            source, i = (plan.expand([key]), 0) if small is None else (small, key)
            trials = dict(real=CODE, positive=prepare_cipher(source, i, pt, rng), shuffle=neg)
            rows = {k: dict(tested=0, paths=0, nodes=0, hit=None) for k in trials}
            for offset in range(0, count, BATCH):
                active = [t for t in trials if not rows[t]['hit'] and used[t] < LIMIT]
                if not active:
                    break
                before = time.perf_counter()
                stop = min(offset+BATCH, count)
                f = plan.expand(np.arange(offset, stop)) if small is None else small
                encode(f, tmp)
                prep = time.perf_counter()-before

                def evaluate(name):
                    clock = time.perf_counter()
                    copyfile(tmp/'keys.bin', tmp/name/'keys.bin')
                    try:
                        line, = query(tmp/name, exe, [trials[name]], TARGET,
                                      max(0.01, LIMIT-used[name]-prep))
                    except subprocess.TimeoutExpired:
                        used[name] = LIMIT
                        return
                    used[name] += prep+time.perf_counter()-clock
                    n, _, _, nodes, paths, hit, *order = line
                    assert (n == len(f) or hit) and 0 < n <= len(f)
                    row = rows[name]
                    row['tested'] += n
                    row['paths'] += paths
                    row['nodes'] += nodes
                    if hit:
                        row['hit'] = dict(index=offset+n-1, **confirm(f, n-1, trials[name], order, w))

                list(pool.map(evaluate, active))
                if offset % (8*BATCH) == 0 or stop == count:
                    print(kind, stop, [(t, r['tested'], bool(r['hit']), round(used[t], 1))
                                      for t, r in rows.items()], flush=True)
            for name, r in rows.items():
                r['decided'] = bool(r['hit']) or r['tested'] == count
                r['cipher'] = ''.join(AZ[x] for x in trials[name])
            results[kind] = dict(keys=count, completions=count*factorial(len(OTHER)), planted=key,
                                 trials=rows)
    report = dict(seed=SEED, target=TARGET, start=start+1, results=results)
    (HERE/'results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    assert all(r['trials']['positive']['hit'] for r in results.values())


if __name__ == '__main__':
    main()
