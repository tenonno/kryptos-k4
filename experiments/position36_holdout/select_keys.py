"""中央29字または対象9字を見ずに、両方式の全鍵から一つを選ぶ。"""

import json
import os
from pathlib import Path
import subprocess
import tempfile

from experiments.position36_relax.run import (
    CODE, H155, HERE as H159, HIDDEN, Plan, SCORE, SHUFFLES, Scores, TARGET, log_scores,
    model, np, sixteen, tests,
)

HERE = Path(__file__).resolve().parent
CENTER = list(range(34, 63))
MASKS = dict(center=CENTER, focus=TARGET)
TRAIN = {name: [i for i in HIDDEN if i not in mask] for name, mask in MASKS.items()}
assert TRAIN['focus'] == SCORE and len(TRAIN['center']) == 44


def samples(plan, p16):
    rows, positive = tests(plan, p16)
    out = np.vstack((rows[:1], rows[SHUFFLES+1:]))
    assert np.array_equal(out[0], CODE) and len(out) == len(positive)+1 == 145
    return out, positive


def scan(tmp, data, plan, p16):
    exe = tmp/('score.exe' if os.name == 'nt' else 'score')
    subprocess.run(['rustc', '--edition=2021', '-O', str(H155/'score.rs'), '-o', str(exe)], check=True)
    init, step = model()
    np.vstack((step, init)).astype('<f8').tofile(tmp/'weights.bin')
    data.tofile(tmp/'tests.bin')
    records = {n: {f: Scores(len(data)) for f in ('nine', 'sixteen')} for n in TRAIN}

    def batch(bank, offset):
        np.column_stack([bank.inv, bank.shifts()]).astype('u1').tofile(tmp/'keys.bin')
        for name, positions in TRAIN.items():
            np.asarray(positions, dtype='u1').tofile(tmp/'positions.bin')
            subprocess.run([str(exe), str(tmp), '0'], check=True)
            scores = np.fromfile(tmp/'scores.bin', dtype=[('score', '<f8'), ('index', '<u4'),
                                                         ('ties', '<u4')])
            assert len(scores) == len(data)
            records[name][bank.name].add(scores, offset)

    batch(p16, 0)
    for n, start in enumerate(range(0, plan.total, 120000)):
        stop = min(plan.total, start+120000)
        batch(plan.expand(np.arange(start, stop)), start)
        if n % 8 == 0 or stop == plan.total:
            print(stop, '/', plan.total, flush=True)
    return records


def winner(scores, t):
    maximum = max(s.top[t] for s in scores.values())
    ties = sum(int(s.ties[t]) for s in scores.values() if s.top[t] == maximum)
    name = 'nine' if scores['nine'].top[t] == maximum else 'sixteen'
    return dict(family=name, index=int(scores[name].which[t]), ties=ties,
                score=float(maximum), other=float(min(s.top[t] for s in scores.values())))


def main():
    plan, p16 = Plan(), sixteen()
    assert plan.total == 7549080 and len(p16) == 26250
    data, positive = samples(plan, p16)
    with tempfile.TemporaryDirectory(prefix='k4_h160_') as tmp:
        best = scan(Path(tmp), data, plan, p16)
    prior = json.loads((H159/'results.json').read_text('utf-8'))
    for name, scores in best['focus'].items():
        assert scores.which[0] == prior['real'][name]['index']
        expected = [prior['real'][name]['value']]+[r['maxima'][name] for r in prior['positives']]
        assert np.allclose(scores.top, expected, rtol=0., atol=1.e-10)
    locked = {name: [winner(row, t) for t in range(len(data))] for name, row in best.items()}
    (HERE/'selected.json').write_text(json.dumps(locked, indent=2)+'\n', encoding='utf-8')
    print({name: rows[0] for name, rows in locked.items()})


if __name__ == '__main__':
    main()
