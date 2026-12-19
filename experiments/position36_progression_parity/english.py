"""対象9字を伏せ、同じ64字・同じ英文モデルで両方式を評価する。"""

import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

from .families import (AZ, CODE, CT, HERE, HIDDEN, KNOWN, M, N, OTHER, PUBLIC, SCORE, SEED,
                       TARGET, W, banks, model, np, numbers)

SHUFFLES = 999


def heldout_texts():
    path = HERE.parent/'running_key_followup/identification/dataset/truth.json'
    rows = json.loads(path.read_text('utf-8'))
    extracts = {r['pair_id']: r['plaintext_97'] for r in rows}
    assert len(extracts) == 48 and len({r['pt_author'] for r in rows}) == 24
    assert all(extracts[r['pair_id']] == r['plaintext_97'] for r in rows)
    return {k: ''.join(PUBLIC.get(i, x) for i, x in enumerate(pt))
            for k, pt in sorted(extracts.items())}


def controls(families):
    rng = random.Random(SEED)
    negatives = np.tile(CODE, (SHUFFLES, 1))
    g = np.random.default_rng(SEED)
    for bit in (0, 1):
        idx = [i for i in SCORE if CODE[i] % 2 == bit]
        negatives[:, idx] = g.permuted(negatives[:, idx], axis=1)
    assert np.all(negatives % 2 == CODE % 2)
    assert np.all(np.sort(negatives, axis=1) == np.sort(CODE))
    assert np.all(negatives[:, TARGET] == CODE[TARGET])
    tests = [CODE, *negatives]
    planted = []
    for name, family in families.items():
        for passage, plain in heldout_texts().items():
            idx = rng.randrange(len(family))
            rem = iter(rng.sample(OTHER, len(OTHER)))
            alphabet = ''.join(KNOWN[i] if i < len(KNOWN) else next(rem) for i in family.inv[idx])
            k = family.key[idx].tolist()
            d = family.steps[idx].tolist()
            ct = numbers(''.join(AZ[(alphabet.index(x)+k[i % len(k)]+(i//W*d[i % W] if d else 0)) % M]
                                 for i, x in enumerate(plain)))
            assert all(ct[i] == CODE[i] for i in PUBLIC)
            planted.append((name, passage, idx, plain))
            tests.append(ct)
    return np.array(tests, dtype=np.uint8), planted


def log_scores(projected, positions):
    initial, step = model()
    values = np.zeros(projected.shape[0])
    for j, i in enumerate(positions):
        col = projected[:, j]
        if not j or positions[j-1] != i-1:
            values += initial[col]
        else:
            values += step[projected[:, j-1], col]
    return values


def compiled_score(families, tests):
    # 全奇数のうち最初の部分が小移動なので、一巡で両方の最高点が取れる。
    with tempfile.TemporaryDirectory(prefix='k4_h155_') as tmp:
        path = Path(tmp)
        exe = path/('score.exe' if os.name == 'nt' else 'score')
        subprocess.run(['rustc', '--edition=2021', '-O', str(HERE/'score.rs'), '-o', str(exe)],
                       check=True)
        initial, step = model()
        np.vstack((step, initial)).astype('<f8').tofile(path/'weights.bin')
        tests.tofile(path/'tests.bin')
        np.array(SCORE, dtype=np.uint8).tofile(path/'positions.bin')
        output = {}
        for name in ('nine', 'sixteen'):
            f = families[name]
            cut = len(families['small']) if name == 'nine' else 0
            np.column_stack((f.inv, f.shifts())).astype(np.uint8).tofile(path/'keys.bin')
            subprocess.run([str(exe), tmp, str(cut)], check=True)
            block = np.fromfile(path/'scores.bin', dtype=[('score', '<f8'), ('index', '<u4'),
                                                          ('ties', '<u4')])
            assert len(block) == len(tests)*(2 if cut else 1)
            if cut:
                output['small'] = block[:len(tests)]
            output[name] = block[-len(tests):]
            print('scored', name, len(f), len(tests), flush=True)
    return output


def key_letter(f, idx, code, i):
    b, d = f.key[idx], f.steps[idx]
    shift = int(b[i % len(b)])+(i//W*int(d[i % W]) if len(d) else 0)
    t = f.inv[idx, (int(code[i])-shift) % M]
    return KNOWN[t] if t < len(KNOWN) else '?'


def summarize(families, scores, tests, planted):
    null = slice(1, SHUFFLES+1)
    highest = np.maximum(scores['nine']['score'], scores['sixteen']['score'])
    def test(values):
        ge = int(np.count_nonzero(values[null] >= values[0]))
        return dict(best=float(values[0]), median=float(np.median(values[null])), ge=ge,
                    p=(1+ge)/(SHUFFLES+1), threshold=float(np.sort(values[null])[-10]))
    real = {}
    for name, f in families.items():
        # 実物の全鍵で独立な NumPy 採点を行い、同点数と先頭の鍵も検査する。
        check = log_scores(f.projection(CT, SCORE), SCORE)
        obs = scores[name][0]
        assert np.isclose(check.max(), obs['score']) and np.argmax(check) == obs['index']
        ties = np.flatnonzero(check == check.max())
        assert obs['ties'] == len(ties)
        hidden = log_scores(f.projection(CT, HIDDEN), HIDDEN)
        projection = ''.join(key_letter(f, int(ties[0]), CODE, i) for i in range(N))
        top = {i+1: ''.join(sorted(set(key_letter(f, k, CODE, i) for k in ties))) for i in TARGET}
        real[name] = dict(**test(scores[name]['score']), ties=len(ties),
                          winners=ties.tolist(), predicted=top, projection=projection,
                          best73=float(hidden.max()), example=f.sample(int(ties[0])))
        for i in (1, SHUFFLES, len(tests)-1):
            ct = ''.join(AZ[v] for v in tests[i])
            assert np.isclose(log_scores(f.projection(ct, SCORE), SCORE).max(), scores[name][i]['score'])
    rows, summary = [], {}
    for idx, (origin, passage, key, pt) in enumerate(planted, SHUFFLES+1):
        true_labels = np.array([[KNOWN.index(pt[i]) if pt[i] in KNOWN else len(KNOWN)
                                 for i in SCORE]])
        truth = float(log_scores(true_labels, SCORE)[0])
        win = scores[origin][idx]
        assert win['score'] >= truth-1e-9
        assert np.isclose(win['score'], truth) or win['index'] != key
        predictions = ''.join(key_letter(families[origin], win['index'], tests[idx], i) for i in TARGET)
        hit = sum(x == pt[i] for x, i in zip(predictions, TARGET))
        family_hit = ((scores['nine']['score'][idx] > scores['sixteen']['score'][idx])
                      if origin != 'sixteen' else
                      (scores['sixteen']['score'][idx] > scores['nine']['score'][idx]))
        ge = int(np.count_nonzero(highest[null] >= highest[idx]))
        rows.append(dict(origin=origin, excerpt=passage, true_score=truth,
                         scores={n: float(s['score'][idx]) for n, s in scores.items()},
                         family_hit=bool(family_hit), family_significant=ge < 10,
                         unique_key=bool(win['index'] == key and win['ties'] == 1),
                         correct=hit, predicted=predictions,
                         called=len(TARGET)-predictions.count('?')))
    for name in families:
        group = [r for r in rows if r['origin'] == name]
        summary[name] = {k: sum(r[k] for r in group)
                         for k in ('unique_key', 'family_hit', 'family_significant', 'called', 'correct')}
    truth = [r['true_score'] for r in rows[:48]]
    return dict(seed=SEED, shuffled=SHUFFLES, scored=[i+1 for i in SCORE],
                masked=[i+1 for i in TARGET], real=real, combined=test(highest),
                true_english=dict(min=min(truth), median=float(np.median(truth)), max=max(truth),
                                  at_or_below=int(sum(x <= highest[0] for x in truth))),
                summary=summary, positives=rows,
                null={n: s['score'][null].tolist() for n, s in scores.items()})


def main():
    families = banks()
    tests, planted = controls(families)
    results = summarize(families, compiled_score(families, tests), tests, planted)
    (HERE/'english.json').write_text(json.dumps(results, indent=2)+'\n', encoding='utf-8')
    print(results['combined'], results['true_english'], results['summary'])
    for name, r in results['real'].items():
        print(name, r['best'], r['p'], r['best73'], r['predicted'])


if __name__ == '__main__':
    main()
