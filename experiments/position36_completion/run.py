"""外側を使った補完と、全区間を見た場合の到達上限を計算する。"""

from collections import Counter
import json
from pathlib import Path

from experiments.position36_holdout.run import (
    CENTER, HERE as H160, MASKS, Plan, TRAIN, heldout_texts, reencrypt, samples, sixteen,
)
from experiments.position36_relax.run import HIDDEN
from .optimize import AZ, OTHER, SCALE, coefficients, np, score, solve, terms

HERE = Path(__file__).resolve().parent
OUTER = TRAIN['center']
SEED, TRIALS = 16136, 9999


def complete(sample, mask, table):
    out = solve(terms(sample['plaintext'], mask, table))
    alphabet = ''.join(OTHER[i] for i in out['key'])
    mapping = str.maketrans(OTHER, alphabet)
    filled = sample | {k: sample[k].translate(mapping) for k in ('plaintext', 'input')}
    numbers = np.array([AZ.index(c) for c in filled['plaintext']])
    assert score(numbers, mask, table)[0] == out['score']
    blank = ''.join(OTHER[i] for i in out['absent'])
    return filled, dict(value=out['score']/SCALE, ties=out['ties'], nodes=out['nodes'],
                        untrained=[i+1 for i in CENTER if sample['plaintext'][i] in blank])


def decrypt_center(sample, data):
    b, d = sample['starts'], sample['steps']
    t = np.array([AZ.index(x) for x in sample['input']])
    offsets = np.array([b[i % len(b)]+(i//len(d)*d[i % len(d)] if d else 0)
                        for i in range(data.shape[1])])
    return t[(data-offsets) % len(AZ)]


def main():
    table = coefficients()
    keys = json.loads((H160/'selected.json').read_text('utf-8'))['center']
    plan, p16 = Plan(), sixteen()
    data, truth = samples(plan, p16)
    texts = heldout_texts()
    reference = np.array([[AZ.index(x) for x in pt] for pt in texts.values()])
    baseline = {k: (score(reference, m, table)/SCALE).tolist()
                for k, m in [('center', CENTER), ('all', HIDDEN)]}
    min_center = min(baseline['center'])
    rng = np.random.default_rng(SEED)
    summary = {n: Counter() for n in ('small', 'nine', 'sixteen')}
    positives, null = [], []
    for n, (code, selected) in enumerate(zip(data, keys, strict=True)):
        idx = selected['index']
        f, j = (plan.expand([idx]), 0) if selected['family'] == 'nine' else (p16, idx)
        ct = ''.join(AZ[x] for x in code)
        original = f.sample(j, ct)
        trained, train_info = complete(original, OUTER, table)
        best, full_info = complete(original, HIDDEN, table)
        for item in (trained, best):
            reencrypt(item, ct)
        rows = np.tile(code, (TRIALS+1, 1))
        rows[1:, CENTER] = rng.permuted(rows[1:, CENTER], axis=1)
        assert np.all(np.sort(rows[:, CENTER], axis=1) == np.sort(code[CENTER]))
        pt = decrypt_center(trained, rows)
        assert ''.join(AZ[i] for i in pt[0]) == trained['plaintext']
        values = score(pt, CENTER, table)
        rank = int((values >= values[0]).sum())
        probability = rank/(TRIALS+1)
        observed = float(values[0]/SCALE)
        verdict = probability <= .01 and observed >= min_center
        target = ''.join('?' if i+1 in train_info['untrained'] else trained['plaintext'][i]
                         for i in MASKS['focus'])
        metrics = dict(outer=train_info, center=observed, median=float(np.median(values[1:])/SCALE),
                       rank=rank, p=probability, all=full_info, passed=verdict, forecast=target)
        if not n:
            real = dict(**metrics, trained=trained, upper=best)
            print(metrics, flush=True)
            for perm in rows[1:100]:
                cipher = ''.join(AZ[x] for x in perm)
                top, info = complete(f.sample(j, cipher), HIDDEN, table)
                reencrypt(top, cipher)
                null.append(info['value'])
            print('refitted', len(null), flush=True)
        else:
            gen = truth[n-1]
            answer = texts[gen['excerpt']]
            guessed = [i for i in CENTER if i+1 not in train_info['untrained']]
            hits = sum(trained['plaintext'][i] == answer[i] for i in guessed)
            summary[gen['source']].update(dict(passed=int(verdict), hits=hits,
                emitted=len(guessed), above_min=int(full_info['value'] >= min(baseline['all']))))
            positives.append(dict(**metrics, source=gen['source'], excerpt=gen['excerpt'], hits=hits))
    ge = sum(x >= real['all']['value'] for x in null)
    report = dict(seed=SEED, shuffles=TRIALS, real=real, reference=baseline, controls=positives,
                  summary=summary, refitted=null, ge=ge, p=(ge+1)/(len(null)+1))
    print(summary, ge, np.median(null))
    (HERE/'results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
