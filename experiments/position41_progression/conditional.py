"""前半の公開13位置の刻字を固定した補足対照。"""

from collections import Counter
import json
import random

from .run import AZ, CT, HERE, M, N, PUBLIC, SEED, T, TRAIN, W, domains, shared


def planted(pt, rng):
    rank = dict(zip(AZ, rng.sample(range(M), M)))
    offsets, steps = [], []
    for j in range(W):
        points = [i for i in TRAIN if i % W == j]
        choices = []
        for d in range(-3, 4):
            shift = {(AZ.index(CT[i])-rank[pt[i]]-d*(i//W)) % M for i in points}
            if len(shift) == 1:
                choices.append((shift.pop(), d))
        b, d = rng.choice(choices)
        offsets.append(b)
        steps.append(d)
    return ''.join(AZ[(rank[x]+offsets[i % W]+steps[i % W]*(i//W)) % M]
                   for i, x in enumerate(pt))


def evaluate(ct, truth=None):
    assert all(ct[i] == CT[i] for i in TRAIN)
    domain = domains([AZ.index(x) for x in ct], TRAIN)[T+1]
    state = shared(ct, 3)['status']
    if truth:
        assert truth[T] in domain and state != 'infeasible'
    return dict(target_cipher=ct[T], prediction=domain if len(domain) == 1 else None, status=state)


def main():
    seed = SEED+1
    rng = random.Random(seed)
    text = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    movable = [ch for i, ch in enumerate(CT) if i not in TRAIN]
    groups = dict(positive=[], negative=[])
    for start in rng.sample(range(len(text)-N+1), 128):
        pt = ''.join(PUBLIC.get(i, x) for i, x in enumerate(text[start:start+N]))
        groups['positive'].append(dict(start=start+1, **evaluate(planted(pt, rng), pt)))
        pool = iter(rng.sample(movable, len(movable)))
        shuffled = ''.join(c if i in TRAIN else next(pool) for i, c in enumerate(CT))
        assert Counter(shuffled) == Counter(CT)
        groups['negative'].append(evaluate(shuffled))
    letter = TRAIN[T-W]
    summary = {}
    for name, group in groups.items():
        summary[name] = dict(status=dict(Counter(row['status'] for row in group)),
                             predicted=sum(row['prediction'] is not None for row in group),
                             predicted_a=sum(row['prediction'] == letter for row in group),
                             both=sum(row['prediction'] == letter and row['status'] == 'feasible'
                                      for row in group))
    out = dict(seed=seed, real=evaluate(CT), summary=summary, **groups)
    print(out['real'], summary)
    (HERE/'conditional.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
