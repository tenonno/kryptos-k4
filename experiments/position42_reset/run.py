"""K4の刻字によって再開する換字表列。判定と対照を同じ手順で処理する。"""

from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import random

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np

from k4.data import CRIBS, CRIB_CHARS as PUBLIC, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
N, T, MARK, SEED = len(CT), 42-1, 'W', 15342
TRAIN, HOLD = [{s+j: x for j, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
MODES = ('independent', 'anchored', 'latin', 'cycle')


def phases(ct, mark):
    """段階を0から数える。合図の文字にも直前から続く表を使う。"""
    result = []
    stage = 0
    for y in ct:
        result.append(stage)
        stage = 0 if y == mark else stage + 1
    return result


def profiles_match(ct, mark):
    chunks = ct.split(mark)
    a, b = (''.join(chunks[j::2]) for j in (0, 1))
    return bool(a) and sorted(Counter(a).values()) == sorted(Counter(b).values())


def anchors(ct):
    """複数の公開位置で観察された完全に同じ対応。"""
    count = Counter((x, ct[i]) for i, x in PUBLIC.items())
    return {pair for pair, n in count.items() if n > 1}


def constraints(ct, stages, known, unique):
    """表内の単射と、指定された対応の段階の一意性を検査する。"""
    forward, inverse, owner = {}, {}, {}
    for i, x in known.items():
        j, y = stages[i], ct[i]
        if forward.setdefault((j, x), y) != y or inverse.setdefault((j, y), x) != x:
            return None
        if unique is None or (x, y) in unique:
            if owner.setdefault((x, y), j) != j:
                return None
    return forward, inverse, owner


def options(state, j, y):
    f, inv, owner = state
    if (j, y) in inv:
        return inv[j, y]
    return ''.join(x for x in AZ if (j, x) not in f and (x, y) not in owner)


def direct(ct, stages, known):
    state = constraints(ct, stages, known, set())
    if state is None:
        return {}
    return {i+1: state[1][stages[i], y] for i, y in enumerate(ct)
            if i not in known and (stages[i], y) in state[1]}


def search(ct):
    domains = {mode: {} for mode in MODES}
    repeated = anchors(ct)
    for mark in AZ:
        seq = phases(ct, mark)
        for mode, unique in (('independent', set()), ('anchored', repeated), ('latin', None)):
            if mode == 'latin' and max(seq) >= len(AZ):
                continue
            state = constraints(ct, seq, PUBLIC, unique)
            if state is not None:
                domains[mode][mark] = options(state, seq[T], ct[T])
        for p in range(1, len(AZ)+1):
            stages = [n % p for n in seq]
            state = constraints(ct, stages, PUBLIC, None)
            if state is not None:
                domains['cycle'][f'{mark}/{p}'] = options(state, stages[T], ct[T])
    return domains


def unknown_stat(ct, seq, rng):
    keep = [i for i in range(N) if i not in PUBLIC and i not in range(T, T+3)
            and ct[i] != MARK]
    pairs = [(i, j) for i, j in combinations(range(len(keep)), 2)
             if seq[keep[i]] == seq[keep[j]]]
    if not pairs:
        return dict(n=len(keep), pairs=0, hits=0, median=0, ge=9999, p=1.)
    a, b = np.array(pairs).T
    x = np.array([AZ.index(ct[i]) for i in keep], dtype=np.uint8)
    trials = np.tile(x, (10000, 1))
    trials[1:] = rng.permuted(trials[1:], axis=1)
    counts = (trials[:, a] == trials[:, b]).sum(axis=1)
    ge = int((counts[1:] >= counts[0]).sum())
    return dict(n=len(keep), pairs=len(pairs), hits=int(counts[0]),
                median=float(np.median(counts[1:])), ge=ge, p=(ge+1)/10000)


def evaluate(ct, rng, truth=None, detail=False):
    seq = phases(ct, MARK)
    early = direct(ct, seq, TRAIN)
    held = {i: x for i, x in early.items() if i-1 in HOLD}
    hits = sum(HOLD[i-1] == x for i, x in held.items())
    full = direct(ct, seq, PUBLIC)
    domains = search(ct)
    counts = {mode: len(group) for mode, group in domains.items()}
    union = {mode: ''.join(sorted(set(''.join(group.values()))))
             for mode, group in domains.items()}
    if truth:
        assert all(truth[i-1] == x for i, x in (early | full).items())
        for mode, group in domains.items():
            assert truth[T] in group[MARK if mode != 'cycle' else f'{MARK}/26']
    profile = ''.join(z for z in AZ if profiles_match(ct, z))
    rec = dict(profile=profile, prediction=early.get(T+1), held=len(held), hits=hits,
               fits={m: MARK in domains[m] for m in MODES[:-1]}, counts=counts, union=union,
               unknown=unknown_stat(ct, seq, rng))
    if truth:
        rec['correct'] = rec['prediction'] == truth[T]
    if detail:
        assert all(v for group in domains.values() for v in group.values())
        strict = constraints(ct, seq, PUBLIC, None)
        rec.update(domains=domains, train_forced=early, held_predictions=held,
                   all_forced=full, stages=[v+1 for v in seq],
                   markers=[i+1 for i, ch in enumerate(ct) if ch == MARK],
                   strict_unknown={i+1: options(strict, seq[i], y)
                                   for i, y in enumerate(ct) if i not in PUBLIC})
    return rec


def synthetic(pt, rng):
    """最長区間が26以内の例だけ採用する。生成した鍵を予測器には渡さない。"""
    for attempt in range(1, 10001):
        a, b = [rng.sample(AZ, len(AZ)) for _ in range(2)]
        shifts = rng.sample(range(len(AZ)), len(AZ))
        out, j = [], 0
        for x in pt:
            if j == len(AZ):
                break
            y = b[(a.index(x)+shifts[j]) % len(AZ)]
            out.append(y)
            j = 0 if y == MARK else j+1
        else:
            return ''.join(out), attempt
    raise RuntimeError('区間長の条件を満たす合成暗号が得られない')


def summarize(group):
    return dict(samples=len(group), predicted=sum(r['prediction'] is not None for r in group),
                held=sum(r['held'] for r in group), hits=sum(r['hits'] for r in group),
                profile_any=sum(bool(r['profile']) for r in group),
                profile_w=sum(MARK in r['profile'] for r in group),
                significant=sum(r['unknown']['p'] <= .01 for r in group),
                fixed_w={m: sum(r['fits'][m] for r in group) for m in MODES[:-1]},
                any_mark={m: sum(bool(r['counts'][m]) for r in group) for m in MODES},
                single_mark={m: sum(r['counts'][m] == 1 for r in group) for m in MODES[:-1]},
                unique_target={m: sum(len(r['union'][m]) == 1 for r in group) for m in MODES})


def main():
    rng, perm = random.Random(SEED), np.random.default_rng(SEED)
    real = evaluate(CT, perm, detail=True)
    print({k: v for k, v in real.items() if k not in ('strict_unknown', 'stages')}, flush=True)
    text = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    positive, negative = [], []
    for start in rng.sample(range(len(text)-N+1), 128):
        pt = ''.join(PUBLIC.get(i, x) for i, x in enumerate(text[start:start+N]))
        cipher, attempts = synthetic(pt, rng)
        positive.append(dict(start=start+1, attempts=attempts, **evaluate(cipher, perm, pt)))
        negative.append(evaluate(''.join(rng.sample(CT, N)), perm))
    summary = dict(positive=summarize(positive), negative=summarize(negative))
    print(summary)
    out = dict(seed=SEED, real=real, summary=summary, positive=positive, negative=negative)
    (HERE/'results.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
