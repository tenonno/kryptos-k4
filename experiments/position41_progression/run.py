"""EAST の反復幅で列を作り、列ごとに一定量ずつ刻字を進める。"""

from collections import Counter
from functools import lru_cache, reduce
from itertools import combinations
from math import prod
from operator import and_
from pathlib import Path
import json
import os
import random

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
from ortools.sat.python import cp_model

from k4.data import (CRIBS, CRIB_CHARS as PUBLIC, K4_CIPHERTEXT as CT,
                     STD_ALPHABET as AZ, KRYPTOS_ALPHABET as KRY, check_cribs)

HERE = Path(__file__).resolve().parent
N, M, T, SEED = len(CT), len(AZ), 41-1, 15441
TRAIN, TEST = [{s+j: x for j, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
FRONT = ''.join(TRAIN.values())
W = min(d for d in range(1, len(FRONT)) if FRONT[d:] == FRONT[:-d])
KEEP = [i for i in range(N) if i not in PUBLIC and i not in range(T, T+4)]
ALL = (1 << M)-1


@lru_cache(None)
def shifts(gap, delta):
    """同じ平文字を置ける送り幅をビット集合で返す。"""
    return sum(1 << d for d in range(M) if (d*gap-delta) % M == 0)


def members(mask):
    return [d for d in range(M) if mask & (1 << d)]


def admissible(code, known, w):
    columns = [[] for _ in range(w)]
    masks = [ALL]*w
    for i, x in known.items():
        j = i % w
        for k, y in columns[j]:
            eq = shifts((i-k)//w, code[i]-code[k])
            masks[j] &= eq if x == y else ALL ^ eq
        columns[j].append((i, x))
    return columns, masks


def domain(code, w, state, i):
    columns, masks = state
    j = i % w
    unused, taken, allowed = masks[j], set(), set()
    for k, x in columns[j]:
        taken.add(x)
        same = shifts((i-k)//w, code[i]-code[k]) & masks[j]
        if same:
            allowed.add(x)
            unused &= ~same
    if unused:
        allowed.update(set(AZ)-taken)
    return ''.join(sorted(allowed))


def domains(code, known):
    state = admissible(code, known, W)
    return {i+1: domain(code, W, state, i) for i in range(N) if i not in known
            } if all(state[1]) else {}


def all_widths(ct):
    out = {}
    for name, alphabet in [('standard', AZ), ('kryptos', KRY)]:
        code = [alphabet.index(y) for y in ct]
        out[name] = {}
        for w in range(1, M+1):
            state = admissible(code, PUBLIC, w)
            if all(state[1]):
                out[name][w] = domain(code, w, state, T)
    return out


def shared(ct, limit, known=PUBLIC):
    """各列の基本表を共通平文表の平行移動に限定。位置1で始まる行を0とする。"""
    model = cp_model.CpModel()
    x = {ch: model.new_int_var(0, M-1, ch) for ch in sorted(set(known.values()))}
    model.add_all_different(list(x.values()))
    model.add(x[min(x)] == 0)
    b = [model.new_int_var(0, M-1, f'b{j}') for j in range(W)]
    d = [model.new_int_var(-limit, min(limit, M//2-1), f'd{j}') for j in range(W)]
    for i, ch in known.items():
        row, j = divmod(i, W)
        wrap = model.new_int_var(-N, N, f'wrap{i}')
        model.add(x[ch]+b[j]+row*d[j] == AZ.index(ct[i])+M*wrap)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = SEED
    solver.parameters.max_time_in_seconds = 1
    status = solver.solve(model)
    if status == cp_model.INFEASIBLE:
        return dict(status='infeasible')
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(status='unknown')
    ranks = {ch: solver.value(v) for ch, v in x.items()}
    unused = iter(sorted(set(range(M))-set(ranks.values())))
    for ch in AZ:
        if ch not in ranks:
            ranks[ch] = next(unused)
    a = ''.join(sorted(AZ, key=ranks.get))
    starts, steps = [[solver.value(v) for v in group] for group in (b, d)]
    tables = [''.join(AZ[(ranks[ch]+v) % M] for ch in AZ) for v in starts]
    sample = decrypt(ct, AZ, steps, tables)
    assert all(sample['plaintext'][i] == x for i, x in known.items())
    return dict(status='feasible', input=a, starts=starts, **sample)


def decrypt(ct, alphabet, steps, tables):
    w = len(steps)
    pt = []
    for i, y in enumerate(ct):
        r, j = divmod(i, w)
        base = alphabet[(alphabet.index(y)-r*steps[j]) % M]
        pt.append(AZ[tables[j].index(base)])
    text = ''.join(pt)
    assert check_cribs(text) == (len(PUBLIC),)*2
    sample = dict(plaintext=text, columns=AZ, output=alphabet, tables=tables,
                  steps=steps, first_column=1, first_row_shift=0, direction='forward')
    assert encrypt(sample) == ct
    return sample


def encrypt(sample):
    """列を縦に処理し、毎回文字表そのものを回転して刻字を生成する。"""
    out = ['']*N
    a = sample['output']
    assert sorted(a) == list(AZ)
    for j, (row, d) in enumerate(zip(sample['tables'], sample['steps'], strict=True)):
        assert sorted(row) == list(AZ)
        rotate = str.maketrans(a, a[d:]+a[:d])
        for i in range(j, N, len(sample['steps'])):
            out[i] = row[sample['columns'].index(sample['plaintext'][i])]
            row = row.translate(rotate)
    return ''.join(out)


def statistic(code, rng):
    masks = admissible(code, TRAIN, W)[1]
    fixed = {j: members(mask)[0] for j, mask in enumerate(masks) if mask.bit_count() == 1}
    ix = [k for k, i in enumerate(KEEP) if i % W in fixed]
    places = [KEEP[k] for k in ix]
    pairs = [(a, b) for a, b in combinations(range(len(ix)), 2) if (places[a]-places[b]) % W == 0]
    left, right = np.array(pairs).T
    offset = np.array([i//W*fixed[i % W] for i in places], dtype=np.int16)
    xs = np.tile(np.array([code[i] for i in KEEP], dtype=np.int16), (10000, 1))
    xs[1:] = rng.permuted(xs[1:], axis=1)
    corrected = (xs[:, ix]-offset) % M
    counts = (corrected[:, left] == corrected[:, right]).sum(axis=1)
    ge = int((counts[1:] >= counts[0]).sum())
    return dict(positions=len(ix), pairs=len(pairs), hits=int(counts[0]),
                median=float(np.median(counts[1:])), ge=ge, p=(ge+1)/10000)


def evaluate(ct, rng, truth=None, detail=False):
    code = [AZ.index(y) for y in ct]
    early = domains(code, TRAIN)
    predictions = {i: x for i, x in early.items() if len(x) == 1}
    held = {i: x for i, x in predictions.items() if i-1 in TEST}
    full = domains(code, PUBLIC)
    widths = all_widths(ct)
    masks = admissible(code, PUBLIC, W)[1]
    shared_results = {limit: shared(ct, limit) for limit in (3, M//2)}
    forced = {i: x for i, x in full.items() if len(x) == 1}
    record = dict(first=predictions.get(T+1), held=len(held),
                  hits=sum(TEST[i-1] == x for i, x in held.items()),
                  fits=bool(full), forced=forced.get(T+1), same_step=bool(reduce(and_, masks)),
                  widths={k: len(v) for k, v in widths.items()},
                  shared={k: v['status'] for k, v in shared_results.items()},
                  test=statistic(code, rng))
    assert widths['standard'].get(W) == full.get(T+1)
    if truth is not None:
        assert full and all(truth[i-1] in v for i, v in (*early.items(), *full.items()))
        record['correct'] = record['first'] == truth[T]
    if detail:
        record.update(early_predictions=predictions, held_predictions=held,
                      all_forced=forced, all_domains=full, by_width=widths,
                      steps=[members(m) for m in masks], step_vectors=prod(m.bit_count() for m in masks),
                      shared_examples=shared_results)
    return record


def simulate(pt, common, rng):
    a = rng.sample(AZ, M)
    starts = rng.choices(range(M), k=W)
    if common:
        rows = [[(a.index(x)+b) % M for x in AZ] for b in starts]
    else:
        rows = [rng.sample(range(M), M) for _ in range(W)]
    steps = rng.choices(range(M), k=W)
    return ''.join(AZ[(rows[i % W][AZ.index(x)] + i//W*steps[i % W]) % M]
                   for i, x in enumerate(pt))


def summarize(group):
    return dict(samples=len(group), fits=sum(r['fits'] for r in group),
                first=sum(r['first'] is not None for r in group),
                hits=sum(r['hits'] for r in group), held=sum(r['held'] for r in group),
                forced=sum(r['forced'] is not None for r in group),
                significant=sum(r['test']['p'] <= .01 for r in group),
                shared={n: dict(Counter(r['shared'][n] for r in group)) for n in (3, M//2)})


def main():
    rng, perm = random.Random(SEED), np.random.default_rng(SEED)
    real = evaluate(CT, perm, detail=True)
    print({k: v for k, v in real.items() if k not in ('all_domains', 'shared_examples', 'steps')},
          flush=True)
    text = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    groups = {'independent': [], 'common': [], 'negative': []}
    for n, start in enumerate(rng.sample(range(len(text)-N+1), 128)):
        pt = ''.join(PUBLIC.get(i, x) for i, x in enumerate(text[start:start+N]))
        common = n % 2 == 1
        rec = evaluate(simulate(pt, common, rng), perm, pt)
        if common:
            assert rec['shared'][M//2] != 'infeasible'
        groups['common' if common else 'independent'].append(dict(start=start+1, **rec))
        groups['negative'].append(evaluate(''.join(rng.sample(CT, N)), perm))
    summary = {k: summarize(v) for k, v in groups.items()}
    print(summary)
    out = dict(seed=SEED, width=W, real=real, summary=summary, **groups)
    (HERE/'results.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
