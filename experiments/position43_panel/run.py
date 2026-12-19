"""銅板の列を使う任意の一対一換字。位置は出力時に1始まりにする。"""

from collections import Counter
from itertools import combinations
import json
import os
from pathlib import Path
import random

for name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
from ortools.sat.python import cp_model

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, check_cribs
from k4.sculpture_layout import build_sculpture_layout_payload

HERE = Path(__file__).resolve().parent
N, TARGET, WIDTH, SEED = len(CT), 43-1, 7, 15243
TRAIN, TEST = [{i+j: x for j, x in enumerate(word)} for i, word in sorted(CRIBS.items())]
CELLS = [cell for r in build_sculpture_layout_payload()['rows'] for cell in r['cells']
         if cell['k4_index'] is not None]
assert ''.join(c['char'] for c in CELLS) == CT
COL = [c['col']-1 for c in CELLS]
PHASE = [j % WIDTH for j in COL]
KEEP = [i for i in range(N) if i not in CRIB_CHARS and i not in (TARGET, TARGET+1)]
LEFT, RIGHT = np.array([(a, b) for a, b in combinations(range(len(KEEP)), 2)
                        if PHASE[KEEP[a]] == PHASE[KEEP[b]]]).T


def direct(ct, known, positions):
    """訓練位置だけで各表に対応を記入。未使用の平文字はすべて可能。"""
    inverse = [{} for _ in range(WIDTH)]
    for i, plain in known.items():
        table = inverse[PHASE[i]]
        if table.setdefault(ct[i], plain) != plain or len(set(table.values())) != len(table):
            return {}
    predictions = {}
    for i in positions:
        table = inverse[PHASE[i]]
        predictions[i+1] = table.get(ct[i], ''.join(x for x in AZ if x not in table.values()))
    return predictions


def solve_rows(ct, width, mode, known):
    """distinctは各位相で別行、reuseは強制される同一行を併合、freeは列制約なし。"""
    group = list(range(width))
    owner = {}
    if mode != 'free':
        for i, pt in known.items():
            j = COL[i] % width
            k = owner.setdefault((pt, ct[i]), j)
            if group[j] != group[k]:
                if mode == 'distinct':
                    return None
                a, b = group[j], group[k]
                group = [b if r == a else r for r in group]
    rows = [{} for _ in range(width)]
    for i, pt in known.items():
        row = rows[group[COL[i] % width]]
        if row.setdefault(pt, ct[i]) != ct[i]:
            return None
    if any(len(set(r.values())) != len(r) for r in rows):
        return None
    return group, rows


def all_widths(ct):
    result = {}
    for mode in ('free', 'distinct', 'reuse'):
        domains = {}
        for w in range(1, len(AZ)+1):
            if solve_rows(ct, w, mode, CRIB_CHARS) is None:
                continue
            domains[w] = ''.join(x for x in AZ if solve_rows(
                ct, w, mode, CRIB_CHARS | {TARGET: x}) is not None)
            assert domains[w]
        result[mode] = domains
    return result


def save_example(ct, rows, key):
    """復号後、物理行を左端から辿って、別実装で97字すべてを暗号化する。"""
    pt = ''.join(AZ[rows[key[j % len(key)]].index(c)] for j, c in zip(COL, ct))
    assert check_cribs(pt) == (len(CRIB_CHARS),)*2
    maps = [dict(zip(AZ, row, strict=True)) for row in rows]
    assert all(sorted(row) == list(AZ) for row in rows)
    rebuilt = []
    for r in build_sculpture_layout_payload()['rows']:
        for j, cell in enumerate(r['cells']):
            if cell['k4_index'] is not None:
                rebuilt.append(maps[key[j % len(key)]][pt[cell['k4_index']]])
    assert ''.join(rebuilt) == ct
    return dict(plaintext=pt, columns=AZ, direction='forward', first_column_phase=1,
                key_rows=[v+1 for v in key], encryption_rows=rows)


def complete(ct, width, mode, target):
    key, rows = solve_rows(ct, width, mode, CRIB_CHARS | {TARGET: target})
    if mode == 'free':
        for row in rows:
            unused = iter([ch for ch in AZ if ch not in row.values()])
            for x in AZ:
                if x not in row:
                    row[x] = next(unused)
    else:
        rows.extend({} for _ in range(len(AZ)-width))
        # 既知のマスを予約し、各行を二部マッチングで完成させる。
        used = {x: {r[x] for r in rows if x in r} for x in AZ}
        for row in sorted(rows, key=len, reverse=True):
            owner = {}

            def fill(x, seen):
                for y in AZ:
                    if y in used[x] or y in row.values() or y in seen:
                        continue
                    seen.add(y)
                    if y not in owner or fill(owner[y], seen):
                        owner[y] = x
                        return True
                return False

            for x in AZ:
                if x not in row and not fill(x, set()):
                    raise ValueError('表の補完失敗')
            for y, x in owner.items():
                used[x].add(y)
                row[x] = y
    out = [''.join(r[x] for x in AZ) for r in rows]
    if mode != 'free':
        assert all(sorted(col) == list(AZ) for col in zip(*out))
    example = save_example(ct, out, key)
    assert example['plaintext'][TARGET] == target
    return example


def additive(ct):
    """平文表・刻字表を独立に選べる加算型。両表の平行移動を除いて1解を求める。"""
    model = cp_model.CpModel()
    def ranks(label, symbols):
        m = {s: model.new_int_var(0, 25, label+s) for s in sorted(set(symbols))}
        model.add_all_different(list(m.values()))
        return m
    p = ranks('P', CRIB_CHARS.values())
    c = ranks('C', (ct[i] for i in CRIB_CHARS))
    phases = [str(n) for n in range(WIDTH)]
    k = ranks('K', phases)
    model.add(p[min(p)] == 0)
    model.add(k['0'] == 0)
    for i, x in CRIB_CHARS.items():
        model.add(p[x] + k[str(PHASE[i])] == c[ct[i]] + 26*model.new_bool_var(f'wrap{i}'))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 2
    solver.parameters.random_seed = SEED
    status = solver.solve(model)
    if status == cp_model.INFEASIBLE:
        return dict(status='infeasible')
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(status='unknown')

    def alphabet(values):
        ranks_by_char = {s: solver.value(var) for s, var in values.items()}
        unused = iter(sorted(set(range(26)) - set(ranks_by_char.values())))
        for ch in AZ:
            if ch not in ranks_by_char:
                ranks_by_char[ch] = next(unused)
        return ''.join(sorted(AZ, key=ranks_by_char.get))
    a, b = alphabet(p), alphabet(c)
    offsets = [solver.value(k[j]) for j in phases]
    rows = [''.join(b[(a.index(x)+d) % 26] for x in AZ) for d in offsets]
    example = save_example(ct, rows, list(range(WIDTH)))
    return dict(status='feasible', input=a, output=b, offsets=offsets, **example)


def test_unknown(ct, rng):
    x = np.array([AZ.index(ct[i]) for i in KEEP], dtype=np.uint8)
    tests = np.tile(x, (10000, 1))
    tests[1:] = rng.permuted(tests[1:], axis=1)
    hits = (tests[:, LEFT] == tests[:, RIGHT]).sum(axis=1)
    counts = Counter((PHASE[i], ct[i]) for i in KEEP)
    assert hits[0] == sum(n*(n-1)//2 for n in counts.values())
    return dict(pairs=len(LEFT), hits=int(hits[0]), shuffled_median=float(np.median(hits[1:])),
                equal_or_higher=int((hits[1:] >= hits[0]).sum()), p=float(np.mean(hits >= hits[0])))


def evaluate(ct, rng, truth=None, detail=False):
    train_widths = [w for w in range(1, len(AZ)+1)
                    if solve_rows(ct, w, 'distinct', TRAIN) is not None]
    early = direct(ct, TRAIN, [i for i in range(N) if i not in TRAIN])
    forced = {i: x for i, x in early.items() if len(x) == 1}
    held = {i: x for i, x in forced.items() if i-1 in TEST}
    full = direct(ct, CRIB_CHARS, [i for i in range(N) if i not in CRIB_CHARS])
    domains = all_widths(ct)
    narrow = additive(ct)
    assert domains['free'].get(WIDTH, '') == full.get(TARGET+1, '')
    if truth is not None:
        assert full and all(truth[i-1] in v for i, v in (early | full).items())
        assert all(truth[TARGET] in d[WIDTH] for d in domains.values())
        assert narrow['status'] != 'infeasible'
    score = test_unknown(ct, rng)
    record = dict(prediction=early.get(TARGET+1, ''), train_distinct_widths=train_widths,
                  held=len(held),
                  hits=sum(TEST[i-1] == x for i, x in held.items()),
                  compatible=bool(full), widths={m: list(d) for m, d in domains.items()},
                  additive_status=narrow['status'], unknown=score)
    if detail:
        # 34字目を既知集合から外し、34・44字目の刻字を読ませない。
        reduced = {i: ch for i, ch in TRAIN.items() if i != max(TRAIN)}
        masked = ''.join('?' if i in (max(TRAIN), TARGET+1) else ch for i, ch in enumerate(ct))
        no_neighbors = direct(masked, reduced, [TARGET])
        assert no_neighbors == {TARGET+1: early[TARGET+1]}
        examples = {}
        for mode, d in domains.items():
            examples[mode] = {}
            for w, chars in d.items():
                for ch in chars:
                    if ch not in examples[mode]:
                        examples[mode][ch] = complete(ct, w, mode, ch)
        record.update(train_forced=forced, held_predictions=held, masked=no_neighbors,
                      all_forced={i: v for i, v in full.items() if len(v) == 1},
                      domains=domains, examples=examples, additive=narrow)
    return record


def main():
    rng = random.Random(SEED)
    perm = np.random.default_rng(SEED)
    real = evaluate(CT, perm, detail=True)
    print({k: v for k, v in real.items() if k not in ('examples', 'additive')}, flush=True)
    src = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    positive, negative = [], []
    for start in rng.sample(range(len(src)-N+1), 64):
        pt = ''.join(CRIB_CHARS.get(i, src[start+i]) for i in range(N))
        a, b = [''.join(rng.sample(AZ, 26)) for _ in range(2)]
        shifts = rng.sample(range(26), WIDTH)
        cipher = ''.join(b[(a.index(x)+shifts[PHASE[i]]) % 26] for i, x in enumerate(pt))
        record = evaluate(cipher, perm, pt)
        positive.append(dict(start=start+1, correct=record['prediction'] == pt[TARGET], **record))
        negative.append(evaluate(''.join(rng.sample(CT, N)), perm))
    for group in (positive, negative):
        print(Counter(r['additive_status'] for r in group),
              sum(r['unknown']['p'] <= .01 for r in group), sum(r['compatible'] for r in group))
    out = dict(seed=SEED, positions=[i+1 for i in KEEP], real=real, positive=positive, negative=negative)
    (HERE/'results.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
