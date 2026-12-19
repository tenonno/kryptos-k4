"""共通の平文番号を使う9列の全鍵。偶奇の制約は暗号化後に検査する。"""

from collections import Counter
from itertools import product
import json
import os
from pathlib import Path
import random
import subprocess
import tempfile

from experiments.position36_progression_parity.families import (
    AZ, CODE, CT, Family, HERE as H155, HIDDEN, KNOWN, M, N, OTHER, PUBLIC, SCORE, TARGET, W,
    admissible, check_cribs, enumerate_keys, members, model, np, numbers, rank_equations)
from experiments.position36_progression_parity.english import heldout_texts, log_scores

HERE = Path(__file__).resolve().parent
SEED, SHUFFLES = 15936, 199


class Plan:
    """既知文字の10・2・1文字の各連結成分を順番に配置する。"""
    def __init__(self):
        opts = [members(m) for m in admissible(CODE, PUBLIC, W)[1]]
        steps = np.array(list(product(*opts)), dtype=np.int16)
        forest = rank_equations(steps)
        assert [len(k) for k in forest] == [10, 2, 1]
        self.letters = [x for comp in forest for x in comp]
        self.order = [self.letters.index(x) for x in KNOWN]
        assert np.all(list(forest[1].values())[1] == M//2)
        subset = np.stack(list(forest[0].values()), axis=1)
        valid = np.all(np.diff(np.sort(subset, axis=1), axis=1) != 0, axis=1)
        self.steps, self.ranks = steps[valid], subset[valid]
        # 第2成分に必要な、13差がある2個の空席を列挙する。
        free = np.ones((len(self.steps), M), dtype=bool)
        free[np.arange(len(self.steps))[:, None], self.ranks] = False
        ids, a = np.where(free & np.roll(free, M//2, axis=1))
        narrow = np.minimum(self.steps, M-self.steps).max(axis=1) <= 3
        self.narrow = int(narrow[ids].sum())*(M-12)
        self.total = len(ids)*(M-12)
        order = np.argsort(~narrow[ids], kind='stable')
        self.ids, self.a = ids[order], a[order]
        self.vectors = dict(nine=len(set(ids)), small=len(set(ids[narrow[ids]])))
        self.reps = [next(i for i in PUBLIC if i % W == j) for j in range(W)]

    def expand(self, indexes):
        """同一の12文字の番号に対し、最後の文字は残り14番号を自由に取れる。"""
        i, o = np.divmod(np.asarray(indexes), M-12)
        ids, a = self.ids[i], self.a[i]
        rank = np.empty((len(ids), len(KNOWN)), dtype=np.int16)
        rank[:, :10] = self.ranks[ids]
        rank[:, 10] = a
        rank[:, 11] = (a+M//2) % M
        free = np.ones((len(ids), M), dtype=bool)
        free[np.arange(len(ids))[:, None], rank[:, :12]] = False
        spare = np.where(free)[1].reshape(-1, M-12)
        rank[:, 12] = spare[np.arange(len(ids)), o]
        rank = rank[:, self.order]
        inv = np.full((len(ids), M), len(KNOWN), dtype=np.uint8)
        inv[np.arange(len(ids))[:, None], rank] = np.arange(len(KNOWN))
        steps = self.steps[ids]
        starts = np.column_stack([(CODE[k]-rank[:, KNOWN.index(PUBLIC[k])]-k//W*steps[:, j]) % M
                                  for j, k in enumerate(self.reps)])
        return Family('nine', starts, steps, inv)


def sixteen():
    key, inv = enumerate_keys(CODE)[0]
    return Family('sixteen', key, np.empty((len(key), 0), dtype=np.int16), inv.astype(np.uint8))


def parity(shifts):
    """実物の逆引き番号が二群にまたがらず、各群が13文字以内なら補完できる。"""
    masks = np.zeros((2, len(shifts)), dtype=np.uint32)
    for i, y in enumerate(CODE):
        rank = (int(y)+M-shifts[:, i]) % M
        masks[(i+y) % 2] |= np.left_shift(np.uint32(1), rank, dtype=np.uint32)
    return ((masks[0] & masks[1]) == 0) & (np.bitwise_count(masks).max(axis=0) <= M//2)


class Counts:
    def __init__(self):
        self.keys = self.observed = self.structural = 0
        self.total = np.zeros((N, len(KNOWN)+1), dtype=np.int64)
        self.partial = np.zeros_like(self.total)
        self.extra_case = None

    def add(self, bank, shifts, observable):
        self.keys += len(bank)
        self.observed += int(observable.sum())
        structural = np.all((shifts % 2) == (np.arange(N) % 2), axis=1)
        assert np.all(~structural | observable)
        self.structural += int(structural.sum())
        extra = np.where(observable & ~structural)[0]
        if len(extra) and self.extra_case is None:
            self.extra_case = bank.sample(int(extra[0]))
        indexes = np.arange(len(bank))
        for i, y in enumerate(CODE):
            cell = bank.inv[indexes, (int(y)+M-shifts[:, i]) % M]
            if i in PUBLIC:
                assert np.all(cell == KNOWN.index(PUBLIC[i]))
            else:
                self.total[i] += np.bincount(cell, minlength=len(KNOWN)+1)
                self.partial[i] += np.bincount(cell[observable], minlength=len(KNOWN)+1)

    def report(self):
        def domains(count):
            out = {}
            for i in HIDDEN:
                letters = ''.join(x for j, x in enumerate(KNOWN) if count[i, j])
                out[i+1] = ''.join(sorted(letters+(OTHER if count[i, -1] else '')))
            return out
        all_chars = domains(self.total)
        observed = domains(self.partial)
        assert all(sum(self.total[i]) == self.keys for i in HIDDEN)
        assert all(sum(self.partial[i]) == self.observed for i in HIDDEN)
        return dict(keys=self.keys, observed=self.observed, structural=self.structural,
                    forced={i: x for i, x in all_chars.items() if len(x) == 1},
                    domains=all_chars, empirical_domains=observed, extra_case=self.extra_case)


def tests(plan, p16):
    rng = random.Random(SEED)
    samples = np.tile(CODE, (SHUFFLES+1, 1)).astype(np.uint8)
    samples[1:, SCORE] = np.random.default_rng(SEED).permuted(samples[1:, SCORE], axis=1)
    assert np.all(np.sort(samples, axis=1) == np.sort(CODE))
    assert np.all(samples[:, TARGET] == CODE[TARGET])
    truth, positives = [], []
    for name, size in [('small', plan.narrow), ('nine', plan.total), ('sixteen', len(p16))]:
        for passage, text in heldout_texts().items():
            idx = rng.randrange(size)
            bank = p16 if name == 'sixteen' else plan.expand([idx])
            n = idx if name == 'sixteen' else 0
            other = iter(rng.sample(OTHER, len(OTHER)))
            alphabet = ''.join(KNOWN[k] if k < len(KNOWN) else next(other) for k in bank.inv[n])
            b, d = bank.key[n].tolist(), bank.steps[n].tolist()
            code = [(alphabet.index(x)+b[i % len(b)]+(i//W*d[i % W] if d else 0)) % M
                    for i, x in enumerate(text)]
            assert all(code[i] == CODE[i] for i in PUBLIC)
            positives.append(code)
            projection = np.array([[KNOWN.index(text[i]) if text[i] in KNOWN else len(KNOWN)
                                    for i in SCORE]])
            truth.append(dict(source=name, excerpt=passage, key=idx,
                              value=float(log_scores(projection, SCORE)[0])))
    return np.vstack((samples, np.array(positives, dtype=np.uint8))), truth


class Scores:
    def __init__(self, n):
        self.top = np.full(n, -np.inf)
        self.which = np.full(n, -1, dtype=int)
        self.ties = np.zeros(n, dtype=int)

    def add(self, result, start):
        better = result['score'] > self.top
        equal = result['score'] == self.top
        self.top[better] = result['score'][better]
        self.which[better] = result['index'][better]+start
        self.ties[better] = result['ties'][better]
        self.ties[equal] += result['ties'][equal]


def process(tmp, tests, plan, p16):
    exe = tmp/('score.exe' if os.name == 'nt' else 'score')
    subprocess.run(['rustc', '--edition=2021', '-O', str(H155/'score.rs'), '-o', str(exe)], check=True)
    init, step = model()
    np.vstack((step, init)).astype('<f8').tofile(tmp/'weights.bin')
    np.asarray(SCORE, dtype='u1').tofile(tmp/'positions.bin')
    tests.tofile(tmp/'tests.bin')
    scores = {k: Scores(len(tests)) for k in ('small', 'nine', 'sixteen')}
    counts = {k: Counts() for k in scores}

    def batch(names, bank, start):
        k = bank.shifts()
        empirical = parity(k)
        np.column_stack([bank.inv, k]).astype('u1').tofile(tmp/'keys.bin')
        subprocess.run([str(exe), str(tmp), '0'], check=True)
        records = np.fromfile(tmp/'scores.bin', dtype=[('score', '<f8'), ('index', '<u4'),
                                                    ('ties', '<u4')])
        assert len(records) == len(tests)
        for name in names:
            scores[name].add(records, start)
            counts[name].add(bank, k, empirical)

    batch(['sixteen'], p16, 0)
    batch(['small', 'nine'], plan.expand(np.arange(plan.narrow)), 0)
    chunk = 110000
    for i, start in enumerate(range(plan.narrow, plan.total, chunk)):
        stop = min(start+chunk, plan.total)
        batch(['nine'], plan.expand(np.arange(start, stop)), start)
        if i % 8 == 0 or stop == plan.total:
            print('enumerated', stop, '/', plan.total, flush=True)
    return counts, scores


def summary(top):
    null = top[1:SHUFFLES+1]
    ge = int(np.count_nonzero(null >= top[0]))
    return dict(value=float(top[0]), median=float(np.median(null)), ge=ge,
                p=(ge+1)/(SHUFFLES+1), threshold=float(np.sort(null)[-2]))


def main():
    plan, p16 = Plan(), sixteen()
    data, truth = tests(plan, p16)
    print('all', plan.total, 'small', plan.narrow, '16', len(p16), 'tests', len(data), flush=True)
    with tempfile.TemporaryDirectory(prefix='k4_h159_') as tmp:
        counts, scores = process(Path(tmp), data, plan, p16)
    certified = json.loads((H155/'results.json').read_text('utf-8'))['families']
    real = {}
    for name, count in counts.items():
        record = count.report()
        assert record['structural'] == certified[name]['normalized_keys']
        top = scores[name]
        idx = int(top.which[0])
        bank, loc = (p16, idx) if name == 'sixteen' else (plan.expand([idx]), 0)
        example = bank.sample(loc)
        test = log_scores(bank.projection(CT, SCORE), SCORE)[loc]
        assert np.isclose(test, top.top[0])
        record.update(summary(top.top), index=idx, ties=int(top.ties[0]), sample=example)
        print(name, count.keys, count.observed, count.structural, record['forced'],
              record['domains'][44], record['value'], record['p'])
        real[name] = record
    maxscore = np.maximum(scores['nine'].top, scores['sixteen'].top)
    combined = summary(maxscore)
    stat = {name: Counter() for name in scores}
    for i, row in enumerate(truth, 1+SHUFFLES):
        name = row['source']
        best = scores[name]
        assert best.top[i]+1e-8 >= row['value']
        row.update(maxima={n: float(s.top[i]) for n, s in scores.items()},
                   key_hit=bool(best.which[i] == row['key'] and best.ties[i] == 1),
                   above=bool(maxscore[i] > combined['threshold']))
        family_hit = (scores['sixteen'].top[i] > scores['nine'].top[i] if name == 'sixteen'
                      else scores['sixteen'].top[i] < scores['nine'].top[i])
        stat[name].update(key=int(row['key_hit']), above=int(row['above']), family=int(family_hit))
    print(combined, stat)
    out = dict(seed=SEED, masks=[i+1 for i in TARGET], shift_vectors=plan.vectors,
               combined=combined, real=real, positives=truth, summary=stat,
               null={n: s.top[1:SHUFFLES+1].tolist() for n, s in scores.items()})
    (HERE/'results.json').write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
