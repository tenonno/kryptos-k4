"""3通りの暗号化で全97字が一致する例を作り、ラテン方格の制限とも照合する。"""

from itertools import combinations
import json
import random

from experiments.position44_digraph.run import LAYOUTS, WORDS, repeated
from experiments.position44_digraph.compare import check_saved
from k4.sculpture_layout import build_sculpture_layout_payload
from .run import AZ, CT, HERE, MARK, N, PUBLIC, SEED, T, anchors, phases
from .verify import fill_rows, verify


BLOCKS = LAYOUTS['first']
CELLS = [c for r in build_sculpture_layout_payload()['rows'] for c in r['cells']
         if c['k4_index'] is not None]
assert ''.join(c['char'] for c in CELLS) == CT
PANEL = [(c['col']-1) % 7 for c in CELLS]
RESET = phases(CT, MARK)


def equal_groups():
    ids = list(range(N))

    def merge(a, b):
        u, v = ids[a], ids[b]
        ids[:] = [u if k == v else k for k in ids]

    for i, j in combinations(range(N), 2):
        if CT[i] == CT[j] and (RESET[i] == RESET[j] or PANEL[i] == PANEL[j]):
            merge(i, j)
    for starts in repeated(CT, BLOCKS).values():
        for a, b in combinations(starts, 2):
            for d in (-1, 0):
                merge(a+d, b+d)
    return ids


def joint():
    ids = equal_groups()
    fixed = {}
    for i, ch in PUBLIC.items():
        old = fixed.setdefault(ids[i], ch)
        assert old == ch
    forced = {i+1: fixed[ids[i]] for i in range(N) if i not in PUBLIC and ids[i] in fixed}
    neighbors = {k: set() for k in ids}
    for i, j in combinations(range(N), 2):
        if CT[i] != CT[j] and (RESET[i] == RESET[j] or PANEL[i] == PANEL[j]):
            assert ids[i] != ids[j]
            neighbors[ids[i]].add(ids[j])
            neighbors[ids[j]].add(ids[i])
    exclusive = {(x, CT[i]): RESET[i] for i, x in PUBLIC.items() if (x, CT[i]) in anchors(CT)}
    rng = random.Random(SEED)
    for trial in range(1, 1001):
        plain = fixed.copy()
        for u in sorted(neighbors, key=lambda k: -len(neighbors[k])):
            used = {plain[v] for v in neighbors[u] if v in plain}
            if u not in plain:
                plain[u] = rng.choice([x for x in AZ if x not in used])
            assert plain[u] not in used
        pt = ''.join(plain[k] for k in ids)
        if any(exclusive.get((pt[i], CT[i]), RESET[i]) != RESET[i] for i in range(N)):
            continue
        pairs = {(pt[i:j], CT[i:j]) for i, j in BLOCKS}
        enc = dict(pairs)
        if len(enc) != len(pairs) or len(set(enc.values())) != len(pairs):
            continue
        digraph = {}
        for n, words in WORDS.items():
            rest = iter([w for w in words if w not in enc.values()])
            digraph[n] = ''.join(enc[w] if w in enc else next(rest) for w in words)

        def rows(seq, reserved):
            maps = [{} for _ in range(max(seq)+1)]
            for i, j in enumerate(seq):
                maps[j][pt[i]] = CT[i]
            return fill_rows(maps, exclusive=reserved)

        return dict(direction='forward', trial=trial, forced=forced, columns=AZ,
                    trigger=MARK, first_row=1, cycle=None, rows=rows(RESET, exclusive),
                    panel_first_column_row=1, panel_rows=rows(PANEL, {}),
                    digraph_start=1, encrypt_in_lexical_order=digraph, plaintext=pt)
    raise RuntimeError('共通例を構成できなかった')


def check(sample):
    verify(sample, 'anchored')
    check_saved('first', sample)
    matrix, pt = sample['panel_rows'], sample['plaintext']
    assert all(sorted(row) == list(AZ) for row in matrix)
    out = []
    for row in build_sculpture_layout_payload()['rows']:
        for j, cell in enumerate(row['cells']):
            if cell['k4_index'] is not None:
                out.append(matrix[j % len(matrix)][AZ.index(pt[cell['k4_index']])])
    assert ''.join(out) == CT


def strict_conflicts(seq, targets):
    return [[i+1, j+1] for j in targets for i in PUBLIC
            if CT[i] == CT[j] and seq[i] != seq[j] and PUBLIC[i] == targets[j]]


def main():
    sample = joint()
    predicted = {i: sample['forced'][i+1] for i in range(T, T+3)}
    conflicts = dict(panel=strict_conflicts(PANEL, predicted), reset=strict_conflicts(RESET, predicted))
    strict = json.loads((HERE/'results.json').read_text('utf-8'))['real']['strict_unknown']
    assert all(predicted[j-1] not in strict[str(j)] for i, j in conflicts['reset'])
    periodic = json.loads((HERE.parent/'latin_periods/results.json').read_text('utf-8'))['real']
    comparison = {}
    for p, data in periodic.items():
        if data['fits']:
            domain = data['domains']
            clash = [int(i) for i, chars in strict.items() if set(chars).isdisjoint(domain[i])]
            comparison[p] = dict(pos42=domain[str(T+1)], disjoint_positions=clash)
    path = HERE/'comparison.json'
    result = dict(strict_conflicts=conflicts, h150=comparison, common=sample)
    path.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    saved = json.loads(path.read_text('utf-8'))['common']
    check(saved)
    print(conflicts, comparison, saved['trial'], saved['forced'], saved['plaintext'][T:T+3])


if __name__ == '__main__':
    main()
