"""先行3方式の予測を後から照合し、同一の97字を使える範囲を検査する。"""

from collections import defaultdict
from itertools import combinations, product
import json
from ortools.sat.python import cp_model

from experiments.position42_reset.compare import BLOCKS, PANEL, RESET, WORDS
from experiments.position42_reset.run import MARK, anchors
from experiments.position42_reset.verify import fill_rows, verify as check_reset
from experiments.position44_digraph.compare import check_saved as check_pairs
from .run import AZ, CT, HERE, M, N, PUBLIC, SEED, T, W, decrypt, shared
from .verify import audit, choices, possibilities


def joint(steps, prior, mode):
    """列送りともう一つの方式で41〜44字目を含む共通平文を構成する。"""
    base = [AZ[(AZ.index(y)-steps[i % W]*(i//W)) % M] for i, y in enumerate(CT)]
    model = cp_model.CpModel()
    text = [model.new_int_var(0, M-1, str(i)) for i in range(N)]
    for i, ch in (PUBLIC | prior).items():
        model.add(text[i] == AZ.index(ch))

    def inverse(columns, values):
        parts = defaultdict(dict)
        for j, y, v in zip(columns, values, text, strict=True):
            model.add(v == parts[j].setdefault(y, v))
        for part in parts.values():
            model.add_all_different(list(part.values()))

    cols = [i % W for i in range(N)]
    inverse(cols, base)
    if mode == 'reset':
        inverse(RESET, CT)
    pairs = {}
    for i, end in (BLOCKS if mode == 'digraph' else []):
        if end-i == 2:
            if CT[i:end] not in pairs:
                pairs[CT[i:end]] = model.new_int_var(0, M*M-1, f'pair{i}')
            model.add(M*text[i]+text[i+1] == pairs[CT[i:end]])
    if pairs:
        model.add_all_different(list(pairs.values()))
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 1
    solver.parameters.random_seed = SEED
    status = solver.solve(model)
    if status == cp_model.INFEASIBLE:
        return dict(status='infeasible')
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(status='undetermined')
    pt = ''.join(AZ[solver.value(v)] for v in text)

    def rows(stages, code, reserved=None):
        table = [{} for _ in range(max(stages)+1)]
        for i, j in enumerate(stages):
            table[j][pt[i]] = code[i]
        return fill_rows(table, exclusive=reserved)

    sample = decrypt(CT, AZ, steps, rows(cols, base))
    assert sample['plaintext'] == pt
    if mode == 'reset':
        exclusive = {(x, CT[i]): RESET[i] for i, x in PUBLIC.items() if (x, CT[i]) in anchors(CT)}
        reset = dict(plaintext=pt, columns=AZ, direction='forward', first_row=1,
                     cycle=None, trigger=MARK, rows=rows(RESET, CT, exclusive))
        return dict(status='feasible', progression=sample, reset=reset)
    enc = {pt[i:end]: CT[i:end] for i, end in BLOCKS}
    tables = {}
    for n, words in WORDS.items():
        rest = iter([y for y in words if y not in enc.values()])
        tables[n] = ''.join(enc[w] if w in enc else next(rest) for w in words)
    digraph = dict(plaintext=pt, direction='forward', digraph_start=1, columns=AZ,
                   encrypt_in_lexical_order=tables)
    return dict(status='feasible', progression=sample, digraph=digraph)


def triple_conflicts(state):
    """列送りで a=b、二字組で b=c、W再開で a≠c なら共通解なし。"""
    contradictions = []
    for (i, end), (k, stop) in combinations(BLOCKS, 2):
        if CT[i:end] != CT[k:stop]:
            continue
        for off in range(end-i):
            for b, c in [(i+off, k+off), (k+off, i+off)]:
                for a in range(b % W, N, W):
                    if RESET[a] != RESET[c] or CT[a] == CT[c]:
                        continue
                    if all((AZ.index(CT[a])-AZ.index(CT[b])-((a-b)//W)*d) % M == 0
                           for d in state[b % W]):
                        contradictions.append([a+1, b+1, c+1])
    return contradictions


def main():
    # 照合する3字は前回の共通例で強制された文字だけから取る。
    saved = json.loads((HERE.parent/'position42_reset/comparison.json').read_text('utf-8'))
    prior = {j: saved['common']['forced'][str(j+1)] for j in range(T+1, T+4)}
    state = choices(W, AZ, PUBLIC | prior)
    assert all(state)
    # 小さい送りから試す。上限を超えたときは全体を未判定と記録する。
    vectors = sorted(product(*[[d for d in group if abs(d) <= 3] for group in state]),
                     key=lambda ds: sum(map(abs, ds)))
    common = {}
    for mode in ('reset', 'digraph'):
        common[mode] = dict(status='undetermined')
        for trial, steps in enumerate(vectors[:100], 1):
            sample = joint(list(steps), prior, mode)
            if sample['status'] == 'feasible':
                common[mode] = dict(trial=trial, **sample)
                break
    additive = shared(CT, M//2, PUBLIC | prior)
    # 7列周期が要求する同一平文の位置対に、列送りの可能集合が重なるか。
    normal = choices(W, AZ, PUBLIC)
    allowed = [set(possibilities(W, AZ, normal, i)) for i in range(N)]
    conflicts = [[i+1, j+1] for i in range(N) for j in range(i+1, N)
                 if PANEL[i] == PANEL[j] and CT[i] == CT[j] and allowed[i].isdisjoint(allowed[j])]
    path = HERE/'comparison.json'
    out = dict(prior={i+1: x for i, x in prior.items()}, panel_conflicts=conflicts,
               triple_conflicts=triple_conflicts(normal),
               additive=additive, common=common)
    path.write_text(json.dumps(out, indent=2)+'\n', encoding='utf-8')
    out = json.loads(path.read_text('utf-8'))
    print(out['prior'], conflicts, out['triple_conflicts'], additive['status'])
    if out['additive']['status'] == 'feasible':
        audit(out['additive'])
    for mode, bank in out['common'].items():
        if bank['status'] != 'feasible':
            print(mode, bank['status'])
            continue
        pt = bank['progression']['plaintext']
        assert bank[mode]['plaintext'] == pt
        assert all(pt[i] == x for i, x in prior.items())
        audit(bank['progression'])
        if mode == 'reset':
            check_reset(bank['reset'], 'anchored')
        else:
            check_pairs('first', bank['digraph'])
        print(mode, pt[T-1:T+4], bank['progression']['steps'])


if __name__ == '__main__':
    main()
