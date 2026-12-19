"""H143の偶奇を実際に使う全セルへ課す。否定は必須条件、肯定は完全な鍵を使う。"""

from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
import json
import random

from k4.data import CRIB_CHARS as PUBLIC, CRIBS, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ
from k4.sculpture_layout import build_sculpture_layout_payload

HERE, SEED, N, LIMIT = Path(__file__).parent, 15736, len(CT), 64
TRAIN, HELD = [{start+i: x for i, x in enumerate(word)} for start, word in sorted(CRIBS.items())]
CELLS = [c for r in build_sculpture_layout_payload()['rows'] for c in r['cells']
         if c['k4_index'] is not None]
assert ''.join(c['char'] for c in CELLS) == CT
PANEL = [(c['col']-1) % 7 for c in CELLS]
WORDS = {n: [''.join(w) for w in product(AZ, repeat=n)] for n in (1, 2)}
TARGETS = [36, *range(39, 47)]
LANST = dict(enumerate('LANST', 39))
PERIODS = (8, 13, 16)
BASE = [f'p{p}' for p in PERIODS]+['first', 'second', 'panel_pairs', 'panel7', 'W']
COMMON = [f'p{p}+first' for p in PERIODS]


def blocks(name):
    if name.endswith('first'):
        cut = [0, N]
    elif name == 'second':
        cut = [0, 1, N]
    elif name == 'panel_pairs':
        cut = [0]+[i for i in range(1, N) if CELLS[i]['col'] == 1]+[N]
    else:
        return []
    return [(i, min(i+2, b)) for a, b in zip(cut, cut[1:]) for i in range(a, b, 2)]


def setup(ct, name):
    p = int(name.partition('+')[0][1:]) if name.startswith('p') and name[1].isdigit() else 0
    if p:
        slots = [i % p for i in range(N)]
    elif name == 'panel7':
        slots = PANEL
    elif name == 'W':
        slots = [i-1-ct.rfind('W', 0, i) for i in range(N)]
    else:
        slots = []
    groups = defaultdict(list)
    for a, b in blocks(name):
        groups[ct[a:b]].append(a)
    parity = [(i+1+AZ.index(c)) % 2 for i, c in enumerate(ct)]
    return ct, p, slots, dict(groups), parity


def prepare(info, known):
    """必須の同一性だけを使う。行の相違を仮定するのは実例の構成時に限る。"""
    ct, p, slots, groups, parity = info
    assigned = dict(known)
    if slots:
        ids = list(range(max(slots)+1))

        def union(a, b):
            u, v = ids[slots[a]], ids[slots[b]]
            if u != v:
                ids[:] = [u if z == v else z for z in ids]

        pairs = {}
        if p:
            for i, x in known.items():
                union(i, pairs.setdefault((x, ct[i]), i))
            for code, starts in groups.items():
                for i in starts[1:]:
                    for d in range(len(code)):
                        union(starts[0]+d, i+d)
        order = list(dict.fromkeys(ids))
        key = [order.index(k) for k in ids]
        seq = [key[s] for s in slots]
        used = [dict() for _ in order]
        required = [dict() for _ in order]
        for i, j in enumerate(seq):
            if required[j].setdefault(ct[i], parity[i]) != parity[i]:
                return 'cell_parity'
            if i in known and used[j].setdefault(ct[i], known[i]) != known[i]:
                return 'same_cell'
        for row in used:
            if len(set(row.values())) != len(row):
                return 'row_injection'
        for i, j in enumerate(seq):
            if ct[i] in used[j]:
                assigned[i] = used[j][ct[i]]
    else:
        key, seq, used, required = [], [], [], []
    patterns = {}
    fixed = set()
    for code, starts in groups.items():
        word = []
        for d in range(len(code)):
            where = [a+d for a in starts]
            if len({parity[i] for i in where}) != 1:
                return 'block_parity'
            opts = {assigned[i] for i in where if i in assigned}
            if len(opts) > 1:
                return 'same_block'
            x = next(iter(opts), '?')
            word.append(x)
            if x != '?':
                for i in where:
                    assigned[i] = x
        word = ''.join(word)
        patterns[code] = word
        if '?' not in word:
            if word in fixed:
                return 'block_injection'
            fixed.add(word)
    labels = {}
    for i, x in assigned.items():
        if labels.setdefault(x, parity[i]) != parity[i]:
            return 'letter_parity'
    if any(list(labels.values()).count(b) > len(AZ)//2 for b in (0, 1)):
        return 'unbalanced'
    return key, seq, used, required, patterns, labels, assigned


def matching(edges):
    owner = {}

    def visit(a, seen):
        for b in edges[a]:
            if b in seen:
                continue
            seen.add(b)
            if b not in owner or visit(owner[b], seen):
                owner[b] = a
                return True
        return False

    for a in sorted(edges, key=lambda k: len(edges[k])):
        if not visit(a, set()):
            return None
    return {a: b for b, a in owner.items()}


def fill_rows(presets, required, labels, latin, rng):
    """刻字→平文字の行を補完。部分表に指定された別の行のマスは予約する。"""
    rows = [dict(row) for row in presets]
    if latin:
        rows += [{} for _ in range(len(AZ)-len(rows))]
    reserved = {y: {row[y] for row in rows if y in row} for y in AZ}
    for j, row in enumerate(rows):
        q = required[j] if j < len(required) else {}
        rem = [x for x in AZ if x not in row.values()]
        rng.shuffle(rem)
        edges = {y: [x for x in rem if (not latin or x not in reserved[y])
                     and (y not in q or labels[x] == q[y])]
                 for y in AZ if y not in row}
        add = matching(edges)
        if add is None:
            return None
        row.update(add)
        for y, x in add.items():
            reserved[y].add(x)
    return rows


def fill_words(groups, patterns, labels, parity, rng):
    edges = {}
    choices = {b: [x for x in AZ if labels[x] == b] for b in (0, 1)}
    for code, pat in patterns.items():
        a = groups[code][0]
        lists = [[x] if x != '?' else choices[parity[a+d]] for d, x in enumerate(pat)]
        opts = [''.join(z) for z in product(*lists)]
        rng.shuffle(opts)
        edges[code] = opts
    inv = matching(edges)
    if inv is None:
        return None
    pt = ['?']*N
    for code, starts in groups.items():
        for a in starts:
            pt[a:a+len(code)] = inv[code]
    return ''.join(pt)


def encode_words(groups, pt):
    direct = {}
    for code, starts in groups.items():
        words = {pt[a:a+len(code)] for a in starts}
        if len(words) != 1:
            return None
        x, = words
        if direct.setdefault(x, code) != code:
            return None
    matrix = {}
    used = set(direct.values())
    for length, domain in WORDS.items():
        avail = iter(w for w in domain if w not in used)
        matrix[str(length)] = ''.join(direct[w] if w in direct else next(avail) for w in domain)
    return matrix


def sample(info, state, seed):
    ct, p, _, groups, parity = info
    key, seq, used, required, patterns, known_labels, assigned = state
    rng = random.Random(seed)
    for t in range(1, LIMIT+1):
        labels = dict(known_labels)
        free = [x for x in AZ if x not in labels]
        rng.shuffle(free)
        need = len(AZ)//2-sum(labels.values())
        labels.update({x: int(i < need) for i, x in enumerate(free)})
        record = dict(direction='forward', first=1, alphabet=AZ, trial=t,
                      odd=''.join(x for x in AZ if labels[x]))
        if seq:
            rows = fill_rows(used, required, labels, bool(p), rng)
            if rows is None:
                continue
            pt = ''.join(rows[j][ct[i]] for i, j in enumerate(seq))
            record.update(key=[k+1 for k in key], rows=[''.join(sorted(AZ, key=r.get)) for r in rows])
        else:
            pt = fill_words(groups, patterns, labels, parity, rng)
            if pt is None:
                continue
        if groups:
            table = encode_words(groups, pt)
            if table is None:
                continue
            record['words'] = table
        assert all(pt[i] == x for i, x in assigned.items())
        assert all(labels[x] == parity[i] for i, x in enumerate(pt))
        return record | dict(plaintext=pt)
    return None


def opposites(info):
    ct, _, slots, groups, parity = info
    if slots:
        return [[i+1, j+1] for i, j in combinations(range(N), 2)
                if ct[i] == ct[j] and slots[i] == slots[j] and parity[i] != parity[j]]
    return [[i+d+1, j+d+1] for code, starts in groups.items()
            for i, j in combinations(starts, 2) for d in range(len(code))
            if parity[i+d] != parity[j+d]]


def early(info):
    state = prepare(info, TRAIN)
    if isinstance(state, str):
        return dict(conflict=state, predicted={}, held=0, hits=0)
    direct = {i+1: ch for i, ch in state[-1].items() if i not in TRAIN}
    held = {i: ch for i, ch in direct.items() if i-1 in HELD}
    return dict(predicted=direct, held=len(held), hits=sum(HELD[i-1] == ch for i, ch in held.items()))


def domain(info, known, seed):
    targets = [j for j in TARGETS if j-1 not in known]
    state = prepare(info, known)
    failure = state if isinstance(state, str) else None
    dom = {j: '' for j in targets}
    pending, records = [], []
    for j in targets:
        for x in AZ:
            if failure:
                continue
            choice = prepare(info, known | {j-1: x})
            if isinstance(choice, str):
                continue
            if not any(r['plaintext'][j-1] == x for r in records):
                record = sample(info, choice, f'{seed}:{j}:{x}')
                if record is None:
                    pending.append([j, x])
                    continue
                records.append(record)
            dom[j] += x
    for r in records:
        for j in targets:
            if r['plaintext'][j-1] not in dom[j]:
                assert [j, r['plaintext'][j-1]] in pending
    for j, x in pending.copy():
        if any(r['plaintext'][j-1] == x for r in records):
            pending.remove([j, x])
            dom[j] = ''.join(sorted(dom[j]+x))
    return dict(conflict=failure, domains=dom, unresolved=pending,
                witnesses=len(records), max_trials=max([r['trial'] for r in records], default=0)), records


def evaluate(ct, save=False):
    result, bank = {}, {}
    for stage, names, known in [('main', BASE, PUBLIC), ('LANST', BASE, PUBLIC | LANST),
                                ('joint', COMMON, PUBLIC), ('joint_LANST', COMMON, PUBLIC | LANST)]:
        result[stage], bank[stage] = {}, {}
        for name in names:
            info = setup(ct, name)
            row, records = domain(info, known, f'{SEED}:{ct}:{stage}:{name}')
            if stage == 'main':
                row.update(early=early(info), opposite_positions=opposites(info))
            result[stage][name] = row
            if save:
                bank[stage][name] = records
    return result, bank


def write(name, data):
    (HERE/name).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    real, bank = evaluate(CT, True)
    write('results.json', dict(seed=SEED, limit=LIMIT, real=real))
    write('witnesses.json', bank)
    for stage, records in real.items():
        for name, row in records.items():
            print(stage, name, row['conflict'], row['domains'], row['witnesses'],
                  row['unresolved'], row.get('opposite_positions'))


if __name__ == '__main__':
    main()
