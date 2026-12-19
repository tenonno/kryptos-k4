"""位置対による再判定、完全な鍵の構成と97字の再暗号化。"""

from itertools import combinations
import json

from k4.data import check_cribs
from .run import AZ, CT, HERE, MARK, MODES, N, PUBLIC, T, anchors, phases


def parameters(mode, label):
    mark, _, period = label.partition('/')
    seq = phases(CT, mark)
    length = int(period) if period else max(seq)+1
    return mark, length, [n % length for n in seq], mode in ('latin', 'cycle')


def check_pairs(mode, label):
    """各位置の直前の合図を文字列検索し、違反する位置対から候補を消す。"""
    mark, _, period = label.partition('/')
    seq = [i-CT.rfind(mark, 0, i)-1 for i in range(N)]
    if mode == 'latin' and max(seq) >= len(AZ):
        return ''
    if period:
        seq = [n % int(period) for n in seq]
    reserved = anchors(CT) if mode == 'anchored' else set()

    def conflict(i, x, j, y):
        if seq[i] == seq[j]:
            return (x == y) != (CT[i] == CT[j])
        if (mode in ('latin', 'cycle') or (x, CT[i]) in reserved):
            return x == y and CT[i] == CT[j]
        return False

    if any(conflict(i, PUBLIC[i], j, PUBLIC[j]) for i, j in combinations(PUBLIC, 2)):
        return ''
    return ''.join(x for x in AZ if not any(conflict(T, x, j, y) for j, y in PUBLIC.items()))


def fill_rows(rows, latin=False, exclusive=None):
    """既知の部分写像を守り、未定の平文字と刻字を二部マッチングで結ぶ。"""
    exclusive = exclusive or {}
    used = {x: {row[x] for row in rows if x in row} for x in AZ}
    for j in sorted(range(len(rows)), key=lambda r: -len(rows[r])):
        row = rows[j]
        owner = {}

        def match(x, visited):
            for y in AZ:
                if y in visited or y in row.values() or (latin and y in used[x]):
                    continue
                if exclusive.get((x, y), j) != j:
                    continue
                visited.add(y)
                if y not in owner or match(owner[y], visited):
                    owner[y] = x
                    return True
            return False

        for x in AZ:
            if x not in row and not match(x, set()):
                raise ValueError('表の補完失敗')
        for y, x in owner.items():
            used[x].add(y)
            row[x] = y
    return [''.join(r[x] for x in AZ) for r in rows]


def example(mode, label, ch):
    mark, length, seq, latin = parameters(mode, label)
    rows = [{} for _ in range(len(AZ) if latin else length)]
    for i, x in (PUBLIC | {T: ch}).items():
        rows[seq[i]][x] = CT[i]
    exclusive = {(x, CT[i]): seq[i] for i, x in PUBLIC.items()
                 if (x, CT[i]) in anchors(CT)} if mode == 'anchored' else {}
    matrix = fill_rows(rows, latin, exclusive)
    plain = ''.join(AZ[matrix[j].index(y)] for j, y in zip(seq, CT, strict=True))
    assert plain[T] == ch
    return dict(trigger=mark, first_row=1, direction='forward', columns=AZ, plaintext=plain,
                cycle=length if mode == 'cycle' else None, rows=matrix)


def verify(sample, mode):
    """再暗号化中に生成した刻字だけで次の表を決める。"""
    pt, rows, period = sample['plaintext'], sample['rows'], sample['cycle']
    assert len(pt) == N and check_cribs(pt) == (len(PUBLIC),)*2
    assert all(sorted(row) == list(AZ) for row in rows)
    if mode in ('latin', 'cycle'):
        assert all(sorted(c) == list(AZ) for c in zip(*rows))
    if mode == 'anchored':
        for x, y in anchors(CT):
            assert sum(row[AZ.index(x)] == y for row in rows) == 1
    maps = [dict(zip(sample['columns'], row, strict=True)) for row in rows]
    out, j = [], sample['first_row']-1
    for x in pt:
        y = maps[j][x]
        out.append(y)
        j = 0 if y == sample['trigger'] else j+1
        if period:
            j %= period
    assert ''.join(out) == CT


def proof():
    (x, y), = anchors(CT)
    a, b = sorted(i+1 for i, ch in PUBLIC.items() if (ch, CT[i]) == (x, y))
    gap = b-a
    possible = []
    for v in range(a):
        u = v+gap
        z = CT[u-1]
        if v and CT[v-1] != z:
            continue
        last = [CT.rfind(z, 0, i-1)+1 for i in (a, b)]
        possible.append(dict(marker=z, before=[v, u], actual=last, matches=last == [v, u]))
    return dict(positions=[a, b], plain=x, cipher=y, gap=gap, alternatives=possible)


def main():
    real = json.loads((HERE/'results.json').read_text('utf-8'))['real']
    bank = {}
    for mode in MODES:
        group = real['domains'][mode]
        labels = AZ if mode != 'cycle' else [f'{z}/{n}' for z in AZ for n in range(1, len(AZ)+1)]
        for label in labels:
            assert check_pairs(mode, label) == group.get(label, '')
        bank[mode] = {}
        for label, chars in group.items():
            for ch in chars:
                if ch not in bank[mode]:
                    bank[mode][ch] = example(mode, label, ch)
        assert set(bank[mode]) == set(real['union'][mode])
    trace = proof()
    assert [a['marker'] for a in trace['alternatives'] if a['matches']] == [MARK]
    print(trace)
    path = HERE/'examples.json'
    path.write_text(json.dumps(dict(trace=trace, examples=bank), indent=2)+'\n', encoding='utf-8')
    for mode, group in json.loads(path.read_text('utf-8'))['examples'].items():
        for ch, sample in group.items():
            verify(sample, mode)
            assert sample['plaintext'][T] == ch
        print(mode, len(group))


if __name__ == '__main__':
    main()
