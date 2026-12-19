"""二字組で結合される位置の上界と、完全な二通りの再暗号化を照合。"""

import json
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, check_cribs
from experiments.position44_digraph.compare import check_saved

HERE = Path(__file__).resolve().parent


def read(file):
    return json.loads(file.read_text('utf-8'))


def confirm(example, limit):
    check_saved('first', example)
    pt = example['plaintext']
    assert check_cribs(pt) == (24, 24)
    assert example['first_column'] == example['digraph_start'] == 1
    assert example['first_row_shift'] == 0 and example['direction'] == 'forward'
    assert example['columns'] == example['output'] == AZ
    assert len(example['steps']) == len(example['tables']) == 9
    zeros = set(example['zero_group'])
    assert len(zeros) == 13
    result = list('?'*len(pt))
    for j, (d, table) in enumerate(zip(example['steps'], example['tables'])):
        assert sorted(table) == list(AZ) and d % 2 and min(d, 26-d) <= limit
        for i in range(j, len(pt), 9):
            row = AZ[((i//9)*d)%26:]+AZ[:((i//9)*d)%26]
            substitution = {x: row[AZ.index(y)] for x, y in zip(AZ, table)}
            assert all((i+AZ.index(y)) % 2 == int(x not in zeros)
                       for x, y in substitution.items())
            result[i] = substitution[pt[i]]
    assert ''.join(result) == CT


def upper(domain, i):
    # H155は二字組なしで各位置の厳密集合を計算済み。
    # 同一の刻字対の同じ側が取れる文字の共通部分は、追加仮定の必要条件。
    start = i-i%2
    candidates = set(AZ)
    for j in range(0, len(CT), 2):
        if CT[j:j+2] != CT[start:start+2]:
            continue
        pos = j+i%2
        candidates.intersection_update(PUBLIC[pos] if pos in PUBLIC else domain[str(pos+1)])
    return ''.join(sorted(candidates))


def main():
    report = read(HERE/'results.json')
    library = read(HERE/'examples.json')
    previous = read(HERE.parent/'position36_progression_parity/results.json')['families']
    latin = read(HERE.parent/'position36_parity/results.json')['real']['joint_LANST']['p16+first']
    assert not latin['unresolved']
    checked = []
    for key, group in report['real'].items():
        assert not group['pending'] and not group['held']
        domain = previous['independent_'+key]['domains']
        for pos, entries in group['index'].items():
            options = upper(domain, int(pos)-1)
            assert ''.join(sorted(entries)) == options == group['possible'][pos]
            for letter, idx in entries.items():
                example = library[idx]
                assert example['plaintext'][int(pos)-1] == letter
                confirm(example, int(key))
                checked.append(idx)
            if pos in ('39','45','46'):
                other = latin['domains'][pos]
                print(key, pos, 'nine only', ''.join(sorted(set(options)-set(other))),
                      'latin only', ''.join(sorted(set(other)-set(options))))
    assert sorted(checked) == list(range(len(library)))
    assert len(report['controls']) == 24
    for r in report['controls']:
        assert not r['pending'] and all(r['possible'].values())
        for pos, x, ends in r['conflicts']:
            # 陰性対照の1件。第9列の送りが公開2位置から決まり、対の前半が一致。
            assert pos == 46 and x == PUBLIC[63] and ends == [45, 63]
            code = r['cipher']
            assert code[44:46] != code[62:64]
            steps = [d for d in range(1, 26, 2)
                     if (AZ.index(code[71])-AZ.index(code[26])-5*d) % 26 == 0]
            assert PUBLIC[71] == PUBLIC[26] and len(steps) == 1
            assert (AZ.index(code[62])-AZ.index(code[44])-2*steps[0]) % 26 == 0
    print('certified', len(checked), 'double re-encryptions')


if __name__ == '__main__':
    main()
