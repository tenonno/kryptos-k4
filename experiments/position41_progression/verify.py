"""送りを直接試す独立検査と、全候補の暗号化表の作成。"""

import json
from .run import (AZ, CT, HERE, KRY, M, N, PUBLIC, T, TRAIN, W, check_cribs, decrypt,
                  encrypt, domains)


def choices(w, alphabet, known):
    """列・送りごとに、刻字の回転を戻して部分順列を作る。"""
    result = []
    for j in range(w):
        valid = {}
        for d in range(-M//2, M//2):
            pairs = {(ch, alphabet[(alphabet.index(CT[i])-d*(i//w)) % M])
                     for i, ch in known.items() if i % w == j}
            row = dict(pairs)
            if len(row) == len(pairs) == len(set(row.values())):
                valid[d] = row
        result.append(valid)
    return result


def possibilities(w, alphabet, state, pos):
    if not all(state):
        return ''
    allowed = set()
    for d, row in state[pos % w].items():
        inv = {y: x for x, y in row.items()}
        y = alphabet[(alphabet.index(CT[pos])-d*(pos//w)) % M]
        allowed.update(inv[y] if y in inv else set(AZ)-set(row))
    return ''.join(sorted(allowed))


def complete(w, alphabet, known):
    state = choices(w, alphabet, known)
    steps, tables = [], []
    for valid in state:
        d = min(valid, key=abs)
        steps.append(d)
        row = valid[d]
        unused = iter([y for y in AZ if y not in row.values()])
        tables.append(''.join(row[x] if x in row else next(unused) for x in AZ))
    sample = decrypt(CT, alphabet, steps, tables)
    assert all(sample['plaintext'][i] == x for i, x in known.items())
    return sample


def audit(sample):
    text = sample['plaintext']
    assert len(text) == N and check_cribs(text) == (len(PUBLIC),)*2
    assert encrypt(sample) == CT
    if 'input' in sample:
        a, b, steps = sample['input'], sample['starts'], sample['steps']
        assert sorted(a) == list(AZ)
        assert ''.join(AZ[(a.index(x)+b[i % W]+(i//W)*steps[i % W]) % M]
                       for i, x in enumerate(text)) == CT


def main():
    real = json.loads((HERE/'results.json').read_text('utf-8'))['real']
    for known in (TRAIN, PUBLIC):
        state = choices(W, AZ, known)
        all_positions = {i+1: possibilities(W, AZ, state, i) for i in range(N) if i not in known}
        assert all_positions == domains([AZ.index(y) for y in CT], known)
        if known == PUBLIC:
            assert [sorted(d % M for d in col) for col in state] == real['steps']
    examples = {}
    for name, a in [('standard', AZ), ('kryptos', KRY)]:
        varying, fixed = {}, {}
        for w in range(1, M+1):
            allowed = possibilities(w, a, choices(w, a, PUBLIC), T)
            assert allowed == real['by_width'][name].get(str(w), '')
            for ch in allowed:
                if ch not in varying:
                    varying[ch] = complete(w, a, PUBLIC | {T: ch})
                if w == W:
                    fixed[ch] = complete(w, a, PUBLIC | {T: ch})
        examples[name] = dict(fixed=fixed, varying=varying)
    path = HERE/'examples.json'
    path.write_text(json.dumps(examples, indent=2)+'\n', encoding='utf-8')
    for name, modes in json.loads(path.read_text('utf-8')).items():
        for mode, samples in modes.items():
            for ch, sample in samples.items():
                assert sample['plaintext'][T] == ch
                audit(sample)
            print(name, mode, len(samples))
    for sample in real['shared_examples'].values():
        if sample['status'] == 'feasible':
            audit(sample)


if __name__ == '__main__':
    main()
