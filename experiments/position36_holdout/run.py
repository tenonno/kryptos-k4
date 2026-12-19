"""学習から外した区間で4文字までのつながりを検査する。"""

from collections import Counter
from hashlib import sha256
import json

from .select_keys import HERE, MASKS, TRAIN, CENTER, Plan, log_scores, np, samples, sixteen
from experiments.position36_relax.run import AZ, KNOWN, OTHER, PUBLIC, heldout_texts

SEED, TRIALS = 16036, 9999
ALPHABET = ''.join(KNOWN)+'?'
SIZE, BASE = len(ALPHABET), len(AZ)
TAGS = np.array([ALPHABET.find(x) if x in KNOWN else SIZE-1 for x in AZ])
LM = HERE.parent/'running_key_followup/audit/train_lm.npz'


def weights():
    """26種類の文字の同時確率を14記号に集めてから条件付き確率にする。"""
    assert sha256(LM.read_bytes()).hexdigest() == (
        'b6101e4a23546648817dfec8f5635e0386edaf1b76b78055c073ee0b2a2ee746')
    prior = np.bincount(TAGS)/BASE
    out = []
    joint = np.array(1.)
    idx = np.array(0)
    with np.load(LM) as raw:
        for k in range(1, 5):
            p = np.exp(raw[f'll{k}'])/BASE
            assert np.allclose(p.sum(axis=-1), 1.)
            joint = joint[..., None]*p
            idx = idx[..., None]*SIZE+TAGS
            mass = np.bincount(idx.ravel(), weights=joint.ravel()).reshape((SIZE,)*k)
            assert np.isclose(mass.sum(), 1.)
            dist = mass / mass.sum(axis=-1, keepdims=True)
            out.append(np.log(dist/prior))
    return out


def evaluate(groups, mask, tables):
    values = np.zeros(len(groups))
    for end in range(len(CENTER)):
        begin = max(0, end-3)
        if any(i in mask for i in CENTER[begin:end+1]):
            values += tables[end-begin][tuple(groups[:, begin:end+1].T)]
    return values


def score_test(code, sample, mask, tables, rng):
    selected = [CENTER.index(i) for i in mask]
    rows = np.tile(code[CENTER], (TRIALS+1, 1)).astype(np.int16)
    rows[1:, selected] = rng.permuted(rows[1:, selected], axis=1)
    assert (np.sort(rows, axis=1) == np.sort(code[CENTER])).all()
    b, d = sample['starts'], sample['steps']
    shift = np.array([b[i % len(b)]+(d[i % len(d)]*(i//len(d)) if d else 0)
                      for i in CENTER])
    lookup = np.array([TAGS[AZ.index(x)] for x in sample['input']])
    groups = lookup[(rows-shift) % BASE]
    assert ''.join(ALPHABET[i] for i in groups[0]) == ''.join(
        x if x in KNOWN else '?' for x in sample['plaintext'][CENTER[0]:CENTER[-1]+1])
    score = evaluate(groups, mask, tables)
    # 同じ数の和の丸め誤差は保守的に同点として扱う。
    rank = int(np.count_nonzero(score >= score[0]-1e-10))
    return dict(value=float(score[0]), median=float(np.median(score[1:])), rank=rank,
                p=rank/(TRIALS+1), forecast=''.join(ALPHABET[g] for g in groups[0, selected]))


def reencrypt(sample, cipher):
    """平文字から出力行を引いたら、その列の文字を左へ送る。"""
    assert sorted(sample['input']) == list(AZ) and sample['output'] == AZ
    assert sample['first_row_shift'] == 0 and sample['first_column'] == 1
    assert sample['direction'] == 'forward' and sample['operation'] == 'add'
    assert len(sample['plaintext']) == len(cipher) == 97
    assert all(sample['plaintext'][i] == x for i, x in PUBLIC.items())
    rows = [AZ[j:]+AZ[:j] for j in sample['starts']]
    steps = sample['steps'] or [0]*len(rows)
    result = []
    for i, ch in enumerate(sample['plaintext']):
        j = i % len(rows)
        result.append(rows[j][sample['input'].index(ch)])
        rows[j] = rows[j][steps[j]:]+rows[j][:steps[j]]
    assert ''.join(result) == cipher


def main():
    plan, p16 = Plan(), sixteen()
    data, truth = samples(plan, p16)
    keys = json.loads((HERE/'selected.json').read_text('utf-8'))
    rng = np.random.default_rng(SEED)
    tables = weights()
    texts = heldout_texts()
    results = {}
    for name, mask in MASKS.items():
        assert len(keys[name]) == len(data)
        trials = []
        summary = {s: Counter() for s in ('small', 'nine', 'sixteen')}
        for t, (item, code) in enumerate(zip(keys[name], data)):
            idx = item['index']
            f, j = (plan.expand([idx]), 0) if item['family'] == 'nine' else (p16, idx)
            ct = ''.join(AZ[i] for i in code)
            example = f.sample(j, ct)
            reencrypt(example, ct)
            p = np.array([[TAGS[AZ.index(example['plaintext'][i])] for i in TRAIN[name]]])
            assert abs(log_scores(p, TRAIN[name])[0]-item['score']) < 1e-9
            row = score_test(code, example, mask, tables, rng)
            if not t:
                real = dict(**row, **item, sample=example)
                continue
            planted = truth[t-1]
            fragment = texts[planted['excerpt']]
            hits = sum(x == fragment[i] for x, i in zip(row['forecast'], mask))
            source = planted['source']
            family = item['family'] == ('sixteen' if source == 'sixteen' else 'nine')
            hit = family and item['index'] == planted['key'] and item['ties'] == 1
            emitted = len(mask)-row['forecast'].count('?')
            if hit:
                assert hits == emitted
            checks = dict(family=int(family), unique_key=int(hit), passed=int(row['p'] <= .01),
                          hits=hits, emitted=emitted, total=len(mask))
            summary[source].update(checks)
            trials.append(dict(**row, **checks, source=source, excerpt=planted['excerpt']))
        results[name] = dict(real=real, summary=summary, controls=trials)
        print(name, {k: v for k, v in real.items() if k != 'sample'}, summary, flush=True)
    both = Counter(a['source'] for a, b in zip(results['center']['controls'],
                   results['focus']['controls']) if a['passed'] and b['passed'])
    report = dict(seed=SEED, trials=TRIALS, **results, passed_both=both)
    (HERE/'results.json').write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(both)


if __name__ == '__main__':
    main()
