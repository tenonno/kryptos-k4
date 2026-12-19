"""位置44の二字組による予測、端数の取り方の比較、別方式との照合。"""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path
import random

import numpy as np

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, check_cribs
from k4.sculpture_layout import build_sculpture_layout_payload

HERE = Path(__file__).resolve().parent
N, TARGET, SEED = len(CT), 44-1, 15144
FIRST, HELD = [{start+j: ch for j, ch in enumerate(text)}
               for start, text in sorted(CRIBS.items())]
WORDS = {1: list(AZ), 2: [''.join(pair) for pair in product(AZ, repeat=2)]}


def split(start, end):
    return [(i, min(i+2, end)) for i in range(start, end, 2)]


def layouts():
    panel = []
    for row in build_sculpture_layout_payload()['rows']:
        n = sum(c['k4_index'] is not None for c in row['cells'])
        if n:
            panel.append(n)
    assert sum(panel) == N
    bounds = np.cumsum([0] + panel).tolist()
    return dict(first=split(0, N), second=[(0, 1)]+split(1, N),
                panel=[b for l, r in zip(bounds, bounds[1:]) for b in split(l, r)])


LAYOUTS = layouts()


def constraints(ct, blocks, known):
    """同じ刻字ブロックに課された平文字を、部分的なものも含めて結合する。"""
    patterns = {}
    for i, end in blocks:
        for j in range(i, end):
            if j in known:
                word = patterns.setdefault(ct[i:end], ['?']*(end-i))
                if word[j-i] not in ('?', known[j]):
                    return None
                word[j-i] = known[j]
    fixed = [''.join(w) for w in patterns.values() if '?' not in w]
    if len(set(fixed)) != len(fixed):
        return None
    # 片側しか分からない組には26候補。25文字以下の指定では必ず順次補完できる。
    assert len(known) <= 25 and len(patterns) <= len(known)
    return {code: ''.join(value) for code, value in patterns.items()}


def possible(ct, blocks, known, targets):
    """各位置について1字を追加したときの厳密な可能集合。"""
    patterns = constraints(ct, blocks, known)
    if patterns is None:
        return {}
    fixed = set(patterns.values())
    result = {}
    for i, end in blocks:
        word = patterns.get(ct[i:end], '?'*(end-i))
        for j in range(i, end):
            if j not in targets:
                continue
            t = j-i
            if word[t] != '?':
                allowed = word[t]
            elif word == '??':
                allowed = AZ
            else:
                allowed = ''.join(c for c in AZ if word[:t]+c+word[t+1:] not in fixed)
            assert allowed
            result[j+1] = allowed
    return result


def count_partial(patterns):
    """各サイズの指定ブロック数と、その部分表を埋める単射の数。残りは自由順列。"""
    fixed = {v for v in patterns.values() if '?' not in v}
    choices = [[w for w in WORDS[2] if w not in fixed and all(x == '?' or x == y
                for x, y in zip(v, w))] for v in patterns.values() if '?' in v]
    return dict(singles=sum(len(s) == 1 for s in patterns),
                pairs=sum(len(s) == 2 for s in patterns),
                fillings=sum(len(set(vals)) == len(vals) for vals in product(*choices)))


def forward(pt, blocks, tables):
    out = []
    for i, end in blocks:
        value = 0
        for ch in pt[i:end]:
            value = value*len(AZ) + AZ.index(ch)
        n = end-i
        out.append(tables[n][value*n:(value+1)*n])
    return ''.join(out)


def witness(ct, blocks, known):
    patterns = constraints(ct, blocks, known)
    assert patterns is not None
    inv = {k: v for k, v in patterns.items() if '?' not in v}
    taken = set(inv.values())
    for k, v in patterns.items():
        if k in inv:
            continue
        val = next(w for w in WORDS[2] if w not in taken and
                   all(a == '?' or a == b for a, b in zip(v, w)))
        inv[k] = val
        taken.add(val)
    tables = {}
    for n, domain in WORDS.items():
        unused = iter([w for w in domain if w not in taken])
        for w in domain:
            if w not in inv:
                inv[w] = next(unused)
        direct = {inv[w]: w for w in domain}
        tables[n] = ''.join(direct[w] for w in domain)
    text = ''.join(inv[ct[i:end]] for i, end in blocks)
    assert all(text[i] == c for i, c in known.items())
    assert check_cribs(text) == (len(CRIB_CHARS),)*2
    assert forward(text, blocks, tables) == ct
    return dict(plaintext=text, encrypt_in_lexical_order=tables)


def repeated(ct, blocks):
    at = defaultdict(list)
    for i, end in blocks:
        if end-i == 2:
            at[ct[i:end]].append(i+1)
    return {s: v for s, v in at.items() if len(v) > 1}


def probe(ct, name, detail=False):
    blocks = LAYOUTS[name]
    targets = set(range(N)) - set(FIRST)
    early = possible(ct, blocks, FIRST, targets)
    direct = {i: ch for i, ch in early.items() if len(ch) == 1}
    scored = {i: ch for i, ch in direct.items() if i-1 in HELD}
    full = possible(ct, blocks, CRIB_CHARS, {TARGET-1, TARGET})
    record = dict(train=early.get(TARGET+1, ''), held=len(scored),
                  hits=sum(HELD[i-1] == ch for i, ch in scored.items()),
                  all=full.get(TARGET+1, ''))
    if full:
        assert set(record['all']) <= set(record['train']) and record['hits'] == len(scored)
    if detail:
        for known, values in [(FIRST, early), (CRIB_CHARS, full)]:
            for pos, choices in values.items():
                brute = ''.join(ch for ch in AZ
                                if constraints(ct, blocks, known | {pos-1: ch}) is not None)
                assert brute == choices
        record.update(direct=direct, after=full, repeats=repeated(ct, blocks),
                      starts=[i+1 for i, end in blocks if end-i == 2],
                      singles=[i+1 for i, end in blocks if end-i == 1],
                      counts=count_partial(constraints(ct, blocks, CRIB_CHARS)),
                      witnesses={ch: witness(ct, blocks, CRIB_CHARS | {TARGET: ch})
                                 for ch in record['all']})
    return record


def choose_alignment(ct, rng):
    keep = [i for i in range(N) if i not in CRIB_CHARS and abs(i-TARGET) > 1]
    x = np.array([AZ.index(ct[i]) for i in keep], dtype=np.int32)
    tests = np.tile(x, (1000, 1))
    tests[1:] = rng.permuted(tests[1:], axis=1)
    stats, measures = {}, []
    for name in ('first', 'second'):
        starts = [keep.index(i) for i, end in LAYOUTS[name]
                  if end-i == 2 and i in keep and i+1 in keep]
        words = tests[:, starts]*26 + tests[:, np.array(starts)+1]
        ordered = np.sort(words, axis=1)
        hits = np.zeros(len(tests), dtype=np.int32)
        for lag in range(1, len(starts)):
            counts = (ordered[:, lag:] == ordered[:, :-lag]).sum(axis=1)
            if not counts.any():
                break
            hits += counts.astype(np.int32)
        pairs = len(starts)*(len(starts)-1)//2
        stats[name] = dict(pairs=pairs, hits=int(hits[0]))
        measures.append((hits, pairs))
    (a, n), (b, m) = measures
    diff = a*m-b*n
    p = float(np.mean(abs(diff) >= abs(diff[0])))
    return dict(**stats, direction=int(np.sign(diff[0])), p=p)


def crosscheck():
    from experiments.parity_gromark_crosscheck.run import reference_digits
    from experiments.gromark_plaintext_recovery.enumerate_primers import scan_base
    src = HERE.parent/'gromark_plaintext_recovery/primers_exact_audit.json'
    records = json.loads(src.read_text(encoding='utf-8'))
    matches = {}
    for base in (8, 10):
        reference = records[f'base{base}']['survivors']
        assert {r['primer'] for r in scan_base(base)['survivors']} == {r['primer'] for r in reference}
        found = []
        for row in reference:
            digits = reference_digits(row['primer'], base)
            equal = {pair: [digits[i-1+x] == digits[j-1+x] for x in range(2)]
                     for pair, (i, j) in repeated(CT, LAYOUTS['first']).items()}
            found.append(dict(seed=row['primer'], matches=equal))
        matches[base] = found
    return matches


def main():
    rng = random.Random(SEED)
    shuffle_rng = np.random.default_rng(SEED)
    real = {k: probe(CT, k, True) for k in LAYOUTS}
    alignment = choose_alignment(CT, shuffle_rng)
    controls = {}
    src = (HERE.parent/'sculpture_text_rk/streams/k123_pt_intended.alpha').read_text().strip()
    for name in [*LAYOUTS, 'shuffle']:
        summary = {k: dict(fit=0, predicted=0, held=0, hits=0, correct=0) for k in LAYOUTS}
        votes = defaultdict(int)
        for trial in range(96 if name == 'shuffle' else 32):
            if name == 'shuffle':
                ct = ''.join(rng.sample(CT, N))
            else:
                start = rng.randrange(len(src)-N+1)
                text = [CRIB_CHARS.get(i, src[start+i]) for i in range(N)]
                if name == 'first' and trial < 16:
                    text[TARGET-1:TARGET+1] = [FIRST[i] for i in sorted(FIRST)[-2:]]
                key = {n: ''.join(rng.sample(words, len(words))) for n, words in WORDS.items()}
                ct = forward(text, LAYOUTS[name], key)
            for k, counts in summary.items():
                r = probe(ct, k)
                counts['fit'] += bool(r['all'])
                counts['predicted'] += len(r['train']) == 1
                counts['held'] += r['held']
                counts['hits'] += r['hits']
                if name != 'shuffle':
                    counts['correct'] += r['train'] == text[TARGET]
                if k == name:
                    assert text[TARGET] in r['all']
            stat = choose_alignment(ct, shuffle_rng)
            votes[stat['direction']] += 1
            if stat['p'] <= .01:
                votes['significant_first' if stat['direction'] > 0 else 'significant_second'] += 1
        controls[name] = dict(variants=summary, alignment=dict(votes))
    result = dict(seed=SEED, alphabet=AZ, direction='forward', real=real, alignment=alignment,
                  controls=controls, gromark=crosscheck())
    (HERE/'results.json').write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print({k: {s: v for s, v in x.items() if s not in ('witnesses', 'starts')} for k, x in real.items()})
    print(alignment, controls)


if __name__ == '__main__':
    main()
