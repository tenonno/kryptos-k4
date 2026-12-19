"""浮いた文字の出典語をK3の復号経路で引き、固定した読み方を検証する。"""

import json
import random
import re
from pathlib import Path

from experiments.k3_widening_substitutions.run import encrypt, evaluate
from k4.ciphers import quagmire3_decrypt
from k4.data import CRIBS, CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET as KA, STD_ALPHABET, check_cribs
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
MARKS = (4, 5, 7)


def trace():
    k3 = build_k123_payload()['k3']
    words = re.findall('[A-Z]+', k3['readable_plaintext'])
    assert ''.join(words) == k3['plaintext']
    word_at = [(word, offset+1) for word in words for offset in range(len(word))]
    cells = [cell for row in k3['steps'][-1]['grid'] for cell in row]
    result = {}
    for p, cell in enumerate(cells, 1):
        c = cell['orig']+1
        assert p == 251*c % 337 and c == 192*p % 337
        assert cell['ch'] == k3['ciphertext'][c-1] == k3['plaintext'][p-1]
        w, off = word_at[p-1]
        result[c] = dict(cipher_pos=c, letter=cell['ch'], plain_pos=p, word=w, offset_in_word=off)
    return result


def derive(trace_map, marks):
    return ''.join(trace_map[c]['word'] for c in marks)


def stream(key, size):
    return (key*(size//len(key)+1))[:size]


def forward(plain, key):
    rows = {k: KA[KA.index(k):]+KA[:KA.index(k)] for k in key}
    return ''.join(rows[k][KA.index(p)] for k,p in zip(stream(key,len(plain)),plain,strict=True))


def fixed(cipher, key):
    msg = quagmire3_decrypt(cipher, key, KA, KA[0])
    assert forward(msg, key) == cipher
    counts = []
    for start, word in sorted(CRIBS.items()):
        actual = msg[start:start+len(word)]
        counts.append(dict(start=start+1, output=actual, correct=sum(c==p for c,p in zip(actual,word))))
    matches, total = check_cribs(msg)
    assert matches == sum(x['correct'] for x in counts)
    return dict(plaintext=msg, blocks=counts, pass_all=matches==total)


def main():
    lookup = trace()
    observed = [lookup[c] for c in MARKS]
    reverse_at = []
    for start in range(1,len(lookup)-2):
        a,b,c = (lookup[start+d]['plain_pos'] for d in (0,1,3))
        if a > b > c:
            reverse_at.append(start)
    key = derive(lookup, MARKS)
    ct = K4_CIPHERTEXT
    actual = dict(fixed=fixed(ct,key), free=evaluate(ct,stream(key,len(ct))))
    rng = random.Random(147)
    initials = ''.join(m['letter'] for m in sorted(observed,key=lambda m:m['plain_pos']))
    three = stream(initials,len(ct))
    short = {}
    for direction in ('forward','reverse'):
        def orient(text):
            return text if direction == 'forward' else text[::-1]

        audit = evaluate(orient(ct),three)
        as_printed = fixed(orient(ct),initials)
        assert orient(forward(as_printed['plaintext'],initials)) == ct
        trials = []
        control_rng = random.Random(1473)
        for _ in range(26):
            tables = {k: ''.join(control_rng.sample(STD_ALPHABET,26)) for k in sorted(set(three))}
            plain = ''.join(CRIB_CHARS.get(i,control_rng.choice(STD_ALPHABET)) for i in range(len(ct)))
            synthetic = orient(encrypt(plain,three,tables))
            positive = evaluate(orient(synthetic),three)
            assert positive['completion'] and all(plain[i-1] in d for i,d in positive['train_domains'].items())
            assert orient(encrypt(positive['completion']['message'],three,
                                  positive['completion']['encryption_tables'])) == synthetic
            shuffled = ''.join(control_rng.sample(ct,len(ct)))
            negative = evaluate(orient(shuffled),three)
            trials.append(dict(positive=bool(positive['completion']),negative=bool(negative['completion'])))
        short[direction] = dict(key=initials,fixed=as_printed,free=audit,controls=trials)
    controls = []
    for _ in range(26):
        marks = sorted(rng.sample(sorted(lookup),3))
        synthetic_key = derive(lookup,marks)
        steps = stream(synthetic_key,len(ct))
        msg = ''.join(CRIB_CHARS.get(i,rng.choice(STD_ALPHABET)) for i in range(len(ct)))
        hidden = {k: ''.join(rng.sample(STD_ALPHABET,26)) for k in sorted(set(steps))}
        simple, general = forward(msg,synthetic_key), encrypt(msg,steps,hidden)
        recovered_key = derive(lookup,marks)
        decoded = fixed(simple,recovered_key)
        general_test = evaluate(general,stream(recovered_key,len(ct)))
        assert decoded['plaintext'] == msg and decoded['pass_all']
        assert general_test['completion'] and all(msg[i-1] in d for i,d in general_test['train_domains'].items())
        shuffled = ''.join(rng.sample(ct,len(ct)))
        negative = {}
        for setting,k in [('synthetic_marks',synthetic_key),('real_marks',key)]:
            sub = evaluate(shuffled,stream(k,len(ct)))
            negative[setting] = dict(fixed_pass=fixed(shuffled,k)['pass_all'],
                                     free_pass=bool(sub['completion']),free_completion=sub['completion'])
        controls.append(dict(marks=marks, key=synthetic_key, fixed_positive=decoded,
                             fixed_cipher=simple, free_cipher=general, free_completion=general_test['completion'],
                             secret_tables=hidden, shuffled_cipher=shuffled, negative=negative))
    output = dict(marks=observed, key=key, three_letter_test=short,reverse_shape_starts=reverse_at,
                  shape_positions_tested=len(lookup)-3, direction='K3 inscription order; K4 forward',
                  phase_at_first=0, alphabet=KA, indicator=KA[0], actual=actual, controls=controls)
    (HERE/'results.json').write_text(json.dumps(output,indent=2)+'\n',encoding='utf-8')
    print(observed, key, actual['fixed']['blocks'],actual['fixed']['plaintext'][38])
    print('conflicts',actual['free']['train_conflicts'],actual['free']['all_conflicts'])
    print('reversed layouts',len(reverse_at),'/',len(lookup)-3)
    for setting in ('synthetic_marks','real_marks'):
        print(setting,[sum(c['negative'][setting][t] for c in controls) for t in ('fixed_pass','free_pass')])


if __name__ == '__main__':
    main()
