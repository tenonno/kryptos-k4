"""Dial with an unrestricted per-letter increment after each output/input letter.

At position i, C_i = sign * P_i + s_i and s_(i+1) = s_i + weight(event_i)
(mod 26), in a shared alphabet. Test STD, KRYPTOS and then any bijective
alphabet. Compare adjacent known transitions with identical events, cancelling
the unspecified weights. For plaintext events test a necessary local
condition. For ciphertext events construct a full 97-position witness using
rank and letter-count equations modulo 2 and 13.

Run python -m experiments.feedback_dial.
"""
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from k4 import CRIB_CHARS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from experiments.h07_extended_gromark_lfsr import solve_linear_mod_p


def transitions(cipher, known, source):
    grouped = defaultdict(list)
    for i in sorted(known):
        if i + 1 in known:
            event = cipher[i] if source == "cipher" else known[i]
            grouped[event].append((i, cipher[i], cipher[i + 1], known[i], known[i + 1]))
    return grouped


def increment(row, ranks, sign):
    _, c0, c1, p0, p1 = row
    return ranks[c1] - ranks[c0] - sign * (ranks[p1] - ranks[p0])


def unrestricted_cipher_fit(cipher, known, sign, attempts=20000):
    # Unknowns: ranks and per-ciphertext-letter increments, then the initial shift.
    # Include the unknown-plaintext stretches using their *known ciphertext*.
    rows, prefix = [], [0]*26
    letters = set()
    for i,c in enumerate(cipher):
        if i in known:
            v = [0]*26
            v[ord(c)-65] += 1
            v[ord(known[i])-65] -= sign
            letters.update((c,known[i]))
            rows.append(v + [-x for x in prefix]+[-1])
        prefix[ord(c)-65] += 1
    mask = sorted(ord(c)-65 for c in letters)
    rhs = [0]*len(rows)
    _,_,basis = solve_linear_mod_p(rows,rhs,13)
    rng = Random(20478)
    for iteration in range(attempts):
        coefficients = [rng.randrange(13) for _ in basis]
        r = [sum(c*v[i] for v,c in zip(basis,coefficients))%13 for i in range(53)]
        bins = defaultdict(list)
        for i in mask:
            bins[r[i]].append(i)
        if any(len(b)>2 for b in bins.values()):
            continue
        extra = []
        for b in bins.values():
            if len(b)==2:
                row=[0]*53
                row[b[0]]=row[b[1]]=1
                extra.append(row)
        ok, parity,_ = solve_linear_mod_p(rows+extra,rhs+[1]*len(extra),2)
        if not ok:
            continue
        vals = [x if x%2==b else x+13 for x,b in zip(r,parity)]
        ranks={chr(i+65):vals[i] for i in mask}
        unused_values=iter(sorted(set(range(26))-set(ranks.values())))
        for c in STD_ALPHABET:
            if c not in ranks:
                ranks[c]=next(unused_values)
        alphabet="".join(sorted(ranks,key=ranks.get))
        weights,phase=vals[26:52],vals[52]
        plain=[]
        for c in cipher:
            plain.append(alphabet[(sign*(ranks[c]-phase))%26])
            phase=(phase+weights[ord(c)-65])%26
        assert all(plain[i]==p for i,p in known.items())
        # Encrypt the reconstructed plaintext using only its past outputs.
        phase=vals[52]
        rebuilt=[]
        for p in plain:
            c=alphabet[(sign*ranks[p]+phase)%26]
            rebuilt.append(c)
            phase=(phase+weights[ord(c)-65])%26
        assert "".join(rebuilt)==cipher
        return dict(status="consistent; fitted using both cribs", alphabet=alphabet,
                    weight_by_az=weights, initial_shift=vals[52], attempts=iteration+1,
                    example_plaintext="".join(plain))
    return dict(status="unknown; witness search exhausted", attempts=attempts)


def check(cipher, known, source, sign):
    grouped = transitions(cipher, known, source)
    pairs = [(event, a, b) for event, rows in grouped.items() for a, b in combinations(rows, 2)]
    result = {}
    for name, alphabet in (("STD", STD_ALPHABET), ("KRYPTOS", KRYPTOS_ALPHABET)):
        ranks = {c: i for i, c in enumerate(alphabet)}
        for event, a, b in pairs:
            shifts = [increment(row, ranks, sign) % 26 for row in (a, b)]
            if shifts[0] != shifts[1]:
                result[name] = dict(status="excluded", event=event, starts=[a[0]+1,b[0]+1], increments=shifts)
                break
        else:
            result[name] = dict(status="locally compatible")

    if source=="cipher":
        result["free"]=unrestricted_cipher_fit(cipher,known,sign)
    else:
        # For a repeated plaintext digraph its ciphertext rank difference must
        # also repeat. If only one ciphertext digraph is a doublet, impossible.
        for _,a,b in pairs:
            if a[3:]==b[3:] and ((a[1]==a[2]) != (b[1]==b[2])):
                result["free"]=dict(status="excluded even with separate arbitrary input/output alphabets",
                                    starts=[a[0]+1,b[0]+1], plaintext_pair="".join(a[3:]),
                                    ciphertext_pairs=["".join(a[1:3]),"".join(b[1:3])])
                break
        else:
            result["free"]=dict(status="unknown")
    return result


def synthetic(source, sign, rng):
    letters = list(STD_ALPHABET)
    rng.shuffle(letters)
    ranks = {c:i for i,c in enumerate(letters)}
    weights = {c:rng.randrange(26) for c in letters}
    phase = rng.randrange(26)
    plain = [rng.choice(letters) for _ in K4_CIPHERTEXT]
    cipher = []
    for p in plain:
        cipher.append(letters[(sign*ranks[p]+phase)%26])
        phase = (phase + weights[cipher[-1] if source == "cipher" else p])%26
    seen = {i:plain[i] for i in CRIB_CHARS}
    for event, rows in transitions(cipher, seen, source).items():
        assert all(increment(row, ranks, sign)%26 == weights[event] for row in rows)


def main():
    rng = Random(260712)
    report = {}
    for source in ("cipher","plain"):
        for sign in (1,-1):
            for _ in range(100):
                synthetic(source, sign, rng)
            name = f"{source}/{sign:+}"
            report[name] = check(K4_CIPHERTEXT, CRIB_CHARS, source, sign)
            print(name, report[name]["free"]["status"], flush=True)
    rng = Random(120716)
    null_witnesses = {1:0,-1:0}
    for _ in range(199):
        shuffled = "".join(rng.sample(K4_CIPHERTEXT,len(K4_CIPHERTEXT)))
        for sign in null_witnesses:
            witness = unrestricted_cipher_fit(shuffled,CRIB_CHARS,sign,attempts=2000)
            null_witnesses[sign] += "example_plaintext" in witness
    payload = dict(positives=400, cases=report, shuffle_seed=120716, shuffles=199,
                   shuffle_attempt_limit=2000, witnessed_shuffle_lower_bounds=null_witnesses)
    Path(__file__).with_name("feedback_dial_results.json").write_text(json.dumps(payload, indent=2)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
