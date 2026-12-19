"""Reuse the exact K3 rotation route on linear 97-cell windows.

python -m experiments.k3_window_order fit SNAPSHOT
python -m experiments.k3_window_order score SNAPSHOT
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.panel_berlin_prediction import ALPHABETS, SIZE, TRAIN, TRAIN_START
from k4.data import K4_CIPHERTEXT
from k4.k123 import K1_KEY, K2_KEY, decrypt_k3_steps


def routes():
    k3 = decrypt_k3_steps()
    order = [v["orig"] for row in k3["steps"][-1]["grid"] for v in row]
    assert "".join(k3["ciphertext"][j] for j in order) == k3["plaintext"]
    result = {}
    for name, grid in (("cipher-window", order), ("plain-window", np.argsort(order).tolist())):
        for start in range(len(grid)-SIZE+1):
            path = [j-start for j in grid if start <= j < start+SIZE]
            assert sorted(path) == list(range(SIZE))
            for orientation, seq in (("read", path), ("write", np.argsort(path).tolist())):
                result.setdefault(tuple(seq), [name, start, orientation])
    return result


def fit(cipher, training=TRAIN):
    paths = routes()
    train = slice(TRAIN_START, TRAIN_START+len(training))
    fits = []
    counts = Counter()
    fixed = dict(settings=0, exact=0, best=-1, winners=set())
    for alphabet in ALPHABETS:
        raw = np.array([alphabet.index(c) for c in cipher])
        expected = np.array([alphabet.index(c) for c in training])
        letters = np.frombuffer(alphabet.encode(), dtype=np.uint8)
        for path, name in paths.items():
            r = np.array(path)
            ct = raw[r]
            for phase in ("plaintext", "ciphertext"):
                indices = np.arange(SIZE) if phase == "plaintext" else r
                for word in (K1_KEY, K2_KEY):
                    key = np.array([alphabet.index(c) for c in word])[indices % len(word)]
                    for plain in ((ct-key)%26, (ct+key)%26, (key-ct)%26):
                        n = int((plain[train] == expected).sum())
                        fixed["settings"] += 1
                        fixed["exact"] += int(n == len(training))
                        if n > fixed["best"]:
                            fixed.update(best=n, winners=set())
                        if n == fixed["best"]:
                            fixed["winners"].add(letters[plain].tobytes().decode())
                for sign, period in product((1, -1), range(1, 11)):
                    # P = sign*C + key[slot]. Negating an unrestricted key is redundant.
                    counts[period] += 1
                    key = [-1]*period
                    slots = indices[train] % period
                    for slot, req in zip(slots, (expected-sign*ct[train]) % 26):
                        if key[slot] not in (-1, req):
                            break
                        key[slot] = int(req)
                    else:
                        fits.append([name, phase, alphabet, sign, key])
    fixed["winners"] = sorted(fixed["winners"])
    return dict(digest=sha256(cipher.encode()).hexdigest(), routes=len(paths),
                settings=counts, fixed=fixed, fits=fits)


def prediction(text, name, phase, alphabet, sign, key, paths, positions):
    r = paths[tuple(name)]
    slots = [(i if phase=="plaintext" else r[i]) % len(key) for i in positions]
    base = [sign*alphabet.index(text[r[i]]) for i in positions]
    word = "".join(alphabet[(v+key[s])%26] if key[s]>=0 else "?" for v,s in zip(base,slots))
    return word, slots, base


def score(frozen, start, target):
    assert frozen["digest"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    paths = {tuple(n): p for p,n in routes().items()}
    periods = {p:dict(settings=n, train_exact=0, joint=0, coverage_on_joint=Counter())
               for p,n in frozen["settings"].items()}
    # The shortest period that can fit training is designated before validation.
    shortest = min((len(f[-1]) for f in frozen["fits"]), default=None)
    pools = {"shortest":set(), "all":set()}
    for name, phase, alphabet, sign, key in frozen["fits"]:
        p = len(key)
        stats = periods[str(p)]
        stats["train_exact"] += 1
        params = (K4_CIPHERTEXT,name,phase,alphabet,sign,key,paths)
        assert prediction(*params, range(TRAIN_START, TRAIN_START+len(TRAIN)))[0] == TRAIN
        word,slots,base = prediction(*params, range(start,start+len(target)))
        pools["all"].add(word)
        if p == shortest:
            pools["shortest"].add(word)
        complete = key.copy()
        for ch,s,v in zip(target,slots,base):
            required = (alphabet.index(ch)-v)%26
            if complete[s] not in (-1, required):
                break
            complete[s] = required
        else:
            stats["joint"] += 1
            stats["coverage_on_joint"][len(word)-word.count("?")] += 1

    rng = np.random.default_rng(33697)
    raw = np.frombuffer(target.encode(),dtype=np.uint8)
    shuffled = rng.permuted(np.tile(raw,(9999,1)),axis=1)
    report = {}
    for label,words in pools.items():
        if not words:
            continue
        pool = np.array([list(w.encode()) for w in sorted(words)],dtype=np.uint8)
        coverage = (pool != ord("?")).sum(axis=1)
        def best(targets):
            hits = (pool[None,:,:] == targets[:,None,:]).sum(axis=2)
            return np.where(hits==coverage,coverage,0).max(axis=1)
        high = int(best(raw[None])[0])
        null = np.concatenate([best(shuffled[i:i+32]) for i in range(0,len(shuffled),32)])
        report[label] = dict(predictions=len(words), coverage_range=[int(coverage.min()),int(coverage.max())],
                             best_fully_correct_coverage=high, max_positional_matches=int((pool==raw).sum(axis=1).max()),
                             shuffled_at_least=int((null>=high).sum()), trials=len(null))
    fixed = frozen["fixed"]
    preds = {w[start:start+len(target)] for w in fixed["winners"]}
    return dict(routes=frozen["routes"], periods=periods, shortest=shortest, heldout=report,
                fixed=dict(settings=fixed["settings"], exact=fixed["exact"], best=fixed["best"],
                           predictions=len(preds), max_holdout=max(sum(c==t for c,t in zip(w,target)) for w in preds)))


def control():
    paths = routes()
    rng = np.random.default_rng(418)
    plain = rng.integers(26,size=SIZE)
    word = "HIDDENTRACK"
    plain[TRAIN_START:TRAIN_START+len(word)] = [ord(c)-65 for c in word]
    route, name = next(iter(paths.items()))
    key = [3,7,19]
    cipher = [""]*SIZE
    for i,j in enumerate(route):
        cipher[j] = chr(65+(key[j%3]-plain[i])%26)
    text = "".join(cipher)
    fitted = fit(text,word)
    assert [name,"ciphertext",ALPHABETS[0],-1,key] in fitted["fits"]
    recovered = prediction(text,name,"ciphertext",ALPHABETS[0],-1,key,{tuple(name):route},range(SIZE))[0]
    assert recovered == "".join(chr(v+65) for v in plain)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("snapshot",type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        control()
        args.snapshot.write_text(json.dumps(fit(K4_CIPHERTEXT)),encoding="utf-8")
        print("Frozen SHA-256",sha256(args.snapshot.read_bytes()).hexdigest())
    else:
        from k4.data import CRIBS
        print(json.dumps(score(json.loads(args.snapshot.read_text(encoding="utf-8")),21,CRIBS[21]),indent=2))
