"""Test free 1..10-letter autokey primers on K3-derived 97-cell routes.

Run fit SNAPSHOT then score SNAPSHOT with python -m experiments.k3_window_autokey.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.k3_window_order import routes
from experiments.panel_berlin_prediction import ALPHABETS, SIZE, TRAIN, TRAIN_START
from k4.data import K4_CIPHERTEXT


MODES = ((1, -1), (1, 1), (-1, 1))


def forms(ct, lag, family, a, b):
    """P[i] = offset[i] + coeff[i]*primer[i % lag] (mod 26)."""
    offset = a * ct.copy()
    coeff = np.full(SIZE, b, dtype=int)
    if family == "CT":
        offset[:, lag:] += b * ct[:, :-lag]
        coeff[lag:] = 0
    else:
        for i in range(lag, SIZE):
            offset[:, i] += b * offset[:, i-lag]
            coeff[i] = b * coeff[i-lag]
    return offset % 26, coeff


def infer(offset, coeff, slot, goal, seed):
    key = list(seed)
    for value, base, sign, col in zip(goal, offset, coeff, slot, strict=True):
        if sign == 0:
            if (value-base) % 26:
                return None
        else:
            required = int((value-base)*sign % 26)
            if key[col] not in (-1, required):
                return None
            key[col] = required
    return key


def layouts(raw, paths, before):
    if before:
        return raw[None, :], paths
    return raw[paths], np.broadcast_to(np.arange(SIZE), paths.shape)


def fit(text, training=TRAIN):
    names = routes()
    paths = np.array(list(names))
    span = slice(TRAIN_START, TRAIN_START+len(training))
    fits = []
    counts = Counter()
    for alpha_id, alphabet in enumerate(ALPHABETS):
        raw = np.array([alphabet.index(c) for c in text])
        goal = [alphabet.index(c) for c in training]
        for before, family, (a,b), lag in product((True,False), ("CT","PT"), MODES, range(1,11)):
            ct, indices = layouts(raw, paths, before)
            base, sign = forms(ct, lag, family, a, b)
            positions = indices[:, span]
            row_ids = np.zeros(len(paths),int) if before else np.arange(len(paths))
            offsets = base[row_ids[:,None], positions]
            signs = sign[positions]
            slots = positions % lag
            counts[family] += len(paths)
            for i in range(len(paths)):
                key = infer(offsets[i], signs[i], slots[i], goal, [-1]*lag)
                if key is not None:
                    fits.append([i, alpha_id, before, family, a, b, key])
    return dict(digest=sha256(text.encode()).hexdigest(), route_names=list(names.values()), counts=counts, fits=fits)


def score(frozen, start, target):
    assert frozen["digest"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    paths = {tuple(n):np.array(p) for p,n in routes().items()}
    report = {}
    for family, count in frozen["counts"].items():
        report[family] = dict(settings=count, train_by_lag=Counter(), joint_exact=0,
                              coverage=Counter(), max_matches=0, shortest_examples={})
    pools = {"CT":set(), "PT":set()}
    for i, aid, before, family, a, b, key in frozen["fits"]:
        path = paths[tuple(frozen["route_names"][i])]
        alphabet = ALPHABETS[aid]
        raw = np.array([alphabet.index(c) for c in K4_CIPHERTEXT])
        ct, order = layouts(raw, path[None,:], before)
        lag = len(key)
        base, signs = forms(ct,lag,family,a,b)
        idx = order[0]
        values = [(base[0,j] + signs[j]*key[j%lag]) % 26
                  if signs[j] == 0 or key[j%lag] >= 0 else None for j in idx]
        message = "".join("?" if v is None else alphabet[v] for v in values)
        assert message[TRAIN_START:TRAIN_START+len(TRAIN)] == TRAIN
        word = message[start:start+len(target)]
        positions = idx[start:start+len(target)]
        joint = infer(base[0,positions], signs[positions], positions%lag,
                      [alphabet.index(c) for c in target], key)
        stats = report[family]
        stats["train_by_lag"][lag] += 1
        stats["joint_exact"] += int(joint is not None)
        stats["coverage"][len(word)-word.count("?")] += 1
        stats["max_matches"] = max(stats["max_matches"],sum(c==t for c,t in zip(word,target)))
        stats["shortest_examples"].setdefault(lag,word)
        pools[family].add(word)
    for family, stats in report.items():
        examples = stats.pop("shortest_examples")
        stats["first_shortest_prediction"] = examples[min(examples)] if examples else None
        stats["distinct_predictions"] = len(pools[family])
    return report


def control():
    rng = np.random.default_rng(336107)
    plain = rng.integers(26,size=SIZE)
    key = [7,20,1,3]
    route = np.array(next(iter(routes())))
    for before, family, (a,b) in product((True,False), ("PT","CT"), MODES):
        work = plain.copy()
        if before:
            work[route] = plain
        cipher = []
        for i,p in enumerate(work):
            source = work if family == "PT" else cipher
            k = key[i] if i<len(key) else source[i-len(key)]
            cipher.append(a*(p-b*k) % 26)
        raw = np.array(cipher)
        if not before:
            raw[route] = cipher
        ct, order = layouts(raw,route[None,:],before)
        base, sign = forms(ct,len(key),family,a,b)
        idx = order[0]
        slots = idx % len(key)
        assert infer(base[0,idx],sign[idx],slots,plain,[-1]*len(key)) == key
        assert np.array_equal((base[0,idx]+sign[idx]*np.array(key)[slots])%26, plain)
        # Enumerate all 26 values independently for each chain on a short span.
        sample = idx[63:74]
        observed = plain[63:74]
        learned = infer(base[0,sample],sign[sample],sample%len(key),observed,[-1]*len(key))
        for col in range(len(key)):
            mask = sample % len(key) == col
            options = [v for v in range(26) if np.all((base[0,sample[mask]]+sign[sample[mask]]*v)%26 == observed[mask])]
            assert options == (list(range(26)) if learned[col] < 0 else [learned[col]])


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
