"""Fit arbitrary bijections on BERLINCLOCK, then score a separate frozen run.

python -m experiments.k3_window_substitution fit SNAPSHOT
python -m experiments.k3_window_substitution score SNAPSHOT
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from experiments.k3_window_order import routes
from experiments.panel_berlin_prediction import SIZE, TRAIN, TRAIN_START
from k4.data import K4_CIPHERTEXT, STD_ALPHABET


MODES = ("single", "alternate_output", "alternate_source")


def cells(cipher, path, mode):
    result = []
    for i, j in enumerate(path):
        phase = {"single": 0, "alternate_output": i % 2, "alternate_source": j % 2}[mode]
        result.append((phase, cipher[j]))
    return result


def extend(cells_, word, existing=()):
    forward = {(table, c): p for table, c, p in existing}
    inverse = {(table, p): c for table, c, p in existing}
    for (table, c), p in zip(cells_, word, strict=True):
        if forward.setdefault((table, c), p) != p or inverse.setdefault((table, p), c) != c:
            return None
    return [(table, c, p) for (table, c), p in sorted(forward.items())]


def fit(cipher, start, word):
    paths = routes()
    fits = []
    for path, name in paths.items():
        for mode in MODES:
            sample = cells(cipher, path, mode)[start:start+len(word)]
            mapping = extend(sample, word)
            if mapping is not None:
                fits.append(dict(route=name, mode=mode, mapping=mapping))
    return dict(routes=len(paths), cipher_hash=sha256(cipher.encode()).hexdigest(), fits=fits)


def matches_by_equality(observations, targets):
    # Independent criterion: within one table, C_i == C_j iff P_i == P_j.
    # Handles held-out repeats and one-to-one restrictions on unused entries.
    valid = np.ones(len(targets), dtype=bool)
    for i, j in combinations(range(len(observations)), 2):
        t, c = observations[i]
        u, d = observations[j]
        if t == u:
            valid &= (targets[:, i] == targets[:, j]) == (c == d)
    return valid


def score(frozen, start, target):
    assert frozen["cipher_hash"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    paths = {tuple(name): path for path, name in routes().items()}
    fits = {(tuple(f["route"]), f["mode"]): f["mapping"] for f in frozen["fits"]}
    results = {m:dict(settings=len(paths), train_exact=0, joint_exact=0,
                      coverage_on_train=Counter(), coverage_on_joint=Counter()) for m in MODES}
    rng = np.random.default_rng(336212)
    true = np.frombuffer(target.encode(), dtype=np.uint8)
    shuffles = rng.permuted(np.tile(true,(9999,1)),axis=1)
    holdouts = np.vstack((true,shuffles))
    train = np.tile(np.frombuffer(TRAIN.encode(),dtype=np.uint8), (len(holdouts),1))
    targets = np.hstack((train,holdouts))
    survivors = np.zeros(len(holdouts),dtype=np.int32)
    best_forced = np.zeros_like(survivors)
    examples = {}
    for name, path in paths.items():
        for mode, result in results.items():
            layout = cells(K4_CIPHERTEXT,path,mode)
            sample = layout[TRAIN_START:TRAIN_START+len(TRAIN)]
            seen = fits.get((name,mode))
            assert bool(matches_by_equality(sample, train[:1])[0]) == (seen is not None)
            if seen is None:
                continue
            result["train_exact"] += 1
            test = layout[start:start+len(target)]
            mapping = {(t,c):p for t,c,p in seen}
            prediction = "".join(mapping.get(cell,"?") for cell in test)
            coverage = len(target)-prediction.count("?")
            result["coverage_on_train"][coverage] += 1
            valid = matches_by_equality(sample+test,targets)
            assert bool(valid[0]) == (extend(test,target,seen) is not None)
            survivors += valid
            best_forced = np.maximum(best_forced, valid * coverage)
            if valid[0]:
                result["joint_exact"] += 1
                result["coverage_on_joint"][coverage] += 1
                examples.setdefault(coverage,prediction)
    return dict(families=results, survivor_examples=examples, shuffle_trials=len(shuffles),
                shuffles_with_any_joint=int((survivors[1:]>0).sum()),
                shuffles_with_at_least_observed_count=int((survivors[1:]>=survivors[0]).sum()),
                best_forced_among_joint=int(best_forced[0]),
                shuffles_with_at_least_observed_forced=int((best_forced[1:]>=best_forced[0]).sum()))


def control():
    # Plant full permutation alphabets and independently encrypt in each order.
    rng = np.random.default_rng(11336)
    path, name = next(iter(routes().items()))
    plain = list(rng.choice(list(STD_ALPHABET),SIZE))
    word = "REFERENCING"
    plain[TRAIN_START:TRAIN_START+len(word)] = word
    for mode in MODES:
        tables = [rng.permutation(list(STD_ALPHABET)) for _ in range(2)]
        cipher = [""]*SIZE
        for i,j in enumerate(path):
            t = (i % 2 if mode == "alternate_output" else j % 2) if mode != "single" else 0
            cipher[j] = tables[t][STD_ALPHABET.index(plain[i])]
        text = "".join(cipher)
        frozen = fit(text,TRAIN_START,word)
        model = next(f for f in frozen["fits"] if f["mode"] == mode and f["route"] == name)
        assert extend(cells(text,path,mode), "".join(plain),model["mapping"]) is not None
    assert extend([(0,"X"),(0,"Y")],"AA") is None
    assert extend([(0,"X"),(0,"X")],"AB") is None
    assert extend([(0,"X"),(1,"X")],"AB") is not None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","score"))
    parser.add_argument("snapshot",type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        control()
        args.snapshot.write_text(json.dumps(fit(K4_CIPHERTEXT,TRAIN_START,TRAIN)),encoding="utf-8")
        print("Frozen SHA-256",sha256(args.snapshot.read_bytes()).hexdigest())
    else:
        from k4.data import CRIBS
        print(json.dumps(score(json.loads(args.snapshot.read_text(encoding="utf-8")),21,CRIBS[21]),indent=2))
