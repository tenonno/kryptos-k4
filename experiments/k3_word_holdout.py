"""K3 word-derived keys. Run fit FILE then score FILE from the repository root."""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import re

import numpy as np

from experiments.panel_berlin_prediction import ALPHABETS, SIZE, TRAIN, TRAIN_START
from k4.data import K4_CIPHERTEXT
from k4.k123 import build_k123_payload


def words():
    k3 = build_k123_payload()["k3"]
    tokens = re.findall("[A-Z]+", k3["readable_plaintext"])
    assert "".join(tokens) == k3["plaintext"] and tokens[-6:] == ["X", "CAN", "YOU", "SEE", "ANYTHING", "Q"]
    return tokens


def pattern(tokens, start, direction, alphabet, feature):
    """Return one word-value per token, its expanded stream, and matching chunks."""
    short, expanded, groups = [], [], []
    while len(expanded) < SIZE or len(short) < SIZE:
        w = tokens[(start + direction * len(short)) % len(tokens)]
        if feature == "length":
            v = len(w)
        else:
            v = alphabet.index(w[0] if feature == "initial" else w[-1])
        short.append(v)
        begin = len(expanded)
        if begin < SIZE:
            end = min(SIZE, begin + len(w))
            groups.append(list(range(begin, end)))
            expanded.extend([v] * (end - begin))
    return np.array(short), np.array(expanded), groups


def streams(text):
    token_list = words()
    index = np.arange(SIZE)
    for keep_marks, direction, alphabet in product((True, False), (1, -1), ALPHABETS):
        tokens = token_list if keep_marks else [w for w in token_list if w not in ("X", "Q")]
        cipher = np.array([alphabet.index(c) for c in text])
        letters = np.frombuffer(alphabet.encode(), dtype=np.uint8)
        for start, feature in product(range(len(tokens)), ("initial", "final", "length")):
            anchor = start == (0 if direction == 1 else len(tokens)-1)
            short, expanded, groups = pattern(tokens, start, direction, alphabet, feature)
            variants = [("one_per_word", cipher, short), ("repeat_for_length", cipher, expanded)]
            for alternate in (False, True):
                # A shortened last group is reversed only over cells that exist.
                route = [i for j, g in enumerate(groups)
                         for i in (g[::-1] if not alternate or j % 2 == 0 else g)]
                variants.append(("reverse_chunks", cipher[route], expanded))
            # A single K3 word, repeated as the entire key. Use just one
            # feature iteration for this model; duplicated settings are counted below.
            if feature == "initial":
                keyword = np.array([alphabet.index(c) for c in tokens[start]])
                variants.append(("repeat_single_word", cipher, keyword[index % len(keyword)]))
            for family, ct, key in variants:
                rows = np.stack(((ct-key) % 26, (ct+key) % 26, (key-ct) % 26))
                yield family, anchor, letters[rows]


def fit(text, target=TRAIN):
    records = {}
    goal = np.frombuffer(target.encode(), dtype=np.uint8)
    for family, anchor, rows in streams(text):
        hits = (rows[:, TRAIN_START:TRAIN_START+len(goal)] == goal).sum(axis=1)
        for scope in (("all_starts", "edge_only") if anchor else ("all_starts",)):
            name = f"{family}/{scope}"
            record = records.setdefault(name, dict(settings=0, best=-1, ties=0, messages=set()))
            record["settings"] += len(rows)
            best = int(hits.max())
            if best < record["best"]:
                continue
            if best > record["best"]:
                record.update(best=best, ties=0, messages=set())
            winners = rows[hits == best]
            record["ties"] += len(winners)
            record["messages"].update(r.tobytes().decode() for r in winners)
    for record in records.values():
        record["messages"] = sorted(record["messages"])
    return dict(cipher_hash=sha256(text.encode()).hexdigest(), families=records)


def score(frozen, position, word):
    assert frozen["cipher_hash"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    report = {}
    pools = {}
    for name, record in frozen["families"].items():
        pool = {m[position:position+len(word)] for m in record["messages"]}
        agreements = [sum(a == b for a,b in zip(w, word)) for w in pool]
        assert all(sum(a == b for a,b in zip(m[TRAIN_START:], TRAIN)) == record["best"]
                   for m in record["messages"])
        report[name] = dict(settings=record["settings"], train_best=record["best"],
                            tied_settings=record["ties"], distinct_predictions=len(pool),
                            max_holdout=max(agreements), exact_predictions=agreements.count(len(word)))
        pools.setdefault(name.split("/")[1], set()).update(pool)
    raw = np.frombuffer(word.encode(), dtype=np.uint8)
    rng = np.random.default_rng(33674)
    shuffled = rng.permuted(np.tile(raw, (9999, 1)), axis=1)
    nulls = {}
    for scope, pool in {**pools, "combined": set.union(*pools.values())}.items():
        encoded = np.array([list(w.encode()) for w in sorted(pool)], dtype=np.uint8)
        def best(targets):
            return (encoded[None,:,:] == targets[:,None,:]).sum(axis=2).max(axis=1)
        observed = int(best(raw[None])[0])
        null = np.concatenate([best(shuffled[i:i+32]) for i in range(0, len(shuffled), 32)])
        nulls[scope] = dict(predictions=len(encoded), observed=observed, trials=len(null),
                            at_least=int((null >= observed).sum()))
    return dict(families=report, shuffle_comparison=nulls)


def control():
    # Encrypt scalar-wise with a nonterminal starting token, backwards word
    # traversal and alternating chunk reversal. Verify full planted message is
    # returned by training-only selection. Synthetic crib differs from K4's.
    rng = np.random.default_rng(46321)
    text = list(rng.choice(list(ALPHABETS[0]), SIZE))
    training = "WINDOWFRAME"
    text[TRAIN_START:TRAIN_START+len(training)] = training
    tokens = words()
    ct = []
    j = 0
    while len(ct) < SIZE:
        w = tokens[(12-j) % len(tokens)]
        block = text[len(ct):len(ct)+len(w)]
        if j % 2 == 0:
            block = block[::-1]
        ct.extend(chr(65+(ord(c)-65+len(w)) % 26) for c in block)
        j += 1
    winners = fit("".join(ct), training)["families"]["reverse_chunks/all_starts"]
    assert winners["best"] == len(training) and "".join(text) in winners["messages"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        control()
        args.snapshot.write_text(json.dumps(fit(K4_CIPHERTEXT)), encoding="utf-8")
        print("Frozen SHA-256", sha256(args.snapshot.read_bytes()).hexdigest())
    else:
        from k4.data import CRIBS
        print(json.dumps(score(json.loads(args.snapshot.read_text(encoding="utf-8")), 21, CRIBS[21]), indent=2))
