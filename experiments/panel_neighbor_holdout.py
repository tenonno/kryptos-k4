"""Physical-neighbor plaintext feedback. Run fit SNAPSHOT, then score SNAPSHOT.

Missing neighbor => independent boundary letter, or one shared boundary letter.
At other cells P = a*C + b*P_neighbor (mod 26). Snapshot stores the root
equations for every exact training fit so scoring cannot refit a model.
"""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from experiments.panel_berlin_prediction import (
    ALPHABETS, COLS, ROWS, SIZE, TRAIN, TRAIN_START, column_routes, sources,
)
from k4.data import K4_CIPHERTEXT


DIRECTIONS = {"left": (0, -1), "up": (-1, 0), "up_left": (-1, -1), "up_right": (-1, 1)}
SIGNS = ((1, 1), (1, -1), (-1, 1))


def neighbors(delta):
    cells = {cell: i for i, cell in enumerate(zip(ROWS, COLS))}
    return [cells.get((r + delta[0], c + delta[1])) for r, c in zip(ROWS, COLS)]


def equations(cipher, parents, a, b, shared):
    # Represent every P as sign * boundary_letter[root] + offset.
    rows = []
    for i, parent in enumerate(parents):
        if parent is None:
            rows.append((0 if shared else i, 1, 0))
        else:
            assert parent < i
            root, sign, offset = rows[parent]
            rows.append((root, b * sign, (a * cipher[i] + b * offset) % 26))
    return rows


def extend(rows, values, fixed):
    fixed = dict(fixed)
    for (root, sign, offset), val in zip(rows, values, strict=True):
        seed = sign * (val - offset) % 26
        if fixed.setdefault(root, seed) != seed:
            return None
    return fixed


def fit(text):
    routes = column_routes(sources())
    fits = []
    counts = Counter()
    for (direction, delta), (route, name), alphabet in product(DIRECTIONS.items(), routes.items(), ALPHABETS):
        parents = neighbors(delta)
        raw = [alphabet.index(c) for c in text]
        training = [alphabet.index(c) for c in TRAIN]
        for physical, shared, (a, b) in product((True, False), (True, False), SIGNS):
            if not physical and route == tuple(range(SIZE)):
                continue  # Layer order is identical for the identity route.
            family = direction + ("/shared" if shared else "/free")
            counts[family] += 1
            cipher = raw if physical else [raw[i] for i in route]
            forms = equations(cipher, parents, a, b, shared)
            ordered = [forms[i] for i in route] if physical else forms
            known = extend(ordered[TRAIN_START:TRAIN_START+len(TRAIN)], training, {})
            if known is not None:
                # Normalizing labels to their string representation keeps JSON roundtrips simple.
                fits.append(dict(family=family, route=name, physical=physical, a=a, b=b,
                                 alphabet=alphabet, known=sorted(known.items()), forms=ordered))
    return dict(cipher_sha256=sha256(text.encode()).hexdigest(), counts=counts, fits=fits)


def score(frozen, start, target):
    assert frozen["cipher_sha256"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    results = {family: dict(settings=n, train_exact=0, joint_exact=0,
                            forced_on_survivors=Counter()) for family, n in frozen["counts"].items()}
    rng = np.random.default_rng(41031)
    predictions = set()
    raw = np.frombuffer(target.encode(), dtype=np.uint8)
    shuffles = rng.permuted(np.tile(raw, (9999, 1)), axis=1)
    shuffled_survivors = np.zeros(len(shuffles), dtype=int)
    ranks = {}
    for alphabet in ALPHABETS:
        lookup = np.zeros(128, dtype=np.int16)
        lookup[list(alphabet.encode())] = np.arange(26)
        ranks[alphabet] = lookup[shuffles]
    free_counts = Counter()
    examples = {}
    for fit in frozen["fits"]:
        result = results[fit["family"]]
        result["train_exact"] += 1
        forms = fit["forms"][start:start+len(target)]
        known = dict(fit["known"])
        alphabet = fit["alphabet"]
        allowed = np.ones(len(shuffles), dtype=bool)
        root_values = dict(known)
        for j, (root, sign, offset) in enumerate(forms):
            required = sign * (ranks[alphabet][:, j] - offset) % 26
            if root in root_values:
                allowed &= required == root_values[root]
            else:
                root_values[root] = required
        shuffled_survivors += allowed
        word = "".join(alphabet[(sign * known[root] + offset) % 26] if root in known else "?"
                       for root, sign, offset in forms)
        predictions.add(word)
        # Unknown holdout letters on the same chain may constrain each other,
        # even when no individual letter is determined by training.
        joint = extend(forms, [alphabet.index(c) for c in target], known)
        if joint is not None:
            free_counts[len(joint)-len(known)] += 1
            forced = len(target) - word.count("?")
            result["joint_exact"] += 1
            result["forced_on_survivors"][forced] += 1
            examples.setdefault(forced, word)

    pool = np.array([list(w.encode()) for w in sorted(predictions)], dtype=np.uint8)
    coverage = (pool != ord("?")).sum(axis=1)
    def max_forced(targets):
        correct = (pool[None, :, :] == targets[:, None, :]).sum(axis=2)
        return np.where(correct == coverage, coverage, 0).max(axis=1)

    observed = int(max_forced(raw[None, :])[0])
    null = np.concatenate([max_forced(shuffles[i:i+32]) for i in range(0, len(shuffles), 32)])
    joint_total = sum(s["joint_exact"] for s in results.values())
    return dict(families=results, distinct_predictions=len(pool), survivor_examples=examples,
                best_all_forced_correct=observed, shuffle_trials=len(null),
                shuffled_at_least=int((null >= observed).sum()), extra_roots_on_survivors=free_counts,
                shuffled_with_any_joint=int((shuffled_survivors > 0).sum()),
                shuffled_with_at_least_observed_joint=int((shuffled_survivors >= joint_total).sum()))


def control():
    rng = np.random.default_rng(31481)
    plain = rng.integers(26, size=SIZE).tolist()
    for delta, (a, b), shared in product(DIRECTIONS.values(), SIGNS, (True, False)):
        parents = neighbors(delta)
        assert parents[0] is None
        assert parents[4] is None  # First column below the 4-letter fragment.
        p = [7 if shared and parent is None else plain[i] for i, parent in enumerate(parents)]
        cipher = [0 if j is None else a * (p[i] - b * p[j]) % 26 for i, j in enumerate(parents)]
        forms = equations(cipher, parents, a, b, shared)
        roots = {0 if shared else i: p[i] for i, j in enumerate(parents) if j is None}
        assert extend(forms, p, {}) == roots
        for i, (root, sign, offset) in enumerate(forms):
            assert (roots[root] * sign + offset) % 26 == p[i]
        bad = p.copy()
        i = next(i for i, parent in enumerate(parents) if parent is not None)
        bad[i] = (bad[i]+1) % 26
        assert extend(forms, bad, {}) is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        control()
        args.snapshot.write_text(json.dumps(fit(K4_CIPHERTEXT), separators=(",", ":")), encoding="utf-8")
        print("Snapshot SHA-256", sha256(args.snapshot.read_bytes()).hexdigest())
    else:
        from k4.data import CRIBS
        print(json.dumps(score(json.loads(args.snapshot.read_text(encoding="utf-8")), 21, CRIBS[21]), indent=2))
