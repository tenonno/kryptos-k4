"""Two-neighbor paper recurrences on the physical K4 cells.

python -m experiments.panel_two_neighbors fit SNAPSHOT
python -m experiments.panel_two_neighbors score SNAPSHOT

P = C + hsign*horizontal + vsign*vertical, modulo 26. For each
direction independently, the neighbor is a plaintext or ciphertext letter.
An absent horizontal or vertical neighbor supplies its own fixed seed.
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


GRID = dict(zip(zip(ROWS, COLS), range(SIZE)))
KEYS = np.array(list(product(range(26), repeat=2)), dtype=np.int32)
FAMILIES = ("CC", "CP", "PC", "PP")  # horizontal, vertical


def geometry(horizontal, vertical):
    order = sorted(range(SIZE), key=lambda i: (-vertical*ROWS[i], -horizontal*COLS[i]))
    hp = [GRID.get((r, c+horizontal)) for r, c in zip(ROWS, COLS)]
    vp = [GRID.get((r+vertical, c)) for r, c in zip(ROWS, COLS)]
    return order, hp, vp


def forms(cipher, layout, family, hs, vs):
    # Three evaluations in parallel: constant and the two seed coefficients.
    order, hp, vp = layout
    raw = np.zeros((SIZE, 3), dtype=np.int32)
    raw[:, 0] = cipher
    out = raw.copy()
    hvalues = raw if family[0] == "C" else out
    vvalues = raw if family[1] == "C" else out
    for i in order:
        left = (0, 1, 0) if hp[i] is None else hvalues[hp[i]]
        above = (0, 0, 1) if vp[i] is None else vvalues[vp[i]]
        for j in range(3):
            out[i, j] = (raw[i, j] + hs*left[j] + vs*above[j]) % 26
    return out


def control():
    # Independent forward encryption with explicit coordinate loops and scalar
    # boundary values. Test corner fragments and nonzero seeds in every family.
    rng = np.random.default_rng(41313)
    plain = rng.integers(26, size=SIZE).tolist()
    for h, v, hs, vs, family in product((-1, 1), (-1, 1), (-1, 1), (-1, 1), FAMILIES):
        ct = {}
        for r in sorted(set(ROWS), reverse=(v == 1)):
            for c in sorted(set(COLS), reverse=(h == 1)):
                if (r, c) not in GRID:
                    continue
                def neighbor(cell, kind, seed):
                    if cell not in GRID:
                        return seed
                    return ct[cell] if kind == "C" else plain[GRID[cell]]
                ct[r, c] = (plain[GRID[r, c]] - hs*neighbor((r, c+h), family[0], 17)
                            - vs*neighbor((r+v, c), family[1], 4)) % 26
        ordered = [ct[r, c] for r, c in zip(ROWS, COLS)]
        result = forms(ordered, geometry(h, v), family, hs, vs)
        assert ((result @ [1, 17, 4]) % 26).tolist() == plain


def fit(text):
    routes = column_routes(sources())
    families = {f: dict(settings=0, best=-1, ties=0, exact=0, messages=set()) for f in FAMILIES}
    layouts = [geometry(h, v) for h, v in product((-1, 1), repeat=2)]
    identity = list(range(SIZE))
    train = slice(TRAIN_START, TRAIN_START+len(TRAIN))
    for alphabet in ALPHABETS:
        letters = np.frombuffer(alphabet.encode(), dtype=np.uint8)
        raw = np.array([alphabet.index(c) for c in text])
        expected = np.array([alphabet.index(c) for c in TRAIN])
        for layout, family, hs, vs in product(layouts, FAMILIES, (-1, 1), (-1, 1)):
            # If feedback is applied before reordering, the forms are shared by all routes.
            physical = forms(raw, layout, family, hs, vs)
            for path in routes:
                path = list(path)
                options = [physical[path]]
                if path != identity:
                    options.append(forms(raw[path], layout, family, hs, vs))
                for matrix in options:
                    s = families[family]
                    m = matrix[train]
                    hits = (((KEYS @ m[:, 1:].T + m[:, 0]) % 26) == expected).sum(axis=1)
                    high = int(hits.max())
                    s["settings"] += len(hits)
                    s["exact"] += int((hits == len(TRAIN)).sum())
                    if high < s["best"]:
                        continue
                    if high > s["best"]:
                        s.update(best=high, ties=0, messages=set())
                    winners = KEYS[hits == high]
                    s["ties"] += len(winners)
                    values = (winners @ matrix[:, 1:].T + matrix[:, 0]) % 26
                    s["messages"].update(row.tobytes().decode() for row in letters[values])
    for s in families.values():
        s["messages"] = sorted(s["messages"])
    return dict(input_hash=sha256(text.encode()).hexdigest(), routes=len(routes), families=families)


def score(frozen, start, word):
    assert frozen["input_hash"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    actual = np.frombuffer(word.encode(), dtype=np.uint8)
    rng = np.random.default_rng(43231)
    shuffled = rng.permuted(np.tile(actual, (9999, 1)), axis=1)
    report = {}
    combined = set()
    for family, stats in frozen["families"].items():
        assert all(sum(a == b for a, b in zip(text[TRAIN_START:], TRAIN)) == stats["best"]
                   for text in stats["messages"])
        words = {text[start:start+len(word)] for text in stats["messages"]}
        combined.update(words)
        hist = Counter(sum(a == b for a, b in zip(w, word)) for w in words)
        report[family] = {k: val for k, val in stats.items() if k != "messages"}
        report[family].update(distinct_predictions=len(words), holdout_histogram=dict(sorted(hist.items())))
    pool = np.array([list(w.encode()) for w in sorted(combined)], dtype=np.uint8)
    def best(targets):
        return (targets[:, None, :] == pool[None, :, :]).sum(axis=2).max(axis=1)
    maximum = int(best(actual[None])[0])
    null = np.concatenate([best(shuffled[i:i+32]) for i in range(0, len(shuffled), 32)])
    return dict(routes=frozen["routes"], families=report, distinct_predictions=len(pool),
                max_holdout=maximum, shuffles=len(null), shuffled_at_least=int((null >= maximum).sum()))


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
