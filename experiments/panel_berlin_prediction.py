"""Run from the project root: python -m experiments.panel_berlin_prediction fit|score FILE

fit freezes full messages, including '?' for unforced letters. Only the separate
score command reads the validation crib. FILE is the same snapshot in both calls.
"""

import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np

from k4.data import K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET
from k4.k123 import K1_KEY, K2_KEY, K3_CIPHERTEXT_RAW, decrypt_k3_steps
from k4.sculpture_layout import CIPHER_PANEL_ROWS


TRAIN_START = 63
TRAIN = "BERLINCLOCK"
WIDTH = len(CIPHER_PANEL_ROWS[-1])
PREFIX = CIPHER_PANEL_ROWS[-4].split("?")[-1]
OFFSET = WIDTH - len(PREFIX)
SIZE = len(K4_CIPHERTEXT)
ROWS, COLS = zip(*(divmod(i + OFFSET, WIDTH) for i in range(SIZE)))
ALPHABETS = (STD_ALPHABET, KRYPTOS_ALPHABET)


def sources():
    return {"carved": K3_CIPHERTEXT_RAW.rstrip("?")[-WIDTH:],
            "decoded": decrypt_k3_steps()["plaintext"][-WIDTH:]}


def column_routes(strips):
    # Read the extant cells in each column. A shared rank can alternatively be
    # read by rows (Myszkowski). Ties in ordinary ranking go left to right.
    routes = {tuple(range(SIZE)): "carved order"}
    for (source, strip), alphabet, tied_rows, descending in product(
        strips.items(), ALPHABETS, (False, True), (False, True)
    ):
        ranks = [alphabet.index(ch) for ch in strip]
        def order(i):
            col = COLS[i]
            rank = -ranks[col] if descending else ranks[col]
            return (rank, ROWS[i], col) if tied_rows else (rank, col, ROWS[i])
        path = sorted(range(SIZE), key=order)
        inverse = sorted(range(SIZE), key=path.__getitem__)
        for label, traversal in (("read", path), ("write", inverse)):
            name = f"{source}/{alphabet[:3]}/tied_rows={tied_rows}/descending={descending}/{label}"
            routes.setdefault(tuple(traversal), name)
    return routes


def seeded_stream_values(sequence, seed, sign, plain_feedback):
    previous = list(seed)
    for i, cipher in enumerate(sequence):
        value = (cipher + sign * previous[i]) % 26
        previous.append(value if plain_feedback else cipher)
        yield value


def infer_unseeded(sequence, positions, training, sign):
    # Each chain has one free initial plaintext symbol. Every later symbol is
    # affine in that symbol with coefficient +1 or -1 (both invertible mod 26).
    offsets = [0] * WIDTH
    factors = [1] * WIDTH
    for i in range(WIDTH, len(sequence)):
        offsets.append((sequence[i] + sign * offsets[i-WIDTH]) % 26)
        factors.append(sign * factors[i-WIDTH])
    seeds = {}
    for i, value in zip(positions, training):
        root = (factors[i] * (value - offsets[i])) % 26
        if seeds.setdefault(i % WIDTH, root) != root:
            return None
    return [(offsets[i] + factors[i] * seeds[i % WIDTH]) % 26 if i % WIDTH in seeds else None
            for i in range(len(sequence))]


def fit(ciphertext, training=TRAIN):
    strips = sources()
    routes = column_routes(strips)
    families = {}
    def record(family, label, message):
        stats = families.setdefault(family, dict(tried=0, exact=0, best=-1, winners=[]))
        stats["tried"] += 1
        if message is None:
            return
        matches = sum(a == b for a, b in zip(message[TRAIN_START:], training))
        stats["exact"] += int(matches == len(training))
        if matches > stats["best"]:
            stats.update(best=matches, winners=[])
        if matches == stats["best"]:
            stats["winners"].append([label, message])

    for route, route_name in routes.items():
        for alphabet in ALPHABETS:
            raw = [alphabet.index(c) for c in ciphertext]
            relative = [raw[i] for i in route]
            train_values = [alphabet.index(c) for c in training]
            for physical in (False, True):
                seq = raw if physical else relative
                out = route if physical else range(SIZE)
                name = f"{route_name} {alphabet[:3]} physical_key={physical}"

                def render(values):
                    return "".join("?" if values[i] is None else alphabet[values[i]] for i in out)

                for first, local, sign in product((0, 1), (False, True), (1, -1)):
                    values = []
                    for i, c in enumerate(seq):
                        word = (K1_KEY, K2_KEY)[(first + ROWS[i]) % 2]
                        j = COLS[i] if local else i
                        values.append((c + sign * alphabet.index(word[j % len(word)])) % 26)
                    record("alternating_keys", f"{name} first={first} column_phase={local} sign={sign}", render(values))

                for sign in (1, -1):
                    for source, strip in strips.items():
                        seed = [alphabet.index(c) for c in strip]
                        for plain_feedback in (False, True):
                            values = list(seeded_stream_values(seq, seed, sign, plain_feedback))
                            label = f"{name} seed={source} plain_feedback={plain_feedback} sign={sign}"
                            record("seeded_lag31", label, render(values))
                    positions = out[TRAIN_START:TRAIN_START+len(training)]
                    values = infer_unseeded(seq, positions, train_values, sign)
                    record("free_lag31", f"{name} sign={sign}", None if values is None else render(values))
                # Constant shift includes zero (pure transposition).
                if not physical:
                    for shift in range(26):
                        record("constant_shift", f"{name} shift={shift}",
                               render([(c + shift) % 26 for c in seq]))
    return dict(routes=len(routes), ciphertext_hash=sha256(ciphertext.encode()).hexdigest(), families=families)


def summarize(frozen, start, target):
    assert frozen["ciphertext_hash"] == sha256(K4_CIPHERTEXT.encode()).hexdigest()
    rng = np.random.default_rng(310425)
    actual = np.frombuffer(target.encode(), dtype=np.uint8)
    shuffles = rng.permuted(np.tile(actual, (9999, 1)), axis=1)
    report = {"routes": frozen["routes"]}
    for family, stats in frozen["families"].items():
        words = sorted({msg[start:start+len(target)] for _, msg in stats["winners"]})
        pool = np.array([list(w.encode()) for w in words], dtype=np.uint8)
        coverage = (pool != ord("?")).sum(axis=1)
        def metric(targets):
            hits = (pool[None, :, :] == targets[:, None, :]).sum(axis=2)
            if family == "free_lag31":
                # Missing letters cannot earn credit. A single wrong letter
                # disqualifies a partial prediction.
                hits = np.where(hits == coverage, hits, 0)
            return hits.max(axis=1)
        observed = int(metric(actual[None, :])[0])
        nulls = np.concatenate([metric(shuffles[i:i+64]) for i in range(0, len(shuffles), 64)])
        agreements = (pool == actual).sum(axis=1)
        compatible = coverage[agreements == coverage]
        report[family] = dict(settings=stats["tried"], train_best=stats["best"],
                              train_exact=stats["exact"], ties=len(stats["winners"]),
                              distinct_predictions=len(words), full_exact=words.count(target),
                              max_matches=int(agreements.max()), coverage=dict(Counter(map(int, coverage))),
                              compatible_coverage=dict(Counter(map(int, compatible))),
                              statistic=observed, shuffled_at_least=int((nulls >= observed).sum()),
                              shuffle_trials=len(nulls))
    return report


def control():
    assert PREFIX == "OBKR" and OFFSET == 27 and WIDTH == 31
    paths = column_routes(sources())
    assert all(sorted(p) == list(range(SIZE)) for p in paths)
    # Independent forward encryption with lagged plaintext, followed by a
    # nonidentity column route. The separate test span uses a synthetic message.
    rng = np.random.default_rng(8231)
    plain = rng.integers(26, size=SIZE).tolist()
    word = "PAPERTRAILS"
    plain[TRAIN_START:TRAIN_START+len(word)] = [STD_ALPHABET.index(c) for c in word]
    route = next(p for p in paths if tuple(sorted(p)) != p)
    ordered = [0] * SIZE
    for j, i in enumerate(route):
        ordered[i] = plain[j]
    seed = [STD_ALPHABET.index(c) for c in sources()["carved"]]
    ciphertext = [(v + (seed[i] if i < WIDTH else ordered[i-WIDTH])) % 26 for i, v in enumerate(ordered)]
    text = "".join(STD_ALPHABET[v] for v in ciphertext)
    recovered = fit(text, word)["families"]
    expected = "".join(STD_ALPHABET[v] for v in plain)
    assert any(msg == expected for _, msg in recovered["seeded_lag31"]["winners"])
    slots = {i % WIDTH for i in route[TRAIN_START:TRAIN_START+len(word)]}
    partial = "".join(ch if i % WIDTH in slots else "?" for ch, i in zip(expected, route))
    assert any(msg == partial for _, msg in recovered["free_lag31"]["winners"])
    # A deliberately inconsistent second observation of the same chain must fail.
    assert infer_unseeded([0]*SIZE, [0, WIDTH], [0, 1], 1) is None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("snapshot", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        control()
        frozen = fit(K4_CIPHERTEXT)
        args.snapshot.write_text(json.dumps(frozen), encoding="utf-8")
        print("Frozen SHA-256", sha256(args.snapshot.read_bytes()).hexdigest())
    else:
        from k4.data import CRIBS
        print(json.dumps(summarize(json.loads(args.snapshot.read_text(encoding="utf-8")), 21, CRIBS[21]), indent=2))
