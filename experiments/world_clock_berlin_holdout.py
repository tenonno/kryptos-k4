"""Train on BERLINCLOCK, freeze candidates, then score them in a separate command.

python -m experiments.world_clock_berlin_holdout fit <freeze.json>
python -m experiments.world_clock_berlin_holdout score <freeze.json>
"""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from k4.data import K4_CIPHERTEXT


TRAIN = "BERLINCLOCK"
START = 63
HOURS = 24
PERIODS = (1, 2, 3, 4, 6, 8, 11)  # Divisors of 24 covered by 11 letters, plus the word length.


def routes():
    """A route maps plaintext positions to source ciphertext positions."""
    n = len(K4_CIPHERTEXT)
    seen = set()
    for rule in ("circle", "word_count"):
        for start in range(HOURS):
            for direction in (1, -1):
                ring = [(start + direction * j) % HOURS for j in range(HOURS)]
                faces = []
                while ring:
                    # Count inclusively among the remaining faces. Resume at the next face.
                    step = 1 if rule == "circle" else ord(TRAIN[len(faces) % len(TRAIN)]) - 64
                    at = (step - 1) % len(ring)
                    faces.append(ring[at])
                    ring = ring[at + 1:] + ring[:at]
                for layout in ("layers", "spokes"):
                    if layout == "layers":
                        groups = [[base + f for f in faces if base + f < n]
                                  for base in range(0, n, HOURS)]
                    else:
                        groups = [list(range(f, n, HOURS)) for f in faces]
                    for snake in (False, True):
                        path = [i for j, group in enumerate(groups)
                                for i in (group[::-1] if snake and j % 2 else group)]
                        assert sorted(path) == list(range(n))
                        inverse = sorted(range(n), key=path.__getitem__)
                        for orientation, route in (("read", path), ("write", inverse)):
                            signature = bytes(route)
                            if signature in seen:
                                continue
                            seen.add(signature)
                            name = [rule, start, direction, layout, snake, orientation]
                            yield name, route


def decode(cipher, route, key):
    return "".join(chr(65 + (ord(cipher[src]) - 65 - key[i % len(key)]) % 26)
                   for i, src in enumerate(route))


def periodic_key(cipher, route, period):
    key = [None] * period
    for i, plain in enumerate(TRAIN, START):
        offset = (ord(cipher[route[i]]) - ord(plain)) % 26
        slot = i % period
        if key[slot] not in (None, offset):
            return None
        key[slot] = offset
    assert None not in key
    return key


def fit(cipher):
    results = {name: {"rank": None, "models": []} for name in ("pure", "word_key", "fitted")}
    periodic_counts = Counter()
    route_count = 0

    def keep(family, rank, name, key):
        result = results[family]
        if result["rank"] is None or rank > result["rank"]:
            result.update(rank=rank, models=[])
        if rank == result["rank"]:
            result["models"].append([name, key])

    word_values = [ord(c) - 65 for c in TRAIN]
    for name, route in routes():
        route_count += 1
        # Positive and negative word shifts, with phase referenced to the
        # start of the message or to the start of the known word.
        for family, keys in (("pure", [[0]]),
                             ("word_key", [[(sign * word_values[(i-phase) % len(TRAIN)]) % 26
                                            for i in range(len(TRAIN))]
                                           for phase in (0, START) for sign in (1, -1)])):
            for key in keys:
                sample = decode(cipher, route, key)[START:START+len(TRAIN)]
                keep(family, sum(a == b for a, b in zip(sample, TRAIN)), name, key)
        for period in PERIODS:
            key = periodic_key(cipher, route, period)
            if key is not None:
                periodic_counts[period] += 1
                keep("fitted", -period, name, key)  # Shortest permitted exact key wins.
    return {"input_sha256": sha256(cipher.encode()).hexdigest(), "distinct_routes": route_count,
            "exact_routes_by_period": {p: periodic_counts[p] for p in PERIODS}, "families": results}


def score(cipher, frozen):
    from k4.data import CRIBS

    assert frozen["input_sha256"] == sha256(cipher.encode()).hexdigest()
    pos = 21
    target = CRIBS[pos]
    paths = {tuple(name): route for name, route in routes()}
    result = {}
    for family, selection in frozen["families"].items():
        predictions = []
        for name, key in selection["models"]:
            text = decode(cipher, paths[tuple(name)], key)
            training = text[START:START+len(TRAIN)]
            hits = sum(a == b for a, b in zip(training, TRAIN))
            assert hits == (len(TRAIN) if family == "fitted" else selection["rank"])
            predictions.append(text[pos:pos+len(target)])
        distinct = set(predictions)
        hist = Counter(sum(a == b for a, b in zip(word, target)) for word in distinct)
        result[family] = {"training_matches": hits, "tied_models": len(predictions),
                          "distinct_predictions": len(distinct), "first_model": selection["models"][0],
                          "first_prediction": predictions[0], "max_test_matches": max(hist),
                          "distinct_predictions_by_matches": dict(sorted(hist.items())),
                          "exact_models": predictions.count(target)}
    return result


def control():
    # Plant a 2-period key in a nontrivial route and recover a separate string.
    name, route = next((n, r) for n, r in routes() if n == ["word_count", 3, -1, "spokes", True, "write"])
    message = list("Q" * len(route))
    message[START:START+len(TRAIN)] = TRAIN
    message[21:34] = "ABCDEFGHIJKLM"
    cipher = [""] * len(route)
    for i, src in enumerate(route):
        cipher[src] = chr(65 + (ord(message[i])-65 + (3, 17)[i % 2]) % 26)
    cipher = "".join(cipher)
    chosen = fit(cipher)["families"]["fitted"]
    assert chosen["rank"] == -2 and [name, [3, 17]] in chosen["models"]
    assert decode(cipher, route, [3, 17]) == "".join(message)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("fit", "score"))
    parser.add_argument("freeze", type=Path)
    args = parser.parse_args()
    if args.stage == "fit":
        control()
        frozen = fit(K4_CIPHERTEXT)
        args.freeze.write_text(json.dumps(frozen), encoding="utf-8")
        print(json.dumps({k: v for k, v in frozen.items() if k != "families"}))
        print("Frozen SHA-256:", sha256(args.freeze.read_bytes()).hexdigest())
    else:
        print(json.dumps(score(K4_CIPHERTEXT, json.loads(args.freeze.read_text(encoding="utf-8"))), indent=2))
