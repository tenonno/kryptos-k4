"""Test ciphertext-driven switching of arbitrary bijective substitution tables.

Run from the project root with python -m experiments.feedback_table_schedules.
Training is the later BERLINCLOCK block. Score every train-compatible rule on
the earlier block using only mappings actually fixed by training.
"""
from collections import Counter
import json
from pathlib import Path
from random import Random

from k4 import CRIBS, K4_CIPHERTEXT, KRYPTOS_ALPHABET, STD_ALPHABET


MORSE = dict(zip(STD_ALPHABET, (
    ".-", "-...", "-.-.", "-..", ".", "..-.", "--.", "....", "..", ".---",
    "-.-", ".-..", "--", "-.", "---", ".--.", "--.-", ".-.", "...", "-",
    "..-", "...-", ".--", "-..-", "-.--", "--..",
), strict=True))


def increments(text):
    codes = [MORSE[c] for c in text]
    for name, steps in (("symbols", [len(v) for v in codes]),
                        ("dots", [v.count(".") for v in codes]),
                        ("dashes", [v.count("-") for v in codes])):
        yield "morse-" + name, steps
    for name, alphabet in (("standard", STD_ALPHABET), ("kryptos", KRYPTOS_ALPHABET)):
        ranks = [alphabet.index(c) for c in text]
        # Advance after a rise or a fall between consecutive ciphertext letters.
        for direction in (1, -1):
            yield f"{name}-direction-{direction}", [0] + [
                int(direction * (b - a) > 0) for a, b in zip(ranks, ranks[1:])]
    seen = set()
    first = []
    for char in text:
        first.append(int(char not in seen))
        seen.add(char)
    yield "first-occurrence", first
    yield "repeat-occurrence", [1-s for s in first]


def fit(block, keys):
    backward, forward = {}, {}
    for (table, cipher), plain in zip(keys, block, strict=True):
        if backward.setdefault((table, cipher), plain) != plain:
            return None
        if forward.setdefault((table, plain), cipher) != cipher:
            return None
    return backward


def evaluate(text, keep_details=False):
    details = []
    stat = 0
    for name, steps in increments(text):
        for n in range(3, 9):
            phase = 0
            keys = []
            for c, step in zip(text, steps, strict=True):
                keys.append((phase, c))
                phase = (phase + step) % n
            trained = fit(CRIBS[63], keys[63:74])
            joint = fit(CRIBS[63] + CRIBS[21], keys[63:74] + keys[21:34]) is not None
            predicted = ""
            correct = covered = 0
            if trained is not None:
                predicted = "".join(trained.get(k, "?") for k in keys[21:34])
                correct = sum(x == y for x, y in zip(predicted, CRIBS[21]))
                covered = 13 - predicted.count("?")
                if covered == correct:
                    stat = max(stat, correct)
            if keep_details:
                details.append(dict(rule=name, tables=n, train_compatible=trained is not None,
                                    joint_compatible=joint, prediction=predicted, covered=covered, correct=correct))
    return stat, details


def main():
    # A partial bijection always extends to a permutation of the alphabet.
    assert fit("EE", [(0,"F"),(0,"G")]) is None
    assert fit("EF", [(0,"F"),(0,"F")]) is None
    assert fit("EE", [(0,"F"),(1,"G")]) is not None
    observed, rules = evaluate(K4_CIPHERTEXT, True)
    rng = Random(721043)
    null = Counter()
    for _ in range(999):
        letters = list(K4_CIPHERTEXT)
        rng.shuffle(letters)
        stat, _ = evaluate("".join(letters))
        null[stat] += 1
    result = dict(fit="BERLINCLOCK", holdout="EASTNORTHEAST",
                  statistic="maximum number forced correct with zero forced errors among training-compatible rules; default zero",
                  seed=721043, shuffle_trials=999, observed=observed, null_histogram=dict(sorted(null.items())),
                  null_at_least_observed=sum(v for k,v in null.items() if k >= observed), rules=rules)
    path = Path(__file__).with_name("feedback_table_schedules_results.json")
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(len(rules), sum(r["train_compatible"] for r in rules), sum(r["joint_compatible"] for r in rules),
          observed, sorted(null.items()))


if __name__ == "__main__":
    main()
