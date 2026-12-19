"""省略文を行指定とする場合の条件付き予測と対照。"""

import json
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from experiments.running_key_followup.adaptation.align_k3_carter import (
    CARTER_1923_CONSENSUS_PROSE, to_alpha,
)
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET


def indicator():
    prose = CARTER_1923_CONSENSUS_PROSE
    parts = []
    for first, after in [
        ("it seemed", "the remains"),
        ("until at last", "With trembling"),
        ("Darkness and blank", "and then, widening"),
    ]:
        start = prose.index(first)
        parts.append(prose[start:prose.index(after, start)])
    stream = to_alpha("".join(parts))
    assert len(stream) >= len(K4_CIPHERTEXT)
    return stream[:len(K4_CIPHERTEXT)]


def evaluate(ct, rows):
    start, word = min(CRIBS.items())
    training = range(start, start + len(word))
    pairs = {}
    for i in training:
        pairs.setdefault((rows[i], ct[i]), []).append(i)

    def consistent(positions):
        forward, reverse = {}, {}
        for i in positions:
            row, c, p = rows[i], ct[i], CRIB_CHARS[i]
            if forward.setdefault((row, c), p) != p or reverse.setdefault((row, p), c) != c:
                return False
        return True

    train_ok = consistent(training)
    predictions = []
    for i, (row, cipher) in enumerate(zip(rows, ct, strict=True)):
        if train_ok and i not in training and (row, cipher) in pairs:
            sources = pairs[row, cipher]
            predictions.append(dict(position=i+1, letter=CRIB_CHARS[sources[0]],
                                    row=row, cipher=cipher, sources=[j+1 for j in sources]))
    holdout = [p for p in predictions if p["position"] - 1 in CRIB_CHARS]
    return dict(training_consistent=train_ok, all_cribs_consistent=consistent(CRIB_CHARS),
                predictions=predictions, holdout_count=len(holdout),
                holdout_hits=sum(CRIB_CHARS[p["position"]-1] == p["letter"] for p in holdout))


def main():
    rows = indicator()
    actual = evaluate(K4_CIPHERTEXT, rows)
    rng = random.Random(130)
    summaries = {}
    for group in ("synthetic", "shuffle"):
        counts = Counter()
        for _ in range(1000):
            if group == "synthetic":
                tables = {r: rng.sample(STD_ALPHABET, 26) for r in sorted(set(rows))}
                pt = [CRIB_CHARS[i] if i in CRIB_CHARS else rng.choice(STD_ALPHABET)
                      for i in range(len(rows))]
                ct = [tables[r][STD_ALPHABET.index(p)] for r, p in zip(rows, pt, strict=True)]
            else:
                ct = rng.sample(K4_CIPHERTEXT, len(rows))
            result = evaluate(ct, rows)
            if group == "synthetic":
                assert result["all_cribs_consistent"]
                assert all(pt[p["position"]-1] == p["letter"] for p in result["predictions"])
            counts["trials"] += 1
            counts["all_cribs_consistent"] += result["all_cribs_consistent"]
            counts["holdout_predictions"] += result["holdout_count"]
            counts["holdout_hits"] += result["holdout_hits"]
            counts["unknown_predictions"] += len(result["predictions"]) - result["holdout_count"]
        summaries[group] = counts
    output = dict(indicator=rows, actual=actual, controls=summaries, seed=130)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
