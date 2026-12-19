"""固定した方位図に対し、公開語が収まる全位置を数える。"""

import json
import random
from fractions import Fraction
from pathlib import Path

from k4.data import CRIBS, K4_CIPHERTEXT, STD_ALPHABET


HERE = Path(__file__).resolve().parent
LENGTH = len(K4_CIPHERTEXT)
BLOCK = CRIBS[21]
EAST, NE = BLOCK[:4], BLOCK[4:]
ROSE = K4_CIPHERTEXT.index("RVQQ") + 1
V = ROSE + 1
QQ = (V + 1, V + 2)


def ne_events(start):
    return {
        "immediately_after": start == V + 1,
        "either_neighbor": abs(start - V) == 1,
        "within_one": abs(start - V) <= 1,
        "overlap_rose": start <= QQ[-1] and start + len(NE) - 1 >= ROSE,
    }


def block_events(start):
    east_near = min(abs(start - q) for q in QQ) <= 1
    ne_near = abs(start + len(EAST) - V) <= 1
    return {"either_matching_direction_within_one": east_near or ne_near}


def summarize(hits, total):
    return {"hits": hits, "total": total, "fraction": str(Fraction(hits, total)),
            "percent": round(100 * hits / total, 4)}


def enumerate_positions(word, events, planted_start, rng):
    starts = range(1, LENGTH - len(word) + 2)
    background = "".join(rng.choices(STD_ALPHABET, k=LENGTH - len(word)))

    def blind_score(start):
        offset = start - 1
        sample = background[:offset] + word + background[offset:]
        recovered = sample.index(word) + 1
        assert sample.rfind(word) + 1 == recovered
        return events(recovered)

    positive = blind_score(planted_start)
    assert all(positive.values())
    counts = dict.fromkeys(positive, 0)
    for start in starts:
        control = blind_score(start)
        assert control == events(start)
        for key, hit in control.items():
            counts[key] += hit
    return {"planted": positive,
            "events": {k: summarize(v, len(starts)) for k, v in counts.items()}}


if __name__ == "__main__":
    rng = random.Random(138)
    assert K4_CIPHERTEXT.count("RVQQ") == 1 and (V, QQ) == (25, (26, 27))
    block_start = 21 + 1
    nine = enumerate_positions(NE, ne_events, block_start + len(EAST), rng)
    thirteen = enumerate_positions(BLOCK, block_events, block_start, rng)
    after = nine["events"]["immediately_after"]
    results = {"v_position": V, "qq_positions": QQ, "nine": nine, "thirteen": thirteen,
               "independent_eight_directions_and_after": summarize(after["hits"], 8 * after["total"])}
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
