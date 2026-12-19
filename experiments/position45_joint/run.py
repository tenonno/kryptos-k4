"""独立表の移動と周期ラテン方格を、それぞれ二字組の条件と組み合わせる。"""

import json
import random
from collections import defaultdict
from itertools import product
from pathlib import Path

from experiments.position36_joint.run import (
    attempt,
    duplicates,
    pair_collision,
    propagate,
)
from experiments.position36_parity.run import prepare, sample, setup
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, N, M = 17245, len(CT), len(AZ)
T = (44, 45, 92, 93)
HIDDEN = [i for i in range(N) if i not in PUBLIC and i not in T]
OTHER = "".join(x for x in AZ if x not in PUBLIC.values())
MODES = ("small", "nine", "latin")


def canonical(word):
    rem, replacement = iter(OTHER), {}
    for ch in word:
        if ch in OTHER and ch not in replacement:
            replacement[ch] = next(rem)
    return "".join(replacement.get(ch, ch) for ch in word)


CLASSES = defaultdict(list)
for letters in product(AZ, repeat=2):
    word = "".join(letters)
    CLASSES[canonical(word)].append(word)


def test(ct, mode, seed, record=False):
    pending, valid, keys = [], [], {}
    info = setup(ct, "p16+first")
    limit = 3 if mode == "small" else 13
    assert ct[T[0] : T[1] + 1] == ct[T[2] : T[3] + 1]
    for j, (pair, words) in enumerate(CLASSES.items()):
        fixed = PUBLIC | dict(zip(T, pair + pair))
        if mode == "latin":
            state = prepare(info, fixed)
            if isinstance(state, str):
                continue
            case = sample(info, state, seed + j)
        else:
            state = propagate(ct, fixed, limit)
            if not state:
                continue
            steps = state[-1]
            for i, k in duplicates(ct):
                if (i - k) % 9 == 0:
                    column = i % 9
                    steps[column] = [d for d in steps[column] if d * ((i - k) // 9) % M == 0]
            if not all(steps) or pair_collision(ct, state):
                continue
            case = attempt(ct, state, random.Random(seed + j))
        if case is None:
            pending.extend(words)
        else:
            assert all(case["plaintext"][i] == x for i, x in fixed.items())
            valid.extend(words)
            if record:
                keys[pair] = case
    return {"pairs": sorted(valid), "pending": sorted(pending)}, keys


def synthetic(mode, rng):
    """各方式で対象の平文字をそろえ、同じ対に暗号化する。"""
    for trial in range(20000):
        plain = [PUBLIC.get(i, rng.choice(AZ)) for i in range(N)]
        plain[92:94] = plain[44:46]
        tags = set(rng.sample(AZ, M // 2))
        if mode == "latin":
            ordered = [""] * M
            for bit in (0, 1):
                group = [x for x in AZ if (x in tags) == bit]
                ordered[bit::2] = rng.sample(group, len(group))
            key = [rng.randrange(j % 2, M, 2) for j in range(16)]
            ct = "".join(AZ[(ordered.index(x) + key[i % 16]) % M] for i, x in enumerate(plain))
        else:
            steps = rng.choices([-3, -1, 1, 3], k=9)
            wanted = [rng.randrange(((x in tags) + i) % 2, M, 2) for i, x in enumerate(plain[44:46])]
            rows = [{} for _ in steps]
            for i, y in zip(T, wanted * 2):
                rows[i % 9][plain[i]] = (y - i // 9 * steps[i % 9]) % M
            for j, row in enumerate(rows):
                for bit in (0, 1):
                    missing = [x for x in AZ if (x in tags) == bit and x not in row]
                    free = [v for v in range((j + bit) % 2, M, 2) if v not in row.values()]
                    assert len(free) == len(missing)
                    row.update(zip(missing, rng.sample(free, len(free))))
            ct = "".join(AZ[(rows[i % 9][x] + i // 9 * steps[i % 9]) % M] for i, x in enumerate(plain))
        pt = "".join(plain)
        pairs = {(pt[i : i + 2], ct[i : i + 2]) for i in range(0, N, 2)}
        if len(pairs) == len({x for x, y in pairs}) == len({y for x, y in pairs}):
            return ct, pt[44:46]
    raise RuntimeError("合成回数の上限")


def shuffled(ct, rng):
    row = list(ct)
    for i, k in zip(HIDDEN, rng.sample(HIDDEN, len(HIDDEN))):
        row[i] = ct[k]
    assert sorted(row) == sorted(ct)
    return "".join(row)


def main():
    real, library = {}, {}
    for mode in MODES:
        r, keys = test(CT, mode, SEED, True)
        real[mode], library[mode] = r, keys
        print(mode, len(r["pairs"]), len(keys), "pending", r["pending"][:15], flush=True)
    r9, rl = (set(real[name]["pairs"]) for name in ("nine", "latin"))
    common = {"both": sorted(r9 & rl), "only_nine": sorted(r9 - rl), "only_latin": sorted(rl - r9)}
    print({n: len(v) for n, v in common.items()}, flush=True)
    rng = random.Random(SEED)
    trials = [("actual_shuffle", shuffled(CT, rng), None) for _ in range(3)]
    for mode in ("small", "latin"):
        for _ in range(3):
            code, pair = synthetic(mode, rng)
            trials.extend([(mode, code, pair), ("control", shuffled(code, rng), None)])
    controls = []
    for i, (origin, code, pair) in enumerate(trials):
        output = {}
        for mode in MODES:
            rec, _ = test(code, mode, SEED + (i + 1) * 1000)
            if mode == origin or (origin == "small" and mode == "nine"):
                assert pair in rec["pairs"] + rec["pending"]
            output[mode] = {
                "count": len(rec["pairs"]),
                "pending": rec["pending"],
                "accepts": (pair in rec["pairs"] if pair else None),
            }
        print(origin, [(v["count"], len(v["pending"])) for v in output.values()], flush=True)
        controls.append({"origin": origin, "source": code, "target": pair, "results": output})
    out = {"seed": SEED, "real": real, "comparison": common, "controls": controls}
    for file, obj in [("results", out), ("examples", library)]:
        (HERE / f"{file}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
