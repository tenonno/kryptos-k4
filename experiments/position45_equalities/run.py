"""どの鍵でも同じになる未知位置の組を、全組について上下から照合する。"""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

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
SEED = 18245
N = len(CT)
UNKNOWN = [i for i in range(N) if i not in PUBLIC]
PAIRS = set(combinations(UNKNOWN, 2))
HIDDEN = next(c for c in AZ if c not in PUBLIC.values())
LETTERS = sorted(set(PUBLIC.values()) | {HIDDEN})


def external(edges):
    return [[a + 1, b + 1] for a, b in sorted(edges)]


def state_for(ct, info, mode, fixed):
    if mode == "latin":
        ans = prepare(info, fixed)
        return None if isinstance(ans, str) else ans
    state = propagate(ct, fixed, 3 if mode == "small" else 13)
    if not state:
        return None
    choices = state[-1]
    for i, j in duplicates(ct):
        if (i - j) % 9 == 0:
            column = i % 9
            choices[column] = [d for d in choices[column] if (i - j) // 9 * d % 26 == 0]
    if not all(choices) or pair_collision(ct, state):
        return None
    return state


def make(ct, info, mode, state, seed):
    if mode == "latin":
        return sample(info, state, seed)
    return attempt(ct, state, Random(seed))


def must_equal(ct, mode, state):
    classes = [{i} for i in range(N)]

    def join(i, j):
        both = classes[i] | classes[j]
        for k in both:
            classes[k] = both

    for i, j in duplicates(ct):
        join(i, j)
    fixed = state[-1] if mode == "latin" else state[0]
    tags, rows = {}, {}
    for i in range(N):
        if i in fixed:
            join(i, tags.setdefault(fixed[i], i))
        if mode == "latin":
            group = state[1][i], ct[i]
        else:
            group = i % 9, tuple((AZ.index(ct[i]) - d * (i // 9)) % 26 for d in state[-1][i % 9])
        join(i, rows.setdefault(group, i))
    return {(i, j) for i, j in PAIRS if j in classes[i]}


def examine(ct, modes, seed):
    info = setup(ct, "p16+first")
    details = {}
    all_edges = set()
    keys = defaultdict(list)
    for mode in modes:
        state = state_for(ct, info, mode, PUBLIC)
        assert state
        necessary = must_equal(ct, mode, state)
        possible = PAIRS.copy()
        for trial in range(64):
            proof = make(ct, info, mode, state, seed + trial)
            if proof is None:
                continue
            pt = proof["plaintext"]
            equal = {(a, b) for a, b in possible if pt[a] == pt[b]}
            assert necessary <= equal
            if equal != possible:
                keys[mode].append(proof)
                possible = equal
            if possible == necessary:
                break
        all_edges |= necessary
        details[mode] = {"always": external(necessary), "unresolved": external(possible - necessary)}
    for mode in modes:
        optional, impossible, pending = [], [], []
        for idx, (a, b) in enumerate(sorted(all_edges)):
            if [a + 1, b + 1] in details[mode]["always"]:
                continue
            if any(e["plaintext"][a] == e["plaintext"][b] for e in keys[mode]):
                optional.append((a, b))
                continue
            uncertain = False
            for j, x in enumerate(LETTERS):
                state = state_for(ct, info, mode, PUBLIC | {a: x, b: x})
                if not state:
                    continue
                e = make(ct, info, mode, state, seed + 1000 + idx * 26 + j)
                if e is not None:
                    assert e["plaintext"][a] == e["plaintext"][b] == x
                    keys[mode].append(e)
                    optional.append((a, b))
                    break
                uncertain = True
            else:
                (pending if uncertain else impossible).append((a, b))
        details[mode].update(
            optional=external(optional),
            impossible=external(impossible),
            pending=external(pending),
            witnesses=len(keys[mode]),
        )
    return details, dict(keys)


def main():
    earlier = json.loads((HERE.parent / "position45_joint/results.json").read_text("utf8"))
    cases = [("actual", CT, list(earlier["real"]), None)]
    for ex in earlier["controls"]:
        if ex["origin"] == "actual_shuffle":
            continue
        modes = [m for m, r in ex["results"].items() if r["count"]]
        cases.append((ex["origin"], ex["source"], modes, ex["target"]))
    results, proofs = [], []
    for k, (origin, ct, modes, answer) in enumerate(cases):
        seed = SEED + 100000 * k
        details, library = examine(ct, modes, seed)
        if answer is not None:
            for mode in ["small", "nine"] if origin == "small" else ["latin"]:
                info = setup(ct, "p16+first")
                known = PUBLIC | dict(zip([44, 45, 92, 93], answer * 2))
                state = state_for(ct, info, mode, known)
                assert state
                demo = make(ct, info, mode, state, seed + 90000)
                assert demo and demo["plaintext"][44:46] == answer
                library[mode].append(demo)
                details[mode]["witnesses"] += 1
        results.append({"origin": origin, "cipher": ct, "answer": answer, "details": details})
        proofs.append(library)
        print(
            k,
            origin,
            details
            if not k
            else [(m, r["witnesses"], r["unresolved"], r["pending"]) for m, r in details.items()],
            flush=True,
        )
    for name, obj in [("results", results), ("examples", proofs)]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
