"""H179　加算に限った周期16と二字組の同じ平文を構成する。"""

import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

from experiments.position36_joint.run import duplicates
from experiments.position36_parity.run import encode_words, prepare, setup
from experiments.position45_free_order.run import (
    BOTH,
    FIRST,
    HELD,
    ORBITS,
    avoid,
    bit,
    evaluate,
    forms,
    table,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, P = 17945, 16


def solve(info, provided, different=False):
    code = info[0]
    state = prepare(info, provided)
    if isinstance(state, str):
        return state, None
    known = state[-1]
    if different and known.get(12) == known[45]:
        return "equal", None
    rng = Random(str((SEED, code, sorted(known.items()), different)))
    ps = sorted(set(known.values()))
    cs = sorted({code[i] for i in known})
    a, b = len(ps), len(ps) + len(cs)
    n = b + P
    equations = []
    for i, x in known.items():
        eq = [0] * n
        eq[ps.index(x)] = eq[b + i % P] = 1
        eq[a + cs.index(code[i])] = -1
        equations.append(eq)
    for i, j in duplicates(code):
        eq = [0] * n
        eq[b + i % P] += 1
        eq[b + j % P] -= 1
        equations.append(eq)
    binary, field = (forms(equations, n, m) for m in (2, 13))
    distinct = list(combinations(range(a), 2)) + list(combinations(range(a, b), 2))
    if any(binary[i] == binary[j] and field[i] == field[j] for i, j in distinct):
        return "linear", None
    short = {x: bit(i, code[i]) for i, x in known.items()}
    tags = [short[x] for x in ps] + [AZ.index(y) % 2 for y in cs] + [(i + 1) % 2 for i in range(P)]
    if any(evaluate(equations, tags, 2)):
        return "pending", None
    rules = {
        tuple((h - k) % 13 for h, k in zip(field[i], field[j]))
        for i, j in distinct
        if tags[i] == tags[j]
    }
    if (0,) * len(field[0]) in rules:
        return "pending", None
    for trial in range(1, 257):
        free = avoid(rules, len(field[0]), rng)
        if free is None:
            continue
        ids = [(13 * x + 14 * y) % 26 for x, y in zip(tags, evaluate(field, free, 13))]
        inp = table(ps, ids[:a], False)
        out = table(cs, ids[a:b], True)
        shifts = ids[b:]
        pt = "".join(inp[(out.index(y) - shifts[i % P]) % 26] for i, y in enumerate(code))
        assert all(pt[i] == x for i, x in provided.items())
        if different and pt[12] == pt[45]:
            continue
        dg = encode_words(info[3], pt)
        if dg is not None:
            return "yes", {
                "plaintext": pt,
                "plain_table": inp,
                "cipher_table": out,
                "key": shifts,
                "first_phase": 1,
                "direction": "forward",
                "first_pair": 1,
                "words": dg,
                "trial": trial,
            }
    return "pending", None


def analyze(ct, segments):
    info = setup(ct, "p16+first")
    examples = {}
    train = prepare(info, FIRST)
    early = {} if isinstance(train, str) else {i + 1: x for i, x in train[-1].items() if i in HELD}
    predictions = {i: HELD[i - 1] == x for i, x in early.items()}
    status, ex = solve(info, FIRST)
    if ex:
        examples["training"] = ex
    summary = defaultdict(list)
    for word, group in ORBITS.items():
        status_pair, proof = solve(info, PUBLIC | dict(zip(BOTH, word * 2)))
        summary[status_pair].extend(group)
        if proof:
            examples[word] = proof
    more = {}
    for label, added, diff in [
        ("IN_repeat", {12: "N", **dict(zip(BOTH, "ININ"))}, False),
        ("IN_apart", dict(zip(BOTH, "ININ")), True),
    ] + [(w, dict(enumerate(w, 37 - (len(w) - 11) // 2)), False) for w in segments]:
        how, proof = solve(info, PUBLIC | added, diff)
        more[label] = how
        if proof:
            examples[label] = proof
    return {
        "train": status,
        "direct": early,
        "hits": sum(predictions.values()),
        "results": {k: sorted(v) for k, v in summary.items()},
        "extra": more,
    }, examples


def main():
    trials = json.loads((HERE.parent / "position45_passages/results.json").read_text("utf8"))["trials"]
    wanted = [0, 1] + [j for i, r in enumerate(trials) if r["origin"] == "latin" for j in [i, i + 1]]
    segments = [w for record in trials[0]["latin"].values() for w in record["words"]]
    assert trials[0]["ct"] == CT
    reports, cases = {}, {}
    for j in wanted:
        ct = trials[j]["ct"]
        assert ct[44:46] == ct[92:94]
        result, keys = analyze(ct, segments)
        if trials[j]["answer"]:
            assert trials[j]["answer"][7:9] in result["results"].get("yes", [])
        reports[j] = dict(cipher=ct, origin=trials[j]["origin"], **result)
        cases[j] = keys
        print(
            j,
            result["train"],
            result["direct"],
            {k: len(v) for k, v in result["results"].items()},
            result["extra"],
            flush=True,
        )
    for name, obj in [("results", reports), ("examples", cases)]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
