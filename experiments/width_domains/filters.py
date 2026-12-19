"""H250　各位置への1字指定を全長の表で検査する。"""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from experiments.width_joint.engine import FULL, variables
from experiments.width_linked_digraph.model import Problem, valid
from experiments.width_markov.constraints import AZ, CT, PUBLIC, STYLES, N, U

HERE = Path(__file__).resolve().parent
SEED = 25046
ALPHA = set(PUBLIC.values())
OTHER = "".join(x for x in AZ if x not in ALPHA)
TEXTS = sorted(ALPHA) + [OTHER[0]]
TEMPLATE = {x: x if x in ALPHA else OTHER[0] for x in AZ}


def base_pairs(code, style):
    _, starts = STYLES[style]
    labels = FULL.copy()
    tied = set()
    for s in starts:
        seen = {}
        for i in range(s, N - 1, 2):
            j = seen.setdefault(code[i : i + 2], i)
            if i == j:
                continue
            for a, b in [(i, j), (i + 1, j + 1)]:
                tied.update([a, b])
                u, v = labels[a], labels[b]
                labels = [v if x == u else x for x in labels]
    fixed = {labels[i]: x for i, x in PUBLIC.items()}
    assert all(fixed[labels[i]] == x for i, x in PUBLIC.items())
    return labels, [fixed.get(x, AZ) for x in labels], tied


def domains(code, style, examples=None):
    labels, initial = variables(code, style)
    w, starts = STYLES[style]
    mode = style.rstrip("0123456789")
    permitted = initial.copy()
    work = {}
    traces = {}
    for i in U:
        if labels[i] in work:
            permitted[i] = permitted[work[labels[i]]]
            continue
        work[labels[i]] = i
        passed = set()
        row = {}
        for x in TEXTS:
            state = Problem(code, w, True, True, mode, {**PUBLIC, i: x}).prepare()
            if isinstance(state, str):
                row[x] = state
                continue
            assert x in initial[i]
            passed.add(x)
            row[x] = "+"
            if examples is None:
                continue
            key = state.sample(f"{SEED}/{style}/{i}/{x}", lambda _: True)
            if key is None:
                row[x] = "?"
                continue
            key["starts"] = [s for s in (0, 1) if valid(code, key["pt"], s)]
            assert set(starts) <= set(key["starts"]) and key["pt"][i] == x
            examples.append(key)
            row[x] = len(examples)
        traces[str(i + 1)] = row
        permitted[i] = "".join(x for x in AZ if TEMPLATE[x] in passed)
        assert permitted[i]
    return labels, permitted, traces


def moves(code, style, labels):
    _, _, tied = base_pairs(code, style)
    copies = Counter(labels[i] for i in U)
    bins = defaultdict(list)
    for i in U:
        if i not in tied and copies[labels[i]] == 1:
            bins[i % 2, AZ.index(code[i]) % 2].append(i)
    return [g for g in bins.values() if len(g) > 1]


def draw(code, bins, rng):
    order = FULL.copy()
    for g in bins:
        for i, j in zip(g, rng.sample(g, len(g)), strict=True):
            order[i] = j
    assert sorted(order) == FULL and all(
        (AZ.index(code[i]) - AZ.index(code[j])) % 2 == 0 for i, j in enumerate(order)
    )
    return order


def main():
    actual = {}
    keys = []
    for s in STYLES:
        labels, initial = variables(CT, s)
        _, allowed, proof = domains(CT, s, keys)
        lost = {
            i + 1: "".join(x for x in initial[i] if x not in allowed[i])
            for i in U
            if initial[i] != allowed[i]
        }
        actual[s] = {
            "permitted": {i + 1: allowed[i] for i in U},
            "proof": proof,
            "lost": lost,
            "variables": {i + 1: next(j + 1 for j in U if labels[i] == labels[j]) for i in U},
            "bins": [[i + 1 for i in group] for group in moves(CT, s, labels)],
        }
        print(
            s,
            len(keys),
            sum(len(z) for z in actual[s]["bins"]),
            sum(len(t) for t in lost.values()),
            {k: lost[k] for k in lost if 35 <= k <= 47},
            sum(v == "?" for r in proof.values() for v in r.values()),
            flush=True,
        )
    data = {
        "codes": ["".join(dict.fromkeys(CT[i : i + 2] for i in range(s, N - 1, 2))) for s in (0, 1)],
        "single": [CT[-1], CT[0]],
        "examples": keys,
    }
    with gzip.GzipFile(filename=str(HERE / "examples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(data, separators=(",", ":")).encode())
    (HERE / "domains.json").write_text(json.dumps(actual, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
