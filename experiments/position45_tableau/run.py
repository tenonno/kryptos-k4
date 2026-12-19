"""出力だけをKRYPTOS順に固定し、未知の平文表と周期鍵を検査する。"""

import json
import subprocess
import tempfile
import time
from itertools import combinations, product
from math import factorial
from pathlib import Path
from random import Random

from experiments.parity_period16.run import (
    KNOWN,
    OTHER,
    domains,
    enumerate_keys,
    np,
    phases,
)
from experiments.position36_global.run import (
    HIDDEN,
    coefficients,
    encode,
    prepare,
    query,
    score,
)
from experiments.position36_progression_parity.families import Family
from experiments.position36_sculpture.run import boundary
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
M, N, LIMIT, SEED, GOAL = len(AZ), len(CT), 35.0, 17145, 36_111_500
FRONT, TEST = [dict(enumerate(word, start)) for start, word in sorted(CRIBS.items())]
SITES = (12, 44, 45, 77, 92, 93)
PAIRS = ((44, 45), (92, 93))
assert len(KNOWN) == len(OTHER) == 13


def consistent(observed, fixed, p):
    """前半13字と1字の検査。異なる平文字は9種類以下。"""
    edges = {x: [] for x in fixed.values()}
    first = {}
    for i, x in fixed.items():
        j = first.setdefault(i % p, i)
        y = fixed[j]
        delta = observed[i] - observed[j]
        edges[y].append((x, delta))
        edges[x].append((y, -delta))
    # 各群を配置するとき既存番号との衝突で禁じられるずれは高々4×5通り。
    assert len(edges) <= 9
    left = set(edges)
    while left:
        start = min(left)
        pending, rel = [start], {start: 0}
        while pending:
            x = pending.pop()
            for y, diff in edges[x]:
                v = (rel[x] + diff) % M
                if y not in rel:
                    pending.append(y)
                if rel.setdefault(y, v) != v:
                    return False
        if len(set(rel.values())) != len(rel):
            return False
        left.difference_update(rel)
    return True


def early(ct, p):
    observed = [KP.index(c) for c in ct]
    fits = consistent(observed, FRONT, p)
    allowed = {}
    if fits:
        for i in (*SITES, *TEST):
            allowed[i + 1] = "".join(x for x in AZ if consistent(observed, FRONT | {i: x}, p))
    calls = {i: x for i, x in allowed.items() if len(x) == 1}
    held = {i: x for i, x in calls.items() if i - 1 in TEST}
    return {
        "fits": fits,
        "domains": allowed,
        "forced": calls,
        "held": len(held),
        "hits": sum(x == TEST[i - 1] for i, x in held.items()),
    }


def sample(ct, keys, inv, index, assigned=None):
    key = keys[index].tolist()
    table = [KNOWN[t] if t < len(KNOWN) else "" for t in inv[index]]
    for i, x in (assigned or {}).items():
        j = (KP.index(ct[i]) - key[i % len(key)]) % M
        assert not table[j] or table[j] == x
        table[j] = x
    free = iter(c for c in AZ if c not in table)
    alpha = "".join(x or next(free) for x in table)
    assert sorted(alpha) == list(AZ)
    text = "".join(alpha[(KP.index(c) - key[i % len(key)]) % M] for i, c in enumerate(ct))
    assert check_cribs(text) == (24, 24)
    return {
        "plaintext": text,
        "key": key,
        "input": alpha,
        "output": KP,
        "first_phase": 1,
        "direction": "forward",
        "operation": "add",
    }


def joint(codes, keys, inv, p):
    """平文番号同士の一致を先に判定し、未使用番号に同じ文字を二度割り当てない。"""
    shifts = {i: keys[:, i % p] for i in SITES}
    stages = {i: (codes[i] - shifts[i]) % M for i in SITES}
    labels = {i: inv[np.arange(len(keys)), stages[i]] for i in SITES}
    relation = {}
    for a, b in combinations(SITES, 2):
        relation[f"{a + 1}-{b + 1}"] = {
            "same_shift": int(np.sum(shifts[a] == shifts[b])),
            "same_plain": int(np.sum(stages[a] == stages[b])),
        }
    flags = (stages[44] == stages[92]).astype(int) * 2 + (stages[45] == stages[93])
    values = np.bincount(flags, minlength=4).tolist()
    outputs = {}
    for label, loc, mask in [
        ("left", PAIRS[0], flags >= 0),
        ("right", PAIRS[1], flags >= 0),
        ("both", PAIRS[0], flags == 3),
    ]:
        a, b = loc
        types = np.column_stack((labels[a], labels[b], stages[a] == stages[b]))
        idx = np.flatnonzero(mask)
        representatives, result = set(), {}
        for n in idx:
            sig = tuple(types[n].tolist())
            if sig in representatives:
                continue
            representatives.add(sig)
            x, y, same = sig
            for u, v in product((KNOWN + [OTHER])[x], (KNOWN + [OTHER])[y]):
                if (u == v) == bool(same):
                    result.setdefault(u + v, int(n))
        outputs[label] = result
    return relation, dict(zip(("none", "second", "first", "both"), values)), outputs


def english(tmp, exe, codes, ct, keys, inv, p, weights, remaining):
    out = {"tested": 0, "passed": 0, "nodes": 0, "paths": 0, "hit": None, "decided": False}
    if remaining <= 0:
        return out
    bank = Family(f"p{p}", keys, np.empty((len(keys), 0), dtype=np.int16), inv.astype(np.uint8))
    encode(bank, tmp)
    try:
        (line,) = query(tmp, exe, [codes], GOAL, remaining)
    except subprocess.TimeoutExpired:
        return out
    count, passed, upper, nodes, paths, reached, *order = line
    assert count == len(keys) or reached
    out.update(tested=count, passed=passed, max_bound=upper, nodes=nodes, paths=paths, decided=True)
    if reached:
        assert sorted(order) == list(range(len(OTHER)))
        index = count - 1
        ranks = np.flatnonzero(inv[index] == len(KNOWN))
        table = dict(zip(ranks, [OTHER[j] for j in order]))
        text = {
            i: table[v] for i in HIDDEN if (v := (int(codes[i]) - int(keys[index, i % p])) % M) in table
        }
        record = sample(ct, keys, inv, index, text)
        value = int(score([AZ.index(c) for c in record["plaintext"]], HIDDEN, weights)[0])
        assert value >= GOAL
        out["hit"] = {"index": index, "value": value, "sample": record}
    return out


def examine(ct, tmp, exe, weights, save):
    codes = np.array([KP.index(c) for c in ct], dtype=np.int16)
    visible = np.zeros(N, dtype=np.int16)
    visible[list(PUBLIC)] = codes[list(PUBLIC)]
    records, examples, used = {}, {}, 0.0
    for p in range(1, 17):
        row = {"front": early(ct, p), "keys": 0, "completions": 0}
        records[p] = row
        if phases(visible, p) is None:
            row["failure"] = "cycle"
            continue
        keys, inv = enumerate_keys(visible, p)[0]
        if not len(keys):
            row["failure"] = "collision"
            continue
        assert row["front"]["fits"] and row["front"]["held"] == row["front"]["hits"]
        dom = domains(codes, keys, inv)
        relation, flags, pairs = joint(codes, keys, inv, p)
        row.update(
            keys=len(keys),
            completions=len(keys) * factorial(len(OTHER)),
            domains=dom,
            forced={i: x for i, x in dom.items() if len(x) == 1},
            relations=relation,
            equality=flags,
            pairs={n: sorted(g) for n, g in pairs.items()},
        )
        if save:
            bank = {}
            for name, d in pairs.items():
                loc = PAIRS[1] if name == "right" else PAIRS[0]
                if name != "left" and flags["both"] == len(keys):
                    bank[name] = "left"
                    continue
                bank[name] = {
                    word: sample(ct, keys, inv, idx, dict(zip(loc, word)))
                    for word, idx in sorted(d.items())
                }
            examples[p] = bank
        start = time.monotonic()
        row["english"] = english(tmp, exe, codes, ct, keys, inv, p, weights, LIMIT - used)
        used += time.monotonic() - start
    return records, examples


def inputs(plain):
    rng = Random(SEED)
    cases = {"real": {"cipher": CT}}
    for period in (8, 13, 16):
        alpha = "".join(rng.sample(AZ, M))
        key = [0] + [rng.randrange(M) for _ in range(period - 1)]
        text = "".join(KP[(alpha.index(c) + key[i % period]) % M] for i, c in enumerate(plain))
        cases[f"positive{period}"] = {
            "cipher": text,
            "planted": {
                "plaintext": plain,
                "input": alpha,
                "output": KP,
                "key": key,
                "direction": "forward",
                "first_phase": 1,
                "operation": "add",
            },
        }
    for name, record in list(cases.items()):
        chars = list(record["cipher"])
        for i, j in zip(HIDDEN, rng.sample(HIDDEN, len(HIDDEN))):
            chars[i] = record["cipher"][j]
        assert sorted(chars) == sorted(record["cipher"])
        cases[f"shuffle_{name}"] = {"cipher": "".join(chars)}
    return cases


def main():
    weights = coefficients()
    first, plain = boundary(weights)
    tests = inputs(plain)
    with tempfile.TemporaryDirectory(prefix="k4_h171_") as name:
        folder = Path(name)
        exe = prepare(folder, weights)
        for label, case in tests.items():
            result, examples = examine(case["cipher"], folder, exe, weights, label == "real")
            case["periods"] = result
            if examples:
                (HERE / "examples.json").write_text(
                    json.dumps(examples, indent=2) + "\n", encoding="utf-8"
                )
            print(
                label,
                {
                    p: (r["keys"], r["english"]["decided"], bool(r["english"]["hit"]))
                    for p, r in result.items()
                    if r["keys"]
                },
                flush=True,
            )
    report = {
        "seed": SEED,
        "target": GOAL,
        "boundary_start": first + 1,
        "seconds": LIMIT,
        "samples": tests,
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
