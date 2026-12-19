"""H194の固定鍵群でH161の英語点を測り、H164の境界と比較する。"""

import json
import subprocess
from math import factorial
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.position36_global.run import TARGET as BOOKS
from experiments.position36_global.run import (
    coefficients,
    heldout_texts,
    prepare,
    query,
    score,
)
from experiments.position36_sculpture.run import TARGET as STONE
from experiments.position36_sculpture.run import boundary

from .model import (
    AZ,
    CT,
    FOCUS,
    HERE,
    HIDDEN,
    OTHER,
    banks,
    compile_rust,
    encrypt,
    fill,
    maximum,
    measure,
    np,
    serialize,
)

SEED, LIMIT = 20443, 60
LEVELS = (STONE, BOOKS)
ZERO = np.zeros((1, len(CT)), dtype="u1")


def control(keys, rng, pt):
    index = rng.randrange(len(keys))
    key = keys[index]
    order = "".join(rng.sample(OTHER, len(OTHER)))
    ex = key | {
        "plain_table": key["plain_table"].translate(str.maketrans(OTHER, order)),
        "plaintext": pt,
    }
    ct = encrypt(ex, pt)
    assert fill(key, ct, order) == ex
    return ct, {"index": index + 1, "planted": ex}


def direct(keys, ct, w, maximize):
    end = perf_counter() + LIMIT
    rows = []
    for index, key in enumerate(keys, 1):
        if perf_counter() >= end:
            break
        try:
            rows.append(maximum(maximize, key, ct, w, end - perf_counter()) | {"index": index})
        except subprocess.TimeoutExpired:
            break
    out = {"cipher": ct, "entries": rows, "decided": len(rows) == len(keys)}
    if rows:
        win = max(rows, key=lambda r: r["value"])
        out.update(top=win["value"], index=win["index"])
    if out["decided"]:
        out["passes"] = [sum(r["value"] >= t for r in rows) for t in LEVELS]
    return out


def wider(keys, ct, w, maximize, tmp, exe):
    """判定を通した最初の鍵で厳密な最高点を計算し、さらに上を探す。"""
    end = perf_counter() + LIMIT
    data = serialize(keys, ct)
    queries = []
    result = {"cipher": ct, "queries": queries, "decided": False, "maximum_decided": False}

    def check(level, offset=0):
        if perf_counter() >= end:
            raise subprocess.TimeoutExpired("query", LIMIT)
        data[offset:].tofile(tmp / "keys.bin")
        (row,) = query(tmp, exe, ZERO, level, max(0.001, end - perf_counter()))
        n, passed, upper, nodes, paths, hit, *order = row
        assert (hit or n == len(keys) - offset) and n > 0
        q = {
            "level": level,
            "start": offset + 1,
            "tested": n,
            "simple": passed,
            "upper": upper,
            "nodes": nodes,
            "paths": paths,
        }
        queries.append(q)
        if not hit:
            return None
        index = offset + n
        candidate = fill(keys[index - 1], ct, "".join(OTHER[i] for i in order))
        info = measure(candidate, w)
        assert info["value"] >= level
        q.update(hit=index, **info)
        return index

    try:
        low = check(STONE)
        high = check(BOOKS) if low else None
        result.update(decided=True, passes=[bool(low), bool(high)])
        hit = high or low
        if not hit:
            for level in range(30, -81, -10):
                hit = check(level * 1_000_000)
                if hit:
                    break
        if not hit:
            return result
        while hit:
            if end <= perf_counter():
                break
            winner = maximum(maximize, keys[hit - 1], ct, w, end - perf_counter())
            proof = next(q for q in reversed(queries) if q.get("hit") == hit)
            assert winner["value"] >= proof["value"]
            result.update(index=hit, top=winner["value"], optimum=winner)
            if hit == len(keys):
                hit = None
            else:
                hit = check(winner["value"] + 1, hit)
        result["maximum_decided"] = not hit
    except subprocess.TimeoutExpired:
        result["timeout"] = True
    return result


def main():
    rng = Random(SEED)
    w = coefficients()
    start, pt = boundary(w)
    test = [list(map(AZ.index, s)) for s in heldout_texts().values()]
    assert len(test) == 48 and int(score(test, HIDDEN, w).min()) == BOOKS
    seq = list(CT)
    for i, j in zip(HIDDEN, rng.sample(list(HIDDEN), len(HIDDEN))):
        seq[i] = CT[j]
    negative = "".join(seq)
    results = {
        "seed": SEED,
        "first_column": 1,
        "first_row": 0,
        "first_pair": 1,
        "direction": "forward",
        "stone_start": start + 1,
        "levels": LEVELS,
        "focus": FOCUS,
        "groups": {},
    }
    with TemporaryDirectory(prefix="k4_204_") as folder:
        tmp = Path(folder)
        exe = prepare(tmp, w)
        solver = compile_rust(HERE / "maximize.rs", tmp / "maximize.exe")
        for name, bank in banks(tmp).items():
            positive, truth = control(bank, rng, pt)
            k = len(bank)
            row = {"keys": k, "tables": k * factorial(len(OTHER)), "truth": truth, "tests": {}}
            results["groups"][name] = row
            for label, ct in {"real": CT, "positive": positive, "shuffled": negative}.items():
                start_time = perf_counter()
                result = direct(bank, ct, w, solver) if k < 100 else wider(bank, ct, w, solver, tmp, exe)
                print(
                    name,
                    label,
                    result.get("passes"),
                    result.get("top"),
                    result.get("maximum_decided"),
                    round(perf_counter() - start_time, 2),
                    flush=True,
                )
                row["tests"][label] = result
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
