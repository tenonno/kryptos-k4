"""H191　1枚・2枚の共有、交互と連続切替、対と78字目の検査。"""

import json
from collections import Counter
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS

from .algebra import (
    AZ,
    BLOCKS,
    COL,
    CT,
    NUM,
    PAIRS,
    PHASE,
    POS,
    ROW,
    SEED,
    SMALL,
    M,
    Problem,
    R,
    W,
    assignments,
    build,
    split,
)

HERE = Path(__file__).resolve().parent
FIRST, SECOND = [{s + j: x for j, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
POOL = assignments()
SINGLE = POOL[0]
ALT = "010101010"
CUT = "000000111"
PROTECTED = {i - 1 for i in (43, 44, 45, 46, 51, 52, 81, 82, 93, 94)}
LINKS = [(32, 42), (33, 43), (50, 80), (51, 81), (44, 92), (45, 93)]
SCOPES = {"small": True, "all": False}


def synthetic(rng, mask, word):
    # 反復する刻字対の前半と後半に必要な初期値を、列の鎖に沿って置く。
    for _ in range(50000):
        given = PUBLIC | {42: PUBLIC[32], 43: PUBLIC[33]} | dict(zip(PAIRS, word * 2, strict=True))
        for i in (50, 51):
            given[i] = given[i + 30] = rng.choice(AZ)
        text = "".join(given.get(i, rng.choice(AZ)) for i in POS)
        if len({text[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 3:
            continue
        labels = {x: (i + 1 + NUM[CT[i]]) % 2 for i, x in PUBLIC.items()}
        spare = [b for b in (0, 1) for _ in range(R - list(labels.values()).count(b))]
        rng.shuffle(spare)
        labels.update({x: spare.pop() for x in AZ if x not in labels})
        odd = "".join(x for x in AZ if labels[x])
        tables = []
        for _ in range(len(set(mask))):
            groups = [[x for x in AZ if labels[x] == b] for b in (0, 1)]
            for g in groups:
                rng.shuffle(g)
            tables.append("".join(groups[j % 2].pop() for j in range(M)))
        d = [2 * rng.choice(SMALL) + 1 for _ in range(W)]
        b = [2 * rng.randrange(R) + PHASE[j] for j in range(W)]

        def encode(i, tables=tables, text=text, b=b, d=d):
            j = COL[i]
            return (tables[int(mask[j])].index(text[i]) + b[j] + ROW[i] * d[j]) % M

        for i, k in LINKS:
            b[COL[k]] = (b[COL[k]] + encode(i) - encode(k)) % M
        c = "".join(AZ[encode(i)] for i in POS)
        if len({c[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 3:
            continue
        assert all(c[i] == c[j] and text[i] == text[j] for i, j in LINKS)
        return c, {
            "mask": mask,
            "pt": text,
            "odd": odd,
            "alphabet": tables,
            "d": "".join(AZ[v] for v in d),
            "b": "".join(AZ[v] for v in b),
        }
    raise RuntimeError(mask)


def inputs():
    rng = Random(SEED)
    data = {"real": CT}
    truth = {}
    for mask, name, word in ((SINGLE, "one", "HA"), (ALT, "two", "IN")):
        data[name], truth[name] = synthetic(rng, mask, word)
    hidden = sorted(set(POS) - set(PUBLIC) - PROTECTED)
    for name, c in list(data.items()):
        out = list(c)
        for i, j in zip(hidden, rng.sample(hidden, len(hidden)), strict=True):
            out[i] = c[j]
        data[name + "_shuffle"] = "".join(out)
    return data, truth


def early(c, small):
    p = Problem(c, FIRST)
    forecasts = {}
    for mask in POOL:
        state = build(p, mask, small)
        if not isinstance(state, str):
            pred = {i + 1: x for i, x in state.forced.items() if i in SECOND}
            forecasts[mask] = pred
    return {
        "passed": len(forecasts),
        "predictions": {k: v for k, v in forecasts.items() if v},
        "hits": sum(x == SECOND[i - 1] for pred in forecasts.values() for i, x in pred.items()),
    }


def try_mask(p, mask, small, rng):
    st = build(p, mask, small)
    if isinstance(st, str):
        return st, None
    m = st.sample(rng, 256)
    if m:
        return "ok", m
    m, _ = split(p, mask, small, rng, st, 15000)
    if m is False:
        return "branches", None
    if m is None:
        m = st.sample(rng, 3000)
    return ("ok", m) if m else ("pending", None)


def primary(c, small, rng, pool):
    out = {}
    for label in ["any", "IN", "HA"]:
        fixed = PUBLIC.copy()
        if label != "any":
            fixed.update(zip(PAIRS, label * 2, strict=True))
        p = Problem(c, fixed)
        cases = {}
        for mask in POOL:
            status, m = try_mask(p, mask, small, rng)
            if m:
                status = len(pool)
                pool.append(m)
            cases[mask] = status
        out[label] = cases
        totals = Counter("ok" if type(v) == int else v for v in cases.values())
        print("small" if small else "all", label, dict(totals), flush=True)
    return out


def main():
    data, truth = inputs()
    outputs = {}
    saved = {}
    for name, c in data.items():
        print(name, flush=True)
        samples = []
        early_trials = {scope: early(c, small) for scope, small in SCOPES.items()}
        main_trials = {
            scope: primary(c, small, Random(SEED), samples) for scope, small in SCOPES.items()
        }
        outputs[name] = {"cipher": c, "early": early_trials, "tables": main_trials}
        saved[name] = {
            "pairs": "".join(dict.fromkeys(c[i : i + 2] for i in BLOCKS)),
            "last": c[-1],
            "samples": samples,
        }
    results = {"seed": SEED, "cases": outputs}
    examples = {
        "truth": truth,
        "output": AZ,
        "first_column": 1,
        "first_row_shift": 0,
        "operation": "add",
        "direction": "forward",
        "digraph_start": 1,
        "cases": saved,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    # 鍵1件につき1行。表の文字を重複して保存しない。
    text = json.dumps(examples, separators=(",", ":")).replace('{"mask":', '\n{"mask":')
    (HERE / "examples.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
