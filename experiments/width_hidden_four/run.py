"""H260　41〜44を隠した対照と、複数の隠し方の補助計算。"""

import gzip
import json
from random import Random
from time import perf_counter

from experiments.width_hidden_four.model import AZ, HERE, SCOPES, SEED, U, compare
from experiments.width_parity_pairs.run import (
    CT,
    DRAWS,
    PRECISE,
    SHUFFLES,
    fixtures,
    material,
    summary,
)

REPS = 4
MAIN = "41-44"


def mask(code, positions):
    return "".join("-" if i in positions else x for i, x in enumerate(code))


def move(code, positions, rng):
    base = mask(code, positions)
    other = list(base)
    for b in range(2):
        ids = [i for i in U if i not in positions and AZ.index(base[i]) % 2 == b]
        for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
            other[i] = base[j]
    return "".join(other)


def trials(tests):
    rng = Random(SEED)
    fixed = SCOPES[MAIN]
    yield "actual", 0, MAIN, mask(CT, fixed)
    for j in range(SHUFFLES):
        yield "negative", j, MAIN, move(CT, fixed, rng)
    for j, e in enumerate(tests):
        yield "synthetic", j, MAIN, mask(e["cipher"], fixed)
        yield "mixed", j, MAIN, move(e["cipher"], fixed, rng)
    for name, positions in SCOPES.items():
        for j in range(REPS):
            yield "precise", j, name, mask(CT, positions)


def analyze(rows, tests):
    answer = summary([r for r in rows if r["scope"] == MAIN], tests)
    extras = {}
    for name in SCOPES:
        sub = [r for r in rows if r["scope"] == name and r["kind"] == "precise"]
        if len(sub) > 1:
            extras[name] = summary(sub, tests)["precise"]
    answer["variants"] = extras
    return answer


def save(rows):
    temp = HERE / "sample.tmp"
    with gzip.GzipFile(filename=str(temp), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    temp.replace(HERE / "samples.json.gz")


def main():
    samples = fixtures()
    m, _ = material()
    t = perf_counter()
    rows = []
    for k, (kind, j, name, code) in enumerate(trials(samples)):
        precise = kind == "precise"
        seed = SEED * 10000 + 2 * k
        cases = compare(
            code, m, SCOPES[name], seed, PRECISE if precise else DRAWS, precise and j % 2 == 1
        )
        rows.append(
            {"kind": kind, "index": j, "scope": name, "code": code, "seed": seed, "cases": cases}
        )
        if k == 0 or k % 10 == 9 or precise:
            save(rows)
            print(
                k,
                kind,
                name,
                [round(v.get("ratio", -1), 3) for v in cases],
                round(perf_counter() - t),
                flush=True,
            )
    report = analyze(rows, samples)
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["shuffle"], report["calibration"])


if __name__ == "__main__":
    main()
