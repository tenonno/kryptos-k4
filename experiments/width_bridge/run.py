"""H262　H260と同じ隠し方と試料を使い、各区切りの内側を総和する。"""

import gzip
import json
import sys
from time import perf_counter

from experiments.width_bridge.model import HERE, SEED, examine
from experiments.width_hidden_four.run import HERE as SRC
from experiments.width_parity_pairs.run import DRAWS, PRECISE, REPS, material


def inputs():
    with gzip.open(SRC / "samples.json.gz", "rt") as f:
        old = [r for r in json.load(f) if r["kind"] != "precise"]
    assert len(old) == 196 and all(r["scope"] == "41-44" for r in old)
    for row in old:
        yield row["kind"], row["index"], row["code"]
    for k in range(REPS):
        yield "precise", k, old[0]["code"]


def save(rows):
    temp = HERE / "samples.tmp"
    with gzip.GzipFile(filename=str(temp), mode="wb", mtime=0) as f:
        f.write(json.dumps(rows, separators=(",", ":")).encode())
    temp.replace(HERE / "samples.json.gz")


def main():
    m, _ = material()
    t = perf_counter()
    rows = []
    if "--resume" in sys.argv:
        with gzip.open(HERE / "samples.json.gz", "rt") as f:
            rows = json.load(f)
    for k, (kind, j, code) in enumerate(inputs()):
        seed = SEED * 10000 + 2 * k
        fine = kind == "precise"
        info = {"kind": kind, "index": j, "code": code, "seed": seed}
        if k < len(rows):
            assert all(rows[k][a] == v for a, v in info.items())
            continue
        cases = [
            examine(code, m, s, PRECISE if fine else DRAWS, seed + s, fine and j % 2 == 1)
            for s in range(2)
        ]
        rows.append({**info, "cases": cases})
        if k == 0 or k % 5 == 4 or fine:
            save(rows)
            print(
                k,
                kind,
                [
                    (round(c["ratio"], 4), round(c["44"][19], 3)) if "44" in c else c["status"]
                    for c in cases
                ],
                round(perf_counter() - t),
                flush=True,
            )


if __name__ == "__main__":
    main()
