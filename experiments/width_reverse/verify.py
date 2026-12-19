"""H236 同列の送りを直接列挙。合成の検算では暗号文字順を1行ずつ回転。"""

import gzip
import json
from pathlib import Path

import numpy as np

from experiments.anchors_scales.verify import compare
from experiments.width_reverse.run import AZ, CODE, GROUPS, TARGETS, B, N, P, colors
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent


def tables(pins):
    matrix, count = compare(pins)
    assert count == colors(CODE, pins)
    return np.array([[sum(row) / 42, sum(row[:7]) / 7, row[1]] for row in matrix]), count


def check_samples():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        bank = json.load(f)
    count = 0
    for name, (width, limit) in GROUPS.items():
        assert len(bank[name]) == 128
        for rec in bank[name]:
            key = rec["rows"]
            steps = rec["shifts"]
            pt = rec["plain"]
            assert len(key) == len(steps) == width
            assert check_cribs(pt) == (len(P), len(P))
            tags = {}
            ct = [None] * N
            for j, row in enumerate(key):
                assert "".join(sorted(row)) == AZ
                step = steps[j]
                assert (width + step) % 2 == 0 and min(step, 26 - step) <= limit
                for x, y in zip(AZ, row, strict=True):
                    bit = (j + 1 + AZ.index(y)) % 2
                    assert tags.setdefault(x, bit) == bit
                output = AZ
                for i in range(j, N, width):
                    ct[i] = AZ.index(output[AZ.index(row[AZ.index(pt[i])])])
                    output = output[step:] + output[:step]
            assert ct == rec["code"]
            count += 1
    return count


def main():
    raw = json.loads((HERE / "results.json").read_text(encoding="utf8"))["actual"]
    base, prior = tables(B)
    both, _ = tables(P)
    error = []

    def check(measured, saved):
        error.extend((abs(measured - saved) / np.maximum(1, abs(measured))).ravel().tolist())

    check(base, raw["back"])
    check(both, raw["both"])
    check(both.sum(0) / base.sum(0), raw["scores"])
    side = {x: (i + 1 + CODE[i]) % 2 for i, x in B.items()}
    for i in TARGETS:
        for x in AZ:
            q = (i + 1 + CODE[i]) % 2
            if side.get(x, q) != q:
                v = np.zeros(3)
            else:
                rows, n = tables(B | {i: x})
                v = rows.sum(0) / base.sum(0) * n / (13 * prior)
            check(v, raw["predictions"][str(i + 1)][x])
    assert max(error) < 1e-11
    record = {"measurements": len(error), "error": max(error), "enciphered": check_samples()}
    print(record)
    (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
