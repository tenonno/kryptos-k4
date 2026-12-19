"""H238 使える送りと表を独立に積算する小区間、偶奇単独の厳密な前向き計算。"""

import gzip
import json
from itertools import product
from math import comb

import numpy as np

from experiments.crib_parity_english.run import partitions
from experiments.width_sequential.runner import (
    AZ,
    HERE,
    LIVE,
    STYLES,
    B,
    N,
    P,
    aggregate,
    estimate,
    material,
    render,
)
from k4.data import check_cribs


def check_inputs(bank):
    for rec in bank:
        pt = rec["plain"]
        assert check_cribs(pt) == (len(P), len(P))
        w, limit = STYLES[rec["model"]]
        actual = ["-"] * N
        groups = {}
        for j in range(w):
            key, step = rec["rows"][j], rec["shifts"][j]
            assert "".join(sorted(key)) == AZ and min(step, 26 - step) <= limit and (w + step) % 2 == 0
            for x, y in zip(AZ, key, strict=True):
                bit = (AZ.index(y) + j + 1) % 2
                assert groups.setdefault(x, bit) == bit
            wheel = AZ
            for i in range(j, N, w):
                actual[i] = AZ.index(wheel[AZ.index(key[AZ.index(pt[i])])])
                wheel = wheel[step:] + wheel[:step]
        assert actual == rec["code"] and sorted(actual) == sorted(rec["control"])
        for i, x in enumerate(actual):
            if i not in LIVE:
                assert x == rec["control"][i]
            else:
                assert (x - rec["control"][i]) % 2 == 0
        for inp in render(actual):
            assert inp[21:46] == "-" * 25


def baseline(code, m, known=B, live=LIVE):
    tags = {x: (i + 1 + code[i]) % 2 for i, x in known.items()}
    rows = partitions(tags)
    acc = 0.0
    for k in range(0, len(rows), 2048):
        part = rows[k : k + 2048]
        weight = np.ones(len(part))
        a = None
        for i in live:
            if i - 1 not in live:
                if a is not None:
                    weight *= a.sum(1)
                a = m[-1]
            else:
                a = a @ m[:26]
            a = a * (2 * (part == ((i + 1 + code[i]) % 2)))
        acc += float((weight * a.sum(1)).sum())
    return acc / len(rows)


def exact(code, m, style, slots):
    """指定3文字を直接置く。各列に整合する送りの数と残り表の割当数から求める。"""
    w, limit = STYLES[style]
    shifts = sorted({d % 26 for d in range(-limit, limit + 1) if (w + d) % 2 == 0})
    labels = {i: AZ.index(x) for i, x in B.items()}

    def probability(obs):
        sides = {}
        for i, x in obs.items():
            bit = (i + 1 + code[i]) % 2
            if sides.setdefault(x, bit) != bit:
                return 0
        p = comb(26 - len(sides), 13 - sum(sides.values()))
        if w == 0:
            return p / 13 ** len(obs)
        for j in range(w):
            selected = [(i, x) for i, x in obs.items() if i % w == j]
            if not selected:
                continue
            if len(selected) == 1:
                p /= 13
                continue
            ways = 0
            for d in shifts:
                pairs = {(x, (code[i] - d * (i // w)) % 26) for i, x in selected}
                if len(pairs) == len(dict(pairs)) == len({y for _, y in pairs}):
                    ways += 1
            if ways == 0:
                return 0
            p *= ways / len(shifts)
            filled = [0, 0]
            for x in {x for i, x in selected}:
                p /= 13 - filled[sides[x]]
                filled[sides[x]] += 1
        return p

    base = probability(labels)
    acc = np.zeros((len(slots), 26))
    for letters in product(range(26), repeat=len(slots)):
        add = dict(zip(slots, letters, strict=True))
        mass = probability(labels | add) / base
        if not mass:
            continue
        for i, x in add.items():
            mass *= 26 * m[add.get(i - 1, 26), x]
        acc[np.arange(len(slots)), letters] += mass
    z = acc[0].sum()
    return z, acc / z


def checks(bank, model):
    small = [r for r in bank if r["index"] == 0]
    code = small[0]["code"]
    uniform = np.full_like(model, 1 / 26)
    unit = estimate(uniform, [r["code"] for r in small], 422000, particles=512, repeat=2, workers=1)
    assert np.allclose(unit[..., 0], 1, atol=1e-11, rtol=0)
    errors = []
    for shift, slots in enumerate([(0, 1, 9), (0, 1, 16)]):
        q = [(i + 1,) for i in slots]
        for kind, lm in enumerate([model, np.tile(model[-1], (27, 1))]):
            v = estimate(
                lm,
                [code],
                926000 + 10000 * shift + 50000 * kind,
                live=slots,
                queries=q,
                particles=16384,
                repeat=16,
                workers=1,
            )
            z, p = aggregate(v)
            for j, style in enumerate(STYLES):
                ref, prob = exact(code, lm, style, slots)
                err = abs(z[0, j] / ref - 1)
                dist = abs(p[0, j] - prob).max()
                errors.append(
                    {
                        "style": style,
                        "model": kind,
                        "positions": [i + 1 for i in slots],
                        "exact": ref,
                        "relative_error": float(err),
                        "largest_difference": float(dist),
                    }
                )
    assert max(float(item["relative_error"]) for item in errors) < 0.03
    assert max(float(item["largest_difference"]) for item in errors) < 0.015
    return errors


def main():
    model, _ = material()
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        sample = json.load(f)
    check_inputs(sample)
    checksums = checks(sample, model)
    print(
        len(sample),
        max(row["relative_error"] for row in checksums),
        max(row["largest_difference"] for row in checksums),
        flush=True,
    )
    screen = json.loads((HERE / "screen.json").read_text())
    raw = np.asarray(screen["likelihoods"])
    ratios = []
    for j, x in enumerate(sample):
        if x["index"] == 0:
            ref = baseline(x["code"], model)
            ratios.append(float(raw[2 * j, -1].mean() / ref))
    assert max(abs(y - 1) for y in ratios) < 0.1
    print(ratios)
    val = {"checked": len(sample), "short": checksums, "baseline_ratios": ratios}
    (HERE / "verification.json").write_text(json.dumps(val, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
