"""実物の各反復位置を伏せ、その位置の観測による尤度比の変化を測る。"""

import json
from collections import Counter
from fractions import Fraction

from .direct import CT, HERE, PAIRS, PUBLIC, Direct


def completions(slots):
    if len(slots) == 2:
        i, j = slots
        for s in PAIRS:
            a = CT[:i] + s + CT[i + 2 : j]
            for t in PAIRS:
                yield a + t + CT[j + 2 :]
    else:
        (i,) = slots
        for s in PAIRS:
            yield CT[:i] + s + CT[i + 2 :]


def inspect(m, slots):
    # 全補完での異なる刻字対数だけが分母を変えるので、同じ型はまとめて数える。
    counts = Counter()
    labels = tuple(m.output)
    partial = [i for i, _, _ in m.edge]
    example = {}
    for ct in completions(slots):
        observed = Counter(ct[i : i + 2] for i in m.starts)
        requested = tuple(ct[j : j + 2] for j in partial)
        if len(set(requested) | set(labels)) < len(labels) + len(requested):
            continue
        known = tuple(observed.pop(y) for y in labels + requested)
        group = (known, tuple(sorted(Counter(observed.values()).items())))
        example[group] = ct
        counts[group] += 1
    mass = sum(m.terms(example[g])[0] * copies for g, copies in counts.items())
    actual = m.terms(CT)[0]
    return float(actual / mass), mass / m.public, len(counts)


def main():
    report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    pair = [Direct(i, PUBLIC, report["counts"]) for i in range(2)]
    slots = {}
    for side, meta in enumerate(report["design"]["full"]):
        for group in meta["repeats"].values():
            for start in group:
                if not {start - 1, start} & PUBLIC.keys():
                    slots[(start - 1,)] = side + 1
    slots[(13, 42)] = 0
    out = []
    for indices, side in slots.items():
        a, b = [inspect(m, indices) for m in pair]
        ratio = a[1] / b[1]
        multiplier = a[0] / b[0]
        assert abs(float(ratio) * multiplier - report["observed"]["full"]["ratio"]) < 1e-13
        if indices == (42,):
            assert ratio == Fraction(report["masked"]["full"]["ratio_exact"])
        out.append(
            {
                "starts": [i + 1 for i in indices],
                "alignment": side,
                "likelihoods": [a[0], b[0]],
                "ratio_omitting": float(ratio),
                "evidence_added": multiplier,
                "profiles": [a[2], b[2]],
            }
        )
        print(indices, a[0], b[0], float(ratio), multiplier, flush=True)
    (HERE / "influence.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
