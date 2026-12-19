"""H232　表の条件付き割合を直接計算し、別の方法で43 Sと44 Tの重みを照合する。"""

import gc
import json
import math
from collections import defaultdict
from functools import lru_cache
from random import Random

from experiments.anchors_joint_readings.verify import PINS, factors
from experiments.anchors_six.run import BITS, COUNTS, ELIGIBLE, column, joint_table
from experiments.anchors_withheld.run import (
    AZ,
    HERE,
    SOURCES,
    Closed,
    columns,
    language,
    np,
    samples,
    source,
)


def inspect(code, rng):
    ct = "".join(AZ[y] for y in code)
    bits = [(i + 1 + y) % 2 for i, y in enumerate(code)]
    hits = 0
    for k, name in enumerate(("small", "all")):
        table = joint_table(code, k, 36)
        for _ in range(128):
            pins = PINS.copy()
            sets = [0, 0]
            for i in (34, 36, 37, 38, 44, 45):
                q = bits[i]
                choices = [v for v in range(26) if ELIGIBLE[q, v] and not BITS[v] & sets[1 - q]]
                x = rng.choice(choices)
                pins[i] = AZ[x]
                sets[q] |= int(BITS[x])
            direct = factors(ct, pins, name)
            p = COUNTS[sets[0].bit_count(), sets[1].bit_count()]
            for i in (34, 37, 38, 44):
                p *= column(k, i, code[i])[AZ.index(pins[i])]
            p *= table[AZ.index(pins[36]), AZ.index(pins[45])]
            assert math.isclose(p, direct, rel_tol=1e-12)
            hits += int(p > 0)
    return hits


def specific(m, states):
    @lru_cache(8192)
    def next_pair(h):
        out = np.zeros((26, 26))
        for i in range(26):
            for before, mass in [(h, 1.0), (m.next[h, 26], m.p[h, 26])]:
                end = m.next[before, i]
                j = m.next[end, 26]
                row = m.p[end, :26] + m.p[end, 26] * m.p[j, :26]
                out[i] += mass * m.p[before, i] * row
        return out.ravel()

    s = AZ.index("S")
    t = AZ.index("T")
    bands = np.zeros((len(states), 4, 676))
    for j, h in enumerate(states):
        active = {h: 1.0}
        for _ in range(2):
            z = defaultdict(float)
            for a, r in active.items():
                for b, p in ((a, 1), (m.next[a, 26], m.p[a, 26])):
                    for x in range(26):
                        z[m.next[b, x]] += r * p * m.p[b, x]
            active = z
        for u, mass in active.items():
            bands[j, 0] += mass * next_pair(u)
        for x, y in sorted({(s, i) for i in range(26)} | {(i, t) for i in range(26)}):
            for gap in range(4):
                u = h
                v = 1.0
                for d, letter in enumerate((x, y)):
                    if (gap >> d) & 1:
                        v *= m.p[u, 26]
                        u = m.next[u, 26]
                    v *= m.p[u, letter]
                    u = m.next[u, letter]
                hits = (x == s, y == t, x == s and y == t)
                for l, on in enumerate(hits, 1):
                    if on:
                        bands[j, l] += v * next_pair(u)
    return bands


def check(name, observed, ct):
    model = Closed(source(name))
    front, pair, states = language(model=model, state_ids=True)
    # 公開語と9列の4字は別途固定。列の集計で43・44などを読めば KeyError になる。
    assert not {42, 43}.intersection(PINS)
    visible = {i: ct[i] for i in (34, 36, 37, 38, 44, 45)}
    before, after = columns(front, visible)
    values = specific(model, states)
    assert np.allclose(values[:, 0].sum(axis=1), 1.0)
    assert np.allclose(values[:, 3].sum(axis=1), pair[:, AZ.index("S") * 26 + AZ.index("T")])
    final = np.einsum("khp,hjp->kj", after, values)
    initial = before @ values.sum(axis=2)
    errors = []
    for k, style in enumerate(("small", "all")):
        for step, table in [("before", initial), ("after", final)]:
            raw = observed[style][step]
            assert math.isclose(raw["normalizer"], table[k, 0], rel_tol=1e-10)
            received = table[k, 1:] / table[k, 0]
            errors.extend(abs(received - [raw["43"]["S"], raw["44"]["T"], raw["ST"]]))
    assert max(errors) < 1e-11
    return list(map(float, errors))


def main():
    tests = list(samples())
    rng = Random(23244)
    hits = sum(inspect(code, rng) for _, code, _, _ in tests)
    doc = json.loads((HERE / "results.json").read_text())
    errors = []
    for name in SOURCES:
        errors += check(name, doc[name][0]["weights"], tests[0][1])
        gc.collect()
    print(hits, len(errors), max(errors))
    record = {
        "tables": len(tests) * 256,
        "nonzero": hits,
        "measurements": len(errors),
        "max_error": max(errors),
    }
    (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
