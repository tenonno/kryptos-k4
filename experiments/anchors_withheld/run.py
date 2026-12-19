"""H232　43・44を一切表に与えず、後続2字の刻字だけから全平文字を積算する。"""

import gc
import json
from functools import lru_cache
from pathlib import Path

from experiments.anchors_blind_pair.marginal import PAIR
from experiments.anchors_closed_word.run import SOURCES, Closed, source
from experiments.anchors_six.run import (
    AZ,
    COUNTS,
    END,
    TRI,
    column,
    joint_table,
    language,
    np,
    options,
    samples,
)

HERE = Path(__file__).resolve().parent
M = 26
S = 26


def next_four(m, states):
    # 42までの履歴ごとに Pr(43=x,45-46)、Pr(44=y,45-46)、Pr(ST,45-46)。
    p, t = m.p, m.next

    @lru_cache(4096)
    def last(h):
        s = t[h, S]
        return (
            p[h, :M, None] * m.future[1][t[h, :M]] + p[h, S] * p[s, :M, None] * m.future[1][t[s, :M]]
        ).ravel()

    out = np.zeros((len(states), 53, 676))
    for j, h in enumerate(states):
        z = np.zeros((M, M, 676))
        for a, w in ((h, 1.0), (t[h, S], p[h, S])):
            for x, u in enumerate(t[a, :M]):
                left = w * p[a, x]
                for b, f in ((u, left), (t[u, S], left * p[u, S])):
                    future = np.stack([last(int(v)) for v in t[b, :M]])
                    z[x] += f * p[b, :M, None] * future
        assert abs(z.sum() - 1) < 1e-10
        out[j, :M] = z.sum(axis=1)
        out[j, M : 2 * M] = z.sum(axis=0)
        out[j, -1] = z[divmod(PAIR, M)]
    return out


def columns(front, code, groups=(0, 0)):
    # 37と46を同じ列に固定し、他の位置について使用可能な偶奇分割の比率を掛ける。
    # 43・44を使わない。35,38,39の順にTRIを参照。36は公開条件から決まる。
    right, masks = options(END, (44, 45), code)
    histories = front.shape[0]
    before = np.zeros((2, histories))
    after = np.zeros((2, histories, 676))
    for k in (0, 1):
        single = np.ones(TRI.shape[1])
        for i, letters in zip((34, 37, 38), TRI, strict=True):
            single *= np.asarray(column(k, i, code[i]))[letters]
        extra = np.array(column(k, 44, code[44]))[END[0, right]]
        prev = np.array(column(k, 36, code[36]))
        together = joint_table(code, k, 36)
        for x in np.flatnonzero(prev):
            values = np.full(TRI.shape[1], x)
            ids, partial = options(np.vstack((values, TRI)), (36, 34, 37, 38), code)
            ok = single[ids] > 0
            ids, partial = ids[ok], partial[:, ok]
            if not len(ids):
                continue
            row = TRI[0, ids] * M**3 + x * M**2 + ids % (M**2)
            prior = COUNTS[np.bitwise_count(partial[0]), np.bitwise_count(partial[1])]
            # 45・46の指定前の重みでは、未使用の2文字への制約はまだ加えない。
            old = front[:, row] * single[ids]
            before[k] += prev[x] * (old @ prior)
            scale = extra * together[x, END[1, right]]
            j = np.flatnonzero(scale > 0)
            if not len(j):
                continue
            a = partial[0, :, None] | masks[0, j] | groups[0]
            b = partial[1, :, None] | masks[1, j] | groups[1]
            dist = COUNTS[np.bitwise_count(a), np.bitwise_count(b)]
            dist[(a & b) != 0] = 0
            after[k][:, right[j]] += (old @ dist) * scale[j]
    return before, after


def describe(row):
    total = row[:M].sum()
    if total <= 0:
        return None
    row = row / total
    assert abs(row[M : 2 * M].sum() - 1) < 1e-11
    return {
        "43": dict(zip(AZ, row[:M].tolist(), strict=True)),
        "44": dict(zip(AZ, row[M : 2 * M].tolist(), strict=True)),
        "ST": float(row[-1]),
        "normalizer": float(total),
    }


def run_group(name, trials):
    model = Closed(source(name))
    front, pairs, states = language(model=model, state_ids=True)
    tail = next_four(model, states)
    plain = tail.sum(axis=2)
    assert np.allclose(plain[:, -1], pairs[:, PAIR])
    assert np.allclose(plain[:, :M], pairs.reshape(-1, M, M).sum(axis=2))
    assert np.allclose(plain[:, M : 2 * M], pairs.reshape(-1, M, M).sum(axis=1))
    records = []
    for label, code, _, idx in trials:
        before, after = columns(front, code)
        start = before @ plain
        finish = np.einsum("ihp,hjp->ij", after, tail)
        values = {}
        for k, key in enumerate(("small", "all")):
            values[key] = {"before": describe(start[k]), "after": describe(finish[k])}
        if label == "actual":
            for k, item in values.items():
                print(
                    name,
                    k,
                    [
                        (max(x["44"], key=x["44"].get), x["44"]["T"], x["43"]["S"], x["ST"])
                        for x in item.values()
                    ],
                    flush=True,
                )
        records.append({"origin": label, "index": idx, "weights": values})
    return records


def main():
    trials = list(samples())
    groups = {}
    for name in SOURCES:
        groups[name] = run_group(name, trials)
        gc.collect()
        print("completed", name, flush=True)
    (HERE / "results.json").write_text(json.dumps(groups, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
