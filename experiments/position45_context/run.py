"""H173. 13または78字目も共通対の後ろの文字に一致する場合を周辺化する。"""

import json
import os
import time
from collections import defaultdict
from pathlib import Path

for env in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[env] = "1"
import itertools

import numpy as np

from experiments.crib_parity_english.run import encoded_bits
from experiments.position36_language.run import (
    load_data,
    positive,
    shuffle,
    split_tables,
)
from experiments.position45_language.run import comparison, pair_score, ranking
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, N, D = 17345, len(K4_CIPHERTEXT), len(AZ)
(S, front), (L, last) = sorted(CRIBS.items())
U, V = S + len(front), L + len(last)
E, X, Y, F, X2, Y2 = (i - 1 for i in (13, 45, 46, 78, 93, 94))
PUBLIC = {i: AZ.index(c) for i, c in CRIB_CHARS.items()}
TRAIN = {i: PUBLIC[i] for i in range(S, U)}
CONTEXT = {"A_LANST": "LANST", "B_NST": "NST"}
PRIMARY = ("baseline", "A", "B")
MODES = PRIMARY + tuple(CONTEXT)
FIXED = set(PUBLIC) | {E, X, Y, F, X2, Y2}
MOVING = [i for i in range(N) if i not in FIXED]
MOVING_CTX = [i for i in MOVING if i not in range(X - 5, X)]
assert len(MOVING) == 67 and len(MOVING_CTX) == 62


class Block:
    """分割ごとに各偶奇の13文字に計算を制限する。"""

    def __init__(self, rows, pi, t):
        self.n = len(rows)
        self.initial, self.t = pi, t
        self.ids = np.argsort(rows, axis=1, kind="stable").reshape(self.n, 2, D // 2)
        self.maps = [
            [t[self.ids[:, a, :, None], self.ids[:, b, None, :]] for b in (0, 1)] for a in (0, 1)
        ]

    def infer(self, bits, modes, held):
        """公開語内の定数は別に掛ける。未固定の後半は行列の積に含める。"""

        def chars(i):
            return self.ids[:, bits[i]]

        def edge(i):
            return self.maps[bits[i]][bits[i + 1]]

        def forward(start, stop, prev=None):
            p = self.initial[chars(start)] if prev is None else self.t[prev, chars(start)]
            for i in range(start, stop):
                p = (p[:, None, :] @ edge(i))[:, 0, :]
            return p

        def backward(start, stop, after=None):
            p = np.ones((self.n, D // 2)) if after is None else self.t[chars(stop), after]
            for i in range(stop - 1, start - 1, -1):
                p = (edge(i) @ p[:, :, None])[:, :, 0]
            return p

        def bridge(start, stop):
            p = edge(start)
            for i in range(start + 1, stop):
                p = p @ edge(i)
            return p

        def to_x(context):
            if not context:
                return forward(U, X, PUBLIC[U - 1])
            pos = X - len(context)
            codes = [AZ.index(c) for c in context]
            a = forward(U, pos - 1, PUBLIC[U - 1])
            weight = np.sum(a * self.t[chars(pos - 1), codes[0]], axis=1)
            for c, d in itertools.pairwise(codes):
                weight *= self.t[c, d]
            return weight[:, None] * self.t[codes[-1], chars(X)]

        # 左端の区間で13字目を候補別に残す。共通の Y とするのは A だけ。
        prefix = forward(0, E) * backward(E, S - 1, PUBLIC[S])
        prefix_sum = prefix.sum(axis=1)
        suffix = backward(Y2, N - 1)
        path = bridge(F, X2)
        if held:
            # 後半の公開平文を知らない状態。46→78→93の経路を全て集計。
            start = bridge(Y, F)
            usual = None
            if any(m[0] != "B" for m in modes):
                usual = (start @ path).swapaxes(1, 2)
            # B では46→78の両端が Y なので対角要素を使う。
            anchored = np.diagonal(start, axis1=1, axis2=2)[:, None, :] * path.swapaxes(1, 2)
        else:
            # 公開語で前後が分離する。78→93は Y と X を同時に指定できる。
            before = backward(Y, L - 1, PUBLIC[L])
            after = forward(V, F, PUBLIC[V - 1])
            final = (after[:, None, :] @ path)[:, 0, :]
            usual = final[:, :, None] * before[:, None, :]
            anchored = (before * after)[:, None, :] * path.swapaxes(1, 2)
        out = {}
        prefix_x = None
        factor = edge(X) ** 2 * suffix[:, None, :]
        cells = (D * chars(X)[:, :, None] + chars(Y)[:, None, :]).ravel()
        for mode in modes:
            if mode in CONTEXT:
                left = to_x(CONTEXT[mode])
            else:
                if prefix_x is None:
                    prefix_x = to_x("")
                left = prefix_x
            pre = prefix[:, None, :] if mode.startswith("A") else prefix_sum[:, None, None]
            link = anchored if mode.startswith("B") else usual
            mass = (left[:, :, None] * pre) * link * factor
            if held:
                out[mode] = float(mass.sum())
            else:
                out[mode] = np.bincount(cells, weights=mass.ravel(), minlength=D * D)
        return out


def calculation(model, arms, sizes=2048):
    return [Block(arms[j : j + sizes], *model) for j in range(0, len(arms), sizes)]


def estimate(cipher, modes, blocks, held=False):
    bits = encoded_bits(cipher)
    real = encoded_bits(K4_CIPHERTEXT)
    assert all(bits[i] == real[i] for i in (TRAIN if held else PUBLIC))
    assert bits[X] == bits[X2] == 1 and bits[Y] == bits[Y2] == 0
    for mode in modes:
        if mode.startswith("A"):
            assert bits[E] == bits[Y]
        if mode.startswith("B"):
            assert bits[F] == bits[Y]
        if mode in CONTEXT:
            assert not held
            labels = {c: real[i] for i, c in CRIB_CHARS.items()}
            ctx = CONTEXT[mode]
            assert all(bits[X - len(ctx) + i] == labels[c] for i, c in enumerate(ctx))
    result = {m: 0.0 for m in modes}
    for block in blocks:
        for name, amount in block.infer(bits, modes, held).items():
            result[name] += amount
    return result


def synthetic_windows(test, arms, rng):
    """各条件で自然に一致する連続した窓を選ぶ。感度検査の前置語だけ上書きする。"""
    prefixes, middle = [], []
    tails = defaultdict(list)
    for book in test:
        text, author = book["plaintext_97"], book["pt_author"]
        for start in range(N - S + 1):
            prefixes.append((author, text[start : start + S]))
        for start in range(N - (L - U) + 1):
            middle.append((author, text[start : start + L - U]))
        for start in range(V + 1):
            win = text[start : start + N - V]
            tails[win[X2 - V : Y2 - V + 1]].append((author, win))

    def choose(items):
        return items[rng.integers(len(items))]

    samples = {k: [] for k in MODES}
    for name in PRIMARY:
        while len(samples[name]) < 48:
            row = choose(arms)
            author, mid = choose(middle)
            x, y = pair = mid[X - U : Y - U + 1]
            if row[AZ.index(x)] != 1 or row[AZ.index(y)] != 0:
                continue
            options = [(a, w) for a, w in tails[pair] if a != author and (name != "B" or w[F - V] == y)]
            if not options:
                continue
            author_end, end = choose(options)
            choices = [
                w for a, w in prefixes if a not in {author, author_end} and (name != "A" or w[E] == y)
            ]
            if not choices:
                continue
            plain = choose(choices) + front + mid + last + end
            for tag in (k for k in MODES if k == name or k.startswith(name + "_")):
                ctx = CONTEXT.get(tag, "")
                text = plain[: X - len(ctx)] + ctx + plain[X:]
                assert text[X : Y + 1] == text[X2 : Y2 + 1] == pair
                assert name != "A" or text[E] == y
                assert name != "B" or text[F] == y
                _, cipher = positive({"plaintext_97": text}, row[None], rng)
                samples[tag].append((cipher, D * AZ.index(x) + AZ.index(y)))
    return samples


def compact(raw):
    return raw / raw.sum()


def main_tests(test, arms, full):
    rng = np.random.default_rng(SEED)
    real = estimate(K4_CIPHERTEXT, MODES, full)
    odds = arms.astype(float)
    uniform = (odds.T @ (1 - odds)).ravel()
    allowed = uniform > 0
    report = {
        "seed": SEED,
        "partition_count": len(arms),
        "uniform": ranking(compact(uniform)),
        "estimates": {},
    }
    for mode in MODES:
        prob = compact(real[mode])
        assert np.array_equal(prob > 0, allowed) and allowed.sum() == 367
        summary = ranking(prob)
        summary.update(
            entropy_bits=float(-np.sum(prob[allowed] * np.log2(prob[allowed]))),
            top10_mass=float(np.sort(prob)[-10:].sum()),
        )
        report["estimates"][mode] = summary
        print(mode, summary["top_10"], np.sort(prob)[::-1][:5], flush=True)

    null = defaultdict(list)
    paired = {m: [] for m in PRIMARY}
    for _ in range(199):
        for modes, moving in ((PRIMARY, MOVING), (tuple(CONTEXT), MOVING_CTX)):
            cipher = shuffle(K4_CIPHERTEXT, moving, rng)
            row = estimate(cipher, modes, full)
            for tag, raw in row.items():
                null[tag].append(float(compact(raw).max()))
                if tag in PRIMARY and len(paired[tag]) < 4:
                    paired[tag].append((cipher, float(raw.sum())))

    samples = synthetic_windows(test, arms, rng)
    report["controls"] = {}
    for tag in MODES:
        yes, no, truths = [], [], []
        for ct, answer in samples[tag]:
            shuffled = shuffle(ct, MOVING_CTX if tag in CONTEXT else MOVING, rng)
            for text, dest in ((ct, yes), (shuffled, no)):
                raw = estimate(text, (tag,), full)[tag]
                dest.append(compact(raw))
                if tag in PRIMARY and len(dest) <= 4:
                    paired[tag].append((text, float(raw.sum())))
            truths.append(answer)
        report["controls"][tag] = {
            "test": comparison(float(compact(real[tag]).max()), null[tag]),
            "positive": pair_score(yes, truths),
            "shuffled": pair_score(no, truths),
            "uniform": pair_score(np.broadcast_to(compact(uniform), (len(truths), D * D)), truths),
            "distinct_pairs": len(set(truths)),
        }
        if tag in PRIMARY:
            paired[tag].insert(0, (K4_CIPHERTEXT, float(real[tag].sum())))
        print(tag, report["controls"][tag], flush=True)
    return report, paired


def holdout(model, records):
    """保留語の全11字の条件付き確率。分割数で重みの和を割らない。"""
    arms, _ = split_tables(K4_CIPHERTEXT, TRAIN)
    assert len(arms) == 43758
    blocks = calculation(model, arms)
    inner = np.prod([model[1][PUBLIC[i - 1], PUBLIC[i]] for i in range(L + 1, V)])
    report = {"partition_count": len(arms)}
    for mode in PRIMARY:
        start = time.monotonic()
        values = []
        for cipher, numerator in records[mode]:
            denominator = estimate(cipher, (mode,), blocks, held=True)[mode]
            value = numerator * inner / denominator
            assert 0 < value < 1
            values.append(float(np.log(value)))
        assert len(values) == 13
        report[mode] = {
            "real": values[0],
            "real_shuffled": values[1:5],
            "positive": values[5::2],
            "shuffled": values[6::2],
        }
        print("held", mode, round(time.monotonic() - start, 2), report[mode], flush=True)
    return report


def main():
    pi, t, test = load_data()
    model = (pi, t)
    arms, _ = split_tables(K4_CIPHERTEXT, PUBLIC)
    assert len(arms) == 1716
    result, pairs = main_tests(test, arms, calculation(model, arms))
    path = HERE / "results.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    result["holdout"] = holdout(model, pairs)
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
