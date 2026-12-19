"""9列の公開制約と偶奇から四つの出力を比較する。外部の二字組表は使用しない。"""

import json
import random
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations, product
from math import comb, factorial, prod
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).parent
M, W, N, HALF = len(AZ), 9, len(CT), len(AZ) // 2
TARGET = [i - 1 for i in (45, 46, 93, 94)]
assert len({i % W for i in TARGET}) == 4 and not set(TARGET).intersection(PUBLIC)
COMPARE = [(TARGET[0], TARGET[2]), (TARGET[1], TARGET[3])]
HIDDEN = [i for i in range(N) if i not in PUBLIC]
TRAIN, HELD = [{s + h: x for h, x in enumerate(w)} for s, w in sorted(CRIBS.items())]
SEED, SIZE = 16845, 128


def tag(i, y):
    return (i + 1 + AZ.index(y)) % 2


def value(p):
    return {"exact": str(p), "decimal": float(p)}


def fits(row, x, base):
    return row.get(x) == base or (x not in row and base not in row.values())


class Model:
    def __init__(self, public, received, limit):
        # 入力はここでは公開位置に限る。対象4か所や未知部の頻度は渡さない。
        assert set(public) == set(received) <= set(PUBLIC)
        self.fixed = {}
        for i, x in public.items():
            assert self.fixed.setdefault(x, tag(i, received[i])) == tag(i, received[i])
        self.free = "".join(x for x in AZ if x not in self.fixed)
        self.spare = [HALF - list(self.fixed.values()).count(g) for g in (0, 1)]
        self.partitions = comb(len(self.free), self.spare[1])
        self.rows, self.pool = [], []
        self.keys = self.partitions
        for j in range(W):
            column, unused = {}, {}
            for d in range(1, M, 2):
                if min(d, M - d) > limit:
                    continue
                row = {}
                for i, x in public.items():
                    if i % W != j:
                        continue
                    base = (AZ.index(received[i]) - i // W * d) % M
                    if not fits(row, x, base):
                        break
                    row[x] = base
                else:
                    column[d] = row
                    unused[d] = [
                        [k for k in range(M) if k not in row.values() and (j + 1 + k) % 2 == g]
                        for g in (0, 1)
                    ]
            assert column
            self.rows.append(column)
            self.pool.append(unused)
            self.keys *= sum(prod(factorial(len(r)) for r in pools) for pools in unused.values())
            assert len({tuple(map(len, pools)) for pools in unused.values()}) == 1
        self.vectors = prod(map(len, self.rows))

    def distribution(self, i, y):
        """固定された群の各文字に対する逆引きの重み。* は同群の未登場1文字。"""
        g, j = tag(i, y), i % W
        dist = Counter()
        for d, row in self.rows[j].items():
            h = (AZ.index(y) - i // W * d) % M
            if h in row.values():
                (x,) = [x for x in row if row[x] == h]
                dist[x] += 1
            else:
                weight = F(1, len(self.pool[j][d][g]))
                dist["*"] += weight
                for x, b in self.fixed.items():
                    if b == g and x not in row:
                        dist[x] += weight
        factor = len(self.rows[j])
        ans = {x: F(dist[x], factor) for x in [*self.fixed, "*"]}
        assert sum(ans.values()) + (self.spare[g] - 1) * ans["*"] == 1
        return ans

    def mass(self, code, text):
        """四文字を同時に実現する完全な鍵の割合。各位置は異なる列にある。"""
        extra = {}
        prob = F(1)
        for i, y, x in zip(TARGET, code, text, strict=True):
            g, t = tag(i, y), self.distributions[i, y]
            if x in self.fixed:
                prob *= t[x]
            elif extra.setdefault(x, g) == g:
                prob *= t["*"]
            else:
                return F(0)
        choose = self.spare[1] - sum(extra.values())
        left = len(self.free) - len(extra)
        return prob * F(comb(left, choose), self.partitions) if 0 <= choose <= left else F(0)

    def freeze(self):
        """公開制約だけで全26^4出力の一致率を決める。"""
        self.distributions = {(i, y): self.distribution(i, y) for i in TARGET for y in AZ}
        self.pairs = []
        for i, k in COMPARE:
            agreement = {}
            for a, b in product(AZ, repeat=2):
                g = tag(i, a)
                if g != tag(k, b):
                    agreement[a, b] = F(0)
                    continue
                s, t = self.distributions[i, a], self.distributions[k, b]
                agreement[a, b] = sum(s[x] * t[x] for x in self.fixed) + self.spare[g] * s["*"] * t["*"]
            self.pairs.append(agreement)
        self.strata = {}
        for name in (
            "all",
            "aligned",
            "repeat",
            "repeat_even",
            "repeat_odd",
            "repeat_even_odd",
            "repeat_odd_even",
        ):
            hist = []
            for j, grid in enumerate(self.pairs):
                h = Counter()
                for (a, b), p in grid.items():
                    if name == "aligned" and AZ.index(a) % 2 != AZ.index(b) % 2:
                        continue
                    if name.startswith("repeat") and a != b:
                        continue
                    if name.startswith("repeat_"):
                        bits = name.split("_")[1:]
                        if AZ.index(a) % 2 != int(bits[j % len(bits)] == "odd"):
                            continue
                    h[p] += 1
                hist.append(h)
            full = Counter()
            for (u, a), (v, b) in product(hist[0].items(), hist[1].items()):
                full[u * v] += a * b
            self.strata[name] = compare_distributions(full)
        assert self.strata["all"]["mean"] == F(1, M * M)

    def score(self, code):
        a, b, c, d = code
        return self.pairs[0][a, c] * self.pairs[1][b, d]


def compare_distributions(hist):
    n = sum(hist.values())
    same = sum(k * count for k, count in hist.items())
    diff = n - same
    assert 0 < same < n
    tv = sum(count * abs(p / same - (1 - p) / diff) for p, count in hist.items()) / 2
    return {"outputs": n, "mean": same / n, "total_variation": tv, "balanced_accuracy": (1 + tv) / 2}


def decide(p, q):
    return "same" if p > q else "different" if p < q else "tie"


def diagnose(model, actual):
    # 刻字対反復のほか、反復かつ実物と同じ偶奇に絞った比較も提示する。
    assert actual[:2] == actual[2:]
    bits = ["odd" if AZ.index(c) % 2 else "even" for c in actual[:2]]
    last = "repeat_" + "_".join(bits[:1] if bits[0] == bits[1] else bits)
    p = model.score(actual)
    out = {}
    for label in ("all", "aligned", "repeat", last):
        record = model.strata[label]
        mean = record["mean"]
        out[label] = {k: value(v) if k != "outputs" else v for k, v in record.items()}
        out[label].update(
            likelihood_ratio=value(p * (1 - mean) / (mean * (1 - p))), verdict=decide(p, mean)
        )
    return out


def predicted(model):
    front, held = {}, {}
    for i, y in enumerate(CT):
        if i in TRAIN or i in TARGET:
            continue
        dist = model.distribution(i, y)
        for x in model.fixed:
            if dist[x] == 1:
                (held if i in HELD else front)[i + 1] = x
    return {"predicted": front, "held": held, "hits": sum(HELD[j - 1] == x for j, x in held.items())}


def links(model):
    data = {}
    for i in TARGET:
        j, matches = i % W, {}
        for k in range(j, N, W):
            if k == i:
                continue
            subset = [
                d
                for d in model.rows[j]
                if (AZ.index(CT[i]) - AZ.index(CT[k]) - (i - k) // W * d) % M == 0
            ]
            if subset:
                matches[k + 1] = subset
        data[i + 1] = {
            "column": j + 1,
            "steps": list(model.rows[j]),
            "matches": matches,
            "forced": [k for k, ds in matches.items() if len(ds) == len(model.rows[j])],
        }
    return data


def make_key(model, pins, rng=None, tags=None, prescribed=None):
    """公開24字と指定された平文・刻字の両方を満たす表を埋める。"""
    labels = dict(model.fixed) if tags is None else tags.copy()
    for i, (x, y) in pins.items():
        assert labels.setdefault(x, tag(i, y)) == tag(i, y)
    free_tags = [b for b in (0, 1) for _ in range(HALF - list(labels.values()).count(b))]
    for x in AZ:
        if x not in labels:
            labels[x] = free_tags.pop()
    assert not free_tags
    key, tables = [], []
    for j in range(W):
        options = list(model.rows[j])
        if prescribed and j in prescribed:
            options = [prescribed[j]]
        if rng:
            rng.shuffle(options)
        for d in options:
            row = model.rows[j][d].copy()
            for i, (x, y) in pins.items():
                if i % W == j:
                    h = (AZ.index(y) - i // W * d) % M
                    if not fits(row, x, h):
                        break
                    row[x] = h
            else:
                break
        else:
            raise AssertionError((pins, j))
        for b in (0, 1):
            pool = [k for k in range(M) if k not in row.values() and (j + 1 + k) % 2 == b]
            if rng:
                rng.shuffle(pool)
            for x in AZ:
                if labels[x] == b and x not in row:
                    row[x] = pool.pop()
            assert not pool
        tables.append("".join(AZ[row[x]] for x in AZ))
        key.append(d)
    return {
        "direction": "forward",
        "columns": AZ,
        "output": AZ,
        "first_column": 1,
        "first_row_shift": 0,
        "odd": "".join(x for x in AZ if labels[x]),
        "steps": key,
        "tables": tables,
    }


def support(model, code):
    def witness(text):
        pins = dict(zip(TARGET, zip(text, code)))
        key = make_key(model, pins)
        pt = "".join(
            AZ[key["tables"][i % W].index(AZ[(AZ.index(y) - i // W * key["steps"][i % W]) % M])]
            for i, y in enumerate(CT)
        )
        assert "".join(pt[i] for i in TARGET) == text
        return key | {"plaintext": pt}

    groups, bank = defaultdict(list), {}
    for a, b in product(AZ, repeat=2):
        pair = a + b
        p = model.mass(code, pair * 2)
        if p:
            count = p * model.keys
            assert count.denominator == 1
            groups[count.numerator].append(pair)
            bank[pair] = witness(pair * 2)
    alternatives = {}
    for text in map("".join, product(AZ, repeat=4)):
        kind = ("1" if text[0] == text[2] else "0") + ("1" if text[1] == text[3] else "0")
        if kind != "11" and kind not in alternatives and model.mass(code, text):
            alternatives[kind] = witness(text)
        if len(alternatives) == 3:
            break
    assert len(alternatives) == 3
    u = model.pairs[0][code[0], code[2]]
    v = model.pairs[1][code[1], code[3]]
    pieces = {"11": u * v, "10": u * (1 - v), "01": (1 - u) * v, "00": (1 - u) * (1 - v)}
    counts = {k: int(p * model.keys) for k, p in pieces.items()}
    assert sum(counts.values()) == model.keys
    assert sum(k * len(v) for k, v in groups.items()) == counts["11"]
    return {
        "allowed": len(bank),
        "groups": dict(groups),
        "counts": counts,
        "first": value(u),
        "second": value(v),
        "joint": value(u * v),
    }, {"same": bank, "different": alternatives}


def synthetic(rng, model, labelings, same, repeat):
    # 4列は相異なる。必要な1マスを各表から先に一様抽出し、採用時に残りを一様に埋める。
    attempts = 0
    while True:
        attempts += 1
        tags = rng.choice(labelings)
        left = rng.choice(AZ) + rng.choice(AZ)
        right = left
        if not same:
            while right == left:
                right = rng.choice(AZ) + rng.choice(AZ)
        text = left + right
        pins, key = {}, {}
        for i, x in zip(TARGET, text):
            j = i % W
            step = rng.choice(tuple(model.rows[j]))
            row = model.rows[j][step]
            h = row[x] if x in row else rng.choice(model.pool[j][step][tags[x]])
            pins[i] = x, AZ[(h + i // W * step) % M]
            key[j] = step
        code = "".join(pins[i][1] for i in TARGET)
        if not repeat or code[:2] == code[2:]:
            break
    full = make_key(model, pins, rng, tags, key)
    pt = dict(PUBLIC) | dict(zip(TARGET, text))
    plain = "".join(pt[i] if i in pt else rng.choice(AZ) for i in range(N))
    encrypted = "".join(
        AZ[(AZ.index(full["tables"][i % W][AZ.index(x)]) + i // W * full["steps"][i % W]) % M]
        for i, x in enumerate(plain)
    )
    assert "".join(encrypted[i] for i in TARGET) == code
    assert all(encrypted[i] == CT[i] for i in PUBLIC)
    assert model.mass(code, text) > 0
    return encrypted, attempts


def shuffled(rng, repeat):
    attempts = 0
    while True:
        attempts += 1
        sel = rng.sample(HIDDEN, 4)
        code = "".join(CT[i] for i in sel)
        if not repeat or code[:2] == code[2:]:
            break
    pos = [i for i in HIDDEN if i not in sel]
    rng.shuffle(pos)
    ch = list(CT)
    for dst, src in zip(TARGET + [i for i in HIDDEN if i not in TARGET], sel + pos, strict=True):
        ch[dst] = CT[src]
    assert sorted(ch) == sorted(CT)
    return "".join(ch), attempts


def controls(model, limit):
    rng = random.Random(SEED + limit)
    labelings = [
        model.fixed | {x: int(x in group) for x in model.free}
        for group in combinations(model.free, model.spare[1])
    ]
    assert len(labelings) == model.partitions
    out = {}
    for mode in ("all", "repeat"):
        stats = {}
        for kind in ("same", "different", "shuffle"):
            codes, trials, counts = [], 0, Counter()
            for _ in range(SIZE):
                if kind == "shuffle":
                    ciphertext, attempts = shuffled(rng, mode == "repeat")
                else:
                    ciphertext, attempts = synthetic(
                        rng, model, labelings, kind == "same", mode == "repeat"
                    )
                code = "".join(ciphertext[i] for i in TARGET)
                trials += attempts
                codes.append(code)
                p = model.score(code)
                assert (kind != "same" or p) and (kind != "different" or p < 1)
                counts[decide(p, model.strata[mode]["mean"])] += 1
            stats[kind] = {"attempts": trials, "decisions": dict(counts), "observed": codes}
        out[mode] = stats
    return out


def main():
    keybank, out, checks = {}, {}, {}
    for limit in (13, 3):
        early = Model(TRAIN, {i: CT[i] for i in TRAIN}, limit)
        main = Model(PUBLIC, {i: CT[i] for i in PUBLIC}, limit)
        main.freeze()
        code = "".join(CT[i] for i in TARGET)
        match, keybank[limit] = support(main, code)
        out[limit] = record = dict(
            steps=[list(r) for r in main.rows],
            vectors=main.vectors,
            partitions=main.partitions,
            keys=main.keys,
            front=predicted(early),
            links_early=links(early),
            links=links(main),
            **match,
            inference=diagnose(main, code),
        )
        checks[limit] = controls(main, limit)
        print(
            limit,
            record["vectors"],
            record["allowed"],
            record["first"],
            record["second"],
            record["joint"],
            record["inference"],
            record["links"],
            flush=True,
        )
        for k, cases in checks[limit].items():
            print(k, {name: c["decisions"] for name, c in cases.items()}, flush=True)
    for path, data in [
        ("results", {"seed": SEED, "trials": SIZE, "real": out}),
        ("controls", checks),
        ("examples", keybank),
    ]:
        (HERE / (path + ".json")).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
