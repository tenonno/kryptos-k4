"""H224　6文字の同時分布。35と44で共有する置換表の確率を1回だけ掛ける。"""

import json
from math import comb
from pathlib import Path
from random import Random

from experiments.anchors_blind_pair.marginal import (
    AZ,
    BASIC,
    COLUMNS,
    CT,
    LETTER,
    PAIR,
    PINS,
    PUBLIC,
    TRIPLE,
    column,
    language,
    np,
)
from experiments.anchors_our_plan.language import encode, spell
from experiments.anchors_prose.run import plant
from experiments.anchors_replication.restore import GROUPS
from experiments.anchors_replication.verify import reconstruct

HERE = Path(__file__).resolve().parent
SEED = 22443
NAMES = ("parity", "small", "all")
CODE = [AZ.index(x) for x in CT]
TRI = np.indices((26, 26, 26)).reshape(3, -1)
END = np.indices((26, 26)).reshape(2, -1)
SIDES = {BASIC[i]: (i + 1 + CODE[i]) % 2 for i in PUBLIC}
FREE = sorted(set(range(26)) - set(SIDES))
BITS = np.array([1 << FREE.index(x) if x in FREE else 0 for x in range(26)], dtype=np.uint16)
ELIGIBLE = np.array([[SIDES.get(x, q) == q for x in range(26)] for q in (0, 1)])
REMAIN = 13 - sum(SIDES.values())
DEN = comb(len(FREE), REMAIN)
assert DEN == 1716


def ratio(zeros, ones):
    z = len(FREE) - ones - zeros
    return comb(z, REMAIN - ones) / DEN if z >= 0 and 0 <= REMAIN - ones <= z else 0.0


COUNTS = np.array([[ratio(a, b) for b in range(14)] for a in range(14)])


def options(seq, slots, code):
    permitted = np.ones(seq.shape[1], bool)
    bitset = np.zeros((2, seq.shape[1]), np.uint16)
    for values, i in zip(seq, slots, strict=True):
        q = (i + 1 + code[i]) % 2
        permitted &= ELIGIBLE[q, values]
        bitset[q] |= BITS[values]
    idx = np.flatnonzero(permitted & ((bitset[0] & bitset[1]) == 0))
    return idx, bitset[:, idx]


def joint_table(code, k, start=34):
    _, taken, opts = COLUMNS[k][start % 9]
    joint = np.zeros((26, 26))
    for step, rev in opts:
        for x in range(26):
            for y in range(26):
                active = rev.copy()
                sizes = [13 - len(taken[q]) for q in (0, 1)]
                prob = 1.0
                for i, v in ((start, x), (start + 9, y)):
                    q = (i + 1 + code[i]) % 2
                    cell = (code[i] - step * (i // 9)) % 26
                    if cell in active:
                        if v != active[cell]:
                            prob = 0
                    elif v in active.values():
                        prob = 0
                    else:
                        active[cell] = v
                        prob /= sizes[q]
                        sizes[q] -= 1
                joint[x, y] += prob / len(opts)
    return joint


def factors(code):
    first = np.ones((3, 26**3))
    second = np.ones((3, 26**2))
    both = np.ones((3, 26, 26))
    for k in (0, 1):
        for i, v in zip(range(36, 39), TRI, strict=True):
            first[k + 1] *= np.asarray(column(k, i, code[i]))[v]
        second[k + 1] = np.asarray(column(k, 42, code[42]))[END[0]]
        both[k + 1] = joint_table(code, k)
    return first, second, both


def scores(front, back, code, truth, visit=None):
    first, second, both = factors(code)
    by35 = np.zeros((3, 26))
    bytri = np.zeros((3, 26**3))
    bypair = np.zeros((3, 26**2))
    st = np.zeros((3, 26**3))
    true = np.zeros(3)
    right, mask = options(END, [42, 43], code)
    follow = back[:, right].copy()
    for x in range(26):
        alpha = np.repeat(x, TRI.shape[1])
        ids, prior = options(np.vstack((alpha, TRI)), [34, 36, 37, 38], code)
        if not len(ids):
            continue
        f = first[:, ids]
        g = second[:, right] * both[:, x, END[1, right]]
        block = x * 26**3
        # 同じ文字が両群に必要な列は不可。残りの13字の分割の割合。
        for begin in range(0, len(ids), 768):
            u = slice(begin, begin + 768)
            left = ids[u]
            a = prior[0, u, None] | mask[0]
            b = prior[1, u, None] | mask[1]
            probs = COUNTS[np.bitwise_count(a), np.bitwise_count(b)]
            probs[(a & b) != 0] = 0
            probs *= front[:, block + left].T @ follow
            if visit is not None:
                visit(x, left, right, probs, f[:, u], g)
            bytri[:, left] += (g @ probs.T) * f[:, u]
            after = (f[:, u] @ probs) * g
            bypair[:, right] += after
            by35[:, x] += after.sum(axis=1)
            if np.any(right == PAIR):
                st[:, left] += f[:, u] * (probs[:, right == PAIR].ravel()[None, :] * g[:, right == PAIR])
            if truth and x == truth[0] and np.any(left == truth[1]) and np.any(right == truth[2]):
                l0 = int(np.where(left == truth[1])[0][0])
                r0 = int(np.where(right == truth[2])[0][0])
                true += f[:, begin + l0] * g[:, r0] * probs[l0, r0]
    rows = {}
    for k, name in enumerate(NAMES):
        total = by35[k].sum()
        if not total:
            rows[name] = None
            continue
        tri = bytri[k] / total
        pair = bypair[k] / total
        assert abs(tri.sum() - 1) < 1e-11 and abs(pair.sum() - 1) < 1e-11
        assert abs(st[k].sum() / total - pair[PAIR]) < 1e-12
        rank = {}
        for label, arr, target, n in [
            ("35", by35[k] / total, None, 1),
            ("37-39", tri, TRIPLE, 3),
            ("39", tri.reshape(-1, 26).sum(axis=0), LETTER, 1),
            ("43", pair.reshape(26, 26).sum(axis=1), AZ.index("D"), 1),
            ("44", pair.reshape(26, 26).sum(axis=0), AZ.index("T"), 1),
            ("43-44", pair, PAIR, 2),
        ]:
            lead = {spell(int(i), n): float(arr[i]) for i in np.argsort(-arr, kind="stable")[:10]}
            rank[label] = {"leaders": lead}
            if target is not None:
                rank[label].update(
                    {"prob": float(arr[target]), "rank": int((arr > arr[target] + 1e-14).sum()) + 1}
                )
            if label == "43":
                rank[label]["S"] = float(arr[AZ.index("S")])
        rank["st_and_p"] = float(st[k, LETTER::26].sum() / total)
        rank["st_and_urp"] = float(st[k, TRIPLE] / total)
        if truth:
            rank["truth"] = float(true[k] / total)
        rows[name] = rank
    return rows


def samples():
    rng = Random(SEED)

    def shuffle(code):
        out = code.copy()
        for q in (0, 1):
            idx = [i for i, x in enumerate(code) if i not in PINS and x % 2 == q]
            for i, j in zip(idx, rng.sample(idx, len(idx)), strict=True):
                out[i] = code[j]
        assert sorted(code) == sorted(out)
        return out

    yield "actual", CODE, None, None
    for _ in range(3):
        yield "actual_shuffle", shuffle(CODE), None, None
    meta = json.loads((HERE.parent / "anchors_replication/results.json").read_text())
    texts = reconstruct(meta)
    for group in GROUPS:
        ids = [j for j, pos in enumerate(meta["positions"]) if pos[0] == group]
        for k, i in enumerate(rng.sample(ids, 2)):
            text = texts[i]
            truth = (AZ.index(text[34]), encode(text[36:39]), encode(text[42:44]))
            code = plant(text, k, SEED + 10000 * k + i)
            assert all(code[j] == CODE[j] for j in PINS)
            yield NAMES[k + 1], code, truth, i
            yield "shuffle", shuffle(code), truth, i


def main():
    front, back = language()
    trials = []
    for name, code, truth, i in samples():
        values = scores(front, back, code, truth)
        if name in ("small", "all"):
            assert values[name]["truth"] > 0
        if name == "actual":
            for label, stats in values.items():
                print(
                    label,
                    [
                        (p, list(stats[p]["leaders"].items())[:1], stats[p]["rank"], stats[p]["prob"])
                        for p in ("39", "43", "44", "43-44")
                    ],
                    flush=True,
                )
        print(name, [round(r["43"]["prob"], 4) if r else None for r in values.values()], flush=True)
        trials.append(
            {"origin": name, "index": i, "cipher": "".join(AZ[x] for x in code), "scores": values}
        )
    (HERE / "results.json").write_text(
        json.dumps({"seed": SEED, "trials": trials}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
