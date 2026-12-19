"""H181　全位置の偶奇と反復二字組の同時条件。"""

import json
import random
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from ortools.sat.python import cp_model

from experiments.position45_identity.run import implied_constraints
from k4.data import (
    CRIB_CHARS,
    CRIBS,
    check_cribs,
)
from k4.data import (
    K4_CIPHERTEXT as CT,
)
from k4.data import (
    STD_ALPHABET as AZ,
)

HERE, SEED = Path(__file__).resolve().parent, 18145
M, N = len(AZ), len(CT)
POS = range(1, N + 1)
PUB = {i + 1: x for i, x in CRIB_CHARS.items()}
FIRST, SECOND = [{i + j + 1: x for j, x in enumerate(w)} for i, w in sorted(CRIBS.items())]
TARGET = (45, 46, 93, 94)
MODES = ("same", "IN", "HA")


def tag(c, i):
    return (i + AZ.index(c[i - 1])) % 2


def repeated(c, full):
    starts = range(1, N, 2) if full else TARGET[::2]
    return [(i, j) for i, j in combinations(starts, 2) if c[i - 1 : i + 1] == c[j - 1 : j + 1]]


def state(c, p, full, mode, known):
    """等しい鍵値を持つ位相を結合する。末尾の仮想位相は恒等行。"""
    ids = list(range(p + 1))

    def link(i, j):
        u, v = ids[i], ids[j]
        if u != v:
            ids[:] = [u if a == v else a for a in ids]

    for i, j in repeated(c, full):
        for k in (0, 1):
            link((i - 1 + k) % p, (j - 1 + k) % p)
    assigned = dict(known)
    mode, _, context = mode.partition("+")
    if context:
        assigned.update(enumerate(context, 40))
    if mode != "same":
        assigned.update(zip(TARGET, mode * 2))
    used = {}
    for i, x in assigned.items():
        h, y = (i - 1) % p, c[i - 1]
        link(h, used.setdefault((x, y), h))
        if x == y:
            link(h, p)
    rows = defaultdict(dict)
    for i, x in assigned.items():
        h, y = ids[(i - 1) % p], c[i - 1]
        if h == ids[-1] and x != y or rows[h].setdefault(y, x) != x:
            return None
        if len(set(rows[h].values())) < len(rows[h]):
            return None
    forced, groups = {}, defaultdict(list)
    for i in POS:
        h, y = ids[(i - 1) % p], c[i - 1]
        groups[h].append(i)
        x = y if h == ids[-1] else rows.get(h, {}).get(y)
        if x is not None:
            forced[i] = x
    if full:
        seen = {}
        for i in range(1, N, 2):
            if i in forced and i + 1 in forced:
                u, v = forced[i] + forced[i + 1], c[i - 1 : i + 1]
                if seen.setdefault(u, v) != v:
                    return None
    return ids, rows, forced, groups


def bound(c, st):
    """同じ平文字が必要な各群で少数側の要求を数える。公開は必ず優先する。"""
    ids, rows, forced, _groups = st
    costs = []
    for positions in group_by(
        POS, lambda i: forced.get(i, (ids[(i - 1) % (len(ids) - 1)], c[i - 1]))
    ).values():
        hard = {tag(c, i) for i in positions if i in PUB}
        assert len(hard) <= 1
        votes = Counter(tag(c, i) for i in positions if i not in PUB)
        count = votes[1 - next(iter(hard))] if hard else min(votes[0], votes[1])
        if count:
            options = [
                [i for i in positions if tag(c, i) != q]
                for q in (hard or {0, 1})
                if votes[1 - q] == count
            ]
            costs.append(
                {
                    "positions": positions,
                    "lower": count,
                    "anchored": ids[(positions[0] - 1) % (len(ids) - 1)] in rows,
                    "options": options,
                }
            )
    return {
        "lower": sum(x["lower"] for x in costs),
        "costs": costs,
        "forced": {i: x for i, x in forced.items() if i not in PUB},
    }


def group_by(seq, key):
    out = defaultdict(list)
    for x in seq:
        out[key(x)].append(x)
    return out


def early(c, full, mode):
    out = {}
    for p in range(1, N // 2 + 1):
        st = state(c, p, full, mode, FIRST)
        if st is not None:
            pred = {i: st[2][i] for i in SECOND if i in st[2]}
            out[p] = {
                "predicted": pred,
                "hits": sum(x == SECOND[i] for i, x in pred.items()),
            }
    return out


def seed(c, st, cap, trial):
    """対応が1つ以上指定された行で、偶奇違反が上限内に収まり得る順位を探す。"""
    _ids, rows, forced, groups = st
    m = cp_model.CpModel()
    letters = random.Random(SEED + trial).sample(AZ, M)
    num = lambda: m.new_int_var(0, M - 1, "")
    rank = {x: num() for x in letters}
    m.add_all_different(list(rank.values()))
    m.add(rank[letters[0]] == 0)
    implied_constraints(m, rank, rows)
    hard, vals = {}, {}
    for h in rows:
        k = num()
        for i in groups[h]:
            v = rank[forced[i]] if i in forced else num()
            vals[i] = v
            m.add(v + k == rank[c[i - 1]] + M * m.new_bool_var(""))
            if i not in PUB:
                hard[i] = m.new_bool_var("")
    # 異なる偶奇を求める2位置が同じ順位なら、どちらかを例外にする。
    for i, j in combinations(vals, 2):
        if tag(c, i) != tag(c, j):
            clause = m.add(vals[i] != vals[j])
            clause.only_enforce_if([~hard[k] for k in (i, j) if k in hard])
    m.add(sum(hard.values()) <= cap)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = 2.0
    solver.parameters.random_seed = SEED + trial
    s = solver.solve(m)
    if s == cp_model.INFEASIBLE:
        return False
    if s not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
        return None
    return "".join(sorted(AZ, key=lambda x: solver.value(rank[x])))


def make(c, a, key, q, full):
    p = len(key)
    t = "".join(a[(a.index(y) - key[j % p]) % M] for j, y in enumerate(c))
    assert check_cribs(t) == (len(PUB),) * 2
    errors = [i for i in POS if q[t[i - 1]] != tag(c, i)]
    assert not set(errors) & set(PUB)
    out = {
        "input": a,
        "output": a,
        "direction": "forward",
        "operation": "add",
        "first_phase": 1,
        "period": p,
        "key": key,
        "odd": "".join(x for x in AZ if q[x]),
        "exceptions": errors,
        "plaintext": t,
        "targets": "".join(t[i - 1] for i in TARGET),
    }
    if full:
        pairs = {t[i : i + 2]: c[i : i + 2] for i in range(0, N - 1, 2)}
        if len(pairs) != len(set(pairs.values())) or any(
            pairs[t[i : i + 2]] != c[i : i + 2] for i in range(0, N - 1, 2)
        ):
            return None
        out.update(pairs=pairs, last={t[-1]: c[-1]})
    return out


def build(c, st, a, rng, full, goal, masks):
    """指定行に合う偶奇表を選び、自由な行で26通りの移動量をそれぞれ評価する。"""
    ids, rows, _forced, groups = st
    shifts = {}
    fixed = {x: tag(c, i) for i, x in PUB.items()}
    score = Counter()
    for h, row in rows.items():
        ks = {(a.index(y) - a.index(x)) % M for y, x in row.items()}
        assert len(ks) == 1
        shifts[h] = ks.pop()
        for i in groups[h]:
            x = a[(a.index(c[i - 1]) - shifts[h]) % M]
            score[x] += 2 * tag(c, i) - 1
    free = {
        h: [[(a[(a.index(c[i - 1]) - k) % M], tag(c, i)) for i in group] for k in range(M)]
        for h, group in groups.items()
        if h not in rows
    }
    best = None
    for _ in range(32):
        order = [x for x in AZ if x not in fixed]
        rng.shuffle(order)
        order.sort(key=lambda x: -score[x])
        q = fixed | {x: int(j < M // 2 - sum(fixed.values())) for j, x in enumerate(order)}
        choices = {}
        for h, options in free.items():
            values = [sum(q[x] != b for x, b in opt) for opt in options]
            low = min(values)
            choices[h] = [k for k, v in enumerate(values) if v == low]
        for _ in range(12 if full else 1):
            shifts.update({h: rng.choice(opts) for h, opts in choices.items()})
            m = make(c, a, [shifts[h] for h in ids[:-1]], q, full)
            if m and (best is None or len(m["exceptions"]) < len(best["exceptions"])):
                best = m
            if m and len(m["exceptions"]) == goal and tuple(m["exceptions"]) not in masks:
                return m
    return best


def search(c, st, full, info, first_only=False):
    rng = random.Random(SEED)
    cap = sum(row["lower"] for row in info["costs"] if row["anchored"])
    lo = info["lower"]
    best = None
    history = Counter()
    masks = {}
    expected = 1
    for row in info["costs"]:
        expected *= len(row["options"])
    for trial in range(32):
        a = seed(c, st, cap, trial)
        if a is None:
            history["timeout"] += 1
            if history["timeout"] >= 2:
                break
            continue
        if a is False:
            history["infeasible"] += 1
            cap += 1
            lo += 1
            continue
        history["feasible"] += 1
        sample = build(c, st, a, rng, full, lo, masks)
        if sample and len(sample["exceptions"]) == info["lower"]:
            masks.setdefault(tuple(sample["exceptions"]), sample)
        if sample and (not best or len(sample["exceptions"]) < len(best["exceptions"])):
            best = sample
        if len(masks) == expected or (
            best and len(best["exceptions"]) == lo and (first_only or trial >= 7)
        ):
            break
    info.update(history=history, solver_lower=lo)
    if best:
        info.update(upper=len(best["exceptions"]), examples=list(masks.values()) or [best])


def evaluate(c, extra=False):
    assert c[44:46] == c[92:94] == CT[44:46]
    out = {}
    for full in (True,) if extra else (False, True):
        for mode in MODES:
            if extra:
                mode += "+LANST"
            name = ("pairs_" if full else "single_") + mode
            cases = {}
            for p in range(1, N // 2 + 1):
                st = state(c, p, full, mode, PUB)
                if st:
                    cases[p] = bound(c, st)
            print(name, {p: r["lower"] for p, r in cases.items()}, flush=True)
            high = 100
            for p in sorted(cases, reverse=True):
                rec = cases[p]
                if rec["lower"] > high:
                    continue
                search(c, state(c, p, full, mode, PUB), full, rec, extra)
                high = min(high, rec.get("upper", 100))
                print(
                    p,
                    rec["history"],
                    rec.get("upper"),
                    [m["exceptions"] for m in rec.get("examples", [])],
                    flush=True,
                )
            out[name] = {
                "early": early(c, full, mode),
                "periods": cases,
                "lower": min((r["lower"] for r in cases.values()), default=None),
                "upper": high if high < 100 else None,
            }
    return {"cipher": c, "tests": out}


def synthetic(rng, mode):
    p = 41
    st = state(CT, p, True, mode, PUB)
    ids, rows, _, groups = st
    fixed = set(PUB) | set(TARGET) | {i + k for pair in repeated(CT, True) for i in pair for k in (0, 1)}
    for trial in range(32):
        a = seed(CT, st, N, 100 + trial + (mode == "HA") * 100)
        if not a:
            continue
        for _ in range(200):
            shifts = {h: rng.randrange(M) for h in groups}
            for h, row in rows.items():
                y, x = next(iter(row.items()))
                shifts[h] = (a.index(y) - a.index(x)) % M
            key = [shifts[h] for h in ids[:-1]]
            q = {}
            for i in sorted(fixed):
                x = a[(a.index(CT[i - 1]) - key[(i - 1) % p]) % M]
                if q.setdefault(x, tag(CT, i)) != tag(CT, i):
                    break
            else:
                fill = [j for j in (0, 1) for _ in range(M // 2 - list(q.values()).count(j))]
                if len(fill) != M - len(q):
                    continue
                rng.shuffle(fill)
                q.update({x: fill.pop() for x in AZ if x not in q})
                c = ""
                for i in POS:
                    if i in fixed:
                        c += CT[i - 1]
                    else:
                        options = [
                            y
                            for y in AZ
                            if (i + AZ.index(y)) % 2 == q[a[(a.index(y) - key[(i - 1) % p]) % M]]
                        ]
                        if not options:
                            break
                        c += rng.choice(options)
                if len(c) == N:
                    truth = make(c, a, key, q, True)
                    if truth and not truth["exceptions"]:
                        return c, truth
    raise RuntimeError(mode)


def main():
    import sys

    if sys.argv[1:] == ["--lanst"]:
        data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["cases"]
        results = {}
        for name, case in data.items():
            print(name, flush=True)
            results[name] = evaluate(case["cipher"], True)
        (HERE / "lanst.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        return
    rng = random.Random(SEED)
    data = {"real": CT}
    secret = {}
    for mode in MODES[1:]:
        name = "positive_" + mode
        data[name], secret[name] = synthetic(rng, mode)
    indices = sorted(set(POS) - set(TARGET) - set(PUB))
    for name, c in list(data.items()):
        temp = list(c)
        for i, j in zip(indices, rng.sample(indices, len(indices))):
            temp[i - 1] = c[j - 1]
        data[name + "_shuffled"] = "".join(temp)
    results = {}
    for name, c in data.items():
        print(name, flush=True)
        results[name] = evaluate(c)
    (HERE / "results.json").write_text(
        json.dumps({"seed": SEED, "cases": results, "truth": secret}, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
