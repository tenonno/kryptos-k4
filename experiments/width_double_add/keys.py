"""H240　97字の共通平文、周期加算の表、二つの二字組換字表を保存する。"""

from collections import Counter
from itertools import combinations
from random import Random

from experiments.position45_free_order.run import avoid, evaluate, forms
from experiments.width_linked_digraph.model import Problem, valid
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

N, M, P = len(CT), len(AZ), 24
J = range(N)
FRONT, HELD = [dict(enumerate(s, j)) for j, s in sorted(CRIBS.items())]
SEED, TRIALS = 24038, 1024


def packet(c, x, y, k):
    pt = "".join(x[(y.index(a) - k[i % P]) % M] for i, a in enumerate(c))
    if not all(valid(c, pt, s) for s in (0, 1)):
        return None
    tags = {}
    for i, a in enumerate(pt):
        t = (i + 1 + AZ.index(c[i])) % 2
        if tags.setdefault(a, t) != t:
            return None
    if max(Counter(tags.values()).values()) > 13:
        return None
    missing = 13 - sum(tags.values())
    odd = sorted([a for a in AZ if tags.get(a, 0)] + [a for a in AZ if a not in tags][:missing])
    codes = []
    for s in (0, 1):
        blocks = {pt[i : i + 2]: c[i : i + 2] for i in range(s, N - 1, 2)}
        codes.append("".join(blocks.values()))
    return {
        "pt": pt,
        "x": x,
        "y": y,
        "k": k,
        "direction": "forward",
        "first_phase": 1,
        "odd": "".join(odd),
        "codes": codes,
        "single": c[-1] + c[0],
    }


def synthetic(rng, same):
    # 合成に使う等号を実物の反復と公開対応から一度だけ決め、乱数での鍵選択と分ける。
    state = Problem(CT, P, True, True, "both", PUBLIC).prepare()
    for _ in range(TRIALS):
        x = AZ if same else "".join(rng.sample(AZ, M))
        shifts = {}
        k = [shifts.setdefault(r, rng.randrange((i + 1) % 2, M, 2)) for i, r in enumerate(state.key)]
        assigned = dict(state.fixed)
        pt = "".join(assigned.setdefault(t, rng.choice(AZ)) for t in state.roots)
        c = "".join(AZ[(x.index(a) + k[i % P]) % M] for i, a in enumerate(pt))
        proof = packet(c, x, AZ, k)
        if proof:
            assert proof["pt"] == pt
            return c, proof
    raise ValueError("合成上限")


def samples():
    rng = Random(SEED)
    cases = {"actual": (CT, None), "output": synthetic(rng, False), "shared": synthetic(rng, True)}
    for name, (c, _) in list(cases.items()):
        chars = list(c)
        for t in (0, 1):
            free = [i for i in J if i not in PUBLIC and AZ.index(c[i]) % 2 == t]
            for i, j in zip(free, rng.sample(free, len(free)), strict=True):
                chars[i] = c[j]
        cases["mix_" + name] = ("".join(chars), None)
    return cases


def restore(occupied, labels, rng, standard_parity=False):
    slots = [""] * M
    pool = [i for i in range(M) if i not in occupied]
    rng.shuffle(pool)
    for i, a in zip(occupied, labels, strict=True):
        slots[i] = a
    for a in AZ:
        if a in labels:
            continue
        i = next(j for j in pool if not standard_parity or (j - AZ.index(a)) % 2 == 0)
        slots[i] = a
        pool.remove(i)
    return "".join(slots)


def derive(st, shared=False):
    """各公開文字と対応刻字、位相の加算量に関する一次式。"""
    letters = sorted(st.fixed.values())
    codes = sorted({y for row in st.rows for t, y in row.items() if t in st.fixed})
    if shared:
        letters = sorted(set(letters + codes))
        codes = []
    a, b = len(letters), len(letters) + len(codes)
    n = b + len(st.rows)
    eq = []
    for j, row in enumerate(st.rows):
        for t, y in row.items():
            if t not in st.fixed:
                continue
            v = [0] * n
            v[letters.index(st.fixed[t])] = v[b + j] = 1
            v[letters.index(y) if shared else a + codes.index(y)] -= 1
            eq.append(v)
    pairs = list(combinations(range(a), 2)) + list(combinations(range(a, b), 2))
    return letters, codes, n, eq, pairs


def projections(st):
    # 各位置の平文番号を Y(刻字)−鍵 として、二つの法での一次式を直接比較する。
    # 公開語の式に現れない刻字番号は新しい自由変数なので、刻字自体を記録する。
    ps, cs, n, eq, _ = derive(st)
    result = []
    for m in (2, 13):
        basis = forms(eq, n, m)
        positions = []
        for i, c in enumerate(st.source.c):
            k = basis[len(ps) + len(cs) + st.key[i % P]]
            z = basis[len(ps) + cs.index(c)] if c in cs else (0,) * len(k)
            positions.append((c if c not in cs else "", tuple((u - v) % m for u, v in zip(z, k))))
        result.append(positions)
    return list(zip(*result, strict=True))


def attempt(st, accept, shared=False):
    ps, cs, n, eq, pairs = derive(st, shared)
    m2, m13 = (forms(eq, n, m) for m in (2, 13))
    if any(m2[i] == m2[j] and m13[i] == m13[j] for i, j in pairs):
        return "linear", 0
    c = st.source.c
    a, b = len(ps), len(ps) + len(cs)
    tags = {x: st.tags[t] for t, x in st.fixed.items()}
    bits = (
        [AZ.index(x) % 2 if shared else tags[x] for x in ps]
        + [AZ.index(y) % 2 for y in cs]
        + [(st.key.index(j) + 1) % 2 for j in range(len(st.rows))]
    )
    if any(evaluate(eq, bits, 2)):
        return "limit", 0
    rules = {tuple((u - v) % 13 for u, v in zip(m13[i], m13[j])) for i, j in pairs if bits[i] == bits[j]}
    if (0,) * len(m13[0]) in rules:
        return "limit", 0
    rng = Random(str((SEED, c, sorted(st.source.known.items()), shared)))
    for trial in range(1, TRIALS + 1):
        free = avoid(rules, len(m13[0]), rng)
        if free is None:
            continue
        slots = [(13 * d + 14 * f) % M for d, f in zip(bits, evaluate(m13, free, 13))]
        x = restore(slots[:a], ps, rng, shared)
        y = x if shared else restore(slots[a:b], cs, rng, True)
        key = [slots[b + j] for j in st.key]
        proof = packet(c, x, y, key)
        if proof and accept(proof):
            return "covered", trial
    return "limit", TRIALS
