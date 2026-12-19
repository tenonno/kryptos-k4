"""平文・刻字の二つの文字表と9列の初期値・送りに関する線形制約。"""

from collections import defaultdict
from itertools import combinations
from random import Random

from experiments.position36_parity.run import encode_words
from experiments.position45_free_order.run import avoid, evaluate, forms, table
from k4.data import STD_ALPHABET as AZ

N, WIDTH, LIMIT, SEED = len(AZ), 9, 256, 19043
LEFT, RIGHT = 45, 77
MODES = ("both", "pair", "parity", "plain")


def bit(i, ch):
    return (1 + i + AZ.index(ch)) % 2


def group(ct):
    parts = defaultdict(list)
    for i in range(0, len(ct), 2):
        parts[ct[i : i + 2]].append(i)
    return parts


def duplicate_edges(parts):
    return [
        (g[0] + k, j + k) for ct_pair, g in parts.items() for j in g[1:] for k in range(len(ct_pair))
    ]


def model(ct, mode, fixed, relation=None):
    """特殊な文字順を仮定しない必要条件。未出の刻字番号は自由変数の最後に置く。"""
    parity = mode in ("parity", "both")
    paired = mode in ("pair", "both")
    parts = group(ct) if paired else {}
    ties = duplicate_edges(parts)
    if relation == "same":
        ties.append((LEFT, RIGHT))
    ps = sorted(set(fixed.values()))
    cs = sorted({ct[i] for i in fixed} | {ct[i] for a, b in ties if ct[a] != ct[b] for i in (a, b)})
    extra = [c for c in AZ if c not in cs]
    a, b = len(ps), len(ps) + len(cs)
    n = a + N + 2 * WIDTH
    cids = {c: j for c, j in zip(cs + extra, list(range(a, b)) + list(range(b + 2 * WIDTH, n)))}

    def input_row(i):
        z = [0] * n
        r, j = divmod(i, WIDTH)
        z[cids[ct[i]]] = 1
        z[b + j] = -1
        z[b + WIDTH + j] = -r
        return z

    eqs = []
    for i, plain in fixed.items():
        expr = input_row(i)
        expr[ps.index(plain)] -= 1
        eqs.append(expr)
    for i, j in ties:
        eqs.append([x - y for x, y in zip(input_row(i), input_row(j))])
    binary, field = [forms(eqs, n, m) for m in (2, 13)]

    def input_form(i, basis, m):
        r, j = divmod(i, WIDTH)
        return tuple(
            (x - y - r * z) % m
            for x, y, z in zip(basis[cids[ct[i]]], basis[b + j], basis[b + WIDTH + j])
        )

    distinct = list(combinations(range(a), 2)) + list(combinations(cids.values(), 2))
    labels = list(zip(binary, field))
    if any(labels[i] == labels[j] for i, j in distinct):
        return "alphabet_collision", None
    plain = [(input_form(i, binary, 2), input_form(i, field, 13)) for i in range(len(ct))]
    if relation == "different" and plain[LEFT] == plain[RIGHT]:
        return "forced_equal", None
    if parity:
        classes = {}
        for i, label in enumerate(plain):
            if classes.setdefault(label, bit(i, ct[i])) != bit(i, ct[i]):
                return "parity_clash", None
        if max(sum(classes[v] == t for v in labels[:a]) for t in (0, 1)) > N // 2:
            return "parity_size", None
    if paired:
        patterns = [tuple(plain[g[0] : g[0] + len(word)]) for word, g in parts.items()]
        if len(set(patterns)) != len(patterns):
            return "pair_collision", None
    by_label = {labels[j]: x for j, x in enumerate(ps)}
    forced = {i: by_label[k] for i, k in enumerate(plain) if k in by_label}
    tags = {x: bit(i, ct[i]) for i, x in fixed.items()}
    bits = [tags[x] for x in ps] + [AZ.index(c) % 2 for c in cs]
    bits += [(j + 1) % 2 for j in range(WIDTH)] + [1] * WIDTH + [AZ.index(c) % 2 for c in extra]
    return None, {
        "ps": ps,
        "cs": cs,
        "extra": extra,
        "a": a,
        "b": b,
        "n": n,
        "binary": binary,
        "field": field,
        "distinct": distinct,
        "forced": forced,
        "parity": parity,
        "parts": parts,
        "tags": bits,
        "eqs": eqs,
        "cids": cids,
        "fixed": fixed,
        "ct": ct,
        "mode": mode,
        "relation": relation,
    }


def solve(state, label, accept=lambda s: True):
    """同じ偶奇の番号が法13で衝突しないようにし、2と13の解を合わせる。"""
    s = state
    ct, ps = s["ct"], s["ps"]
    a, b, binary, field = s["a"], s["b"], s["binary"], s["field"]
    rng = Random(f"{SEED}/{ct}/{s['mode']}/{sorted(s['fixed'].items())}/{label}")
    fixed_bits = s["tags"]
    prefer = not any(evaluate(s["eqs"], fixed_bits, 2))
    last = None
    for trial in range(1, LIMIT + 1):
        if s["parity"] or trial <= 8 and prefer:
            if not prefer:
                break
            bits = fixed_bits
        else:
            bits = evaluate(binary, [rng.randrange(2) for _ in binary[0]], 2)
            if any(g.count(t) > 13 for g in (bits[:a], bits[a:b]) for t in (0, 1)):
                continue
            # 計算に現れない刻字はどの番号の偶奇にも自由に割り振れる。
            rest = [v for v in (0, 1) for _ in range(13 - bits[a:b].count(v))]
            rng.shuffle(rest)
            bits[b + 2 * WIDTH :] = rest
        if last != bits:
            rules = {
                tuple((x - y) % 13 for x, y in zip(field[i], field[j]))
                for i, j in s["distinct"]
                if bits[i] == bits[j]
            }
            last = bits
        if (0,) * len(field[0]) in rules:
            if s["parity"]:
                break
            continue
        free = avoid(rules, len(field[0]), rng)
        if free is None:
            continue
        numbers = [(13 * v + 14 * w) % N for v, w in zip(bits, evaluate(field, free, 13))]
        inp = table(ps, numbers[:a], False)
        out = table(AZ, [numbers[s["cids"][x]] for x in AZ], False)
        init = numbers[b : b + WIDTH]
        step = numbers[b + WIDTH : b + 2 * WIDTH]
        plain = "".join(
            inp[(out.index(c) - init[i % WIDTH] - i // WIDTH * step[i % WIDTH]) % N]
            for i, c in enumerate(ct)
        )
        assert all(plain[i] == x for i, x in s["forced"].items())
        assert all(plain[i] == x for i, x in s["fixed"].items())
        if s["relation"] and (plain[LEFT] == plain[RIGHT]) != (s["relation"] == "same"):
            continue
        if not accept(plain):
            continue
        dg = None
        if s["parts"]:
            dg = encode_words(s["parts"], plain)
            if not dg:
                continue
        return {
            "plaintext": plain,
            "plain_table": inp,
            "cipher_table": out,
            "initial": init,
            "step": step,
            "mode": s["mode"],
            "odd": inp[1::2] if s["parity"] else None,
            "words": dg,
            "trial": trial,
        }
    return None
