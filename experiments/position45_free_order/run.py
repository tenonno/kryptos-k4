"""H177　任意の独立2表の周期加算で、候補ごとに成立例を作る。"""

import json
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from random import Random

from experiments.latin_periods.run import group
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FIRST, HELD = [{a + j: x for j, x in enumerate(w)} for a, w in sorted(CRIBS.items())]
SEED = 17745
PERIODS = (8, 13, 16)
TARGETS = (35, 41, 43, 44, 45, 77, 92, 93)
BOTH = (44, 45, 92, 93)
FREE = "".join(x for x in AZ if x not in PUBLIC.values())


def signature(word):
    seen = {}
    return "".join(seen.setdefault(x, FREE[len(seen)]) if x in FREE else x for x in word)


ORBITS = defaultdict(list)
for a, b in product(AZ, repeat=2):
    ORBITS[signature(a + b)].append(a + b)


def bit(i, c):
    return (i + 1 + AZ.index(c)) % 2


def necessary(ct, known, p, parity):
    merged = group(ct, known, p)
    if merged is None:
        return None
    ids, rows = merged
    if parity:
        tags, cells = {}, {}
        for i, x in known.items():
            t = bit(i, ct[i])
            if tags.setdefault(x, t) != t:
                return None
        if any(list(tags.values()).count(t) > 13 for t in (0, 1)):
            return None
        for i, c in enumerate(ct):
            t = bit(i, c)
            if cells.setdefault((ids[i % p], c), t) != t:
                return None
    return ids, rows


def forms(rows, n, m):
    """係数の行基本変形。各変数を自由変数の一次式にする。"""
    pivots = {}
    for row in rows:
        v = list(row)
        for j, basis in pivots.items():
            if v[j]:
                v = [(x - v[j] * y) % m for x, y in zip(v, basis)]
        j = next((k for k, x in enumerate(v) if x % m), None)
        if j is not None:
            inv = pow(v[j], -1, m)
            pivots[j] = [(x * inv) % m for x in v]
    free = [i for i in range(n) if i not in pivots]
    d = len(free)
    out = [None] * n
    for j, i in enumerate(free):
        out[i] = tuple(int(h == j) for h in range(d))
    for i, row in reversed(list(pivots.items())):
        temp = [0] * d
        for j, coefficient in enumerate(row):
            if j != i and coefficient:
                temp = [(x - coefficient * y) % m for x, y in zip(temp, out[j])]
        out[i] = tuple(temp)
    return out


def avoid(rules, n, rng):
    """法13。自由変数を一つずつ割り当て、同じ表での番号の重複を防ぐ。"""
    by_last = [[] for _ in range(n)]
    for rule in sorted(rules):
        k = max(i for i, v in enumerate(rule) if v)
        inv = pow(rule[k], -1, 13)
        by_last[k].append([(j, -v * inv % 13) for j, v in enumerate(rule[:k]) if v])
    current = []
    left = 2000

    def walk():
        nonlocal left
        if len(current) == n:
            return list(current)
        banned = {sum(current[i] * c for i, c in tail) % 13 for tail in by_last[len(current)]}
        options = [x for x in range(13) if x not in banned]
        rng.shuffle(options)
        for x in options:
            if left <= 0:
                break
            left -= 1
            current.append(x)
            result = walk()
            if result is not None:
                return result
            current.pop()
        return None

    return walk()


def evaluate(mat, values, m):
    return [sum(x * y for x, y in zip(v, values)) % m for v in mat]


def table(letters, numbers, parity):
    out = [""] * 26
    for x, v in zip(letters, numbers):
        assert not out[v]
        out[v] = x
    for x in AZ:
        if x not in letters:
            j = next(
                j for j, ch in enumerate(out) if not ch and (not parity or (j - AZ.index(x)) % 2 == 0)
            )
            out[j] = x
    return "".join(out)


def construct(ct, known, p, parity):
    if necessary(ct, known, p, parity) is None:
        return "latin", None
    rng = Random(f"{SEED}/{ct}/{p}/{parity}/{sorted(known.items())}")
    ps = sorted(set(known.values()))
    cs = sorted({ct[i] for i in known})
    a, b = len(ps), len(ps) + len(cs)
    n = b + p
    rows = []
    for i, x in known.items():
        v = [0] * n
        v[ps.index(x)] = 1
        v[a + cs.index(ct[i])] = -1
        v[b + i % p] = 1
        rows.append(v)
    m2, m13 = (forms(rows, n, m) for m in (2, 13))
    pairs = list(combinations(range(a), 2)) + list(combinations(range(a, b), 2))
    if any(m2[i] == m2[j] and m13[i] == m13[j] for i, j in pairs):
        return "linear", None
    if parity:
        tags = {x: bit(i, ct[i]) for i, x in known.items()}
        bits = [tags[x] for x in ps] + [AZ.index(c) % 2 for c in cs] + [(j + 1) % 2 for j in range(p)]
        if any(evaluate(rows, bits, 2)):
            return "pending", None
    for trial in range(1, 65):
        if not parity:
            bits = evaluate(m2, [rng.randrange(2) for _ in m2[0]], 2)
        if any(group_bits.count(t) > 13 for group_bits in (bits[:a], bits[a:b]) for t in (0, 1)):
            continue
        rules = {
            tuple((x - y) % 13 for x, y in zip(m13[i], m13[j])) for i, j in pairs if bits[i] == bits[j]
        }
        if (0,) * len(m13[0]) in rules:
            if parity:
                break
            continue
        values = avoid(rules, len(m13[0]), rng)
        if values is None:
            continue
        numbers = [(13 * v + 14 * w) % 26 for v, w in zip(bits, evaluate(m13, values, 13))]
        px = table(ps, numbers[:a], False)
        cy = table(cs, numbers[a:b], parity)
        key = numbers[b:]
        plain = "".join(px[(cy.index(c) - key[i % p]) % 26] for i, c in enumerate(ct))
        assert all(plain[i] == x for i, x in known.items())
        assert not parity or all(px.index(x) % 2 == bit(i, ct[i]) for i, x in enumerate(plain))
        return "yes", {
            "plain_table": px,
            "cipher_table": cy,
            "key": key,
            "plaintext": plain,
            "direction": "forward",
            "first_phase": 1,
            "attempt": trial,
        }
    return "pending", None


def check_case(ct, p, parity):
    examples = {}
    counts = defaultdict(int)

    def seek(name, extra):
        status, case = construct(ct, PUBLIC | extra, p, parity)
        counts[status] += 1
        if case is not None:
            examples[name] = case
        return status

    training, demo = construct(ct, FIRST, p, parity)
    direct = {}
    if demo:
        examples["first"] = demo
        ids, rows = necessary(ct, FIRST, p, parity)
        for i in HELD:
            mapping = {y: x for x, y in rows[ids[i % p]]}
            if ct[i] in mapping:
                direct[i + 1] = mapping[ct[i]]
    status = seek("public", {})
    out = {
        "training": training,
        "direct": direct,
        "hits": sum(HELD[i - 1] == x for i, x in direct.items()),
        "public": status,
        "counts": counts,
    }
    if status in ("latin", "linear"):
        return out, examples
    domains, pending = {}, {}
    for i in TARGETS:
        good, uncertain = [], []
        for x in AZ:
            if x in FREE[1:]:
                continue
            result = seek(f"{i + 1}_{x}", {i: x})
            if result in ("yes", "pending"):
                (good if result == "yes" else uncertain).extend(FREE if x == FREE[0] else x)
        domains[i + 1] = "".join(sorted(good))
        if uncertain:
            pending[i + 1] = "".join(sorted(uncertain))

    same, undecided = [], []
    for word, orbit in ORBITS.items():
        result = seek(f"both_{word}", dict(zip(BOTH, word * 2)))
        if result == "yes":
            same.extend(orbit)
        elif result == "pending":
            undecided.extend(orbit)
    equality = {}
    for j, (a, b) in enumerate(zip(BOTH[:2], BOTH[2:])):
        eq = {}
        for equal in (True, False):
            name = "equal" if equal else "different"
            # 同じ表の同じ刻字かどうかで決まる場合。
            if a % p == b % p and (ct[a] == ct[b]) != equal:
                eq[name] = "latin"
                continue
            if any(
                (case["plaintext"][a] == case["plaintext"][b]) == equal
                for k, case in examples.items()
                if k != "first"
            ):
                eq[name] = "yes"
                continue
            states = set()
            for word in ORBITS:
                if (word[0] == word[1]) == equal:
                    found = seek(f"cmp{j}_{word}", {a: word[0], b: word[1]})
                    states.add(found)
                    if found == "yes":
                        break
            eq[name] = next(s for s in ("yes", "pending", "linear", "latin") if s in states)
        equality[a + 1] = eq
    out.update(
        domains=domains,
        pending=pending,
        same=sorted(same),
        same_pending=sorted(undecided),
        equality=equality,
    )
    return out, examples


def synth(p, rng):
    px = rng.sample(AZ, 26)
    cy = rng.sample(AZ, 26)
    key = [rng.randrange(26) for _ in range(p)]
    if p % 2 == 0:
        for t in (0, 1):
            cy[t::2] = rng.sample(AZ[t::2], 13)
        key = [rng.randrange((j + 1) % 2, 26, 2) for j in range(p)]
    pt = "".join(PUBLIC.get(i, rng.choice(AZ)) for i in range(len(CT)))
    ct = "".join(cy[(px.index(x) + key[i % p]) % 26] for i, x in enumerate(pt))
    return ct, {
        "plain_table": "".join(px),
        "cipher_table": "".join(cy),
        "key": key,
        "plaintext": pt,
        "direction": "forward",
        "first_phase": 1,
    }


def main():
    rng = Random(SEED)
    samples = {"real": (CT, None)}
    samples.update({f"synth{p}": synth(p, rng) for p in PERIODS})
    for name, (ct, _) in list(samples.items()):
        free = [c for i, c in enumerate(ct) if i not in PUBLIC]
        rng.shuffle(free)
        sh = "".join(c if i in PUBLIC else free.pop() for i, c in enumerate(ct))
        samples["shuffle_" + name] = (sh, None)
    results, proofs = {}, {}
    for name, (ct, planted) in samples.items():
        results[name] = {"cipher": ct, "planted": planted, "modes": {}}
        proofs[name] = {}
        for p, parity in product(PERIODS, (False, True)):
            label = f"{p}_" + ("parity" if parity else "basic")
            row, proof = check_case(ct, p, parity)
            print(
                name,
                label,
                row["public"],
                row.get("domains", {}),
                len(row.get("same", [])),
                dict(row["counts"]),
                row.get("equality", {}),
                flush=True,
            )
            results[name]["modes"][label] = row
            proofs[name][label] = proof
    for path, obj in [("results.json", results), ("examples.json", proofs)]:
        (HERE / path).write_text(
            json.dumps(obj, ensure_ascii=False, indent=2 if path == "results.json" else None) + "\n",
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
