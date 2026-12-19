"""実物と同じ二字組の反復を両方に持つ合成と、度数保存の並べ替え。"""

from random import Random

from k4.data import CRIB_CHARS as PUBLIC

from .core import (
    AZ,
    CT,
    POS,
    SEED,
    SIDES,
    Engine,
    M,
    Rule,
    join,
    quality,
    repeats,
)


def connected():
    parent = list(POS)
    sites = set()
    for side in SIDES:
        for i, k in repeats(CT, side):
            sites.update((i, k))
            join(parent, i, k)
    return [[i for i in POS if parent[i] == u] for u in sorted({parent[i] for i in sites})]


def generate(w, rng):
    groups = connected()
    alphabet = tuple(AZ)
    rule = Rule(True, 3, "joint")
    for attempt in range(1, 300001):
        text = [rng.choice(alphabet) for _ in POS]
        for i, x in PUBLIC.items():
            text[i] = x
        for sites in groups:
            name = next((PUBLIC[i] for i in sites if i in PUBLIC), text[sites[0]])
            for i in sites:
                text[i] = name
        plain = "".join(text)
        if quality(plain, CT) != (3, 3):
            continue
        odd = set(rng.sample(alphabet, M // 2))
        steps = [rng.choice(rule.shifts(w)) for _ in range(w)]
        tables = [{} for _ in range(w)]
        for sites in groups:
            if len({i % w for i in sites}) < len(sites):
                assert w % 2 == 0
                for i in sites:
                    if sum(k % w == i % w for k in sites) > 1:
                        steps[i % w] = 0
            first = sites[0]
            tag = (int(plain[first] in odd) + first + 1) % 2
            symbol = 2 * rng.randrange(M // 2) + tag
            clash = False
            for i in sites:
                j = i % w
                rank = (symbol - i // w * steps[j]) % M
                if tables[j].setdefault(plain[i], rank) != rank:
                    clash = True
            if clash:
                break
        else:
            if any(len(table) != len(set(table.values())) for table in tables):
                continue
            for j, table in enumerate(tables):
                for b in range(2):
                    free = [x for x in AZ if x not in table and (x in odd) == b]
                    slots = [k for k in range(M) if k not in table.values() and (k + j + 1) % 2 == b]
                    rng.shuffle(slots)
                    table.update(zip(free, slots, strict=True))
            cipher = "".join(
                AZ[(tables[i % w][x] + i // w * steps[i % w]) % M] for i, x in enumerate(plain)
            )
            if quality(plain, cipher) != (3, 3):
                continue
            proof = Engine(cipher, w).encode(plain, steps)
            assert rule.accepts(proof)
            return cipher, {
                "width": w,
                "used": proof,
                "attempt": attempt,
                "tables": ["".join(AZ[t[x]] for x in AZ) for t in tables],
                "odd": "".join(x for x in AZ if x in odd),
            }
    raise RuntimeError(w)


def cases():
    rng = Random(SEED)
    rows = {"real": (CT, None)}
    for w in (9, 16):
        rows[f"plant{w}"] = generate(w, rng)
    fixed = set(PUBLIC).union(*connected())
    for name, (cipher, _) in list(rows.items()):
        text = list(cipher)
        for b in range(2):
            pool = [i for i in POS if i not in fixed and AZ.index(cipher[i]) % 2 == b]
            for i, k in zip(pool, rng.sample(pool, len(pool)), strict=True):
                text[i] = cipher[k]
        rows["shuffle_" + name] = ("".join(text), None)
    return rows
