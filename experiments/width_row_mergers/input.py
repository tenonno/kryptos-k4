"""H257 必須の統合、各候補行の事前検査と、反復位置を保つ陰性。"""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as P
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
N = len(CT)
SEED = 25743
FRONT, HELD = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
U = [i for i in range(N) if i not in P]
STYLES = {"first16": (16, (0,)), "second16": (16, (1,)), "both24": (24, (0, 1))}


def duplicates(text, starts):
    sides = []
    for s in starts:
        groups = defaultdict(list)
        for i in range(s, N - 1, 2):
            groups[text[i : i + 2]].append(i)
        sides.extend(g for g in groups.values() if len(g) > 1)
    return sides


def foundation(code, style, known):
    w, starts = STYLES[style]
    key = list(range(w))

    def match(i, j):
        a, b = sorted((key[i % w], key[j % w]))
        if a != b:
            key[:] = [a if k == b else k for k in key]

    for first, *others in duplicates(code, starts):
        for i in others:
            match(first, i)
            match(first + 1, i + 1)
    forced = {}
    for i, x in known.items():
        match(i, forced.setdefault((x, code[i]), i))
    ids = sorted(set(key))
    return [ids.index(x) for x in key]


def legal_rows(code, key, known):
    n = max(key) + 1
    assert n <= 16
    groups = [[i for i in range(N) if key[i % len(key)] == g] for g in range(n)]
    data = []
    for positions in groups:
        parity = [0, 0]
        columns = {}
        inverse = {}
        valid = True
        for i in positions:
            c = AZ.index(code[i])
            parity[(i + 1 + c) % 2] |= 1 << c
            if i in known:
                x = known[i]
                valid &= columns.setdefault(c, x) == x and inverse.setdefault(x, c) == c
        if not valid:
            return []
        data.append((parity[0], parity[1], columns, inverse))
    assets = []

    def visit(low, mask, a, b, forward, inverse):
        if mask:
            assets.append(mask)
        for g in range(low, n):
            p, q, f, r = data[g]
            x, y = a | p, b | q
            if x & y or x.bit_count() > 13 or y.bit_count() > 13:
                continue
            if any(forward.get(c, t) != t for c, t in f.items()):
                continue
            if any(inverse.get(t, c) != c for t, c in r.items()):
                continue
            visit(g + 1, mask | (1 << g), x, y, forward | f, inverse | r)

    visit(0, 0, 0, 0, {}, {})
    return sorted(assets)


def counts(key, rows):
    n = max(key) + 1
    dp = [Counter() for _ in range(1 << n)]
    dp[0][0] = 1
    for bits in range(1, 1 << n):
        anchor = bits & -bits
        for block in rows:
            if block & anchor and (block & bits) == block:
                for k, v in dp[bits ^ block].items():
                    dp[bits][k + 1] += v
    return dp[-1]


def shuffle(code, style, rng):
    starts = STYLES[style][1]
    reps = duplicates(code, starts)
    used = {i + d for group in reps for i in group for d in [0, 1]}
    pools = [[i for i in U if i not in used and AZ.index(code[i]) % 2 == p] for p in [0, 1]]
    for _ in range(10000):
        copy = list(code)
        for pool in pools:
            for i, j in zip(pool, rng.sample(pool, len(pool)), strict=True):
                copy[i] = code[j]
        new = "".join(copy)
        if new != code and duplicates(new, starts) == reps:
            return new
    raise RuntimeError("shuffle cap")


def samples():
    data = json.loads(gzip.decompress((HERE.parent / "width_contacts/samples.json.gz").read_bytes()))
    rng = Random(SEED)
    for style in STYLES:
        yield style, "actual", CT, None
        yield style, "actual_shuffled", shuffle(CT, style, rng), None
        selected = {}
        for i, r in enumerate(data["bank"]):
            if r["style"] == style and r["regime"] == "replacement":
                selected.setdefault(r["pg_id"], i)
        for ref in list(selected.values())[:12]:
            c = data["bank"][ref]["cipher"]
            yield style, "positive", c, ref
            yield style, "negative", shuffle(c, style, rng), ref


if __name__ == "__main__":
    for mode in STYLES:
        for known in [P, FRONT]:
            key = foundation(CT, mode, known)
            rows = legal_rows(CT, key, known)
            n = counts(key, rows)
            print(mode, len(known), len(set(key)), len(rows), n.total(), sorted(n.items()), flush=True)
    for style, kind, c, ref in samples():
        if kind in ("actual_shuffled", "positive"):
            k = foundation(c, style, FRONT)
            print(style, kind, len(set(k)), flush=True)
