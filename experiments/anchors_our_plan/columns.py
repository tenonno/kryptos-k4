"""H215　公開語にない13文字の改名をまとめ、4文字指定の可否を全て検査する。"""

import gzip
import json
from collections import Counter
from random import Random

from experiments.anchors_passages.run import check
from experiments.anchors_progression_range.columns import Grid, Mode

from .language import AZ, CT, GRID, HERE, HOLES, PINS, SEED, encode, np, spell

SPARE = "".join(x for x in AZ if x not in PINS.values())
assert len(SPARE) == 13
CAP = 20000
FORMS = {"small": Mode(True, True, 3), "all": Mode(True, True, 13)}


def classes():
    ids = np.array([AZ.index(x) for x in SPARE])
    n = GRID.shape[1]
    names = np.zeros(n, dtype=np.int32)
    fresh = np.zeros(n, dtype=np.int32)
    prior = []
    for j, chars in enumerate(GRID):
        unbound = np.isin(chars, ids)
        a = np.where(unbound, ids[fresh], chars)
        for k in range(j):
            same = GRID[k] == chars
            a[same] = prior[k][same]
            unbound[same] = False
        prior.append(a)
        names = 26 * names + a
        fresh += unbound
    return np.unique(names, return_inverse=True)


def pins(word):
    return PINS | dict(zip(HOLES, word, strict=True))


def controls():
    rng = Random(SEED)

    def shuffle(ct):
        code = list(ct)
        for i, j in zip(HOLES, rng.sample(HOLES, len(HOLES)), strict=True):
            code[i] = ct[j]
        assert Counter(ct) == Counter(code)
        return "".join(code)

    yield "actual", CT, None
    yield "actual_shuffle", shuffle(CT), None
    for name, form in FORMS.items():
        for _ in range(1000):
            raw = list(CT)
            for i in HOLES:
                raw[i] = rng.choice(AZ)
            ct = "".join(raw)
            proof = Grid(ct, 9).solve(form, PINS, rng, [])
            if proof and ct != CT:
                check(proof, ct, PINS, form)
                yield name, ct, proof
                yield name + "_shuffle", shuffle(ct), None
                break
        else:
            raise RuntimeError(name)


def match(ct, form, unique, inv, seed):
    g = Grid(ct, 9)
    rng = Random(seed)
    pool = {}
    unresolved = []
    count = 0
    available = np.ones(len(unique), dtype=bool)
    for i, x in zip(HOLES, GRID[:, unique], strict=True):
        allowed = [j for j, letter in enumerate(AZ) if g.state(form, PINS | {i: letter}, None, None)]
        available &= np.isin(x, allowed)
    for idx in np.flatnonzero(available):
        k = int(unique[idx])
        if count >= CAP:
            unresolved.append(k)
            continue
        given = pins(spell(k))
        count += 1
        proof = g.solve(form, given, rng, [])
        if proof is None:
            unresolved.append(k)
        elif proof:
            check(proof, ct, given, form)
            pool[k] = proof
    mask = np.isin(unique, list(pool))[inv]
    stats = {
        "checks": count,
        "classes": len(pool),
        "pending": unresolved,
        "found": int(mask.sum()),
        "triples": int(mask.reshape(26, -1).any(axis=0).sum()),
        "solver": dict(Counter(g.sat)),
    }
    return stats, mask, pool


def main():
    unique, inv = classes()
    print("classes", len(unique), flush=True)
    results = []
    masks = []
    real = {}
    for idx, (name, ct, truth) in enumerate(controls()):
        row = {"source": name, "cipher": ct, "truth": truth, "conditions": {}}
        for mode, form in FORMS.items():
            stats, mask, pool = match(ct, form, unique, inv, SEED + idx)
            if truth:
                val = encode("".join(truth["pt"][i] for i in HOLES))
                stats["recovered"] = bool(mask[val])
            if pool:
                stats["example"] = next(iter(pool.values()))
            row["conditions"][mode] = stats
            masks.append(np.packbits(mask))
            if idx == 0:
                real[mode] = pool
            print(
                name,
                mode,
                stats["checks"],
                stats["classes"],
                stats["found"],
                stats["triples"],
                len(stats["pending"]),
                stats.get("recovered"),
                flush=True,
            )
        results.append(row)
    (HERE / "feasible.gz").write_bytes(gzip.compress(np.array(masks).tobytes(), mtime=0))
    (HERE / "keys.json.gz").write_bytes(gzip.compress(json.dumps(real).encode(), mtime=0))
    (HERE / "columns.json").write_text(json.dumps(results, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
