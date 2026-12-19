"""各方式の一様換字を、公開対応を保って生成する。"""

from random import Random

from .likelihood import AZ, CT, NAMES, PUBLIC, B, M, N, PairModel, code, word

SEED, SHUFFLES, PLANTED = 22143, 9999, 256


def encrypt(model, rng, plain=None):
    if plain is None:
        pt = [rng.choice(AZ)] * N
        free = iter(rng.choices(range(M), weights=model.counts, k=len(model.empty)))
        halves = {
            i: rng.choices(labels, weights=[model.counts[v] for v in labels])[0]
            for i, labels, _ in model.halves
        }
        for i in model.positions:
            q = model.known[i] if i in model.known else (halves[i] if i in halves else next(free))
            pt[i : i + 2] = word(q)
        plain = "".join(pt)
    assert all(plain[i] == x for i, x in PUBLIC.items())
    fixed = {x: y for y, x in model.fixed.items()}
    for (i, _, _), available in zip(model.halves, model.available):
        fixed[code(plain[i : i + 2])] = rng.choice(available)
    assert len(set(fixed.values())) == len(fixed) == model.labels
    remaining = sorted(set(range(M)) - set(fixed.values()))
    rng.shuffle(remaining)
    table = [fixed[x] if x in fixed else remaining.pop() for x in range(M)]
    single = "".join(rng.sample(AZ, B))
    encoded = [single[AZ.index(x)] for x in plain]
    for i in model.positions:
        encoded[i : i + 2] = word(table[code(plain[i : i + 2])])
    assert all(encoded[i] == CT[i] for i in PUBLIC)
    return {
        "plaintext": plain,
        "cipher": "".join(encoded),
        "pairs": "".join(map(word, table)),
        "singleton": single,
        "start": model.start + 1,
        "direction": "forward",
    }


def samples(counts, held):
    rng = Random(SEED)
    texts = []
    for book, raw in held.items():
        for i in sorted(rng.sample(range(0, len(raw) - N + 1, N), PLANTED // 2)):
            text = "".join(PUBLIC.get(j, x) for j, x in enumerate(raw[i : i + N]))
            texts.append((text, [book, i + 1]))
    assert len(texts) == PLANTED
    results = {}
    for j, name in enumerate(NAMES):
        model = PairModel(j, PUBLIC, counts)
        results[name + "_independent"] = [encrypt(model, rng) for _ in range(PLANTED)]
        results[name + "_heldout"] = [
            encrypt(model, rng, text) | {"source": source} for text, source in texts
        ]
    return results


def sets(positives, masked):
    rng = Random(SEED + 1 + int(masked))
    index = [i for i in range(N) if i not in PUBLIC and (not masked or i not in (42, 43))]

    def shuffled(ct):
        result = list(ct)
        for i, j in zip(index, rng.sample(index, len(index))):
            result[i] = ct[j]
        return "".join(result)

    groups = {"real": [CT], "shuffled": [shuffled(CT) for _ in range(SHUFFLES)]}
    for name, records in positives.items():
        groups[name] = [r["cipher"] for r in records]
        groups[name + "_shuffled"] = [shuffled(ct) for ct in groups[name]]
    return groups
