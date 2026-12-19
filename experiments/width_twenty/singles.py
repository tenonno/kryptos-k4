"""H259　単字の成立を全長鍵で確認し、相違条件を緩和した英語の重みを計算する。"""

from experiments.width_domains import run as h250
from experiments.width_domains.filters import TEMPLATE, TEXTS, domains, variables
from experiments.width_joint.engine import FULL, LIMIT, Joint, arrange, schedule
from experiments.width_linked_digraph.model import Problem
from experiments.width_markov.constraints import AZ, CT, PUBLIC, U, material
from experiments.width_sampler.verify import table
from experiments.width_twenty.setup import SEED, STARTS, STYLE, W, load, save, selected


def permitted():
    keys = []
    labels, a0 = variables(CT, STYLE)
    _, allowed, proof = domains(CT, STYLE, keys)
    base = Problem(CT, W, True, True, "second", PUBLIC).prepare()
    group = {i: next(j for j in U if labels[i] == labels[j]) for i in U}
    distinct = allowed.copy()
    for i in U:
        if i != group[i]:
            distinct[i] = distinct[group[i]]
            continue
        keep = set()
        for x in TEXTS:
            if x not in allowed[i]:
                continue
            j = proof[str(i + 1)][x]
            assert isinstance(j, int)
            k = keys[j - 1]
            assert set(STARTS) <= set(k["starts"])
            if k["key"] == "".join(AZ[r] for r in base.key):
                keep.add(x)
        distinct[i] = "".join(x for x in AZ if TEMPLATE[x] in keep)
        assert distinct[i]
    spec = {
        "variables": {str(i + 1): j + 1 for i, j in group.items()},
        "permitted": {str(i + 1): allowed[i] for i in U},
        "distinct": {str(i + 1): distinct[i] for i in U},
        "extra_loss": {
            str(i + 1): "".join(x for x in allowed[i] if x not in distinct[i])
            for i in U
            if allowed[i] != distinct[i]
        },
        "proof": proof,
        "forced_rows": [k + 1 for k in base.key],
        "direction": "forward",
        "first_phase": 1,
        "alphabet": AZ,
        "style": STYLE,
        "k": len(keys),
    }
    save("domains.json", spec)
    save("examples.json.gz", table(CT) | {"examples": keys})
    print(len(keys), sum(len(allowed[i]) for i in U), sum(len(distinct[i]) for i in U), flush=True)
    assert all(set(allowed[i]) <= set(a0[i]) for i in U)
    return spec, labels, distinct


def measure():
    spec, labels, distinct = permitted()
    model, _ = material()
    engine = Joint(CT, model)
    strict = engine.compute(labels, distinct, want=U)
    assert strict["done"]
    intermediate = {
        "score": strict["score"],
        "marginal": {str(i + 1): dict(zip(AZ, strict["marg"][i].tolist(), strict=True)) for i in U},
    }
    engine.domain.cache_clear()
    h250.SEED = SEED
    observed = h250.measure(CT, STYLE, model, 0, spec)
    print(observed["models"], observed["removed"], flush=True)
    samples = load("controls.json.gz")["permitted"]
    results = []
    for i, e in enumerate(samples, 1):
        code = e["cipher"]
        indices, allow, _ = domains(code, STYLE)
        _, width = schedule(*arrange(indices, allow, FULL))
        if width > LIMIT:
            result = {"style": STYLE, "negative": [{"width": width}], "unknown": True}
        else:
            result = h250.measure(code, STYLE, model, i, None, e["plain"][40])
        results.append(result)
        if i % 12 == 0:
            print(i, flush=True)
    h250.summarize({STYLE: observed}, results)
    print(observed["control"], observed["positive"], flush=True)
    save("single_scores.json", {"actual": observed, "intermediate": intermediate, "synthetic": results})


if __name__ == "__main__":
    with selected():
        measure()
