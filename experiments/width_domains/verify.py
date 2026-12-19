"""H250　再暗号化、同値類による矛盾の検算、定常分布の検算。"""

import gzip
import json

import numpy as np

from experiments.width_domains.filters import (
    AZ,
    CT,
    HERE,
    OTHER,
    PUBLIC,
    STYLES,
    TEMPLATE,
    TEXTS,
    U,
    base_pairs,
)
from experiments.width_joint.engine import FULL, Joint, variables
from experiments.width_linked_digraph.verify import infer, reencrypt
from experiments.width_markov.constraints import HERE as SOURCE
from experiments.width_markov.constraints import material
from experiments.width_markov.verify import synthetic


def audit_masks():
    domain = json.loads((HERE / "domains.json").read_text())
    with gzip.open(HERE / "examples.json.gz", "rt") as f:
        bank = json.load(f)
    trials = 0
    count = 0
    good = 0
    for style, (w, starts) in STYLES.items():
        table = domain[style]
        mode = style.rstrip("0123456789")
        for pos, proof in table["proof"].items():
            i = int(pos) - 1
            for x in TEXTS:
                known = {**PUBLIC, i: x}
                b = infer(CT, w, "latin_q", mode, known)
                trials += 1
                value = proof[x]
                if isinstance(value, int):
                    assert b is not None
                    rec = bank["examples"][value - 1]
                    assert rec["pt"][i] == x and set(starts) <= set(rec["starts"])
                    reencrypt(bank, rec, CT, w, PUBLIC)
                    count += 1
                else:
                    assert value != "?" and b is None
        for i in U:
            pos = str(table["variables"][str(i + 1)])
            for x in AZ:
                rule = table["proof"][pos][TEMPLATE[x]]
                possible = x in table["permitted"][str(i + 1)]
                assert possible == isinstance(rule, int)
                b = infer(CT, w, "latin_q", mode, {**PUBLIC, i: x})
                assert possible == (b is not None)
                if possible:
                    key = bank["examples"][rule - 1]
                    assert key["pt"][i] == TEMPLATE[x]
                    if x in OTHER:
                        assert TEMPLATE[x] in OTHER and x not in PUBLIC.values()
                    good += 1
    assert len(bank["examples"]) == count
    return {"cases": len(STYLES) * len(U) * len(AZ), "allowed": good, "tests": trials, "keys": count}


def validate():
    meta = audit_masks()
    print(meta, flush=True)
    with gzip.open(SOURCE / "samples.json.gz", "rt") as f:
        secret = json.load(f)["bank"]
    for r in secret:
        synthetic(r)
    meta["synthetic"] = len(secret)
    data = json.loads((HERE / "results.json").read_text())
    assert len(data["synthetic"]) == len(secret)
    masks = json.loads((HERE / "domains.json").read_text())
    model, _ = material()
    stationary = np.tile(model[-1], (27, 1))
    err = []
    for s, row in data["actual"].items():
        lab, original = variables(CT, s)
        allow = [masks[s]["permitted"][str(i + 1)] if i in U else x for i, x in enumerate(original)]
        ties, small, _ = base_pairs(CT, s)
        eng = Joint(CT, stationary)
        for key, labels, alpha in [
            ("q", FULL, [AZ] * len(CT)),
            ("direct", ties, small),
            ("joint", lab, original),
            ("complete", lab, allow),
        ]:
            d = eng.compute(labels, alpha, alternate=True)
            err.append(abs(d["score"] / row["models"][key]["stationary"] - 1))
        post = Joint(CT, model).compute(lab, allow, want=U, alternate=True)
        err.append(abs(post["score"] / row["score"] - 1))
        for i, p in post["marg"].items():
            v = row["marginal"][str(i + 1)]
            err.extend(abs(p[j] - v[x]) for j, x in enumerate(AZ))
            assert {x for x in AZ if v[x] > 0} == set(allow[i])
        assert len(row["negative"]) == 99
        eng.domain.cache_clear()
    assert max(err) < 1e-10
    meta.update(comparisons=len(err), error=max(err))
    (HERE / "verification.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    print(meta)


if __name__ == "__main__":
    validate()
