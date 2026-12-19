"""H260　刻字の片側指定を実際の全候補で照合し、伏せた情報が漏れないことを検査。"""

import gzip
import json
from collections import Counter
from itertools import product
from random import Random

import numpy as np

from experiments.width_hidden_four.model import Missing, Partial, symbols
from experiments.width_hidden_four.run import (
    AZ,
    CT,
    HERE,
    SCOPES,
    SEED,
    analyze,
    compare,
    fixtures,
    mask,
    material,
    trials,
)
from experiments.width_parity_pairs.model import compare as complete
from experiments.width_parity_pairs.verify import check_keys


def enumerate_half(plain, encoded, bits, s):
    ixs = range(s, len(plain) - 1, 2)
    mapping = {plain[j : j + 2]: encoded[j : j + 2] for j in ixs if "-" not in encoded[j : j + 2]}
    slots = [j for j in ixs if encoded[j : j + 2].count("-") == 1]
    need = list(dict.fromkeys(plain[j : j + 2] for j in slots))
    choices = []
    for word in need:
        if word in mapping:
            choices.append([mapping[word]])
            continue
        seq = []
        for x, y in product(AZ, repeat=2):
            z = x + y
            if z in mapping.values():
                continue
            if all((AZ.index(z[i]) + 1 + s + i) % 2 == bits[word[i]] for i in range(2)):
                seq.append(z)
        choices.append(seq)
    total = 0
    hits = 0
    for vals in product(*choices):
        if len(set(vals)) < len(vals):
            continue
        trial = dict(zip(need, vals, strict=True))
        total += 1
        if all(
            all(
                u == "-" or u == v
                for u, v in zip(encoded[j : j + 2], trial[plain[j : j + 2]], strict=True)
            )
            for j in slots
        ):
            hits += 1
    return 13 ** len(slots) * hits / total


def check_edges(samples, lm):
    rng = Random(SEED)
    tested = 0
    errors = []
    for record in samples[::7]:
        s = record["start"]
        code = record["cipher"]
        pt = record["plain"]
        bits = {x: int(x in record["odd"]) for x in AZ}
        for hidden in SCOPES.values():
            m = Missing(code, lm, hidden)
            m.parts = np.array([[bits[x] for x in AZ]])
            m.domain.cache_clear()
            spec = symbols(m.code, s, hidden)
            samp = Partial(m, spec, s, False)
            if not samp.half:
                continue
            words = [pt]
            for _ in range(4):
                words.append("".join(rng.choice(AZ) if j in hidden else x for j, x in enumerate(pt)))
            chars = [np.array([AZ.index(w[j]) for w in words]) for j in range(len(code))]
            pred = samp.adjust(np.ones(len(words)), chars, np.zeros(len(words), int))
            for word, value in zip(words, pred, strict=True):
                ref = enumerate_half(word, m.code, bits, s)
                errors.append(abs(value - ref))
                tested += 1
    assert max(errors) < 1e-11
    return {"assignments": tested, "error": max(errors)}


def invariant(lm):
    short = 512
    r = compare(CT, lm, (), SEED, short)
    other = complete(CT, lm, SEED, short)
    assert all(
        abs(x["ratio"] / y["ratio"] - 1) < 1e-10 and x["marginal"] == y["marginal"]
        for x, y in zip(r, other, strict=True)
    )
    for h in SCOPES.values():
        mod = "".join(x if i not in h else AZ[(AZ.index(x) + 7) % 26] for i, x in enumerate(CT))
        assert compare(CT, lm, h, SEED, short) == compare(mod, lm, h, SEED, short)
    return len(SCOPES)


def main():
    m, _ = material()
    source = fixtures()
    check_keys(source)
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    for r, t in zip(rows, trials(source), strict=True):
        assert (r["kind"], r["index"], r["scope"], r["code"]) == t
        original = CT if t[0] not in ("mixed", "synthetic") else source[r["index"]]["cipher"]
        code = mask(original, SCOPES[t[2]])
        assert Counter(code) == Counter(t[3])
        assert all(
            x == y if x == "-" else AZ.index(x) % 2 == AZ.index(y) % 2
            for x, y in zip(code, t[3], strict=True)
        )
    assert analyze(rows, source) == json.loads((HERE / "results.json").read_text())
    info = check_edges(source, m)
    info.update(invariance=invariant(m), keys=len(source), trials=len(rows))
    print(info)
    (HERE / "verification.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
