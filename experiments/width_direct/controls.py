"""H252 片方だけの表から作った刻字を、両区切りにも合わせられるか。"""

import gzip
import json
from collections import Counter, defaultdict
from random import Random

from experiments.width_direct.model import (
    AZ,
    CENTER,
    CT,
    FRONT,
    HELD,
    HERE,
    SEED,
    START,
    N,
    P,
    Q,
    Restrictions,
    U,
    initialize,
    local_test,
    palette,
    save,
    tables,
)
from experiments.width_linked_digraph.model import Problem


def sources():
    path = HERE.parent / "width_contacts/samples.json.gz"
    collection = defaultdict(list)
    for record in json.loads(gzip.decompress(path.read_bytes()))["bank"]:
        if record["regime"] == "replacement" and record["style"] == "both24":
            collection[record["pg_id"]].append(record)
    return [r for values in collection.values() for r in sorted(values, key=lambda t: t["start"])[:2]]


def one_table(plain, mode, rng):
    side = START[mode][0]
    keys = sorted({plain[i : i + 2] for i in range(side, N - 1, 2)})
    values = rng.sample([a + b for a in AZ for b in AZ], len(keys))
    mapping = dict(zip(keys, values, strict=True))
    body = "".join(mapping[plain[i : i + 2]] for i in range(side, N - 1, 2))
    single = rng.choice(AZ)
    return single + body if side else body + single


def complete(state, rng):
    names, edges = state
    for _ in range(256):
        assignment = palette(names, edges, (), Q, rng, randomize=True, collapse=False)
        if assignment is not None:
            return "".join(AZ[assignment.get(x, x)] for x in names)
    return None


def shadow(code, rng):
    out = list(code)
    for bit in range(2):
        pos = [i for i in U if AZ.index(code[i]) % 2 == bit]
        values = [code[i] for i in pos]
        rng.shuffle(values)
        for i, c in zip(pos, values, strict=True):
            out[i] = c
    return "".join(out)


def bank(passages):
    maker, shuffle = Random(SEED + 1), Random(SEED + 2)
    yield {"kind": "actual", "cipher": CT}
    for _ in range(999):
        yield {"kind": "actual_shuffled", "cipher": shadow(CT, shuffle)}
    for k, item in enumerate(passages):
        plain = item["plain"]
        for variant in ["first", "second", "both", "latin"]:
            mode = "both" if variant == "latin" else variant
            if variant == "latin":
                code = item["cipher"]
            elif variant == "both":
                code = complete(initialize(plain, "both", {}), maker)
            else:
                code = one_table(plain, mode, maker)
            assert code is not None
            yield {"kind": variant, "cipher": code, "index": k, "keys": tables(plain, code, mode)}
            yield {"kind": variant + "_shuffled", "cipher": shadow(code, shuffle), "index": k}


def strong(code, override):
    return not isinstance(Problem(code, 24, True, True, "both", override).prepare(), str)


def front(code):
    out = Counter()
    for mode in START:
        base = initialize(code, mode, FRONT)
        out[mode + "_front"] = int(base is not None)
        if base is None:
            continue
        restricted = Restrictions(*base)
        for i, x in HELD.items():
            available = restricted.letters(i)
            out[mode + "_fixed"] += int(len(available) == 1)
            out[mode + "_hit"] += int(available == x)
            out[mode + "_ban_true"] += int(x not in available)
            out[mode + "_ban_count"] += Q - len(available)
    out["strong_front"] = int(strong(code, FRONT))
    return out


def adjusted(word, tags):
    used = {}
    return tuple(t if t < Q else used.setdefault(t, x) for t, x in zip(tags, word, strict=True))


def accepted(code, state, phrases, truth, allow_strong):
    tags = [state[0][i] for i in CENTER]
    test = local_test(*state, CENTER)
    memory = {}

    def score(candidate):
        if candidate not in memory:
            direct = test(candidate)
            latin = False
            if allow_strong and direct:
                proposed = {i: AZ[x] for i, x in zip(CENTER, candidate, strict=True)}
                latin = strong(code, P | proposed)
            memory[candidate] = (int(direct), int(latin))
        return memory[candidate]

    out = Counter()
    if truth is not None:
        out["pass_truth"], out["pass_truth_strong"] = score(truth)
    catalogs = {}
    for label, options in (("raw", phrases), ("adjusted", [adjusted(row, tags) for row in phrases])):
        mask = []
        for candidate in options:
            ordinary, latin = score(candidate)
            if candidate == truth:
                mask.append("-")
                continue
            out[label + "_n"] += 1
            out[label + "_pass"] += ordinary
            out[label + "_strong_n"] += int(allow_strong)
            out[label + "_strong_pass"] += latin
            out[label + "_direct_given_strong"] += ordinary * int(allow_strong)
            mask.append(str(ordinary + latin))
        catalogs[label] = "".join(mask)
    return out, catalogs


def measure(code, phrases, truth, plain, rng):
    counts = front(code)
    states = {m: initialize(code, m, P) for m in START}
    for mode, state in states.items():
        counts[mode + "_full"] = int(state is not None)
    ready = strong(code, P)
    counts["strong_full"] = int(ready)
    counts["n"] = 1
    if plain is not None:
        counts["same_plain_both"] = int(initialize(code, "both", dict(enumerate(plain))) is not None)
    state = states["both"]
    if state is None:
        assert not ready
        return {"counts": dict(counts)}
    # 片方で作った刻字に対しても、両方で読める別の平文を1例作る。
    witness = complete(state, rng)
    assert witness is not None
    counts["both_constructed"] = 1
    if plain is not None:
        counts["false_fit"] = int(not counts["same_plain_both"])
    extra, masks = accepted(code, state, phrases, truth, ready)
    counts.update(extra)
    return {
        "counts": dict(counts),
        "masks": masks,
        "plain": witness,
        "keys": tables(witness, code, "both"),
    }


def main():
    passages = sources()
    assert len(passages) == 96
    phrases = [tuple(AZ.index(item["plain"][i]) for i in CENTER) for item in passages]
    rng = Random(SEED + 3)
    records = []
    totals = defaultdict(Counter)
    for k, record in enumerate(bank(passages)):
        index = record.get("index")
        truth = phrases[index] if index is not None else None
        plain = passages[index]["plain"] if index is not None else None
        output = measure(record["cipher"], phrases, truth, plain, rng)
        totals[record["kind"]].update(output["counts"])
        records.append(record | {"output": output})
        if k % 200 == 0:
            print(k, flush=True)
    metadata = [
        {"pg_id": item["pg_id"], "start": item["start"], "plain": item["plain"]} for item in passages
    ]
    save(
        "controls.json.gz",
        {"alphabet": AZ, "direction": "forward", "sources": metadata, "data": records},
    )
    summary = {"seeds": {"cipher": SEED + 1, "shuffle": SEED + 2, "fit": SEED + 3}, "totals": totals}
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    for name, x in totals.items():
        print(name, x["n"], x["both_full"], x["strong_full"], x["adjusted_pass"], x["adjusted_n"])


if __name__ == "__main__":
    main()
