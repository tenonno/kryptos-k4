"""H175　対象を伏せた下限証明と、対応する共通加算表の構成。"""

import json
import random
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from ortools.sat.python import cp_model

from experiments.position45_identity.run import implied_constraints, necessary
from experiments.position45_parity.run import (
    FIRST,
    PERIODS,
    POSITIONS,
    PUBLIC,
    SECOND,
    TARGET,
    M,
    N,
    bit,
    check,
    masked,
    phases,
    reasons,
    reorder,
)
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
SEED = 17545
HIDDEN = sorted(set(POSITIONS) - set(PUBLIC))


def early(visible):
    out = {}
    for p in PERIODS:
        # 保留語の平文も、公開外の偶奇も与えない。
        subset = {i: visible[i] for i in FIRST.keys() | SECOND.keys()}
        # 恒等行と公開対応からの強制値のみ。公開外では例外があり得る。
        if check(p, {i: visible[i] for i in FIRST}, FIRST)[0] != "open":
            continue
        ids, identity = phases(p, subset, FIRST)
        table = {(ids[i], visible[i]): x for i, x in FIRST.items()}
        predicted = {}
        for i in sorted(SECOND):
            x = visible[i] if ids[i] == identity else table.get((ids[i], visible[i]))
            if x is not None:
                predicted[i] = x
        out[p] = {"predicted": predicted, "hits": sum(x == SECOND[i] for i, x in predicted.items())}
    return out


def bound(p, visible):
    # H170 の各反例について公開外の文字を集める。互いに重ならない組を最大数取る。
    options = {}
    public = {i: visible[i] for i in PUBLIC}
    if check(p, public, PUBLIC)[0] != "open":
        return {"public_impossible": next(iter(reasons(p, public).values()))}
    for support, reason in reasons(p, visible).items():
        extra = support - set(PUBLIC)
        assert extra
        options.setdefault(extra, reason)
    sets = sorted(options, key=lambda s: (len(s), sorted(s)))

    def choose(j, used):
        if j == len(sets):
            return []
        more = choose(j + 1, used)
        if used & sets[j]:
            return more
        return max([sets[j]] + choose(j + 1, used | sets[j]), more, key=len)

    group = choose(0, set())
    return {"lower": len(group), "disjoint": [{"extra": sorted(s), "proof": options[s]} for s in group]}


def model(cipher, alpha, key, odd):
    p = len(key)
    text = "".join(alpha[(alpha.index(y) - key[j % p]) % M] for j, y in enumerate(cipher))
    assert check_cribs(text) == (len(PUBLIC),) * 2
    faults = [i for i in POSITIONS if (text[i - 1] in odd) != bit(i, cipher[i - 1])]
    assert set(faults) <= set(HIDDEN)
    return {
        "plaintext": text,
        "input": alpha,
        "output": alpha,
        "key": key,
        "period": p,
        "first_phase": 1,
        "direction": "forward",
        "operation": "add",
        "odd": odd,
        "exceptions": faults,
        "targets": "".join(text[i - 1] for i in TARGET),
    }


def generate(rng, lock):
    # 公開24か所の位相が全て異なる周期28。鍵と平文は探索には渡さない。
    p = 28
    for _ in range(10000):
        alpha = "".join(rng.sample(AZ, M))
        key = rng.choices(range(M), k=p)
        q = {}
        for i, x in PUBLIC.items():
            y = CT[i - 1]
            key[(i - 1) % p] = (alpha.index(y) - alpha.index(x)) % M
            assert q.setdefault(x, bit(i, y)) == bit(i, y)
        pool = [j for j in range(2) for _ in range(M // 2 - list(q.values()).count(j))]
        rng.shuffle(pool)
        q.update({x: pool.pop() for x in AZ if x not in q})
        defect = 89 if lock else rng.choice(HIDDEN)
        plain, cipher = "", ""
        for i in range(1, N + 1):

            def enc(x, order=alpha, step=key[(i - 1) % p]):
                return order[(order.index(x) + step) % M]

            choices = [x for x in AZ if (q[x] != bit(i, enc(x))) == (i == defect)]
            if not choices:
                break
            x = PUBLIC.get(i, rng.choice(choices))
            if lock and i == defect:
                x = PUBLIC[30]
            assert x in choices
            plain += x
            cipher += enc(x)
        else:
            truth = model(cipher, alpha, key, "".join(x for x in AZ if q[x]))
            assert truth["exceptions"] == [defect] and truth["plaintext"] == plain
            return cipher, truth
    raise RuntimeError("synthetic")


@lru_cache(None)
def initial(public, p, variant):
    # 1位相に公開が複数ある場合の初期順。対象に関する事前指定は一切使わない。
    if len({i % p for i, _, _ in public}) == len(public):
        return AZ
    _, rows = necessary(public, p, "")
    cp = cp_model.CpModel()
    letters = random.Random(SEED + variant).sample(AZ, M) if variant else AZ
    rank = {x: cp.new_int_var(0, M - 1, x) for x in letters}
    cp.add_all_different(list(rank.values()))
    cp.add(rank[letters[0]] == 0)
    implied_constraints(cp, rank, rows)
    keys = [cp.new_int_var(0, M - 1, str(j)) for j in range(p)]
    for i, x, y in public:
        cp.add(rank[y] + M * cp.new_bool_var("carry") == rank[x] + keys[i % p])
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = SEED
    solver.parameters.max_time_in_seconds = 10.0
    assert solver.solve(cp) in (cp_model.OPTIMAL, cp_model.FEASIBLE)
    return "".join(sorted(AZ, key=lambda x: solver.value(rank[x])))


def search(binary, visible, p, lower, *, variant=0, budget=12_000_000, keep=8):
    public = tuple((i - 1, x, visible[i]) for i, x in sorted(PUBLIC.items()))
    order = initial(public, p, variant)
    params = [
        SEED + p + 1000 * variant,
        budget,
        keep,
        p,
        lower,
        *(order.index(x) for x in AZ),
        len(visible),
    ]
    for i, y in sorted(visible.items()):
        params.extend((i, AZ.index(PUBLIC[i]) if i in PUBLIC else M, AZ.index(y)))
    raw = subprocess.run(
        [binary], input=" ".join(map(str, params)), capture_output=True, text=True, check=True
    ).stdout.splitlines()
    trials, restarts = map(int, raw.pop().split())
    examples = []
    for line in raw:
        v, *rest = map(int, line.split())
        rank, key, tags = rest[:M], rest[M : M + p], rest[M + p :]
        alpha = "".join(AZ[rank.index(j)] for j in range(M))
        odd = "".join(x for x, b in zip(AZ, tags, strict=True) if b)
        examples.append((v, alpha, key, odd))
    return {"upper": examples[0][0], "trials": trials, "restarts": restarts}, examples


def fit(visible, binary):
    assert set(visible) == set(POSITIONS)
    public = {i: visible[i] for i in PUBLIC}
    assert public == {i: CT[i - 1] for i in PUBLIC}
    report = {"early": early(visible), "periods": {}}
    choices = {}
    for p in PERIODS:
        record = bound(p, visible)
        report["periods"][p] = record
        if "lower" in record:
            info, choices[p] = search(binary, visible, p, record["lower"])
            record.update(info)
            print(p, record["lower"], record["upper"], record["trials"], len(choices[p]), flush=True)
    return report, choices


def reveal(cipher, report, choices):
    for p, examples in choices.items():
        record = report["periods"][p]
        record["examples"] = []
        for v, alpha, key, odd in examples:
            sample = model(cipher, alpha, key, odd)
            assert record["upper"] == v == len(sample["exceptions"]) >= record["lower"]
            record["examples"].append(sample)
        if record["upper"] <= 1:
            print("targets", p, [m["targets"] for m in record["examples"]], flush=True)
    return dict(cipher=cipher, **report)


def main():
    rng = random.Random(SEED)
    data = {"real": CT}
    secret = {}
    for num, lock in enumerate((True, False), 1):
        kind = f"positive{num}"
        data[kind], secret[kind] = generate(rng, lock)
    for name, ct in list(data.items()):
        data[name + "_shuffled"] = reorder(ct, rng, True)
    results = {}
    with tempfile.TemporaryDirectory() as td:
        binary = Path(td) / "search.exe"
        subprocess.run(
            ["rustc", "-C", "codegen-units=1", "-O", HERE / "search.rs", "-o", binary], check=True
        )
        for name, ct in data.items():
            print(name, flush=True)
            results[name] = reveal(ct, *fit(masked(ct), binary))
    payload = {
        "seed": SEED,
        "target": TARGET,
        "known": sorted(PUBLIC),
        "hidden": HIDDEN,
        "cases": results,
        "truth": secret,
    }
    (HERE / "results.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
