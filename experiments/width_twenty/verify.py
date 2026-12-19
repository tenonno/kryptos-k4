"""H259　全例の再暗号化、行の同一性、英語得点・積分と両対照の独立照合。"""

from collections import Counter, defaultdict
from itertools import combinations
from random import Random

import numpy as np
from scipy.integrate import simpson

from experiments.width_domains.filters import TEMPLATE, TEXTS, base_pairs, moves
from experiments.width_joint.engine import FULL, Joint, variables
from experiments.width_linked_digraph.verify import infer, reencrypt
from experiments.width_markov.constraints import U, material
from experiments.width_markov.verify import synthetic
from experiments.width_sampler.run import BURN, COUNT, STEPS
from experiments.width_sampler.verify import score, table
from experiments.width_twenty.setup import SEED, STYLE, W, load, save, selected
from experiments.width_twenty.summarize import CONDITIONS, summary
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

N = len(CT)
STATS = Counter()


def repetitions(c):
    index = defaultdict(list)
    for i in range(1, N - 1, 2):
        index[c[i : i + 2]].append(i)
    return sorted(v for v in index.values() if len(v) > 1)


def row_groups(code, known):
    # 位相グラフの推移閉包。平面の使用行の文字そのものを比較する必要はない。
    matrix = np.eye(W, dtype=bool)
    for g in repetitions(code):
        for a, b in combinations(g, 2):
            for i, j in [(a, b), (a + 1, b + 1)]:
                matrix[i % W, j % W] = matrix[j % W, i % W] = True
    for i, j in combinations(known, 2):
        if code[i] == code[j] and known[i] == known[j]:
            matrix[i % W, j % W] = matrix[j % W, i % W] = True
    for k in range(W):
        matrix |= matrix[:, [k]] & matrix[[k], :]
    indices = matrix.argmax(axis=1).tolist()
    return [indices[i % W] for i in range(N)]


def validate_key(key, rows):
    assert len(key) == W
    assert len(set(rows)) == len(set(key)) == len(set(zip(rows[:W], key, strict=True)))


def validate_controls(controls):
    for field, expected in (
        ("direction", "forward"),
        ("first_phase", 1),
        ("alphabet", AZ),
        ("seed", SEED),
    ):
        assert controls[field] == expected
    old = load("../width_contacts/samples.json.gz")["bank"]
    h243 = load("../width_markov/samples.json.gz")["bank"]
    assert len(controls["permitted"]) == 48 and len(controls["distinct"]) == 12
    original = {e["index"]: e["plain"] for e in h243 if e["style"] == "second16"}
    seen = set()
    selected_entries = []
    for k, e in enumerate(old):
        if e["style"] == "second16" and e["regime"] == "distinct" and e["pg_id"] not in seen:
            selected_entries.append(k)
            seen.add(e["pg_id"])
    assert [r["source"] for r in controls["distinct"]] == selected_entries[:12]
    for key in ("permitted", "distinct"):
        for rec in controls[key]:
            if key == "distinct":
                source = old[rec["source"]]
                assert source["pg_id"] == rec["pg_id"] and source["plain"] == rec["plain"]
                validate_key(rec["key"], row_groups(rec["cipher"], PUBLIC))
            else:
                assert rec["plain"] == original[rec["index"]]
            assert rec["style"] == STYLE
            synthetic(rec)
            c = rec["cipher"]
            assert all(rec[k] == x for k, x in table(c).items())
            assert all(
                (rec["alphabet"].index(x) - i - AZ.index(c[i - 1])) % 2 == 0
                for i, x in enumerate(rec["plain"], 1)
            )
            STATS["positive_keys"] += 1


def validate_singles(d, bank):
    assert d["direction"] == "forward" and d["first_phase"] == 1 and d["alphabet"] == AZ
    assert d["k"] == len(bank["examples"])
    baseline = row_groups(CT, PUBLIC)
    validate_key(d["forced_rows"], baseline)
    seen = set()
    for i in U:
        var = str(d["variables"][str(i + 1)])
        assert set(d["proof"][var]) == set(TEXTS)
        for x in AZ:
            known = PUBLIC | {i: x}
            labels = infer(CT, W, "latin_q", "second", known)
            row = d["proof"][var][TEMPLATE[x]]
            fits = isinstance(row, int)
            assert row != "?" and fits == (labels is not None)
            assert fits == (x in d["permitted"][str(i + 1)])
            STATS["tests"] += 1
            if fits:
                w = bank["examples"][row - 1]
                assert w["pt"][i] == TEMPLATE[x]
                assert (
                    TEMPLATE[x] == x or x not in PUBLIC.values() and TEMPLATE[x] not in PUBLIC.values()
                )
                after = row_groups(CT, known)
                if row not in seen:
                    reencrypt(bank, w, CT, W, PUBLIC)
                    assert 1 in w["starts"] and w["odd"] is not None
                    seen.add(row)
                validate_key(w["key"], after)
                assert (baseline == after) == (x in d["distinct"][str(i + 1)])
                STATS["permitted"] += 1
                STATS["distinct"] += int(after == baseline)
            else:
                assert x not in d["distinct"][str(i + 1)]
    assert seen == set(range(1, len(bank["examples"]) + 1))
    STATS["single_examples"] = len(seen)
    triples = load("../width_io_periods/triples.json")["cases"]["actual"]["20"]
    assert triples["singles"] == [d["permitted"][str(i)] for i in (36, 42, 46)]


def validate_single_scores(model, masks, scores, controls):
    errors = []
    main = scores["actual"]
    labels, initial = variables(CT, STYLE)
    allowed = [masks["permitted"].get(str(i + 1), a) for i, a in enumerate(initial)]
    distinct = [masks["distinct"].get(str(i + 1), a) for i, a in enumerate(initial)]
    ties, small, _ = base_pairs(CT, STYLE)
    stable = Joint(CT, np.tile(model[-1], (27, 1)))
    for name, ids, alpha in [
        ("q", FULL, [AZ] * N),
        ("direct", ties, small),
        ("joint", labels, initial),
        ("complete", labels, allowed),
    ]:
        denominator = stable.compute(ids, alpha, alternate=True)["score"]
        errors.append(abs(denominator / main["models"][name]["stationary"] - 1))
    stable.domain.cache_clear()
    chain = Joint(CT, model)
    for alpha, report in [(allowed, main), (distinct, scores["intermediate"])]:
        exact = chain.compute(labels, alpha, want=U, alternate=True)
        errors.append(abs(exact["score"] / report["score"] - 1))
        for j, v in exact["marg"].items():
            column = report["marginal"][str(j + 1)]
            assert set(alpha[j]) == {a for a in AZ if column[a] > 0}
            errors.extend(abs(column[a] - v[k]) for k, a in enumerate(AZ))
    assert len(main["negative"]) == 99 and len(scores["synthetic"]) == 48
    # 対照用に生成された位置順を元の乱数種から復元して文字度数と固定を照合。
    bins = moves(CT, STYLE, labels)
    for k, case in enumerate(main["negative"]):
        rng = Random(SEED + k)
        order = FULL.copy()
        for group in bins:
            for i, j in zip(group, rng.sample(group, len(group)), strict=True):
                order[i] = j
        assert all(order[i] == i for i in PUBLIC) and sorted(order) == FULL
        if k in (0, 1, 98):
            result = chain.compute(labels, allowed, order, alternate=True)
            if result["done"] and "ratio" in case:
                errors.append(abs(result["score"] / main["score"] - case["ratio"]))
    count = sum(d.get("ratio", float("inf")) >= 1 - 1e-10 for d in main["negative"])
    errors.append(abs((1 + count) / 100 - main["control"]["tail_upper"]))
    tracked = Counter()
    for row, truth in zip(scores["synthetic"], controls["permitted"], strict=True):
        if "ratio" in row["negative"][0]:
            assert row["truth"] == truth["plain"][40]
            tracked["win"] += int(row["negative"][0]["ratio"] < 1 - 1e-10)
            tracked["right"] += int(row["best"] == row["truth"])
            tracked["negative_right"] += int(row["negative"][0]["best"] == row["truth"])
    assert all(main["positive"][k] == v for k, v in tracked.items())
    chain.domain.cache_clear()
    return max(errors)


def validate_trial(r, model, c, distinct):
    kind = r["kind"]
    rows = row_groups(c, PUBLIC)
    if r["status"] == "unknown_draw":
        return 0
    new = r["cipher"]
    if kind in ("matched", "locked"):
        assert Counter(zip(rows, c, strict=True)) == Counter(zip(rows, new, strict=True))
        assert repetitions(new) == repetitions(c)
        assert row_groups(new, PUBLIC) == rows
        assert all(new[i] == c[i] for i in PUBLIC)
        assert all((AZ.index(c[i]) - AZ.index(new[i])) % 2 == 0 for i in U)
        if kind == "locked":
            labels = infer(c, W, "latin_q", "second", PUBLIC)
            fixed = [i + 1 for i in U if isinstance(labels[i], str)]
            assert r["pinned"] == fixed
            assert all(c[i - 1] == new[i - 1] for i in [*fixed, 41])
    else:
        assert c == new
    if r["status"] == "impossible":
        assert infer(new, W, "latin_q", "second", PUBLIC) is None
        return 0
    order = [i - 1 for i in r["order"]]
    assert sorted(order) == FULL and all(order[i] == i for i in PUBLIC)
    assert all(
        (i - j) % 2 == 0 and (AZ.index(new[i]) - AZ.index(new[j])) % 2 == 0 for i, j in enumerate(order)
    )
    if kind not in ("shuffle", "within"):
        assert order == FULL
    used = Counter((rows[i], c[i]) for i in U)
    for j in U:
        if used[rows[j], c[j]] > 1:
            assert c[j] == new[j] and order[j] == j
    for group in repetitions(c):
        for i in group:
            assert new[i : i + 2] == c[i : i + 2] and order[i : i + 2] == [i, i + 1]
    if r["status"] == "unknown_start":
        return 0
    assert r["status"] == "ok" and r["rows"] == len(set(rows))
    assert all(r[k] == x for k, x in table(new).items())
    errors = []
    if kind != "relaxed":
        proof = r["example"]
        validate_key(proof["key"], rows)
        reencrypt(r, proof, new, W, PUBLIC)
        assert 1 in proof["starts"] and proof["odd"] is not None
        errors.append(abs(score(model, proof["pt"], order) - r["peak"]))
        STATS["full_examples"] += 1
    else:
        assert "example" not in r
    STATS["trials"] += 1
    assert len(r["means"]) == STEPS + 1
    errors.extend(
        [
            abs(simpson(r["means"], dx=1 / STEPS) - r["logZ"]),
            abs(simpson(r["means"][::2], dx=2 / STEPS) - r["coarse"]),
        ]
    )
    marg = np.array(r["marginals"])
    assert np.all(marg.sum(1) == 1)
    assert AZ[marg[U.index(40)].argmax()] == r["best41"]
    assert r["A"] == marg[U.index(40), 0] == np.mean(r["blocks"])
    pair = np.array(r["pairs"]).reshape(26, 26) / COUNT
    assert np.array_equal(pair.sum(axis=1), marg[U.index(44)])
    assert np.array_equal(pair.sum(axis=0), marg[U.index(45)])
    if new == CT and kind != "relaxed":
        for j, vector in zip(U, marg, strict=True):
            assert all(x in distinct[str(j + 1)] for x, v in zip(AZ, vector, strict=True) if v > 0)
    return max(errors)


def validate_runs(trials, m, controls, masks):
    count = Counter(t["kind"] for t in trials)
    assert count == {
        "locked": 51,
        "actual": 4,
        "relaxed": 2,
        "shuffle": 31,
        "matched": 51,
        "within": 51,
        "synthetic": 12,
    }
    errors = []
    indexed = {}
    for r in trials:
        idx = r["index"]
        code = CT if idx is None else controls["distinct"][idx]["cipher"]
        errors.append(validate_trial(r, m, code, masks["distinct"]))
        key = (idx, r["kind"], r["rep"])
        assert key not in indexed
        indexed[key] = r
    for (idx, kind, rep), r in indexed.items():
        if kind != "within":
            continue
        pair = indexed[idx, "matched", rep]
        assert pair["trial"] == r["trial"] and pair["seed"] == r["seed"]
        if r["status"] == "unknown_draw":
            continue
        assert "".join(r["cipher"][i - 1] for i in r["order"]) == pair["cipher"]
        STATS["same_shuffles"] += 1
    return max(errors)


def main():
    controls = load("controls.json.gz")
    scores = load("single_scores.json")
    masks = load("domains.json")
    trials = load("samples.json.gz") + load("locked.json.gz")
    model, _ = material()
    validate_controls(controls)
    validate_singles(masks, load("examples.json.gz"))
    single_error = validate_single_scores(model, masks, scores, controls)
    sampling_error = validate_runs(trials, model, controls, masks)
    assert max(single_error, sampling_error) < 1e-8
    result = load("results.json")
    assert result == summary(trials, scores, controls["distinct"])
    for kind in CONDITIONS:
        stats = result["actual_controls"][kind]
        values = [
            r["logZ"] for r in trials if r["index"] is None and r["kind"] == kind and r["status"] == "ok"
        ]
        for t, rate in zip(result["logZ"], stats["tail"], strict=True):
            assert rate == (
                1
                + sum(v >= t for v in values)
                + sum(v for k, v in stats["status"].items() if k.startswith("unknown"))
            ) / (1 + stats["n"])
    record = {
        **STATS,
        "steps": STEPS,
        "burn": BURN,
        "count": COUNT,
        "max_single_error": float(single_error),
        "max_sampling_error": float(sampling_error),
    }
    save("verification.json", record)
    print(record)


if __name__ == "__main__":
    with selected():
        main()
