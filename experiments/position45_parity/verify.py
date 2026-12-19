"""恒等行の必須条件、反例の共用、4位置までの成立例を別実装で検査する。"""

import json
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from math import comb
from pathlib import Path

from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, check_cribs
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).parent
KNOWN = {j + 1: x for j, x in CRIB_CHARS.items()}
VISIBLE = sorted(set(range(1, len(K4_CIPHERTEXT) + 1)) - {45, 46, 93, 94})
C = {i: K4_CIPHERTEXT[i - 1] for i in VISIBLE}
UNKNOWN = sorted(set(VISIBLE) - set(KNOWN))
FRONT, BACK = [{i + 1 + j: x for j, x in enumerate(word)} for i, word in sorted(CRIBS.items())]
PERIODS = range(1, 49)


def read(name):
    return json.loads((HERE / (name + ".json")).read_text("utf-8"))


def q(i, y):
    return (i ^ AZ.index(y)) & 1


def predict(period, code, public):
    # 反復する平文・刻字対を通る辺と、自己対応から恒等行へ向かう辺を張る。
    edges = {v: set() for v in range(period + 1)}
    seen = {}
    for i in public:
        h = (i - 1) % period
        a, b = public[i], code[i]
        root = period if a == b else seen.setdefault((a, b), h)
        edges[h].add(root)
        edges[root].add(h)
    group = {}
    for head in edges:
        if head not in group:
            todo = [head]
            while todo:
                k = todo.pop()
                if k not in group:
                    group[k] = head
                    todo.extend(edges[k])
    typed = defaultdict(set)
    for i, y in code.items():
        typed[group[(i - 1) % period], y].add(i)
    forced = {}
    for (v, y), ix in typed.items():
        if len({i % 2 for i in ix}) != 1:
            return None
        options = {public[i] for i in ix if i in public}
        if v == group[period]:
            options.add(y)
        if len(options) > 1:
            return None
        if options:
            forced.update(dict.fromkeys(ix, next(iter(options))))
    cells = {(group[(i - 1) % period], x, code[i]) for i, x in forced.items()}
    if len(cells) != len({(v, x) for v, x, y in cells}):
        return None
    tags = [{x for i, x in forced.items() if q(i, code[i]) == b} for b in range(2)]
    if tags[0] & tags[1] or max(map(len, tags)) > len(AZ) // 2:
        return None
    return {str(i): forced[i] for i in BACK if i in forced}


def audit(code, record):
    assert sorted(code) == VISIBLE
    early, pub, final = {}, [], []
    for p in PERIODS:
        test = predict(p, code, FRONT)
        if test is not None:
            early[str(p)] = {"hold": test, "hits": sum(x == BACK[int(i)] for i, x in test.items())}
        if predict(p, {i: code[i] for i in KNOWN}, KNOWN) is not None:
            pub.append(p)
        if predict(p, code, KNOWN) is not None:
            final.append(p)
    assert pub == record["public"] and final == record["remaining"] and early == record["front"]


def audit_proof(p, record):
    positions = record["positions"]
    assert sorted(set(record["links"] + record["test"])) == positions
    visible = {j: C[j] for j in positions}
    public = {j: KNOWN[j] for j in positions if j in KNOWN}
    assert predict(p, visible, public) is None


def optimize(proofs, counted, goal):
    # 選択済み位置を差し引き、残る選択肢の少ない周期から直接分岐して下界を確認。
    groups = []
    for options in proofs.values():
        masks = {sum(1 << i for i in r["positions"] if i in counted) for r in options}
        if 0 not in masks:
            groups.append(sorted(masks, key=int.bit_count))
    groups.sort(key=len)

    @lru_cache(None)
    def possible(chosen):
        if chosen.bit_count() >= goal:
            return False
        for masks in groups:
            if not any(m & chosen == m for m in masks):
                return any(possible(chosen | m) for m in masks)
        return True

    assert not possible(0)


def certify(data):
    assert sorted(i for i, x in KNOWN.items() if C[i] == x) == [33, 74]
    distances = {i - 33 for i in BACK if i != 74} | {74 - i for i in FRONT if i < 33}
    assert distances == set(range(31, 41)) | set(range(42, 53))
    assert data["real"]["public"] == [p for p in PERIODS if all(d % p for d in distances)]
    proofs = data["all_proofs"]
    assert sorted(map(int, proofs)) == list(PERIODS)
    for p, items in proofs.items():
        for r in items:
            audit_proof(int(p), r)
        assert data["shortest"][p] in items
    for p, rec in data["readable"].items():
        audit_proof(int(p), rec)
        assert not set(rec["positions"]) - set(KNOWN) - {3, 41, 82, 87, 89}
    for objective, case in data["covers"].items():
        assert case["proof_optimal"]
        selected = set(case["public"] + case["extra"])
        assert sorted(map(int, case["items"])) == list(PERIODS)
        for p, rec in case["items"].items():
            assert rec in proofs[p] and set(rec["positions"]) <= selected
        cost = {"extra": set(UNKNOWN), "public": set(KNOWN), "total": set(VISIBLE)}[objective]
        optimize(proofs, cost, len(cost & selected))
        print(objective, len(cost & selected), flush=True)


def encrypt(sample):
    text, key = sample["plaintext"], sample["key"]
    alphabet = sample["output"]
    assert sorted(alphabet) == list(AZ) and sample["input"] == alphabet
    assert sample["period"] == len(key) and sample["period"] in PERIODS and sample["first_phase"] == 1
    assert sample["operation"] == "add" and sample["direction"] == "forward"
    assert check_cribs(text) == (len(KNOWN),) * 2
    rows = [dict(zip(alphabet, alphabet[d:] + alphabet[:d])) for d in key]
    return "".join(rows[i % len(rows)][x] for i, x in enumerate(text))


def witness_cover(data):
    examples = data["witnesses"]
    assert all(encrypt(item) == K4_CIPHERTEXT for item in examples)
    # 位置対ごとに条件を満たす例の集合を整数の各ビットに記録。
    labels = {x: q(i, C[i]) for i, x in KNOWN.items()}
    assert max(Counter(labels.values()).values()) + 4 <= 13
    edges = {}
    for i, j in combinations(UNKNOWN, 2):
        mask = 0
        for h, row in enumerate(examples):
            a, b = row["plaintext"][i - 1], row["plaintext"][j - 1]
            u, v = q(i, C[i]), q(j, C[j])
            if (a != b or u == v) and labels.get(a, u) == u and labels.get(b, v) == v:
                mask |= 1 << h
        edges[i, j] = mask
    coverage = [0] * len(examples)
    for a, b, c, d in combinations(UNKNOWN, 4):
        ids = edges[a, b] & edges[a, c] & edges[a, d] & edges[b, c] & edges[b, d] & edges[c, d]
        assert ids
        coverage[(ids & -ids).bit_length() - 1] += 1
    assert coverage == [r["covered"] for r in examples]
    assert sum(coverage) == data["count"] == comb(len(UNKNOWN), 4)
    print("lower bound", len(examples), sum(coverage), flush=True)


def main():
    raw = read("results")
    audit(C, raw["real"])
    certify(raw)
    witness_cover(read("lower"))
    trials = read("controls")
    for trial in trials:
        truth = trial["truth"]
        ct = encrypt(truth)
        assert ct == trial["cases"]["positive"]["cipher"]
        assert len(set(truth["odd"])) == 13
        assert all(
            q(i, c) == (x in truth["odd"]) for i, (x, c) in enumerate(zip(truth["plaintext"], ct), 1)
        )
        for name, case in trial["cases"].items():
            assert sorted(case["cipher"]) == sorted(ct)
            view = {i: case["cipher"][i - 1] for i in VISIBLE}
            if name == "hidden":
                assert all(view[k] == ct[k - 1] for k in KNOWN)
            audit(view, case)
            if name == "positive":
                assert truth["period"] in case["remaining"]
    k4 = read("k4_shuffles")
    for trial in k4:
        out = dict(zip(VISIBLE, trial["visible"], strict=True))
        assert all(out[i] == C[i] for i in KNOWN)
        assert sorted(out.values()) == sorted(C.values())
        assert trial["remaining"] == [p for p in PERIODS if predict(p, out, KNOWN) is not None]
    print("control sets", len(trials), len(k4), "K4 exclusions", sum(not r["remaining"] for r in k4))


if __name__ == "__main__":
    main()
