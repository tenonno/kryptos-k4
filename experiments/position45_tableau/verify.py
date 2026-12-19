"""H171の独立検算。平文字の番号差から全鍵を組み直し、刻字の順を保って再暗号化する。"""

import json
import tempfile
from collections import Counter
from itertools import combinations, permutations, product
from math import factorial
from pathlib import Path

from experiments.position36_global.run import prepare, query
from experiments.position36_global.verify import language, np, plain_score
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as OUTPUT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps

HERE = Path(__file__).resolve().parent
ACTIVE = sorted(set(PUBLIC.values()))
FREE = "".join(x for x in AZ if x not in ACTIVE)
SITES = [13, 45, 46, 78, 93, 94]
M, N = len(AZ), len(CT)
FRONT, HELD = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]


def solve(values, period):
    """同位相の公開対応から平文字どうしの差を定め、未使用番号に連結成分を配置。"""
    columns = [[i for i in PUBLIC if i % period == j] for j in range(period)]
    edges = {x: [] for x in ACTIVE}
    for col in columns:
        for i, j in permutations(col, 2):
            edges[PUBLIC[i]].append((PUBLIC[j], values[j] - values[i]))
    anchor = columns[0][0]
    pending = set(ACTIVE)
    components = []
    while pending:
        a = PUBLIC[anchor] if not components else min(pending)
        rank, stack = {a: 0}, [a]
        while stack:
            x = stack.pop()
            for y, d in edges[x]:
                r = (rank[x] + d) % M
                if y not in rank:
                    stack.append(y)
                if rank.setdefault(y, r) != r:
                    return
        if len(rank) != len(set(rank.values())):
            return
        pending.difference_update(rank)
        components.append(rank)
    components[1:] = sorted(components[1:], key=len, reverse=True)

    def assign(level, table):
        if level < len(components):
            part = components[level]
            for delta in [values[anchor]] if level == 0 else range(M):
                placed = {x: (a + delta) % M for x, a in part.items()}
                if not set(placed.values()).intersection(table.values()):
                    yield from assign(level + 1, table | placed)
            return
        choices = [
            [(values[row[0]] - table[PUBLIC[row[0]]]) % M] if row else range(M) for row in columns
        ]
        for key in product(*choices):
            assert key[0] == 0
            assert all((table[x] + key[i % period]) % M == values[i] for i, x in PUBLIC.items())
            yield key, table

    yield from assign(0, {})


def feasible_front(code, fixed, p):
    # 主計算とは逆に同一平文字から鍵の差を決める。
    graph = {i: [] for i in range(p)}
    for a, b in combinations(fixed, 2):
        if fixed[a] == fixed[b]:
            graph[a % p].append((b % p, code[b] - code[a]))
            graph[b % p].append((a % p, code[a] - code[b]))
    seen = set()
    for root in graph:
        if root in seen:
            continue
        shift, stack = {root: 0}, [root]
        while stack:
            x = stack.pop()
            for y, delta in graph[x]:
                w = (shift[x] + delta) % M
                if y not in shift:
                    stack.append(y)
                if shift.setdefault(y, w) != w:
                    return False
        seen.update(shift)
        rank = {x: (code[i] - shift[i % p]) % M for i, x in fixed.items() if i % p in shift}
        if len(rank) != len(set(rank.values())):
            return False
    return True


def check_front(code, p, front):
    assert front["fits"] == feasible_front(code, FRONT, p)
    expected = {}
    if front["fits"]:
        for j in SITES + [i + 1 for i in HELD]:
            expected[str(j)] = "".join(x for x in AZ if feasible_front(code, FRONT | {j - 1: x}, p))
    assert expected == front["domains"]
    forced = {j: x for j, x in expected.items() if len(x) == 1}
    assert forced == front["forced"]
    held = [i for i in HELD if str(i + 1) in forced]
    assert len(held) == front["held"] and front["hits"] == sum(
        forced[str(i + 1)] == HELD[i] for i in held
    )


def encrypt(sample, cipher):
    alpha, key = sample["input"], sample["key"]
    assert sample["first_phase"] == 1 and sample["operation"] == "add"
    assert sample["direction"] == "forward" and sample["output"] == OUTPUT
    assert key[0] == 0 and sorted(alpha) == list(AZ) and all(0 <= x < M for x in key)
    text = sample["plaintext"]
    assert check_cribs(text) == (24, 24)
    rebuilt = list(text)
    for j, n in enumerate(key):
        translate = str.maketrans(alpha, OUTPUT[n:] + OUTPUT[:n])
        rebuilt[j :: len(key)] = text[j :: len(key)].translate(translate)
    assert "".join(rebuilt) == cipher


def pair_sets(tags, ranks):
    results = {name: set() for name in ("left", "right", "both")}
    for a, b in ((1, 2), (4, 5)):
        d = "left" if a == 1 else "right"
        sig = np.stack(
            (
                tags[:, a],
                tags[:, b],
                ranks[:, a] == ranks[:, b],
                (ranks[:, 1] == ranks[:, 4]) & (ranks[:, 2] == ranks[:, 5]),
            ),
            axis=1,
        )
        for x, y, same, both in np.unique(sig, axis=0):
            values = []
            for t in (x, y):
                values.append(FREE if t >= M else AZ[t])
            valid = {u + v for u in values[0] for v in values[1] if bool(same) == (u == v)}
            results[d].update(valid)
            if both:
                results["both"].update(valid)
    return {name: sorted(words) for name, words in results.items()}


def check_period(cipher, p, data, weights, target, tmp, exe, examples=None):
    values = [OUTPUT.index(x) for x in cipher]
    check_front(values, p, data["front"])
    solutions = list(solve(values, p))
    assert len(solutions) == data["keys"]
    assert data["completions"] == len(solutions) * factorial(len(FREE))
    if not solutions:
        return
    keys = np.array([k for k, _ in solutions], dtype=np.int16)
    valid = {k for k, _ in solutions}
    assert len(valid) == len(solutions)
    labels = np.full((len(keys), M), M, dtype=np.int16)
    for j, (_, table) in enumerate(solutions):
        for x, pos in table.items():
            labels[j, pos] = AZ.index(x)
    shifts = keys[:, np.arange(N) % p]
    raw = (np.asarray(values) - shifts) % M
    decoded = np.take_along_axis(labels, raw, axis=1)
    domain = {}
    for i in range(N):
        u = set(np.flatnonzero(np.bincount(decoded[:, i])).tolist())
        if i in PUBLIC:
            assert u == {AZ.index(PUBLIC[i])}
        else:
            domain[str(i + 1)] = "".join(x for j, x in enumerate(AZ) if j in u or M in u and x in FREE)
    assert data["domains"] == domain
    assert data["forced"] == {i: x for i, x in domain.items() if len(x) == 1}
    for a, b in combinations(SITES, 2):
        counts = data["relations"][f"{a}-{b}"]
        assert counts["same_shift"] == np.count_nonzero(shifts[:, a - 1] == shifts[:, b - 1])
        assert counts["same_plain"] == np.count_nonzero(raw[:, a - 1] == raw[:, b - 1])
    flags = Counter(
        ("both" if b else "first") if a else ("second" if b else "none")
        for a, b in zip(raw[:, 44] == raw[:, 92], raw[:, 45] == raw[:, 93])
    )
    assert flags == Counter(data["equality"])
    select = np.asarray(SITES) - 1
    assert pair_sets(decoded[:, select], raw[:, select]) == data["pairs"]
    result = data["english"]
    assert 0 <= result["paths"] <= result["passed"] <= result["tested"] <= len(keys)
    assert result["nodes"] >= result["paths"]
    hit = result["hit"]
    assert result["decided"] == (bool(hit) or len(keys) == result["tested"])
    if hit:
        ex = hit["sample"]
        assert hit["index"] + 1 == result["tested"] and tuple(ex["key"]) in valid
        encrypt(ex, cipher)
        assert plain_score(ex["plaintext"], weights) == hit["value"] >= target
    elif result["decided"]:
        # 未到達の全試料で独立に組み立てた鍵を使い、同じRust判定器を再実行する。
        labels[labels == M] = np.tile(np.arange(M, M + len(FREE)), len(keys))
        np.hstack((labels, shifts)).astype(np.uint8).tofile(tmp / "keys.bin")
        (row,) = query(tmp, exe, [values], target, limit=35)
        assert row == [result[k] for k in ("tested", "passed", "max_bound", "nodes", "paths")] + [0]
    if examples is None:
        return
    for kind, words in data["pairs"].items():
        rows = examples["left"] if examples[kind] == "left" else examples[kind]
        assert sorted(rows) == words
        for pair, sample in rows.items():
            assert tuple(sample["key"]) in valid
            encrypt(sample, cipher)
            text = sample["plaintext"]
            if kind != "right":
                assert text[44:46] == pair
            if kind != "left":
                assert text[92:94] == pair
    if p == 16:
        counts = Counter((r["A"], r["N"]) for _, r in solutions)
        assert len(counts) == 132 and set(counts.values()) == {15 * 14}
        for _, r in solutions:
            assert [r[c] for c in "SECTRO"] == [6, 2, 8, 1, 24, 17]
            assert r["L"] == (r["A"] + 8) % M and r["B"] == (r["A"] + 19) % M
            assert r["K"] == (r["N"] + 6) % M
    print("実物", p, "周期", len(keys), "鍵", len(data["pairs"]["both"]), "対", result)


def check_samples(tmp):
    result = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    examples = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    weights = language()
    exe = prepare(tmp, weights)
    whole = decrypt_k1() + decrypt_k2() + decrypt_k3_steps()["plaintext"]
    segments = [
        "".join(PUBLIC.get(i, c) for i, c in enumerate(whole[j : j + N]))
        for j in range(len(whole) - N + 1)
    ]
    totals = [plain_score(text, weights) for text in segments]
    assert result["target"] == min(totals) == 36_111_500
    start = totals.index(min(totals))
    assert 1 + start == result["boundary_start"]
    samples = result["samples"]
    assert len(samples) == 8 and samples["real"]["cipher"] == CT
    for name, record in samples.items():
        cipher = record["cipher"]
        if name.startswith("shuffle_"):
            initial = samples[name.removeprefix("shuffle_")]
            assert sorted(cipher) == sorted(initial["cipher"])
            assert all(cipher[i] == initial["cipher"][i] for i in PUBLIC)
        if "planted" in record:
            planted = record["planted"]
            encrypt(planted, cipher)
            assert planted["plaintext"] == segments[start]
            own = record["periods"][str(len(planted["key"]))]
            assert all(planted["plaintext"][int(i) - 1] in xs for i, xs in own["domains"].items())
            assert own["english"]["hit"]
        assert set(record["periods"]) == set(map(str, range(1, 17)))
        for p, data in record["periods"].items():
            check_period(
                cipher,
                int(p),
                data,
                weights,
                result["target"],
                tmp,
                exe,
                examples.get(p) if name == "real" else None,
            )
    print("8試料×16周期の鍵数・候補・一致関係、保存例、境界と到達得点が一致")


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="k4_h171_verify_") as work:
        check_samples(Path(work))
