"""同じ英字順での周期加算。対象の刻字を与える前に位相の再使用を検査する。"""

import json
import random
from collections import defaultdict
from functools import lru_cache
from itertools import product
from pathlib import Path
from time import perf_counter

from ortools.sat.python import cp_model

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .residues import solve

HERE = Path(__file__).resolve().parent
TRAIN, TEST = [{i + j: x for j, x in enumerate(s)} for i, s in sorted(CRIBS.items())]
SEED, M, N = 16645, len(AZ), len(CT)
TARGET = (44, 45, 92, 93)
PAIRS = ((44, 92), (45, 93))
PERIODS = range(1, N // 2 + 1)
PATTERNS = ["".join(s) for s in product("01", repeat=2)]


def merge(ids, u, v):
    old, new = ids[v], ids[u]
    if old != new:
        ids[:] = [new if x == old else x for x in ids]


def necessary(data, period, pattern):
    # 最後の節点は鍵値0。この節点につながった位相は全字をそのまま写す。
    ids, unique = list(range(period + 1)), {}
    for i, plain, code in data:
        phase = i % period
        if plain == code:
            merge(ids, phase, period)
        merge(ids, phase, unique.setdefault((plain, code), phase))
    for bit, (i, j) in zip(pattern, PAIRS):
        if bit == "1":
            merge(ids, i % period, j % period)
    for bit, (i, j) in zip(pattern, PAIRS):
        if bit == "0" and ids[i % period] == ids[j % period]:
            return None
    maps = defaultdict(dict)
    for i, x, y in data:
        label = ids[i % period]
        if label == ids[period] and x != y:
            return None
        if maps[label].setdefault(y, x) != x:
            return None
    if any(len(set(row.values())) != len(row) for row in maps.values()):
        return None
    return ids, maps


def observed(ct, known):
    return tuple((i, x, ct[i]) for i, x in sorted(known.items()))


def reduced(rows, names, modulus):
    """同じ鍵での文字番号差が等しい式を2と13の体でそれぞれ掃き出す。"""
    forms = []
    for row in rows.values():
        a, b = next(iter(row.items()))
        for c, d in list(row.items())[1:]:
            forms.append(
                [(int(x == a) - int(x == b) - int(x == c) + int(x == d)) % modulus for x in names]
            )
    k = 0
    for j in range(len(names)):
        i = next((i for i in range(k, len(forms)) if forms[i][j]), None)
        if i is None:
            continue
        forms[i], forms[k] = forms[k], forms[i]
        inv = pow(forms[k][j], -1, modulus)
        forms[k] = [(x * inv) % modulus for x in forms[k]]
        for i, v in enumerate(forms):
            if i != k and v[j]:
                forms[i] = [(x - v[j] * y) % modulus for x, y in zip(v, forms[k])]
        k += 1
    return forms[:k]


def implied_constraints(model, rank, rows):
    for r in (13, 2):
        for eq in reduced(rows, list(rank), r):
            coeff = [x if x <= r // 2 else x - r for x in eq]
            used = [v for v, x in zip(rank.values(), coeff) if x]
            if r == 13 and len(used) == 2:
                # 2つの番号が法13で等しく、しかも異なるなら差はちょうど13。
                model.add_abs_equality(13, used[0] - used[1])
            else:
                scale = sum(map(abs, coeff)) * M // r
                model.add(
                    sum(v * x for v, x in zip(rank.values(), coeff))
                    == r * model.new_int_var(-scale, scale, "mult")
                )


def earlier(ct, period):
    state = necessary(observed(ct, TRAIN), period, "")
    if not state:
        return None
    ids, maps = state
    output = {}
    # 保留語の平文字は探索・同点処理に渡さない。
    for i in TEST:
        phase = ids[i % period]
        if phase == ids[period]:
            output[i + 1] = ct[i]
        elif ct[i] in maps[phase]:
            output[i + 1] = maps[phase][ct[i]]
    return {"predicted": output, "matches": sum(x == TEST[j - 1] for j, x in output.items())}


@lru_cache(None)
def decide(data, period, pattern):
    state = necessary(data, period, pattern)
    if state is None:
        return "collision", None
    ids, rows = state
    start = perf_counter()
    names = [x for x in AZ if any(x in r[1:] for r in data)]
    unequal = [(ids[i % period], ids[j % period]) for bit, (i, j) in zip(pattern, PAIRS) if bit == "0"]
    assignment = solve(
        rows, names, ids[-1], unequal, reduced(rows, names, 2), reduced(rows, names, 13), start + 0.70
    )
    if assignment is False:
        return "congruence", None
    if assignment is not None:
        letters = {v: x for x, v in assignment.items()}
        extra = iter(x for x in AZ if x not in names)
        alpha = "".join(letters[i] if i in letters else next(extra) for i in range(M))
        bound = {ids[-1]: 0}
        for label, row in rows.items():
            for c, x in row.items():
                delta = (assignment[c] - assignment[x]) % M
                assert bound.setdefault(label, delta) == delta
        for label in ids:
            if label not in bound:
                skip = {
                    bound[b if a == label else a]
                    for a, b in unequal
                    if label in (a, b) and (b if a == label else a) in bound
                }
                bound[label] = next(v for v in range(M) if v not in skip)
        assert all(bound[a] != bound[b] for a, b in unequal)
        return "feasible", (alpha, tuple(bound[k] for k in ids[:-1]))
    model = cp_model.CpModel()
    rank = {x: model.new_int_var(0, M - 1, x) for x in AZ if any(x in r[1:] for r in data)}
    model.add(next(iter(rank.values())) == 0)
    # 26と互いに素な係数を全番号と鍵に掛けても同じ暗号になる。
    # 非零の2文字目の番号は最大公約数による3軌道を各1代表にできる。
    model.add_linear_expression_in_domain(
        list(rank.values())[1], cp_model.Domain.from_values([1, 2, 13])
    )
    # 使われていない文字には残った番号をどの順でも割り当てられる。
    for j, a in enumerate(rank.values()):
        for b in list(rank.values())[:j]:
            model.add(a != b)
    key = {j: model.new_int_var(0, M - 1, f"k{j}") for j in sorted(set(ids))}
    implied_constraints(model, rank, rows)
    model.add(key[ids[-1]] == 0)
    for label, row in rows.items():
        for y, x in row.items():
            model.add(rank[y] + M * model.new_bool_var("carry") == rank[x] + key[label])
    for mask, (i, j) in zip(pattern, PAIRS, strict=True):
        if mask == "0":
            model.add(key[ids[i % period]] != key[ids[j % period]])
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.max_time_in_seconds = max(0.001, 1.0 - (perf_counter() - start))
    solver.parameters.random_seed = SEED
    solver.parameters.cp_model_presolve = False
    solver.parameters.linearization_level = 0
    status = solver.solve(model)
    if status == cp_model.INFEASIBLE:
        return "congruence", None
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return "pending", None
    order = [""] * M
    for x, var in rank.items():
        order[solver.value(var)] = x
    rest = iter(x for x in AZ if x not in rank)
    alpha = "".join(x or next(rest) for x in order)
    return "feasible", (alpha, tuple(solver.value(key[k]) for k in ids[:-1]))


def reuse(key):
    return "".join(str(int(key[i % len(key)] == key[j % len(key)])) for i, j in PAIRS)


def eval_case(ct, keep=False):
    data = observed(ct, PUBLIC)
    assert all(i not in TARGET for i, _, _ in data)
    earlier_rows = {p: earlier(ct, p) for p in PERIODS}
    result = {p: {mask: decide(data, p, mask)[0] for mask in PATTERNS} for p in PERIODS}
    out = {"early": earlier_rows, "status": result}
    if keep:
        cases = []
        for p in PERIODS:
            for mask in PATTERNS:
                if result[p][mask] != "feasible":
                    continue
                alpha, key = decide(data, p, mask)[1]
                assert reuse(key) == mask
                pt = "".join(alpha[(alpha.index(y) - key[i % p]) % M] for i, y in enumerate(ct))
                assert check_cribs(pt) == (len(PUBLIC),) * 2
                cases.append(
                    {
                        "period": p,
                        "pattern": mask,
                        "key": key,
                        "input": alpha,
                        "output": alpha,
                        "plaintext": pt,
                        "first_phase": 1,
                        "direction": "forward",
                        "operation": "add",
                    }
                )
        out["cases"] = cases
    return out


def main():
    real = eval_case(CT, True)
    print(
        "real",
        {s: [p for p in PERIODS if real["status"][p][s] == "feasible"] for s in PATTERNS},
        flush=True,
    )
    rng = random.Random(SEED)
    text = (HERE.parent / "sculpture_text_rk/streams/k123_pt_carved.alpha").read_text().strip()
    secret, controls = [], []
    for period in (8, 13, 16, 24, 48):
        start = rng.randrange(len(text) - N + 1)
        pt = "".join(PUBLIC.get(i, x) for i, x in enumerate(text[start : start + N]))
        order = "".join(rng.sample(AZ, M))
        key = rng.choices(range(M), k=period)
        cipher = "".join(order[(order.index(x) + key[i % period]) % M] for i, x in enumerate(pt))
        secret.append({"period": period, "pattern": reuse(key), "start": start + 1})
        for kind in ("positive", "hidden", "all"):
            chars = list(cipher)
            if kind != "positive":
                indices = [i for i in range(N) if kind == "all" or i not in PUBLIC]
                for j, k in zip(indices, rng.sample(indices, len(indices))):
                    chars[j] = cipher[k]
            row = eval_case("".join(chars))
            if kind == "positive":
                assert row["status"][period][reuse(key)] in ("feasible", "pending")
            elif kind == "hidden":
                assert row == controls[-1]["data"]
            controls.append({"kind": kind, "cipher": "".join(chars), "data": row})
    pending = sum(
        v == "pending"
        for record in [real] + [r["data"] for r in controls]
        for groups in record["status"].values()
        for v in groups.values()
    )
    print("pending", pending, "examples", len(real["cases"]), decide.cache_info())
    report = {"seed": SEED, "real": real, "controls": controls, "truth": secret, "pending": pending}
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
