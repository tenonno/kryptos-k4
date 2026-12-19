"""平文二本の不一致数を制限し、二種類の完全な鍵を構成する。"""

from collections import defaultdict
from itertools import combinations
from random import Random

from ortools.sat.python import cp_model

from experiments.position36_parity.run import encode_words, fill_rows, prepare, setup
from experiments.position45_equalities.run import state_for
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import STD_ALPHABET as AZ

N, D = 97, len(AZ)


def build(ct, mode, given):
    info = setup(ct, "p16+first")
    row = state_for(ct, info, mode, given)
    latin = prepare(info, given)
    if not row or isinstance(latin, str):
        return None
    model = cp_model.CpModel()
    code = [AZ.index(x) for x in ct]

    def flag():
        return model.new_bool_var("")

    def symbol():
        return model.new_int_var(0, D - 1, "")

    def make_plain(fixed):
        tags = [flag() for _ in AZ]
        model.add(sum(tags) == D // 2)
        for i, x in fixed.items():
            model.add(tags[AZ.index(x)] == info[-1][i])
        alpha = [symbol() for _ in ct]
        for i, x in enumerate(alpha):
            if i in fixed:
                model.add(x == AZ.index(fixed[i]))
            else:
                model.add_element(x, tags, info[-1][i])
        pairs = {}
        for i in range(0, N - 1, 2):
            w = ct[i : i + 2]
            if w not in pairs:
                pairs[w] = model.new_int_var(0, D * D - 1, "")
            model.add(alpha[i] * D + alpha[i + 1] == pairs[w])
        model.add_all_different(list(pairs.values()))
        return alpha, tags

    a, tag9 = make_plain(row[0])
    b, tag16 = make_plain(latin[-1])
    steps = []
    for j, options in enumerate(row[-1]):
        d = model.new_int_var_from_domain(cp_model.Domain.from_values(options), "")
        steps.append(d)
        for i, k in combinations(range(j, N, 9), 2):
            ties = [int((code[k] - code[i] - s * ((k - i) // 9)) % D == 0) for s in options]
            if all(ties):
                model.add(a[i] == a[k])
            elif not any(ties):
                model.add(a[i] != a[k])
            else:
                eq = flag()
                model.add_allowed_assignments([d, eq], list(zip(options, ties)))
                model.add(a[i] == a[k]).only_enforce_if(eq)
                model.add(a[i] != a[k]).only_enforce_if(eq.Not())

    # 既に同一だと分かる位相をまとめる。残る各組の行の一致は自由に選ぶ。
    units = defaultdict(dict)
    for i, k in enumerate(latin[1]):
        first = units[k].setdefault(ct[i], i)
        if first != i:
            model.add(b[first] == b[i])
    ids = [model.new_int_var(0, k, "") for k in range(len(units))]
    for group in units.values():
        model.add_all_different([b[i] for i in group.values()])
    for u, v in combinations(units, 2):
        same = flag()
        model.add(ids[u] == ids[v]).only_enforce_if(same)
        model.add(ids[u] != ids[v]).only_enforce_if(same.Not())
        for c, i in units[u].items():
            for z, k in units[v].items():
                if c == z:
                    model.add(b[i] == b[k]).only_enforce_if(same)
                    model.add(b[i] != b[k]).only_enforce_if(same.Not())
                elif info[-1][i] == info[-1][k]:
                    model.add(b[i] != b[k]).only_enforce_if(same)
    changes = []
    for i in range(N):
        if i not in given:
            diff = flag()
            model.add(a[i] == b[i]).only_enforce_if(diff.Not())
            model.add(a[i] != b[i]).only_enforce_if(diff)
            changes.append(diff)
    return model, changes, info, latin[0], (a, b, tag9, tag16, steps, ids)


def reconstruct(info, phases, vals, seed):
    ct = info[0]
    a, b, q9, q16, steps, ids = vals
    pt = "".join(AZ[x] for x in a)
    rows = [{} for _ in range(9)]
    for i, x in enumerate(pt):
        rows[i % 9][x] = (AZ.index(ct[i]) - steps[i % 9] * (i // 9)) % D
    for j, row in enumerate(rows):
        for h, x in enumerate(AZ):
            if x not in row:
                row[x] = next(y for y in range(D) if y not in row.values() and (j + 1 + y) % 2 == q9[h])
    nine = {
        "plaintext": pt,
        "steps": steps,
        "tables": ["".join(AZ[r[x]] for x in AZ) for r in rows],
        "columns": AZ,
        "output": AZ,
        "direction": "forward",
        "first_column": 1,
        "first_row_shift": 0,
        "digraph_start": 1,
        "zero_group": "".join(x for j, x in enumerate(AZ) if q9[j]),
        "encrypt_in_lexical_order": encode_words(info[3], pt),
    }
    pt2 = "".join(AZ[x] for x in b)
    order = sorted(set(ids))
    key = [order.index(ids[h]) for h in phases]
    presets = [{} for _ in order]
    needed = [{} for _ in order]
    for i, y in enumerate(ct):
        presets[key[i % 16]][y] = pt2[i]
        needed[key[i % 16]][y] = info[-1][i]
    rng = Random(seed)
    for _ in range(64):
        rows = fill_rows(presets, needed, dict(zip(AZ, q16)), True, rng)
        if rows is not None:
            sixteen = {
                "plaintext": pt2,
                "key": [h + 1 for h in key],
                "first": 1,
                "direction": "forward",
                "alphabet": AZ,
                "rows": ["".join(sorted(AZ, key=r.get)) for r in rows],
                "odd": "".join(x for j, x in enumerate(AZ) if q16[j]),
                "words": encode_words(info[3], pt2),
            }
            return {"nine": nine, "latin": sixteen}
    return None


def solve(ct, mode, impose, seed, word="IN"):
    given = PUBLIC.copy()
    if impose:
        given.update(dict(zip([44, 45, 92, 93], word * 2)))
    built = build(ct, mode, given)
    if built is None:
        return {"status": "contradiction"}, None
    model, changes, info, phases, variables = built
    logs = []
    lower = 0
    for d in range(7):
        gate = model.new_bool_var("")
        model.add(sum(changes) <= d).only_enforce_if(gate)
        model.clear_assumptions()
        model.add_assumption(gate)
        for trial in range(4):
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            solver.parameters.max_time_in_seconds = 5.0
            solver.parameters.random_seed = seed + trial
            ans = solver.solve(model)
            logs.append([d, solver.status_name(ans)])
            if ans == cp_model.INFEASIBLE:
                lower = d + 1
                model.add(gate == 0)
                break
            if ans not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                continue
            vals = [[solver.value(x) for x in part] for part in variables]
            proofs = reconstruct(info, phases, vals, seed + trial)
            if proofs:
                diff = [j + 1 for j, (x, y) in enumerate(zip(*vals[:2])) if x != y]
                assert lower <= len(diff) <= d
                return {
                    "lower": lower,
                    "upper": len(diff),
                    "diff": diff,
                    "logs": logs,
                    "status": "exact" if lower == len(diff) else "bounds",
                }, proofs
    return {"status": "bounds", "lower": lower, "logs": logs}, None
