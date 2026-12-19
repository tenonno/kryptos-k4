"""H278　銅板の規則と H277 に同時に適合する平文の存在判定。"""

from itertools import combinations

from ortools.sat.python import cp_model

from experiments.panel39_rotation.panel import AZ, CT, PUBLIC, SEED, N, complete, unroll
from experiments.parity_neighbor.model import Model


def common(mode, kind):
    # H277の群内の平文字順位を未知量とする。両モデルに同じ平文字を割り当てる。
    prev = Model(CT, "R.norm." + kind)
    state = prev.state
    constraints = []
    cells = unroll(CT, mode)
    for i, j in combinations(range(N), 2):
        if i in PUBLIC and j in PUBLIC:
            constraints.append(("public", i, j, PUBLIC[i] == PUBLIC[j]))
        if cells[i][0] == cells[j][0]:
            constraints.append(("panel", i, j, cells[i][1] == cells[j][1]))
        if kind == "table" and state[i][:2] == state[j][:2]:
            constraints.append(("table", i, j, state[i][2] == state[j][2]))

    def decide(conditions):
        m = cp_model.CpModel()
        v = [m.new_int_var(0, 12, "") for _ in range(N)]
        if kind == "shift":
            # h が等しいとき (z-r) mod 13 が共通。全順位を同時にずらせる。
            k = [m.new_int_var(0, 12, "") for _ in range(27)]
            m.add(v[0] == 0)
            for name, (h, _, z) in zip(v, state, strict=True):
                m.add_allowed_assignments([name, k[h]], [(x, (z - x) % 13) for x in range(13)])
        for _, i, j, eq in conditions:
            if state[i][1] != state[j][1]:
                if eq:
                    return None
            elif eq:
                m.add(v[i] == v[j])
            else:
                m.add(v[i] != v[j])
        solver = cp_model.CpSolver()
        solver.parameters.num_search_workers = 1
        solver.parameters.random_seed = SEED
        status = solver.solve(m)
        if status == cp_model.INFEASIBLE:
            return None
        if status not in (cp_model.FEASIBLE, cp_model.OPTIMAL):
            raise RuntimeError(solver.status_name(status))
        return [(state[i][1], solver.value(x)) for i, x in enumerate(v)]

    values = decide(constraints)
    if values is None:
        # 矛盾する少数の制約に縮めて、別計算からも追えるようにする。
        constraints = [c for c in constraints if c[3] or state[c[1]][1] == state[c[2]][1]]
        span = len(constraints) // 2
        while span:
            j = 0
            while j < len(constraints):
                trial = constraints[:j] + constraints[j + span :]
                if decide(trial) is None:
                    constraints = trial
                else:
                    j += span
            span //= 2
        return {
            "compatible": False,
            "conflict": [[kind_, i + 1, j + 1, same] for kind_, i, j, same in constraints],
        }, None
    letter = {values[i]: x for i, x in PUBLIC.items()}
    extra = iter(x for x in AZ if x not in set(PUBLIC.values()))
    for cell in values:
        if cell not in letter:
            letter[cell] = next(extra)
    pt = "".join(letter[p] for p in values)
    allp = dict(enumerate(pt))
    panel = complete(CT, mode, allp)
    neighbor = prev.solve(allp, True).key
    assert panel["pt"] == neighbor["pt"] == pt
    return {"compatible": True}, {"panel": panel, "neighbor": neighbor}
