"""H200　乱択で構成できない設定を平文字と順位の制約充足で直接判定。"""

from ortools.sat.python import cp_model as cp

from experiments.anchors_shared_columns.algebra import AZ, BLOCKS, COL, PHASE, POS, ROW


def complete(st):
    p = st.p
    model = cp.CpModel()

    def var(values):
        return model.new_int_var_from_domain(cp.Domain.from_values(values), "")

    b = [model.new_int_var(0, 12, "") for _ in range(9)]
    d = [var(steps) for steps in st.dsets]
    for i, coeff in st.rows.items():
        terms = sum(z * u for z, u in zip(b + d, coeff[:-1], strict=True)) + coeff[-1]
        model.add_modulo_equality(0, terms, 13)
    tables = []
    for _ in range(st.num):
        table = [var(st.colours[z % 2]) for z in range(26)]
        model.add_all_different(table)
        tables.append(table)
    text = [var(st.colours[bit]) for bit in p.bits]
    for i in POS:
        j = COL[i]
        v = model.new_int_var(0, 12, "")
        model.add_modulo_equality(v, 13 * 11 + p.constants[i] - b[j] - ROW[i] * d[j], 13)
        model.add_element(v, tables[st.g[i]][p.bits[i] :: 2], text[i])
        if i != st.roots[i]:
            model.add(text[i] == text[st.roots[i]])
        if i in p.signature:
            model.add(text[i] == p.signature[i])
    used = {}
    for i in BLOCKS:
        used.setdefault(p.c[i : i + 2], 26 * text[i] + text[i + 1])
    model.add_all_different(list(used.values()))
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 3
    solver.parameters.random_seed = 20035
    status = solver.solve(model)
    if status == cp.INFEASIBLE:
        return "infeasible", None
    if status == cp.UNKNOWN:
        return "pending", None
    assert status in (cp.FEASIBLE, cp.OPTIMAL)

    def letters(l):
        return "".join(AZ[solver.value(x)] for x in l)

    return "cp", {
        "mask": st.mask,
        "pt": letters(text),
        "odd": p.odd,
        "alphabet": [letters(table) for table in tables],
        "b": letters([2 * z + q for z, q in zip(b, PHASE, strict=True)]),
        "d": letters([2 * z + 1 for z in d]),
    }
