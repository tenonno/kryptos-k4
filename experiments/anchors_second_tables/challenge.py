"""線形の消去で決まらなかった等号をまとめて崩せるか、基本表を番号から文字へ引いて調べる。"""

from ortools.sat.python import cp_model as cp

from experiments.anchors_shared_columns.algebra import AZ, BLOCKS, COL, PHASE, POS, ROW


def separate(st, pairs):
    p = st.p
    model = cp.CpModel()

    def variable(values):
        return model.new_int_var_from_domain(cp.Domain.from_values(values), "")

    b = [model.new_int_var(0, 12, "") for _ in range(9)]
    d = [variable(steps) for steps in st.dsets]
    for coeff in st.rows.values():
        terms = sum(z * u for z, u in zip(b + d, coeff[:-1], strict=True)) + coeff[-1]
        model.add_modulo_equality(0, terms, 13)
    tables = []
    for _ in range(st.num):
        table = [variable(st.colours[z % 2]) for z in range(26)]
        model.add_all_different(table)
        tables.append(table)
    text = [variable(st.colours[bit]) for bit in p.bits]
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
    conditions = []
    for i, j in sorted(pairs):
        test = model.new_bool_var("")
        model.add(text[96 - i] != text[96 - j]).only_enforce_if(test)
        conditions.append(test)
    model.add_bool_or(conditions)
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 3
    solver.parameters.random_seed = 22835
    status = solver.solve(model)
    if status == cp.INFEASIBLE:
        return False
    if status == cp.UNKNOWN:
        return None
    assert status in (cp.FEASIBLE, cp.OPTIMAL)

    def letters(seq):
        return "".join(AZ[solver.value(x)] for x in seq)

    return {
        "mask": st.mask,
        "pt": letters(text),
        "odd": p.odd,
        "alphabet": [letters(table) for table in tables],
        "b": letters([2 * z + q for z, q in zip(b, PHASE, strict=True)]),
        "d": letters([2 * z + 1 for z in d]),
    }
