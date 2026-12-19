"""H240　共通表の追加判定。番号の偶奇を仮定せず、観測位置に二色を割り当てる。"""

from itertools import combinations

from ortools.sat.python import cp_model

from .keys import AZ, SEED, M, packet


def solve(st):
    model = cp_model.CpModel()
    nums = {a: model.new_int_var(0, M - 1, a) for a in AZ}
    model.add_all_different(list(nums.values()))
    model.add(nums[AZ[0]] == 0)
    model.add_linear_expression_in_domain(nums[AZ[1]], cp_model.Domain.from_values([1, 2, 13]))
    shifts = [model.new_int_var(0, M - 1, f"k{j}") for j in range(len(st.rows))]
    ranks = {
        t: nums[st.fixed[t]] if t in st.fixed else model.new_int_var(0, M - 1, f"r{t}") for t in st.tags
    }
    parity = [model.new_bool_var(f"p{j}") for j in range(M)]
    model.add(sum(parity) == 13)
    for t, r in ranks.items():
        model.add_element(r, parity, st.tags[t])
    for j, row in enumerate(st.rows):
        for t, y in row.items():
            model.add(ranks[t] + shifts[j] == nums[y] + M * model.new_bool_var("up"))
    # すでに群が違う平文字や異なる公開文字なら対も異なる。
    for (s, a, b), (u, d, e) in combinations(st.pairs, 2):
        if s != u or st.tags[a] != st.tags[d] or st.tags[b] != st.tags[e]:
            continue
        if a != d and a in st.fixed and d in st.fixed:
            continue
        if b != e and b in st.fixed and e in st.fixed:
            continue
        model.add(M * (ranks[a] - ranks[d]) != ranks[e] - ranks[b])
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = SEED
    solver.parameters.max_time_in_seconds = 10
    solver.parameters.linearization_level = 0
    status = solver.solve(model)
    if status == cp_model.INFEASIBLE:
        return "sat_no", None
    if status == cp_model.UNKNOWN:
        return "limit", None
    assert status in (cp_model.FEASIBLE, cp_model.OPTIMAL)
    x = "".join(sorted(AZ, key=lambda a: solver.value(nums[a])))
    k = [solver.value(shifts[j]) for j in st.key]
    w = packet(st.source.c, x, x, k)
    assert w
    return "sat_yes", w
