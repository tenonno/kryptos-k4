"""初回計算の保留位置の非一意性と、未判定部分の補足検査。"""

from ortools.sat.python import cp_model

from .run import AZ, FIRST, HELD, HERE, PUBLIC, SEED, construct, json


def holdout(ct, p, parity, direct):
    first_free = [x for x in AZ if x not in FIRST.values()]
    out = {}
    for i in HELD:
        if str(i + 1) in direct:
            continue
        answers = []
        for x in first_free[:1] + sorted(set(FIRST.values())):
            status, case = construct(ct, FIRST | {i: x}, p, parity)
            if status != "yes":
                continue
            answers.append(case)
            if x in first_free or len(answers) >= 2:
                break
        out[i + 1] = answers
    return out


def generic(ct, p, parity, fixed):
    """X, Y の番号と独立に、復号した番号ごとの群を未知にする。"""
    model = cp_model.CpModel()
    x = {ch: model.new_int_var(0, 25, f"x{ch}") for ch in AZ}
    y = {ch: model.new_int_var(0, 25, f"y{ch}") for ch in AZ}
    key = [model.new_int_var(0, 25, f"k{i}") for i in range(p)]
    model.add_all_different(list(x.values()))
    model.add_all_different(list(y.values()))
    # 両表の番号の原点を独立に変更し、鍵にも同じ変更の差を加える。
    model.add(key[0] == 0)
    model.add(y[ct[0]] == 0)
    if parity:
        tags = [model.new_bool_var(f"tag{r}") for r in range(26)]
        model.add(sum(tags) == 13)
    decoded = {}
    for i, c in enumerate(ct):
        cell = (i % p, c)
        if cell not in decoded:
            z = model.new_int_var(0, 25, f"r{i}")
            decoded[cell] = z
            model.add(z + key[i % p] == y[c] + 26 * model.new_bool_var(f"carry{i}"))
        if i in fixed:
            model.add(decoded[cell] == x[fixed[i]])
        if parity:
            model.add_element(decoded[cell], tags, (i + 1 + AZ.index(c)) % 2)
    solver = cp_model.CpSolver()
    solver.parameters.num_search_workers = 1
    solver.parameters.random_seed = SEED
    solver.parameters.max_time_in_seconds = 30
    status = solver.solve(model)
    result = {
        "status": solver.status_name(status),
        "fixed": {i + 1: x for i, x in fixed.items() if i not in PUBLIC},
    }
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        a, b = ["".join(sorted(AZ, key=lambda c: solver.value(t[c]))) for t in (x, y)]
        pt = "".join(a[solver.value(decoded[i % p, c])] for i, c in enumerate(ct))
        result["case"] = {
            "plain_table": a,
            "cipher_table": b,
            "key": [solver.value(v) for v in key],
            "plaintext": pt,
            "direction": "forward",
            "first_phase": 1,
        }
    return result


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    out = {}
    for name, sample in data.items():
        out[name] = {}
        ct = sample["cipher"]
        for label, r in sample["modes"].items():
            p, tag = label.split("_")
            p, parity = int(p), tag == "parity"
            training = holdout(ct, p, parity, r["direct"]) if r["training"] == "yes" else {}
            pending = [{int(j) - 1: ch} for j, chars in r.get("pending", {}).items() for ch in chars]
            pending += [dict(zip((44, 45, 92, 93), w * 2)) for w in r.get("same_pending", [])]
            extra = [generic(ct, p, parity, PUBLIC | fixed) for fixed in pending]
            out[name][label] = {"holdout": training, "followup": extra}
            if extra:
                print(name, label, extra, flush=True)
        print(name, sum(len(row["holdout"]) for row in out[name].values()), flush=True)
    (HERE / "supplement.json").write_text(json.dumps(out) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
