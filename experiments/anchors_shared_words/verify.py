"""H200　指定文字の改名、独立の消去、2方式での全長再暗号化を検査。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

from experiments.anchors_shared_columns.check_linear import (
    column_exclusion,
    common_inputs,
    legal,
    projection,
    reason,
)
from experiments.anchors_shared_columns.verify import STATS, check
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .exclude import deny

HERE = Path(__file__).resolve().parent
MASKS = {f"{i:09b}" for i in range(256)}
SPECIAL = set(PUBLIC.values())
SPARE = sorted(set(AZ) - SPECIAL)


def translate(w):
    diff = []
    for z in w:
        if z in SPARE and z not in diff:
            diff.append(z)
    diff.extend(x for x in SPARE if x not in diff)
    form = w.translate(str.maketrans("".join(diff), "".join(SPARE)))
    return form, str.maketrans("".join(SPARE), "".join(diff))


def fixed(s):
    start, last = s.split("/")
    return PUBLIC | dict(enumerate(start, 34)) | dict(enumerate(last, 92))


def bounded(c, refs, mask, small):
    """別の消去順で160枝まで検査し、残る場合は直接の整数制約で照合。"""
    budget = 160

    def visit(names, pins):
        nonlocal budget
        if budget <= 0:
            return False
        opts = legal(c, names, small)
        _, free = projection(c, names, mask, opts, pins)
        if not free:
            return False
        j, domain = min(free, key=lambda v: (v[0] % 2, len(v[1]), v[0]))
        for z in domain:
            budget -= 1
            nxt = pins + [(j, z)]
            merged = reason(c, names, mask, small, nxt, hold=True)
            if merged and not visit(merged, nxt):
                return False
        return True

    return visit(refs, [])


def second_proof(c, known, mask, small):
    """加算表を平文字から順位へ引き、法26の整数等式に戻す。"""
    from ortools.sat.python import cp_model as cp

    model = cp.CpModel()

    def var(opts):
        return model.new_int_var_from_domain(cp.Domain.from_values(opts), "")

    q = [(i + 1 + AZ.index(y)) % 2 for i, y in enumerate(c)]
    labels = {x: q[i] for i, x in known.items()}
    assigned = [a for a in AZ if a not in labels]
    odd = 13 - sum(labels.values())
    if odd < 0 or odd > len(assigned):
        return
    labels.update({a: int(i < odd) for i, a in enumerate(assigned)})
    alphabet = [[i for i, z in enumerate(AZ) if labels[z] == v] for v in (0, 1)]
    tables = {}
    for h in set(mask):
        tables[h] = [var(list(range(labels[z], 26, 2))) for z in AZ]
        model.add_all_different(tables[h])
    b = [var(list(range((j + 1) % 2, 26, 2))) for j in range(9)]
    d = [var([1, 3, 23, 25] if small else list(range(1, 26, 2))) for _ in range(9)]
    for h in set(mask):
        j = mask.index(h)
        model.add(b[j] == (j + 1) % 2)
    pt = [var(alphabet[bit]) for bit in q]
    for i, y in enumerate(c):
        j = i % 9
        r = model.new_int_var(0, 25, "")
        model.add_element(pt[i], tables[mask[j]], r)
        model.add(r + b[j] + (i // 9) * d[j] == AZ.index(y) + 26 * model.new_int_var(0, 11, ""))
        if i in known:
            model.add(pt[i] == AZ.index(known[i]))
    pairs = {}
    for i in range(0, 96, 2):
        pair = c[i : i + 2]
        code = pairs.setdefault(pair, model.new_int_var(0, 675, ""))
        model.add(26 * pt[i] + pt[i + 1] == code)
    model.add_all_different(list(pairs.values()))
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 3
    assert solver.solve(model) == cp.INFEASIBLE, (
        known,
        mask,
        small,
        solver.response_stats(),
    )
    STATS["integer"] += 1


def common(s, t):
    return t if s is None else {k: v for k, v in s.items() if t.get(k) == v}


def audit(records, c, keys, small, detailed):
    forced = {}
    prefixes = {}
    for key, row in records.items():
        assert not row["pending"], (c, key, row["pending"])
        known = fixed(key)
        refs = common_inputs(c, known, [])
        prefix = key[:12] + "/"
        masks = MASKS if key == prefix else set(records[prefix]["ok"])
        assert masks.issuperset(row["ok"])
        if not masks:
            continue
        if column_exclusion(c, refs, small):
            assert not row["ok"]
            STATS["column"] += len(masks)
            continue
        if key == prefix:
            head = key[:10]
            if head not in prefixes:
                reduced = common_inputs(c, PUBLIC | dict(enumerate(head, 34)), [])
                prefixes[head] = {m for m in MASKS if reason(c, reduced, m, small, hold=True)}
            masks = prefixes[head]
            assert masks.issuperset(row["ok"])
            STATS["prefix"] += len(MASKS) - len(masks)
        for mask in sorted(masks):
            idx = row["ok"].get(mask)
            if idx is not None:
                m = keys["samples"][idx]
                text = check(c, m, keys, small, mask=mask)
                assert all(text[i] == x for i, x in known.items())
                if not detailed:
                    continue
            names = reason(c, refs, mask, small, hold=True)
            if idx is not None:
                assert names
                forced[idx] = {
                    str(i + 1): x for i, x in enumerate(names) if isinstance(x, str) and i not in PUBLIC
                }
            elif names and deny(c, names, mask, small):
                STATS["enumeration"] += 1
            elif names and not bounded(c, names, mask, small):
                second_proof(c, known, mask, small)
            else:
                STATS["linear"] += 1
    return forced


def scope(c, sub, keys, small, banks, detailed):
    records = sub["records"]
    assert set(records) == {translate(w)[0] for ls in banks.values() for w in ls}
    forced = audit(records, c, keys, small, detailed)
    for stage, words in banks.items():
        passed = defaultdict(set)
        bygroup = defaultdict(list)
        must = {}
        shared = {}
        for w in words:
            key, trans = translate(w)
            for mask, idx in records[key]["ok"].items():
                t = check(c, keys["samples"][idx], keys, small, mask=mask, rename=trans)
                assert all(t[i] == z for i, z in fixed(w).items())
                passed[mask].add(w)
                groups = ["any"]
                if mask == "000000000":
                    groups.append("single")
                if mask == "010101010":
                    groups.append("alternating")
                if mask == "000000111":
                    groups.append("cut6")
                if sum(a != b for a, b in pairwise(mask)) == 1:
                    groups.append("one_cut")
                for group in groups:
                    bygroup[group].append(w)
                    if detailed:
                        must[group] = common(
                            must.get(group),
                            {i: z.translate(trans) for i, z in forced[idx].items()},
                        )
                        shared[group] = common(
                            shared.get(group),
                            {str(i + 1): z for i, z in enumerate(t) if i not in PUBLIC},
                        )
        summary = sub["summary"][stage]
        assert {k: len(v) for k, v in passed.items()} == summary["masks"]
        assert not summary["pending"] and set(bygroup) == set(summary["groups"])
        for pair in ("HA", "IN"):
            assert (
                sorted(m for m, ws in passed.items() if pair in {x[10:12] for x in ws}) == summary[pair]
            )
        for group, lst in bygroup.items():
            stats = summary["groups"][group]
            base = {w[:12] for w in lst}
            assert len(lst) == stats["assignments"]
            assert sorted(set(lst)) == stats["words"] and len(base) == stats["unique"]
            assert sorted({w[10:12] for w in base}) == stats["pairs"]
            assert Counter(w[:5] for w in base) == stats["starts"]
            assert must.get(group) == stats["forced"]
            assert shared.get(group) == stats["common_samples"]


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    saved = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    assert (
        set(data["cases"])
        == set(saved["cases"])
        == {"real", "one", "two", "real_shuffle", "one_shuffle", "two_shuffle"}
    )
    assert data["cases"]["real"]["cipher"] == CT
    for name, case in data["cases"].items():
        c = case["cipher"]
        keys = saved["cases"][name]
        if name.endswith("_shuffle"):
            original = data["cases"][name[:-8]]["cipher"]
            assert Counter(c) == Counter(original)
            assert all(c[i] == z or i + 1 in data["shuffle_positions"] for i, z in enumerate(original))
        for scope_name in ("small", "all"):
            print(name, scope_name, dict(STATS), flush=True)
            scope(
                c,
                case[scope_name],
                keys,
                scope_name == "small",
                data["words"][scope_name],
                name == "real",
            )
            if name in saved["truth"]:
                true = saved["truth"][name]
                check(c, true, keys, True)
                row = case[scope_name]["records"][translate(true["word"])[0]]
                assert true["mask"] in row["ok"]
    other = json.loads((HERE.parent / "anchors_two_orders" / "results.json").read_text(encoding="utf8"))
    for kind, stages in data["simple_orders"].items():
        for stage, matches in stages.items():
            assert not matches
            for w in data["words"]["all"][stage]:
                for model in other["cases"]["real"][kind]["samples"]:
                    names = {x: x for x in SPECIAL}
                    for i, z in fixed(w).items():
                        if names.setdefault(model["pt"][i], z) != z:
                            break
                    else:
                        assert len(set(names.values())) != len(names)
    print(dict(STATS))


if __name__ == "__main__":
    main()
