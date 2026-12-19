"""H228　元の向きで全長を照合し、別の順序の消去で除外と強制を検査する。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations, pairwise
from pathlib import Path

from ortools.sat.python import cp_model as cp

from experiments.anchors_shared_columns.check_linear import (
    column_exclusion,
    common_inputs,
    legal,
    projection,
    reason,
)
from experiments.anchors_shared_words.verify import bounded, deny, translate
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FIRST, SECOND = [dict(enumerate(v, k)) for k, v in sorted(CRIBS.items())]
MASKS = [f"{i:09b}" for i in range(256)]
SINGLE = MASKS[0]
POS = range(97)
TALLY = Counter()


def prove(c, known, mask, small, challenge=()):
    """平文字から順位へ引く法26の直接の式で、いずれかの等号を壊す鍵がないことを照合。"""
    model = cp.CpModel()
    colours = [(i + 1 + AZ.index(y)) % 2 for i, y in enumerate(c)]
    tags = {x: colours[i] for i, x in known.items()}
    if any(tags[x] != colours[i] for i, x in known.items()):
        return
    if max(Counter(tags.values()).values()) > 13:
        return
    free = iter([b for b in (0, 1) for _ in range(13 - list(tags.values()).count(b))])
    tags.update({x: next(free) for x in AZ if x not in tags})

    def var(opts):
        return model.new_int_var_from_domain(cp.Domain.from_values(list(opts)), "")

    pool = [[AZ.index(x) for x in AZ if tags[x] == q] for q in (0, 1)]
    b = [var(range((j + 1) % 2, 26, 2)) for j in range(9)]
    d = [var([1, 3, 23, 25] if small else range(1, 26, 2)) for _ in range(9)]
    ranks = {}
    for k in set(mask):
        j = mask.index(k)
        model.add(b[j] == (j + 1) % 2)
        ranks[k] = [var(range(tags[x], 26, 2)) for x in AZ]
        model.add_all_different(ranks[k])
    text = [var(pool[v]) for v in colours]
    for i, y in enumerate(c):
        j = i % 9
        rank = model.new_int_var(0, 25, "")
        model.add_element(text[i], ranks[mask[j]], rank)
        model.add(rank + b[j] + (i // 9) * d[j] == AZ.index(y) + 26 * model.new_int_var(0, 11, ""))
        if i in known:
            model.add(text[i] == AZ.index(known[i]))
    code = {}
    for i in range(1, 97, 2):
        key = c[i : i + 2]
        z = code.setdefault(key, model.new_int_var(0, 675, ""))
        model.add(z == text[i] * 26 + text[i + 1])
    model.add_all_different(list(code.values()))
    if challenge:
        differs = []
        for i, j in sorted(challenge):
            u = model.new_bool_var("")
            model.add(text[i] != text[j]).only_enforce_if(u)
            differs.append(u)
        model.add_bool_or(differs)
    solver = cp.CpSolver()
    solver.parameters.num_workers = 1
    solver.parameters.max_time_in_seconds = 3
    status = solver.solve(model)
    assert status == cp.INFEASIBLE, (mask, known, small, solver.status_name(status), len(challenge))


def encrypt(c, keys, m, known, small, mask, rename=None):
    rename = rename or {}
    assert m["mask"] == mask
    t = m["pt"].translate(rename)
    assert len(t) == 97 and all(t[i] == x for i, x in known.items())
    if known != FIRST:
        assert check_cribs(t) == (24, 24)
    alphabets = [s.translate(rename) for s in m["alphabet"]]
    odd = set(m["odd"].translate(rename))
    assert len(odd) == 13 and len(alphabets) == len(set(mask))
    for table in alphabets:
        assert sorted(table) == list(AZ) and set(table[1::2]) == odd
    offset = list(map(AZ.index, m["b"]))
    delta = list(map(AZ.index, m["d"]))
    assert len(offset) == len(delta) == 9 and all(z % 2 == (j + 1) % 2 for j, z in enumerate(offset))
    assert set(delta) <= ({1, 3, 23, 25} if small else set(range(1, 26, 2)))
    out = []
    for i, x in enumerate(t):
        j = i % 9
        out.append(AZ[(alphabets[int(mask[j])].index(x) + offset[j] + (i // 9) * delta[j]) % 26])
    assert "".join(out) == c
    plain = list(dict.fromkeys(t[i : i + 2] for i in range(1, 97, 2)))
    dest = keys["pairs"]
    enc = dict(zip(plain, [dest[i : i + 2] for i in range(0, len(dest), 2)], strict=True))
    assert len(set(enc.values())) == len(enc)
    head = {t[0]: keys["first"]}
    assert head[t[0]] + "".join(enc[t[i : i + 2]] for i in range(1, 97, 2)) == c
    TALLY["renamed" if rename else "base"] += 1
    return t


def equalities(seq, known):
    by = defaultdict(list)
    for i, z in enumerate(seq):
        by[z].append(i)
    return {
        (i, j)
        for group in by.values()
        for i, j in combinations(group, 2)
        if not (i in known and j in known)
    }


def groups(masks):
    out = defaultdict(list)
    for mask in masks:
        changes = [i for i, (a, b) in enumerate(pairwise(mask), 1) if a != b]
        out["all" if changes else "single"].append(mask)
        if len(changes) == 1:
            out["cut"].append(mask)
            out[f"cut{changes[0]}"].append(mask)
        if len(changes) == 8:
            out["alternating"].append(mask)
    return out


def by_branch(c, known, mask, small, needed):
    # 残る自由変数を順に代入し、必要な順位が全ての枝で一致するか確かめる。
    reverse = c[::-1]
    back = "".join(mask[i % 9] for i in range(96, 87, -1))
    refs = common_inputs(reverse, {96 - i: x for i, x in known.items()}, [])

    def covers(names, pins):
        if not names or all(names[96 - i] == names[96 - j] for i, j in needed):
            return True
        opts = legal(reverse, names, small)
        _, free = projection(reverse, names, back, opts, pins)
        if not free:
            return deny(reverse, names, back, small)
        j, choices = min(free, key=lambda item: len(item[1]))
        for v in choices:
            layer = [*pins, (j, v)]
            if not covers(reason(reverse, names, back, small, layer, hold=True), layer):
                return False
        return True

    return covers(reason(reverse, refs, back, small, hold=True), [])


def required(c, record, keys, small, known, eqs, used):
    grouping = groups(record["ok"])
    if known != FIRST and known != PUBLIC:
        grouping = {k: v for k, v in grouping.items() if k == "all"}
    assert set(grouping) == set(record["groups"])
    for name, masks in grouping.items():
        result = record["groups"][name]
        lower = {(a - 1, b - 1) for a, b in result["same"]}
        upper = None
        for mask in masks:
            extra = lower - eqs[mask]
            if extra:
                if not by_branch(c, known, mask, small, extra):
                    prove(c, known, mask, small, extra)
                TALLY["extra_equalities"] += len(extra)
            t = keys["samples"][record["ok"][mask]]["pt"]
            observed = equalities(t, known)
            upper = observed if upper is None else upper & observed
        for index in result["extra"]:
            used.add(index)
            m = keys["samples"][index]
            assert m["mask"] in masks
            t = encrypt(c, keys, m, known, small, m["mask"])
            upper &= equalities(t, known)
        assert lower <= upper
        assert upper - lower == {(a - 1, b - 1) for a, b in result["open"]}
        TALLY["open"] += len(upper - lower)
        fixed = {}
        for i, j in lower:
            if i in known:
                fixed[str(j + 1)] = known[i]
            if j in known:
                fixed[str(i + 1)] = known[j]
        assert fixed == result["fixed"]
        if known == FIRST:
            held = {k: x for k, x in fixed.items() if int(k) - 1 in SECOND}
            assert (
                held == result["held"]
                and sum(x == SECOND[int(k) - 1] for k, x in held.items()) == result["hits"]
            )


def verify(c, scope, keys, small, words, used):
    records = scope["records"]
    assert set(records) == {"front", "main"} | set(words.values())
    for label, row in records.items():
        assert not row["pending"], (label, row["pending"])
        ok = row["ok"]
        assert set(ok) <= set(MASKS)
        assert row["single"] == (SINGLE in ok)
        assert row["split"] == len(ok) - int(SINGLE in ok)
        assert row["alternating"] == ("010101010" in ok)
        assert row["cuts"] == sorted(
            mask.index("1") for mask in ok if mask != SINGLE and "10" not in mask
        )
        base = label in ("front", "main")
        known = (
            FIRST
            if label == "front"
            else PUBLIC
            if label == "main"
            else PUBLIC | dict(enumerate(label, 34))
        )
        rev = c[::-1]
        refs = common_inputs(rev, {96 - i: x for i, x in known.items()}, [])
        masks = MASKS if base else list(records["main"]["ok"])
        assert set(ok) <= set(masks)
        TALLY["subset"] += len(MASKS) - len(masks)
        if column_exclusion(rev, refs, small):
            assert not ok
            TALLY["column"] += len(masks)
            continue
        eqs = {}
        for mask in masks:
            # 逆向きでの列番号には元の97字目から順に列名を入れる。
            back = "".join(mask[i % 9] for i in range(96, 87, -1))
            if mask in ok:
                index = ok[mask]
                used.add(index)
                encrypt(c, keys, keys["samples"][index], known, small, mask)
                TALLY["admitted"] += 1
            names = reason(rev, refs, back, small, hold=True)
            if mask in ok:
                assert names
                eqs[mask] = equalities(names[::-1], known)
            elif not names:
                TALLY["linear"] += 1
            elif deny(rev, names, back, small):
                TALLY["finite"] += 1
            elif bounded(rev, names, back, small):
                TALLY["branches"] += 1
            else:
                prove(c, known, mask, small)
                TALLY["integer"] += 1
        required(c, row, keys, small, known, eqs, used)
    outside = {}
    for word, key in words.items():
        canonical, rename = translate(word)
        assert key == canonical
        given = PUBLIC | dict(enumerate(word, 34))
        for mask, idx in records[key]["ok"].items():
            encrypt(c, keys, keys["samples"][idx], given, small, mask, rename)
        if records[key]["split"]:
            details = records[key]["groups"]["all"]
            outside[word] = {i: x.translate(rename) for i, x in details["fixed"].items()}
            for idx in details["extra"]:
                witness = keys["samples"][idx]
                encrypt(c, keys, witness, given, small, witness["mask"], rename)
    assert outside == scope["outside"]
    if outside:
        common = next(iter(outside.values()))
        for possible in outside.values():
            common = {i: x for i, x in common.items() if possible.get(i) == x}
        assert common == scope["common"]
    else:
        assert scope["common"] is None


def main():
    result = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    keys = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    assert result["cases"]["actual"]["cipher"] == CT
    actual = json.loads(
        (HERE.parent / "anchors_long_readings" / "results.json").read_text(encoding="utf8")
    )["trials"][0]
    assert actual["cipher"] == CT
    assert set(result["words"]) == {
        s for r in actual["scores"].values() for k in ("leaders", "old_best") for s in r[k]
    }
    assert len(result["words"]) == 19
    for name, obj in result["cases"].items():
        c = obj["cipher"]
        bank = keys["cases"][name]
        used = set()
        if name.endswith("_shuffle"):
            base = result["cases"][name[:-8]]["cipher"]
            assert Counter(base) == Counter(c)
            starts = (14, 34, 18, 62, 46, 78, 56, 84)
            protect = set(PUBLIC) | set(range(34, 46)) | {i for a in starts for i in (a - 1, a)}
            assert all(c[i] == base[i] for i in protect)
            assert all((AZ.index(c[i]) - AZ.index(base[i])) % 2 == 0 for i in POS)
        for scope in ("small", "all"):
            print(name, scope, dict(TALLY), flush=True)
            verify(c, obj[scope], bank, scope == "small", result["words"], used)
        assert used == set(range(len(bank["samples"])))
        if name in keys["secret"]:
            secret = keys["secret"][name]
            mask = secret["mask"]
            t = encrypt(c, bank, secret, PUBLIC, True, mask)
            assert len({t[i : i + 2] for i in range(1, 97, 2)}) == 44
            label = translate(t[34:46])[0]
            for scope in ("small", "all"):
                rows = obj[scope]["records"]
                outside = obj[scope]["outside"][t[34:46]]
                assert all(t[int(i) - 1] == x for i, x in outside.items())
                for key in ("front", "main", label):
                    assert mask in rows[key]["ok"]
                for k in ("front", "main"):
                    for group in groups([mask]):
                        assert all(t[a - 1] == t[b - 1] for a, b in rows[k]["groups"][group]["same"])
    assert sum(
        TALLY[k] for k in ("subset", "column", "admitted", "linear", "finite", "branches", "integer")
    ) == len(result["cases"]) * 2 * 256 * (2 + len(set(result["words"].values())))
    print(dict(TALLY))
    (HERE / "verification.json").write_text(
        json.dumps(TALLY, indent=1, sort_keys=True) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
