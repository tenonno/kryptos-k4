"""独立の加算表・二字組表・除外判定による検査。"""

import csv
import json
from collections import Counter
from itertools import product
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .check_linear import column_exclusion, common_inputs, reason

HERE = Path(__file__).resolve().parent
SINGLE = "000000000"
ALT = "010101010"
CUT = "000000111"
SET = {f"{i:09b}" for i in range(256)}
FIRST, SECOND = [{s + i: x for i, x in enumerate(word)} for s, word in sorted(CRIBS.items())]
SPARE = "".join(x for x in AZ if x not in PUBLIC.values())
POS = range(len(CT))
TARGET = (44, 45, 92, 93)
STATS = Counter()


def check(c, m, blocks, small, mask=None, min_count=None, rename=None):
    """平文字→基本出力の9表を展開し、独立に暗号化する。"""
    trans = rename or {}
    t = m["pt"].translate(trans)
    assert check_cribs(t) == (len(PUBLIC), len(PUBLIC))
    odd = set(m["odd"].translate(trans))
    assert len(odd) == 13
    starts = [AZ.index(x) for x in m["b"]]
    steps = [AZ.index(x) for x in m["d"]]
    assert len(starts) == len(steps) == len(m["mask"]) == 9
    assert mask is None or mask == m["mask"]
    assert all(d % 2 and (not small or min(d, 26 - d) <= 3) for d in steps)
    orders = [a.translate(trans) for a in m["alphabet"]]
    assert all("".join(sorted(a)) == AZ for a in orders)
    assert len(orders) == len(set(m["mask"]))
    normalized = {a[a.index(AZ[0]) :] + a[: a.index(AZ[0])] for a in orders}
    if min_count:
        assert len(normalized) == min_count
    base = []
    for j, h in enumerate(m["mask"]):
        row = {x: (r + starts[j]) % 26 for r, x in enumerate(orders[int(h)])}
        assert all((x in odd) == ((v + j + 1) % 2) for x, v in row.items())
        base.append(row)
    output = "".join(AZ[(base[i % 9][x] + (i // 9) * steps[i % 9]) % 26] for i, x in enumerate(t))
    assert output == c
    span = range(0, len(CT) - 1, 2)
    keys = list(dict.fromkeys(t[i : i + 2] for i in span))
    data = blocks["pairs"]
    code = dict(zip(keys, [data[i : i + 2] for i in range(0, len(data), 2)], strict=True))
    assert len(set(code.values())) == len(code)
    last = {t[-1]: blocks["last"]}
    assert "".join(code[t[i : i + 2]] for i in span) + last[t[-1]] == c
    STATS["renamed" if rename else "original"] += 1
    return t


def class_of(word):
    used = list(dict.fromkeys(x for x in word if x in SPARE))
    mapping = dict(zip(used, SPARE[: len(used)], strict=True))
    key = "".join(mapping.get(x, x) for x in word)
    inverse = {v: k for k, v in mapping.items()}
    free = iter(x for x in SPARE if x not in used)
    for x in SPARE:
        if x not in inverse:
            inverse[x] = next(free)
    return key, str.maketrans(inverse)


def deny(c, small, fixed, masks, eq=False):
    known = PUBLIC | fixed
    refs = common_inputs(c, known, [(45, 77)] if eq else [])
    if not column_exclusion(c, refs, small):
        for mask in masks:
            assert not reason(c, refs, mask, small)
    STATS["domain_exclusions"] += 1


def domains(c, small, masks, blocks, data, samples):
    total = data["tables"]
    assert not data["pending"]
    assert total == (1 if masks == [SINGLE] else 2)
    texts = []
    for m in samples:
        assert m["mask"] in masks
        texts.append(check(c, m, blocks, small, min_count=total))
    pairs = []
    done = set()
    for x, y in product(AZ, repeat=2):
        word = x + y
        key, trans = class_of(word)
        idx = data["pair_index"][key]
        if isinstance(idx, int):
            value = check(c, samples[idx], blocks, small, min_count=total, rename=trans)
            assert value[44:46] == value[92:94] == word
            pairs.append(word)
        elif key not in done:
            deny(c, small, dict(zip(TARGET, key * 2, strict=True)), masks)
            done.add(key)
    assert pairs == data["pairs"]
    possible = []
    for x in AZ:
        key, trans = class_of(x)
        idx = data["index78"][key]
        if isinstance(idx, int):
            value = check(c, samples[idx], blocks, small, min_count=total, rename=trans)
            assert value[77] == x
            possible.append(x)
        elif key not in done:
            deny(c, small, {77: key}, masks)
            done.add(key)
    assert "".join(possible) == data["at78"]
    if isinstance(data["equal"], int):
        t = texts[data["equal"]]
        assert t[45] == t[77]
    else:
        deny(c, small, {}, masks, True)
    t = texts[data["different"]]
    assert t[45] != t[77]
    return {
        "pair_count": len(pairs),
        "at45": "".join(sorted({x[0] for x in pairs})),
        "at46": "".join(sorted({x[1] for x in pairs})),
        "at78": data["at78"],
        "equal": isinstance(data["equal"], int),
        "different": True,
    }


def audit(name, case, blocks, extra, additional):
    c = case["cipher"]
    result = {}
    used = set()
    for scope, tables in case["tables"].items():
        small = scope == "small"
        detail = {}
        early = case["early"][scope]
        front = common_inputs(c, FIRST, [])
        predictions = {}
        for mask in SET:
            v = reason(c, front, mask, small, hold=True)
            if v:
                pred = {str(i + 1): v[i] for i in SECOND if isinstance(v[i], str)}
                if pred:
                    predictions[mask] = pred
        assert early["predictions"] == predictions
        assert early["hits"] == sum(
            x == SECOND[int(i) - 1] for row in predictions.values() for i, x in row.items()
        )
        minimum = None
        for label in ("any", "IN", "HA"):
            statuses = tables[label]
            assert set(statuses) == SET and "pending" not in statuses.values()
            given = PUBLIC.copy()
            if label != "any":
                given.update(zip(TARGET, label * 2, strict=True))
            refs = common_inputs(c, given, [])
            feasible = [m for m, v in statuses.items() if isinstance(v, int)]
            if label == "any":
                minimum = 1 if SINGLE in feasible else 2
                masks = [SINGLE] if minimum == 1 else feasible
                common = {}
            for mask, idx in statuses.items():
                if isinstance(idx, int):
                    used.add(idx)
                    t = check(
                        c,
                        blocks["samples"][idx],
                        blocks,
                        small,
                        mask,
                        minimum if mask in masks else None,
                    )
                    assert all(t[i] == x for i, x in given.items())
                    if label == "any" and mask in masks:
                        for i in POS:
                            if i not in PUBLIC:
                                common.setdefault(i, set()).add(t[i])
                else:
                    assert not reason(c, refs, mask, small)
                    STATS["assignment_exclusions"] += 1
            detail[label] = {
                "single": SINGLE in feasible,
                "splits": len(set(feasible) - {SINGLE}),
                "alternating": ALT in feasible,
                "cuts": [k for k in range(1, 9) if "0" * k + "1" * (9 - k) in feasible],
            }
        detail["min_tables"] = minimum
        detail["common_in_examples"] = {i + 1: next(iter(s)) for i, s in common.items() if len(s) == 1}
        detail.update(domains(c, small, masks, blocks, extra[scope], additional[scope]))
        if name == "real":
            assert all(m[5] != m[6] for m in masks)
            assert set(predictions) == {m for m in SET if m[5] == m[6]}
            assert all(row == {"69": "T"} for row in predictions.values())
            assert all(m[3] != m[5] for m, v in tables["IN"].items() if isinstance(v, int))
            if not small:
                alt = reason(c, common_inputs(c, PUBLIC, []), ALT, False, hold=True)
                assert alt[0] == alt[82] == "S"
        result[scope] = detail
    assert used == set(range(len(blocks["samples"])))
    return result


def main():
    data, examples, extra, additional = [
        json.loads((HERE / (stem + ".json")).read_text(encoding="utf-8"))
        for stem in ("results", "examples", "domains", "witnesses")
    ]
    assert (
        examples["first_column"] == examples["digraph_start"] == 1 and examples["first_row_shift"] == 0
    )
    assert (
        examples["operation"] == "add"
        and examples["direction"] == "forward"
        and examples["output"] == AZ
    )
    assert data["cases"]["real"]["cipher"] == CT
    independent = json.loads(
        (HERE.parent / "position45_joint/results.json").read_text(encoding="utf-8")
    )["real"]
    for scope, key in [("small", "small"), ("all", "nine")]:
        assert extra["real"][scope]["pairs"] == independent[key]["pairs"]
    report = {}
    for name, case in data["cases"].items():
        c = case["cipher"]
        blocks = examples["cases"][name]
        if name in examples["truth"]:
            original = examples["truth"][name]
            check(c, original, blocks, True)
            assert isinstance(case["tables"]["small"]["any"][original["mask"]], int)
        if name.endswith("_shuffle"):
            orig = data["cases"][name.removesuffix("_shuffle")]["cipher"]
            assert Counter(orig) == Counter(c)
            assert all(orig[i] == c[i] for i in set(PUBLIC) | {42, 43, 44, 45, 50, 51, 80, 81, 92, 93})
        report[name] = audit(name, case, blocks, extra[name], additional[name])
        print(name, STATS, flush=True)
    (HERE / "summary.json").write_text(
        json.dumps({"checks": STATS, "cases": report}, indent=2) + "\n",
        encoding="utf-8",
    )
    with (HERE / "assignments.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "1〜9列の表",
                *[a + b for a in ("小", "全") for b in ("指定なし", "IN", "HA")],
            ]
        )
        for mask in sorted(SET):
            entries = [
                data["cases"]["real"]["tables"][s][q][mask]
                for s in ("small", "all")
                for q in ("any", "IN", "HA")
            ]
            w.writerow(
                [
                    mask.replace("0", "A").replace("1", "B"),
                    *["可" if type(v) == int else "不可" for v in entries],
                ]
            )


if __name__ == "__main__":
    main()
