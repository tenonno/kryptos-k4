"""実物に対する代表鍵を各書籍窓の文字に展開し直し、上位の具体例を出力する。"""

import json
from itertools import product

from experiments.width_linked_digraph.verify import check_digraph, tables
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

from .verify import GROUPS, HERE, POSITIONS, XY, conditions, load, mark


def restore(mode, text, proof, index):
    key = index[mark(text)]
    w = proof["examples"][key]
    order, rows = tables(w, 16)
    change = {x: x for x in PUBLIC.values()}
    change.update(zip(key, text, strict=True))
    change.update(
        zip(
            sorted(set(AZ) - change.keys()),
            sorted(set(AZ) - set(change.values())),
            strict=True,
        )
    )
    back = {v: k for k, v in change.items()}
    assert len(back) == 26
    pt = w["pt"].translate(str.maketrans(change))
    odd = w["odd"].translate(str.maketrans(change))
    square = ["".join(row[back[x]] for x in AZ) for row in rows]
    assert "".join(pt[i] for i in POSITIONS[len(text)]) == text
    assert check_cribs(pt) == (24, 24)
    assert all(len(set(line)) == 26 for line in square)
    assert all(len({line[i] for line in square}) == 26 for i in range(26))
    assert "".join(square[order[i % 16]][AZ.index(x)] for i, x in enumerate(pt)) == CT
    assert all(
        (x in odd) == bool((i + 1 + AZ.index(CT[i])) % 2) for i, x in enumerate(pt)
    )
    assert check_digraph(proof, pt, CT, int(mode == "second"))
    return {"pt": pt, "odd": odd, "key": w["key"], "rows": square}


def main():
    results = load("results.json")
    evidence = load("keys.json.gz")
    records = load("windows.json.gz")
    outputs = {}
    for mode in ("first", "second"):
        known = conditions(mode)
        proof = evidence[mode]["actual"]
        index = {mark(s): s for s in proof["examples"]}
        row = results[mode]
        count = 0
        for x, y in product(AZ, repeat=2):
            if mark(x + y) in index:
                restore(mode, x + y, proof, index)
                count += 1
        assert count == row["pairs"]
        output = outputs[mode] = {
            "pairs": count,
            "windows": 0,
            "combinations": 0,
            "codes": proof["codes"],
            "single": proof["single"],
        }
        for group in GROUPS:
            candidates = {"tail": [], "joined": []}
            for book, j, end, s, n, options in records[mode]["actual"][group]:
                tail = restore(mode, s, proof, index)
                output["windows"] += 1
                common = {
                    "pg_id": book,
                    "offset": j,
                    "end": bool(end),
                    "xy": s[7:9],
                    "tail": s[:5] + " " + s[5:],
                }
                candidates["tail"].append(common | {"weight": n} | tail)
                for x, f, w in options:
                    middle = known[41] + x + known[43] + s[7:9] + s[4]
                    joined = restore(mode, s + middle, proof, index)
                    output["combinations"] += 1
                    candidates["joined"].append(
                        common | {"weight": f * w, "middle": middle} | joined
                    )
            examples = output[group] = {}
            for k, choices in candidates.items():
                runner = next(x for x, _ in row[group][k]["top"] if x != XY)
                examples[k] = {}
                for label in (XY, runner):
                    examples[k][label] = max(
                        (z for z in choices if z["xy"] == label),
                        key=lambda t: t["weight"],
                    )
                    print(
                        mode,
                        group,
                        k,
                        label,
                        examples[k][label]["tail"],
                        examples[k][label].get("middle", ""),
                    )
    (HERE / "examples.json").write_text(
        json.dumps(outputs, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
