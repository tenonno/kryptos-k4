"""H194 本検査後の任意交換3回までの感度と KRYPTOS 順の上界。"""

import json
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIB_MASK
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ

from .run import BUDGET, HERE, TIMEOUT, recover


def predicates(pt):
    lan, both = pt[39:42] == "LAN", pt[44:46] == pt[92:94] == "IN"
    joint = lan and both
    return {
        "36O": pt[35] == "O",
        "36I": pt[35] == "I",
        "LAN": lan,
        "IN": both,
        "78N": pt[77] == "N",
        "same": pt[45] == pt[77],
        "not41A": pt[40] != "A",
        "joint": joint,
        "joint36O78N": joint and pt[35] == "O" and pt[77] == "N",
        "joint36I78N": joint and pt[35] == "I" and pt[77] == "N",
    }


def layers(exe, ct, base, mode, mask=CRIB_MASK, limit=BUDGET):
    output = subprocess.check_output(
        [exe, ct, mask, base, mode, str(limit), str(TIMEOUT)], text=True, timeout=TIMEOUT + 10
    )
    entries = []
    for line in output.splitlines():
        tag, *xs = line.split()
        if tag == "ok":
            entries.append((xs[0], list(map(AZ.index, xs[1]))))
        elif tag == "layer":
            distance, tested, linear, count, done = map(int, xs)
            assert (done or mode == "four") and count == len(entries)
            yield (
                {
                    "distance": distance,
                    "tested": tested,
                    "linear": linear,
                    "keys": count,
                    "tables": len({order for order, _ in entries}),
                    "done": bool(done),
                },
                entries,
            )
            entries = []


def collect(exe, ct):
    samples = {}

    def example(entry):
        k = entry[0] + "_" + "".join(AZ[i] for i in entry[1])
        if k not in samples:
            samples[k] = recover(ct, *entry)
        return k

    standard = []
    for row, entries in layers(exe, ct, AZ, "through3"):
        row["counts"] = dict.fromkeys(predicates("?" * len(ct)), 0)
        row["examples"] = {}
        for order, key in entries:
            ranks = [
                (order.index(c) - key[i % 9] - i // 9 * key[9 + i % 9]) % 26 for i, c in enumerate(ct)
            ]
            names = {ranks[i]: x for i, x in PUBLIC.items()}
            partial = "".join(names.get(r, "?") for r in ranks)
            answers = predicates(partial)
            answers["same"] = ranks[45] == ranks[77]
            for field, flag in answers.items():
                if flag:
                    row["counts"][field] += 1
                    if field not in row["examples"]:
                        row["examples"][field] = example((order, key))
        standard.append(row)
    kryptos = []
    for row, entries in layers(exe, ct, KP, "repair"):
        if entries:

            def inversions(rec):
                a = list(map(KP.index, rec[0]))
                return sum(i > j for i, j in combinations(a, 2))

            best = min(entries, key=inversions)
            row.update(adjacent=inversions(best), example=example(best))
        kryptos.append(row)
    return {"standard": standard, "kryptos": kryptos, "examples": samples}


def main():
    inputs = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    out = {"first_column": 1, "first_row": 0, "first_pair": 1, "direction": "forward", "cases": {}}
    with tempfile.TemporaryDirectory(prefix="k4_194_ex_") as work:
        exe = Path(work) / "orders.exe"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", str(HERE / "engine.rs"), "-o", str(exe)], check=True
        )
        for name, case in inputs["cases"].items():
            result = collect(exe, case["cipher"])
            out["cases"][name] = result
            print(
                name,
                [(r["distance"], r["keys"]) for r in result["standard"]],
                [(r["distance"], r["keys"], r.get("adjacent")) for r in result["kryptos"]],
                flush=True,
            )
            if name == "real":
                for row in result["standard"]:
                    print(row["distance"], row["counts"])
    (HERE / "sensitivity.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
