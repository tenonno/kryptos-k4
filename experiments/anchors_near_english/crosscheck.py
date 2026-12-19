"""任意交換2・3回で一度到達した点に1を加え、全鍵から検査し直す。"""

import json
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .model import HERE, banks, compile_rust, maximum
from .run import LIMIT, ZERO, coefficients, prepare, query, serialize
from .verify import confirm, language, load


def main():
    records = load(HERE / "results.json")
    w = coefficients()
    check = language()
    report = {}
    with TemporaryDirectory(prefix="k4_204_check_") as temp:
        folder = Path(temp)
        groups = banks(folder)
        exe = prepare(folder, w)
        solver = compile_rust(HERE / "maximize.rs", folder / "maximize.exe")
        for name in ("double", "triple"):
            keys = groups[name]
            report[name] = {}
            for label, test in records["groups"][name]["tests"].items():
                stop = perf_counter() + LIMIT
                ct = test["cipher"]
                data = serialize(keys, ct)
                queries = []
                winner = test["top"]
                result = {"initial": winner, "tests": queries, "decided": False}
                report[name][label] = result
                confirm(test["optimum"], test["index"], keys, ct, records["focus"], check)
                first = 0
                try:
                    while first < len(keys) and perf_counter() < stop:
                        data[first:].tofile(folder / "keys.bin")
                        (row,) = query(folder, exe, ZERO, winner + 1, max(0.001, stop - perf_counter()))
                        n, _, _, _, _, hit, *_ = row
                        proof = {"start": first + 1, "tested": n, "target": winner + 1}
                        queries.append(proof)
                        first += n
                        if hit:
                            ex = maximum(
                                solver, keys[first - 1], ct, w, max(0.001, stop - perf_counter())
                            )
                            assert ex["value"] > winner
                            confirm(ex, first, keys, ct, records["focus"], check)
                            proof.update(reached=first, example=ex)
                            winner = ex["value"]
                        else:
                            assert first == len(keys)
                    result["decided"] = first == len(keys)
                except subprocess.TimeoutExpired:
                    result["timeout"] = True
                result["value"] = winner
                assert not test["maximum_decided"] or winner == test["top"]
                print(name, label, winner, result["decided"], flush=True)
    (HERE / "crosscheck.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
