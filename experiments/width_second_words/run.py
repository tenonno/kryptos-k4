"""H248　全長の完成試験、英字連鎖と別資料の比較。"""

import gc

from experiments.anchors_breaks.run import Model, read_books
from experiments.anchors_new_books.run import material as english
from experiments.anchors_replication.restore import GROUPS
from experiments.width_markov.constraints import material

from .common import EXTRA, SEED, A, Latin, cases, save, windows
from .local import explore
from .long import printed, search


def main():
    books = list(windows())
    input_data = cases(books)
    save("inputs.json", input_data)
    solvers = {name: Latin(c) for name, (c, _) in input_data.items()}
    result = {
        "seed": SEED,
        "exposed": {i + 1: x for i, x in EXTRA.items()},
        "corpora": {},
        "trials": {},
    }
    matrix, _ = material()
    for name, solver in solvers.items():
        trial = {
            "reason": solver.reason,
            "opts": {k + 1: v for k, v in solver.opts.items()},
        }
        result["trials"][name] = trial
        if solver.reason:
            continue
        trial["local"] = explore(solver, matrix)
        trial["printed"] = printed(books, solver)
        trial["search"] = {}
        print(
            name,
            trial["local"]["complete"]["prob"][41][A],
            trial["printed"]["outcomes"],
            flush=True,
        )
    save("results.json", result)
    for group in ("six", *GROUPS):
        if group == "six":
            src = read_books()
            model = Model(list(src.values())[:6])
            meta = {"ids": list(src)[:6]}
        else:
            model, meta = english(group)
        result["corpora"][group] = meta
        for name, solver in solvers.items():
            if solver.reason:
                continue
            pair = {
                "A": search(model, solver, True),
                "other": search(model, solver, False),
            }
            result["trials"][name]["search"][group] = pair
            print(
                group,
                name,
                [
                    (
                        k,
                        t["certified"],
                        t["top"][0]["spaced"] if t["top"] else "-",
                        t.get("popped"),
                    )
                    for k, t in pair.items()
                ],
                flush=True,
            )
        save("results.json", result)
        save("witnesses.json.gz", {k: v.evidence() for k, v in solvers.items()})
        del model
        gc.collect()


if __name__ == "__main__":
    main()
