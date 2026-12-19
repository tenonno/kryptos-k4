"""H232 補足。W の群を固定して二分し、44の W の重みを計算する。"""

import gc
import json

from experiments.anchors_six.run import BITS
from experiments.anchors_withheld.run import (
    AZ,
    HERE,
    SOURCES,
    Closed,
    columns,
    language,
    next_four,
    np,
    samples,
    source,
)


def investigate(name, trials, raw, ties):
    index = AZ.index("W")
    flag = int(BITS[index])
    assert flag
    m = Closed(source(name))
    front, _, states = language(model=m, state_ids=True)
    tail = next_four(m, states)[:, 26:52]
    results = []
    for j, (_, code, _, _) in enumerate(trials):
        by_group = []
        for mask in [(flag, 0), (0, flag)]:
            _, w = columns(front, code, mask)
            by_group.append(np.einsum("ihp,hjp->ij", w, tail))
        for k, mode in enumerate(("small", "all")):
            record = raw[j]["weights"][mode]["after"]
            expected = np.array([record["44"][x] for x in AZ])
            total = np.sum(by_group, axis=0)[k] / record["normalizer"]
            diff = float(np.max(abs(total - expected)))
            assert diff < 1e-11
            fraction = float(by_group[0][k, index] / sum(g[k, index] for g in by_group))
            out = {"source": name, "trial": j, "mode": mode, "error": diff, "even_given_W": fraction}
            tie = ties[j, name, mode]
            if "bounds" in tie:
                leader = tie["fixed_group_best"]
                bound = tie["bounds"].copy()
                bound["W"] *= fraction
                if bound["W"] > bound[leader]:
                    leader = "W"
                potential = [x for x in bound if x != leader and bound[x] >= bound[leader]]
                out.update(
                    leader=leader, W_over_leader=bound["W"] / bound[leader], possible_rivals=potential
                )
                if j == 0:
                    print(
                        name,
                        mode,
                        leader,
                        round(fraction, 4),
                        out["W_over_leader"],
                        potential,
                        flush=True,
                    )
            results.append(out)
    return results


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    ties = {
        (t["trial"], t["source"], t["mode"]): t
        for t in json.loads((HERE / "tie.json").read_text(encoding="utf8"))
    }
    trials = list(samples())
    results = []
    for name in SOURCES:
        results.extend(investigate(name, trials, data[name], ties))
        gc.collect()
    assert len(results) == 72
    print(max(x["error"] for x in results))
    (HERE / "rival.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
