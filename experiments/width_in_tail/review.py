"""H254　初回と追加分を区別して対照での順位・対応する正解数を数える。"""

import json
from collections import Counter

from .verify import GROUPS, HERE, XY, load, only_leader


def stage(value):
    return Counter(value.get("weights", {}))


def negatives(data, n):
    summary = Counter()
    actual = data["actual"]
    for j in range(1, n + 1):
        trial = data["actual_shuffle" + str(j)]
        summary["draws"] += 1
        if trial["reason"]:
            summary["infeasible"] += 1
            continue
        if not all(trial[g]["tail"]["total"] for g in GROUPS):
            summary["empty"] += 1
            continue
        summary["both_available"] += 1
        lead = all(only_leader(stage(trial[g]["tail"])) == XY for g in GROUPS)
        rise = all(
            trial[g]["tail"]["mass_IN"] > trial[g]["pair"]["mass_IN"] for g in GROUPS
        )
        higher = all(
            trial[g]["tail"]["mass_IN"] >= actual[g]["tail"]["mass_IN"] for g in GROUPS
        )
        summary["lead_both"] += lead
        summary["lead_and_rise"] += lead and rise
        summary["higher_both"] += higher
    return dict(summary)


def positives(cases, data, old):
    grade = {}
    for k in ("pair", "short4", "short7", "tail"):
        summary = Counter()
        for name, (_, truth) in cases.items():
            if not truth or (old and name[-1].isnumeric()):
                continue
            answer = truth["plain"][92:94]
            summary["tests"] += 1
            (held,) = [g for g in GROUPS if g != truth["origin"][0]]
            key = data[name]
            other = data[name + "_shuffle"]
            u = stage(key[held][k])
            v = Counter() if other["reason"] else stage(other[held][k])
            for label, row in (("positive", u), ("negative", v)):
                if row:
                    summary[label + "_available"] += 1
                    summary[label + "_correct"] += only_leader(row) == answer
                    summary[label + "_IN"] += only_leader(row) == XY
                    summary[label + "_IN_correct"] += only_leader(row) == answer == XY
            if u and v:
                summary["both_available"] += 1
                summary["paired_positive_correct"] += only_leader(u) == answer
                summary["paired_negative_correct"] += only_leader(v) == answer
        grade[k] = summary
    return grade


def main():
    data = load("all.json.gz")
    cases = load("inputs.json")
    summary = {}
    for mode, rows in cases.items():
        s = data[mode]
        summary[mode] = {
            "initial_shuffle": negatives(s, 9),
            "all_shuffle": negatives(s, 39),
            "initial_syn": positives(rows, s, True),
            "all_syn": positives(rows, s, False),
        }
        print(mode, summary[mode]["initial_shuffle"], summary[mode]["all_shuffle"])
        print(summary[mode]["all_syn"])
    (HERE / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
