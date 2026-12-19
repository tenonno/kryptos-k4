"""最大一致の型を基本表2枚以下で構成できるか。"""

import json
from pathlib import Path
from random import Random

from experiments.anchors_shared_columns.algebra import Problem, assignments
from experiments.anchors_shared_columns.check_linear import (
    column_exclusion,
    common_inputs,
    reason,
)
from experiments.anchors_shared_columns.run import ALT, CUT, try_mask
from experiments.anchors_shared_columns.verify import check
from k4.data import CRIB_CHARS as PUBLIC

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))["cases"]
    saved = json.loads((HERE / "examples.json").read_text(encoding="utf8"))["cases"]
    output = {}
    for name, case in data.items():
        c = case["cipher"]
        out = {}
        for mode in ("both_small", "both_all"):
            small = mode == "both_small"
            info = case["conditions"][mode]
            levels = {}
            for pattern in sorted(info["gap"]["all"], key=lambda s: (s.count("."), s)):
                target = pattern.count(".")
                if any(
                    n < target and any(row["sample"] for row in rows.values())
                    for n, rows in levels.items()
                ):
                    break
                fixed = PUBLIC | {i: z for i, z in enumerate(pattern, 36) if z != "."}
                problem = Problem(c, fixed)
                pending = []
                sample = None
                for mask in assignments():
                    status, sample = try_mask(problem, mask, small, Random(20937))
                    if sample:
                        check(
                            c,
                            sample,
                            {"pairs": saved[name]["pair_outputs"], "last": c[-1]},
                            small,
                        )
                        actual = "".join(
                            sample["pt"][i]
                            if sample["pt"][i] in [x for j, x in PUBLIC.items() if j % 9 == i % 9]
                            else "."
                            for i in range(36, 39)
                        )
                        assert actual == pattern, (pattern, actual)
                        break
                    if status == "pending":
                        pending.append(mask)
                if not sample and not pending:
                    refs = common_inputs(c, fixed, [])
                    if not column_exclusion(c, refs, small):
                        for mask in assignments():
                            assert not reason(c, refs, mask, small)
                extra = {}
                if pattern in info["gap"]["best"]:
                    for m in (ALT, CUT):
                        status, witness = try_mask(problem, m, small, Random(20937))
                        if witness:
                            check(
                                c,
                                witness,
                                {"pairs": saved[name]["pair_outputs"], "last": c[-1]},
                                small,
                                mask=m,
                            )
                            assert all(witness["pt"][i] == z for i, z in fixed.items())
                        else:
                            assert status != "pending"
                            assert not reason(c, common_inputs(c, fixed, []), m, small)
                        extra[m] = witness
                levels.setdefault(target, {})[pattern] = {
                    "sample": sample,
                    "pending": pending if not sample else [],
                    "special": extra,
                }
            out[mode] = levels
            print(
                name,
                mode,
                {n: [s for s, v in t.items() if v["sample"]] for n, t in levels.items()},
                flush=True,
            )
        output[name] = out
    (HERE / "two.json").write_text(json.dumps(output, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
