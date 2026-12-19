"""公開24字に任意の4刻字を加えても、全周期を除外できないことを実例で調べる。"""

import json
import os
import random
from itertools import combinations
from math import comb
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np
from ortools.sat.python import cp_model

from k4.data import CRIB_CHARS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).parent
EXTRA = [i for i in range(len(CT)) if i not in CRIB_CHARS and i + 1 not in (45, 46, 93, 94)]
LABELS = {x: (i + 1 + AZ.index(CT[i])) % 2 for i, x in CRIB_CHARS.items()}
BITS = np.array([(i + 1 + AZ.index(CT[i])) % 2 for i in EXTRA], dtype=np.uint8)


def cover(cases, letters):
    # 公開語でラベルが固定されたものと、追加位置どうしに現れる同字を照合。
    # 既知の群は7・6文字。4位置を追加しても13文字を超えない。
    legal = np.array([LABELS.get(x, b) == b for x, b in zip(letters, BITS)])
    candidate = np.flatnonzero(legal[cases].all(axis=1))
    if not len(candidate):
        return cases
    colors = BITS[cases[candidate]]
    codes = np.array([AZ.index(x) for x in letters], dtype=np.uint8)[cases[candidate]]
    ok = np.ones(len(candidate), bool)
    for i, j in combinations(range(4), 2):
        ok &= (codes[:, i] != codes[:, j]) | (colors[:, i] == colors[:, j])
    keep = np.ones(len(cases), bool)
    keep[candidate[ok]] = False
    return cases[keep]


def trials(rng, originals):
    untouched = [x for x in AZ if x not in LABELS and x not in {CT[i] for i in CRIB_CHARS}]
    for step in range(1024):
        orig = originals[step % len(originals)]
        key, alpha, p = orig["key"][:], orig["input"], orig["period"]
        if step >= len(originals):
            repl = dict(zip(untouched, rng.sample(untouched, len(untouched))))
            alpha = "".join(repl.get(x, x) for x in alpha)
            for j in sorted(set(range(p)) - {i % p for i in CRIB_CHARS}):
                key[j] = rng.randrange(len(AZ))
        yield p, alpha, key


def directed(cases, periods):
    """既存例の変形で足りない4位置には、必要な制約だけで共通表を組み立てる。"""
    for group in cases:
        for p in periods:
            targets = {EXTRA[h]: int(BITS[h]) for h in group}
            anchor = {i: x for i, x in CRIB_CHARS.items()}
            model = cp_model.CpModel()
            ranks = [model.new_int_var(0, 25, f"x{c}") for c in AZ]
            model.add_all_different(ranks)
            model.add(ranks[0] == 0)
            shifts = [model.new_int_var(0, 25, f"k{j}") for j in range(p)]
            variables = {}
            for i in sorted(set(anchor) | set(targets)):
                if i in anchor:
                    rank = ranks[AZ.index(anchor[i])]
                else:
                    labels = [j for j, c in enumerate(AZ) if LABELS.get(c, targets[i]) == targets[i]]
                    index = model.new_int_var_from_domain(cp_model.Domain.from_values(labels), f"p{i}")
                    variables[i] = index
                    rank = model.new_int_var(0, 25, f"r{i}")
                    model.add_element(index, ranks, rank)
                model.add(
                    rank + shifts[i % p] == ranks[AZ.index(CT[i])] + 26 * model.new_bool_var("wrap")
                )
            for i, j in combinations(targets, 2):
                if targets[i] != targets[j]:
                    model.add(variables[i] != variables[j])
            solver = cp_model.CpSolver()
            solver.parameters.num_search_workers = 1
            solver.parameters.max_time_in_seconds = 0.25
            solver.parameters.random_seed = 17045
            solver.parameters.cp_model_presolve = False
            solver.parameters.linearization_level = 0
            status = solver.solve(model)
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
                yield (
                    p,
                    "".join(sorted(AZ, key=lambda x: solver.value(ranks[AZ.index(x)]))),
                    [solver.value(k) for k in shifts],
                )
                break


def main():
    originals = json.loads((HERE.parent / "position45_identity/results.json").read_text("utf-8"))[
        "real"
    ]["cases"]
    rng = random.Random(17045)
    n = comb(len(EXTRA), 4)
    cases = np.fromiter(combinations(range(len(EXTRA)), 4), dtype=(np.uint8, 4), count=n)
    examples = []

    def generate():
        yield from trials(rng, originals)
        yield from directed(cases, sorted({k["period"] for k in originals}))

    for p, alpha, key in generate():

        def decode(i, order=alpha, shifts=key, period=p):
            return order[(order.index(CT[i]) - shifts[i % period]) % len(AZ)]

        assert all(decode(i) == x for i, x in CRIB_CHARS.items())
        remaining = cover(cases, [decode(i) for i in EXTRA])
        if len(remaining) == len(cases):
            continue
        examples.append(
            {
                "period": p,
                "input": alpha,
                "output": alpha,
                "first_phase": 1,
                "key": key,
                "direction": "forward",
                "operation": "add",
                "covered": len(cases) - len(remaining),
            }
        )
        cases = remaining
        if len(cases) == 0:
            break
    print(n, len(examples), "uncovered", len(cases), [[EXTRA[h] + 1 for h in row] for row in cases[:15]])
    if len(cases):
        raise RuntimeError("追加4位置に対する証人が不足した。保存ファイルは更新していない。")
    # 計数を終えてから、参考に全97字を復号し鍵とともに保存する。
    for sample in examples:
        a, k = sample["input"], sample["key"]
        text = "".join(a[(a.index(y) - k[i % len(k)]) % len(a)] for i, y in enumerate(CT))
        assert check_cribs(text) == (len(CRIB_CHARS),) * 2
        sample["plaintext"] = text
    (HERE / "lower.json").write_text(
        json.dumps({"count": n, "witnesses": examples}, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
