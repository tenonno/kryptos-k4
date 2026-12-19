"""Planted positive controls: English text, random columnar x periodic setting, one ciphertext error.

For each case the solver is run on the corrupted 97-letter text over the true (w, p) and all variants
of the error kind. Pass = the planted read order and key appear among the solutions (unknown key
residues allowed), and every returned solution re-checks in reference.py.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reference import CRIB_LIST, check_solution, encrypt  # noqa: E402
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps  # noqa: E402

SOLVER = HERE / "solver_rs" / "target" / "release" / "ct_error_solver"
RUNS = HERE / "runs" / "positive"
SEED = 2026120801
CASES_PER_KIND = 4


def english() -> str:
    text = decrypt_k1() + decrypt_k2() + decrypt_k3_steps()["plaintext"]
    return "".join(ch for ch in text.upper() if "A" <= ch <= "Z")


def make_case(rng: random.Random, kind: str, idx: int, corpus: str, trans: str = "col") -> dict:
    length = {"del": 98, "ins": 96, "sub": 97, "sub2": 97, "base": 97}[kind]
    if kind == "del":
        shifts = rng.choice([[0, 0], [0, 1], [1, 1]])
    elif kind == "ins":
        shifts = rng.choice([[0, 0], [0, -1], [-1, -1]])
    else:
        shifts = [0, 0]
    start = rng.randrange(len(corpus) - length)
    pt = corpus[start:start + length]
    w = rng.randint(6, 13)
    p = rng.randint(2, 12)
    setting = {
        "w": w,
        "read_order": rng.sample(range(w), w),
        "key": [rng.randrange(26) for _ in range(p)],
        "alphabet": rng.choice(["STD", "KRY"]),
        "mode": rng.choice(["Vig", "Beau"]),
        "order": rng.choice(["Sub->Trans", "Trans->Sub"]),
        "direction": rng.choice(["fwd", "inv"]),
        "trans": trans,
        "grid": "col" if trans == "col" else rng.choice(["chk1", "chk2"] + (["seq1", "seq2"] if w % 2 == 0 else [])),
    }
    true_ct = encrypt(pt, **setting)
    # cribs in carved convention: the planted plaintext letters at the shifted positions
    cribs = [(s0, pt[s0 + sh: s0 + sh + len(word)]) for (s0, word), sh in zip(CRIB_LIST, shifts)]
    x = None
    if kind == "del":
        x = rng.randrange(length)
        carved = true_ct[:x] + true_ct[x + 1:]
    elif kind == "ins":
        x = rng.randrange(length + 1)
        carved = true_ct[:x] + chr(65 + rng.randrange(26)) + true_ct[x:]
    elif kind == "sub":
        # corrupt the ciphertext letter that carries a crib, so the error matters
        from reference import route
        m = route(length, w, setting["read_order"], setting["direction"], setting["trans"], setting["grid"])
        crib_pos = [s0 + o for s0, word in CRIB_LIST for o in range(len(word))]
        j = m[rng.choice(crib_pos)]
        bad = chr(65 + (ord(true_ct[j]) - 65 + rng.randrange(1, 26)) % 26)
        carved = true_ct[:j] + bad + true_ct[j + 1:]
        x = j
    elif kind == "sub2":
        # corrupt two ciphertext letters that carry two different crib letters
        from reference import route
        m = route(length, w, setting["read_order"], setting["direction"], setting["trans"], setting["grid"])
        crib_pos = [s0 + o for s0, word in CRIB_LIST for o in range(len(word))]
        carved = true_ct
        js = sorted(m[i] for i in rng.sample(crib_pos, 2))
        for j in js:
            bad = chr(65 + (ord(carved[j]) - 65 + rng.randrange(1, 26)) % 26)
            carved = carved[:j] + bad + carved[j + 1:]
        x = js
    else:
        carved = true_ct
    return {"id": f"{trans}_{kind}{idx}", "kind": kind, "x_true": x, "shifts_true": shifts, "pt": pt,
            "carved": carved, "cribs": cribs, "setting": setting, "p": p}


def key_compatible(found: list[int], true: list[int]) -> bool:
    return all(f < 0 or f == t for f, t in zip(found, true))


def run_case(case: dict) -> dict:
    s = case["setting"]
    out = RUNS / case["id"]
    cribs_arg = ",".join(f"{s0}:{word}" for s0, word in case["cribs"])
    cmd = [str(SOLVER), f"ct={case['carved']}", f"cribs={cribs_arg}", f"wmin={s['w']}", f"wmax={s['w']}",
           f"pmin={case['p']}", f"pmax={case['p']}", f"kinds={case['kind']}", "threads=4",
           f"trans={s['trans']}",
           "maxsol=100000", "solcap=1000000", f"out={out}"]
    subprocess.run(cmd, check=True, capture_output=True)
    sols = [json.loads(l) for l in open(f"{out}_solutions.jsonl", encoding="utf-8")]
    recovered = False
    bad_checks = 0
    for sol in sols:
        chk = check_solution(sol, carved=case["carved"], cribs=case["cribs"])
        if chk["crib_mismatches"]:
            bad_checks += 1
        if (sol["read_order"] == s["read_order"] and key_compatible(sol["key"], s["key"])
                and sol["alphabet"] == s["alphabet"] and sol["mode"] == s["mode"]
                and sol["order"] == s["order"] and sol["direction"] == s["direction"]
                and sol["grid"] == s["grid"]):
            recovered = True
    summary = json.load(open(f"{out}_summary.json", encoding="utf-8"))
    return {"id": case["id"], "trans": s["trans"], "grid": s["grid"], "kind": case["kind"], "w": s["w"], "p": case["p"], "x_true": case["x_true"],
            "shifts_true": case["shifts_true"], "solutions": len(sols),
            "solver_total_solutions": summary["total_solutions"], "recovered": recovered,
            "reference_check_failures": bad_checks}


def main() -> None:
    trans = sys.argv[1] if len(sys.argv) > 1 else "col"
    RUNS.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED if trans == "col" else SEED + 1)
    corpus = english()
    results = []
    kinds = sys.argv[2].split(",") if len(sys.argv) > 2 else ["base", "sub", "del", "ins"]
    for kind in kinds:
        for i in range(CASES_PER_KIND):
            r = run_case(make_case(rng, kind, i, corpus, trans))
            print(r)
            results.append(r)
    passed = sum(r["recovered"] and r["reference_check_failures"] == 0 for r in results)
    out = {"trans": trans, "seed": SEED if trans == "col" else SEED + 1, "cases": len(results), "passed": passed,
           "results": results}
    suffix = "" if len(sys.argv) <= 2 else "_" + "_".join(kinds)
    name = ("positive_controls" if trans == "col" else f"positive_controls_{trans}") + suffix + "_results.json"
    (HERE / name).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"passed {passed}/{len(results)}")


if __name__ == "__main__":
    main()
