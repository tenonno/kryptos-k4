"""各入力で両側の表が作れる平文の相違位置数を比較する。"""

import json
from pathlib import Path
from random import Random

from experiments.position45_distance.solve import solve
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 18345


def extra(rng):
    # 奇数番目と偶数番目で13ずつ送る。9列も周期16も同じ文を作れる。
    letters = rng.sample(AZ, 26)
    row = [PUBLIC.get(i, rng.choice(AZ)) for i in range(len(CT))]
    row[44:46] = row[92:94] = "IN"
    plain = "".join(row)
    ct = "".join(AZ[(letters.index(x) + 13 * i) % 26] for i, x in enumerate(row))
    forward = {
        "first_phase": 1,
        "direction": "forward",
        "input_order": "".join(letters),
        "output_order": AZ,
        "plaintext": plain,
        "step": 13,
        "offset": 0,
    }
    free = [i for i in range(len(CT)) if i not in PUBLIC and i not in (44, 45, 92, 93)]
    sh = list(ct)
    for i, k in zip(free, rng.sample(free, len(free))):
        sh[i] = ct[k]
    return [("both", ct, forward), ("both_shuffle", "".join(sh), None)]


def main():
    cases = [("actual", CT, None)]
    joint = json.loads((HERE.parent / "position45_joint/results.json").read_text("utf8"))
    for r in joint["controls"]:
        cases.append((r["origin"], r["source"], None))
    rng = Random(SEED)
    for _ in range(2):
        cases.extend(extra(rng))
    results, library = [], {}
    for j, (name, ct, truth) in enumerate(cases):
        record = {"origin": name, "cipher": ct, "truth": truth, "items": {}}
        for mode in ("nine", "small"):
            for impose in (False, True):
                label = mode + ("_IN" if impose else "")
                result, proof = solve(ct, mode, impose, SEED + j * 100)
                record["items"][label] = result
                if proof:
                    library[f"{j}_{label}"] = proof
                if j == 0 or truth:
                    print(name, label, result, flush=True)
        results.append(record)
        print(
            j, name, [item.get("upper", item["status"]) for item in record["items"].values()], flush=True
        )
    for filename, data in [("results", results), ("examples", library)]:
        (HERE / f"{filename}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
