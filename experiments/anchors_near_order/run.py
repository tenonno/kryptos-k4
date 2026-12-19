"""H194　刻字表の交換距離順に、9列の両表を共用できる鍵を求める。"""

import json
import subprocess
import tempfile
from itertools import combinations
from pathlib import Path
from random import Random

from experiments.anchors_free_progression.solver import duplicate_edges, group
from experiments.position36_parity.run import encode_words
from experiments.position45_free_order.run import forms
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIB_MASK, CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, BUDGET, TIMEOUT = 19443, 10_000_000, 40
BASES = {"standard": AZ, "kryptos": KP}
TRAIN, HELD = [dict(enumerate(text, start)) for start, text in sorted(CRIBS.items())]
FREE = "".join(x for x in AZ if x not in PUBLIC.values())
COPIES = ((32, 42), (44, 92), (50, 80))


def swap(order, i, j):
    return order.translate(str.maketrans(order[i] + order[j], order[j] + order[i]))


def planted(out, rng):
    for _ in range(50000):
        chars = [PUBLIC.get(i, rng.choice(AZ)) for i in range(len(CT))]
        for i, j in COPIES:
            chars[j : j + 2] = chars[i : i + 2]
        pt = "".join(chars)
        inp = "".join(rng.sample(AZ, 26))
        a = [rng.randrange((j + 1) % 2, 26, 2) for j in range(9)]
        d = [rng.randrange(1, 26, 2) for _ in range(9)]
        for i, j in ((32, 42), (33, 43), (50, 80), (51, 81), (44, 92), (45, 93)):
            a[j % 9] = (a[i % 9] + i // 9 * d[i % 9] - j // 9 * d[j % 9]) % 26
        text = "".join(out[(inp.index(x) + a[i % 9] + i // 9 * d[i % 9]) % 26] for i, x in enumerate(pt))
        parts = group(text)
        if len(parts) != 46:
            continue
        words = encode_words(parts, pt)
        if words:
            return text, {
                "plaintext": pt,
                "plain_table": inp,
                "cipher_table": out,
                "initial": a,
                "step": d,
                "odd": inp[1::2],
                "words": words,
            }
    raise RuntimeError("合成に失敗")


def inputs():
    rng = Random(SEED)
    cases = {"real": (CT, None)}
    for k, a in enumerate(rng.sample(range(24), 2), 1):
        cases[f"positive{k}"] = planted(swap(AZ, a, a + 2), rng)
    keep = set(PUBLIC) | {i + u for g in COPIES for i in g for u in (0, 1)}
    movable = [j for j in range(len(CT)) if j not in keep]
    for name, (ct, _) in list(cases.items()):
        seq = list(ct)
        for i, j in zip(movable, rng.sample(movable, len(movable))):
            seq[i] = ct[j]
        cases["shuffle_" + name] = "".join(seq), None
    return cases


def front(ct, base):
    """後半の平文字に触れず、線形の式だけで前半と同一になる位置を調べる。"""
    links = duplicate_edges(group(ct))
    known = {}
    for i, x in TRAIN.items():
        j = known.setdefault(x, i)
        if i != j:
            links.append((i, j))
    equations = [[1] + [0] * 17]
    for i, j in links:
        z = [0] * 18
        z[i % 9] += 1
        z[j % 9] -= 1
        z[9 + i % 9] += i // 9
        z[9 + j % 9] -= j // 9
        equations.append(z)
    # 未知数を18個の鍵、26個の刻字番号とし、刻字番号の制約も残す。
    rows = [equations[0] + [0] * 26]
    for (i, j), z in zip(links, equations[1:]):
        terms = [0] * 26
        terms[AZ.index(ct[i])] -= 1
        terms[AZ.index(ct[j])] += 1
        rows.append(z + terms)
    spaces = []
    for m in (2, 13):
        f = forms(rows, 44, m)
        # 刻字番号を指定したときの整合を、後ろの自由変数の単位列で判定する。
        independent = []
        for i, form in enumerate(f[18:]):
            if form.count(1) == 1 and sum(form) == 1:
                independent.append((i, form.index(1)))
        chosen = {j: i for i, j in independent}
        free = [j for j in range(len(f[0])) if j not in chosen]
        coeff = []
        for i, c in enumerate(ct):
            coeff.append(
                tuple(
                    (v - w - i // 9 * u) % m
                    for v, w, u in zip(f[18 + AZ.index(c)], f[i % 9], f[9 + i % 9])
                )
            )
        spaces.append((m, f, chosen, free, coeff))
    skipped = 0
    reports = []
    for order in [base] + [swap(base, i, j) for i, j in combinations(range(26), 2)]:
        signatures = {i: [] for i in (*TRAIN, *HELD)}
        for m, f, chosen, free, coeff in spaces:
            values = {j: order.index(AZ[i]) for j, i in chosen.items()}

            def evaluate(v, values=values, m=m):
                return sum(v[j] * t for j, t in values.items()) % m

            if any(evaluate(v) != order.index(AZ[i]) % m for i, v in enumerate(f[18:])):
                break
            for i, ids in signatures.items():
                ids.append((tuple(coeff[i][j] for j in free), evaluate(coeff[i])))
        else:
            mapping = {tuple(signatures[i]): x for i, x in TRAIN.items()}
            if len(mapping) == len(known):
                calls = {
                    i + 1: mapping[tuple(signatures[i])] for i in HELD if tuple(signatures[i]) in mapping
                }
                if calls:
                    reports.append({"order": order, "calls": calls})
                continue
        skipped += 1
    return {
        "checked": 326,
        "incompatible": skipped,
        "direct": reports,
        "hits": sum(HELD[i - 1] == x for rec in reports for i, x in rec["calls"].items()),
    }


def recover(ct, order, key):
    a, d = key[:9], key[9:]
    ranks = [(order.index(c) - a[i % 9] - (i // 9) * d[i % 9]) % 26 for i, c in enumerate(ct)]
    names = {ranks[i]: x for i, x in PUBLIC.items()}
    assert len(names) == len(set(PUBLIC.values()))
    free = iter(FREE)
    inp = "".join(names[i] if i in names else next(free) for i in range(26))
    text = "".join(inp[j] for j in ranks)
    assert check_cribs(text) == (24, 24)
    colors = {}
    for i, c in enumerate(ct):
        t = (i + 1 + AZ.index(c)) % 2
        assert colors.setdefault(text[i], t) == t
    odd = "".join(x for x in AZ if colors.get(x))
    odd += "".join(x for x in AZ if x not in colors)[: 13 - len(odd)]
    words = encode_words(group(ct), text)
    assert words and len(odd) == 13
    return {
        "plaintext": text,
        "plain_table": inp,
        "cipher_table": order,
        "initial": a,
        "step": d,
        "odd": odd,
        "words": words,
    }


def describe(proofs):
    texts = [proof["plaintext"] for proof in proofs]
    candidates = {}
    for i in range(len(CT)):
        if i in PUBLIC:
            continue
        allowed = {t[i] for t in texts}
        if allowed.intersection(FREE):
            allowed.update(FREE)
        candidates[i + 1] = "".join(sorted(allowed))
    questions = {
        "36O": lambda t: t[35] == "O",
        "36I": lambda t: t[35] == "I",
        "LAN": lambda t: t[39:42] == "LAN",
        "IN": lambda t: t[44:46] == t[92:94] == "IN",
        "78N": lambda t: t[77] == "N",
        "same": lambda t: t[45] == t[77],
    }
    return {
        "domains": candidates,
        "forced": {i: x for i, x in candidates.items() if len(x) == 1},
        "counts": {name: sum(f(s) for s in texts) for name, f in questions.items()},
    }


def search(exe, ct, base, kind):
    lines = subprocess.check_output(
        [exe, ct, CRIB_MASK, base, kind, str(BUDGET), str(TIMEOUT)], text=True, timeout=TIMEOUT + 10
    ).splitlines()
    result = {"layers": [], "examples": []}
    for line in lines:
        tag, *xs = line.split()
        if tag == "ranks":
            result["offset_counts"] = list(map(int, xs))
        elif tag == "ok":
            result["examples"].append(recover(ct, xs[0], list(map(AZ.index, xs[1]))))
        else:
            assert tag == "layer"
            distance, total, linear, hits, done = map(int, xs)
            result["layers"].append(
                {
                    "distance": distance,
                    "tested": total,
                    "linear": linear,
                    "keys": hits,
                    "done": bool(done),
                }
            )
    if result["examples"]:
        result["tables"] = len({case["cipher_table"] for case in result["examples"]})
        result["minimum"] = result["layers"][-1]["distance"]
        if result["layers"][-1]["done"]:
            result.update(describe(result["examples"]))
    return result


def main():
    data = {"seed": SEED, "budget": BUDGET, "timeout": TIMEOUT, "bases": BASES, "cases": {}}
    examples = {"first_column": 1, "first_row": 0, "first_pair": 1, "direction": "forward", "cases": {}}
    with tempfile.TemporaryDirectory(prefix="k4_194_") as work:
        exe = Path(work) / "orders.exe"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", str(HERE / "engine.rs"), "-o", str(exe)], check=True
        )
        for name, (ct, truth) in inputs().items():
            case = {"cipher": ct, "tests": {}}
            records = {}
            if truth:
                records["planted"] = truth
            for source, base in BASES.items():
                part = {"front": front(ct, base)}
                records[source] = {}
                for kind in ("any", "adjacent"):
                    out = search(exe, ct, base, kind)
                    records[source][kind] = out.pop("examples")
                    part[kind] = out
                    print(name, source, kind, out["layers"][-1], flush=True)
                case["tests"][source] = part
            data["cases"][name] = case
            examples["cases"][name] = records
    for name, obj in [("results", data), ("examples", examples)]:
        (HERE / (name + ".json")).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
