"""H192　公開平文の連結成分を受け渡し、二段の鍵と全位置の偶奇を照合する。"""

import json
import subprocess
import tempfile
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path
from random import Random

from experiments.h70_graph_exact.run_h70_graph_exact import (
    build_h70_canonical_configs,
    solve_bipartite_exact,
)
from experiments.position40_double_period.run import support
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
CFG = build_h70_canonical_configs()
RANGE = sorted(product(range(2, 27), repeat=2), key=lambda z: (sum(z), z))
EARLY, LATE = [{i + h: x for h, x in enumerate(w)} for i, w in sorted(CRIBS.items())]
POSITIONS = (35, 39, 41, 43, 45, 77)
SPECIFIC = ((10, 13), (2, 26), (26, 2), (9, 16), (16, 9))
SEED = 19236
SINGLE, BUDGET = 20_000_000, 400_000_000
TABLES = ["".join(AZ[x] for layer in (cfg.l1, cfg.l2) for row in layer.dec for x in row) for cfg in CFG]


def numbers(text):
    return [AZ.index(x) for x in text]


def text(nums):
    return "".join(AZ[x] for x in nums)


def tags(pt, ct, positions):
    side = {}
    for i in positions:
        b = (i + 1 + AZ.index(ct[i])) % 2
        if side.setdefault(pt[i], b) != b:
            return None
    return side if max(Counter(side.values()).values()) <= 13 else None


def key_record(cfg, keys, plain):
    return {
        "direction": "forward",
        "first_positions": [1, 1],
        "layers": cfg.label,
        "alphabets": [cfg.l1.alphabet, cfg.l2.alphabet],
        "shifts": keys,
        "plaintext": plain,
    }


def synth(rng, idx, p, q):
    cfg = CFG[idx]
    for _ in range(200000):
        keys = [[rng.randrange(26) for _ in range(n)] for n in (p, q)]
        pt = "".join(PUBLIC.get(i, AZ[0]) for i in range(len(CT)))
        ct = text(cfg.encrypt(numbers(pt), *keys))
        known = tags(pt, ct, PUBLIC)
        if known is None:
            continue
        free = [x for x in AZ if x not in known]
        odd = set(rng.sample(free, 13 - sum(known.values())))
        known.update({x: int(x in odd) for x in free})
        pt = list(pt)
        for i in range(len(CT)):
            if i in PUBLIC:
                continue
            alphabet = [
                x
                for a, x in enumerate(AZ)
                if (i + 1 + cfg.l2.enc[cfg.l1.enc[a][keys[0][i % p]]][keys[1][i % q]]) % 2 == known[x]
            ]
            if not alphabet:
                break
            pt[i] = rng.choice(alphabet)
        else:
            pt = "".join(pt)
            ct = text(cfg.encrypt(numbers(pt), *keys))
            assert tags(pt, ct, range(len(ct)))
            return ct, key_record(cfg, keys, pt)
    raise RuntimeError((idx, p, q))


def cases():
    rng = Random(SEED)
    inputs = {"actual": (CT, None)}
    for idx, p, q in [(0, 10, 13), (7, 2, 26), (1, 9, 16), (6, 16, 9)]:
        inputs[f"plant_{p}_{q}"] = synth(rng, idx, p, q)
    for name, (ct, _) in list(inputs.items()):
        free = [x for i, x in enumerate(ct) if i not in PUBLIC]
        rng.shuffle(free)
        inputs["shuffle_" + name] = (
            "".join(x if i in PUBLIC else free.pop() for i, x in enumerate(ct)),
            None,
        )
    return inputs


def component_vectors(solution):
    ids = list(solution["comp_id_of"])
    states = [None] * len(ids)
    widths = []
    for block in solution["comp_val_maps"]:
        widths.append(len(next(iter(block.values()))))
        for v, values in block.items():
            states[v] = text(values)
    for i, ident in enumerate(ids):
        if ident < 0:
            ids[i] = len(widths)
            widths.append(26)
            states[i] = AZ
    assert prod(widths) == solution["total_solutions"]
    return len(widths), list(zip(ids, states))


def key_from_vectors(vec, choice, p):
    roots = numbers(choice)
    shifts = [AZ.index(domain[roots[k]]) for k, domain in vec]
    return shifts[:p], shifts[p:]


def inspect(exe, ct, pins, query, lo, hi, real=False):
    c = numbers(ct)
    crib = [(i, AZ.index(x), c[i]) for i, x in pins.items()]
    total = Counter()
    items, probes, keys = [], {}, {}
    by_sum = {}
    tasks = []
    request = [
        ct,
        "".join(pins.get(i, "-") for i in range(len(ct))),
        " ".join(map(str, [len(query), *query, SINGLE, BUDGET])),
        *TABLES,
    ]
    for p, q in RANGE:
        length = p + q
        if not lo <= length <= hi:
            continue
        counts = by_sum.setdefault(length, Counter())
        for idx, cfg in enumerate(CFG):
            counts["settings"] += 1
            sol = solve_bipartite_exact(cfg, p, q, crib, need_components=True)
            before = sol["total_solutions"]
            if before:
                counts["public"] += 1
                counts["before"] += before
            name = f"{p}_{q}_{idx}"
            if real and pins == PUBLIC and (p, q) in SPECIFIC:
                item = {"before": before}
                if before:
                    item["domains"] = {
                        i + 1: "".join(sorted(support(sol, cfg, (p, q), i, c))) for i in query
                    }
                probes[name] = item
            if not before or lo > 38:
                continue
            n, vec = component_vectors(sol)
            tasks.append((p, q, idx, before, n, vec))
            request.append(f"{idx} {p} {q} {n} " + " ".join(f"{k} {s}" for k, s in vec))
    if tasks:
        data = subprocess.run(
            [str(exe)], input="\n".join(request) + "\n", text=True, capture_output=True, check=True
        )
        for (p, q, idx, before, n, vec), line in zip(tasks, data.stdout.splitlines(), strict=True):
            done, cost, count, *proofs = line.split()
            done, cost, count = bool(int(done)), int(cost), int(count)
            cfg = CFG[idx]
            name = f"{p}_{q}_{idx}"
            counts = by_sum[p + q]
            counts["assignments"] += cost
            counts["after"] += count
            if done:
                counts["complete"] += 1
                counts["complete_before"] += before
            else:
                counts["pending"] += 1
            if count:
                counts["found"] += 1
            if name in probes:
                probes[name].update(after=count, complete=done)
                example = key_from_vectors(vec, "A" * n, p)
                pt = text(cfg.decrypt(c, *example))
                keys[name + "_before"] = [key_record(cfg, example, pt)]
            if not (count or not done):
                continue
            row = {"setting": name, "before": before, "after": count, "complete": done, "probes": cost}
            if proofs:
                examples = []
                for x in proofs:
                    shifts = key_from_vectors(vec, x, p)
                    pt = text(cfg.decrypt(c, *shifts))
                    assert tags(pt, ct, range(len(CT))) and all(pt[i] == x for i, x in pins.items())
                    examples.append(key_record(cfg, shifts, pt))
                row["domains"] = {
                    i + 1: "".join(sorted({e["plaintext"][i] for e in examples})) for i in query
                }
                keys[name] = examples
            assert bool(proofs) == bool(count)
            items.append(row)
    for cnt in by_sum.values():
        total.update(cnt)
    result = {"total": dict(total), "by_sum": {s: dict(cnt) for s, cnt in by_sum.items()}}
    if lo <= 38:
        assert total["public"] == total["complete"] + total["pending"]
        result["survivors_or_pending"] = items
    if real and probes:
        result["focus"] = probes
    return result, keys


def evaluate(exe, name, ct, plant):
    out = {"cipher": ct, "plant": plant}
    examples = {}
    for label, lo, hi, pins, query in [
        ("primary", 4, 34, PUBLIC, POSITIONS),
        ("extension", 35, 38, PUBLIC, POSITIONS),
        ("outside", 39, 52, PUBLIC, POSITIONS),
        ("holdout", 4, 19, LATE, tuple(EARLY)),
    ]:
        rec, library = inspect(exe, ct, pins, query, lo, hi, name == "actual")
        out[label] = rec
        if label == "holdout":
            rows = rec["survivors_or_pending"]
            first = min((sum(map(int, r["setting"].split("_")[:2])) for r in rows), default=None)
            opening = [r for r in rows if sum(map(int, r["setting"].split("_")[:2])) == first]
            pred = {}
            if opening and all(r["complete"] for r in opening):
                for i in query:
                    letters = set("".join(r["domains"][i + 1] for r in opening))
                    if len(letters) == 1:
                        pred[i + 1] = next(iter(letters))
            rec["shortest_or_pending"] = first
            rec["held_predictions"] = pred
            rec["hits"] = sum(EARLY[i - 1] == ch for i, ch in pred.items())
        examples[label] = library
        print(name, label, rec["total"], flush=True)
    if plant:
        p, q = map(len, plant["shifts"])
        idx = next(i for i, cfg in enumerate(CFG) if cfg.label == plant["layers"])
        same = next(
            r for r in out["primary"]["survivors_or_pending"] if r["setting"] == f"{p}_{q}_{idx}"
        )
        if same["complete"]:
            assert all(plant["plaintext"][i] in same["domains"][i + 1] for i in POSITIONS)
    return out, examples


def main():
    samples = cases()
    all_cases, proofs = {}, {}
    with tempfile.TemporaryDirectory(prefix="k4_h192_") as tmp:
        exe = Path(tmp) / "filter.exe"
        subprocess.run(
            ["rustc", "-C", "codegen-units=1", "-O", str(HERE / "filter.rs"), "-o", str(exe)], check=True
        )
        for name, (ct, plant) in samples.items():
            all_cases[name], proofs[name] = evaluate(exe, name, ct, plant)
    output = {"modes": [cfg.label for cfg in CFG], "samples": all_cases}
    (HERE / "results.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf8")
    (HERE / "examples.json").write_text(
        json.dumps(proofs, separators=(",", ":")) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
