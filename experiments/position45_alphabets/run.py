"""刻字表の順序だけを変え、共通平文表と周期鍵の全解で残る予測を集計する。"""

import json
import re
import tempfile
import time
from math import factorial
from pathlib import Path
from random import Random

from experiments.position45_tableau import run as base
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SEED = 17645
FRONT, HELD = [dict(enumerate(word, start)) for start, word in sorted(CRIBS.items())]
SITES = (13, 36, 42, 44, 45, 46, 78, 93, 94)
np = base.np


def alphabets():
    data = build_k123_payload()
    words = [(s, data[s]["key"]) for s in ("k1", "k2")]
    for s in ("k1", "k2", "k3"):
        tokens = re.findall("[A-Z]{6,}", data[s]["readable_plaintext"])
        for direction in (tokens, reversed(tokens)):
            words.extend((s, x) for x in list(dict.fromkeys(direction))[:3])
    tables = {AZ: ("reference", "STD"), KP: ("reference", "KRYPTOS")}
    for source, token in words:
        alphabet = "".join(dict.fromkeys(token + AZ))
        tables.setdefault(alphabet, (source, token))
    return {name: {"source": s, "output": alpha} for alpha, (s, name) in tables.items()}


def inputs(tables, plain):
    rng = Random(SEED)
    samples = {"real": {"cipher": CT}}
    for p, label in zip((8, 13, 16), rng.sample(list(tables)[2:], 3)):
        alpha = "".join(rng.sample(AZ, len(AZ)))
        out = tables[label]["output"]
        key = [0] + [rng.randrange(len(AZ)) for _ in range(p - 1)]
        ct = "".join(out[(alpha.index(x) + key[i % p]) % len(AZ)] for i, x in enumerate(plain))
        samples[f"positive{p}"] = {
            "cipher": ct,
            "table": label,
            "planted": {
                "plaintext": plain,
                "input": alpha,
                "output": out,
                "key": key,
                "operation": "add",
                "direction": "forward",
                "first_phase": 1,
            },
        }
    for name, data in list(samples.items()):
        chars = list(data["cipher"])
        for a, b in zip(base.HIDDEN, rng.sample(base.HIDDEN, len(base.HIDDEN))):
            chars[a] = data["cipher"][b]
        samples["shuffle_" + name] = {"cipher": "".join(chars)}
    return samples


def early(visible, p):
    """前半を使った保留試験。後半の正解は一意な予測を集め終えてから見る。"""
    if not base.consistent(visible, FRONT, p):
        return None
    calls = {}
    for i in HELD:
        choices = [c for c in AZ if base.consistent(visible, FRONT | {i: c}, p)]
        assert choices
        if len(choices) == 1:
            calls[i + 1] = choices[0]
    return {"calls": calls, "hits": sum(HELD[i - 1] == x for i, x in calls.items())}


def relations(codes, keys, inv, p):
    _, flags, pairs = base.joint(codes, keys, inv, p)
    a, b, c, d, e = [(codes[i - 1] - keys[:, (i - 1) % p]) % len(AZ) for i in (45, 46, 78, 93, 94)]
    return {
        "first": int((a == d).sum()),
        "second": int((b == e).sum()),
        "second_three": int(((b == c) & (b == e)).sum()),
        "both": flags["both"],
        "all": int(((a == d) & (b == e) & (b == c)).sum()),
        "pairs": sorted(pairs["both"]),
    }


def analyze(ct, tables, tmp, exe, weights, save):
    used = 0.0
    records = {}
    for name, table in tables.items():
        out = table["output"]
        codes = np.array([out.index(c) for c in ct], dtype=np.int16)
        # 既存のH171で使う文字表に同じ番号を載せ替える。得点は標準英字順。
        proxy = "".join(KP[i] for i in codes)
        visible = [int(a) if i in PUBLIC else 0 for i, a in enumerate(codes)]
        mask = np.asarray(visible, dtype=np.int16)
        front, failures, fits = {}, {}, {}
        records[name] = {"front": front, "failures": failures, "fits": fits}
        for p in range(1, 17):
            held = early(visible, p)
            if held is not None:
                front[p] = held
            if base.phases(mask, p) is None:
                failures[p] = "cycle"
                continue
            keys, inv = base.enumerate_keys(mask, p)[0]
            if not len(keys):
                failures[p] = "collision"
                continue
            assert held is not None and held["hits"] == len(held["calls"])
            domains = base.domains(codes, keys, inv)
            eq = relations(codes, keys, inv, p)
            if not save:
                eq["pairs"] = len(eq["pairs"])
            row = {
                "keys": len(keys),
                "completions": len(keys) * factorial(len(base.OTHER)),
                "domains": domains if save else {i: domains[i] for i in SITES},
                "forced": {i: x for i, x in domains.items() if len(x) == 1},
                "equality": eq,
            }
            if save:
                witness = base.sample(proxy, keys, inv, 0)
                witness["output"] = out
                row["example"] = witness
            start = time.monotonic()
            decision = base.english(tmp, exe, codes, proxy, keys, inv, p, weights, base.LIMIT - used)
            used += time.monotonic() - start
            if decision["hit"]:
                decision["hit"]["sample"]["output"] = out
            row["english"] = decision
            fits[p] = row
    return records


def summarize(records, save):
    groups = {}
    for name, data in records.items():
        for p, row in data["fits"].items():
            groups.setdefault(str(p), []).append((name, row))
            groups.setdefault("all", []).append((name, row))
    summary = {}
    for group, entries in groups.items():
        rows = [r for _, r in entries]
        stats = {
            "tables": len({k for k, _ in entries}),
            "cases": len(rows),
            "keys": sum(r["keys"] for r in rows),
            "completions": sum(r["completions"] for r in rows),
            "untested": sum(not r["english"]["decided"] for r in rows),
            "hit_cases": sum(r["english"]["hit"] is not None for r in rows),
            "english_keys": sum(r["english"]["tested"] for r in rows),
        }
        if save:
            for label, op in (("union", set.union), ("intersection", set.intersection)):
                stats[label] = {
                    i: "".join(sorted(op(*(set(r["domains"][i]) for r in rows))))
                    for i in rows[0]["domains"]
                }
                stats[label + "_pairs"] = sorted(op(*(set(r["equality"]["pairs"]) for r in rows)))
            stats["forced"] = {i: c for i, c in stats["union"].items() if len(c) == 1}
            stats["equality"] = {
                k: sum(r["equality"][k] for r in rows) for k in rows[0]["equality"] if k != "pairs"
            }
        summary[group] = stats
    return summary


def main():
    tables = alphabets()
    weights = base.coefficients()
    first, plain = base.boundary(weights)
    cases = inputs(tables, plain)
    print("表", list(tables), flush=True)
    with tempfile.TemporaryDirectory(prefix="k4_h176_") as work:
        tmp = Path(work)
        exe = base.prepare(tmp, weights)
        for name, data in cases.items():
            save = name == "real"
            data["results"] = analyze(data["cipher"], tables, tmp, exe, weights, save)
            summary = summarize(data["results"], save)
            data["summary"] = summary
            print(
                name,
                {g: (v["tables"], v["keys"], v["hit_cases"], v["untested"]) for g, v in summary.items()},
                flush=True,
            )
    report = {
        "seed": SEED,
        "seconds": base.LIMIT,
        "target": base.GOAL,
        "boundary_start": first + 1,
        "tables": tables,
        "samples": cases,
    }
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
