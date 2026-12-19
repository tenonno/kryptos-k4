"""H251　固定した比較手順と同じ温度・掃引数で全試料を実行。"""

import gzip
import json
from random import Random
from time import perf_counter

import numpy as np

from experiments.width_domains.filters import draw
from experiments.width_sampler.runner import (
    AZ,
    CT,
    FULL,
    HERE,
    SEED,
    STYLES,
    Design,
    U,
    compile_engine,
    fixtures,
    material,
)

STEPS = 32
BURN = 1024
COUNT = 8192


def summarize(records):
    spec = json.loads((HERE.parent / "width_domains" / "results.json").read_text())["actual"]
    summary = {}
    for style in STYLES:
        rows = [r for r in records if r["style"] == style]
        actual = [r for r in rows if r["kind"] == "actual"]
        if not actual:
            continue
        trials = [r for r in rows if r["kind"] == "shuffle"]
        relaxed = [r for r in rows if r["kind"] == "relaxed"]
        synth = [r for r in rows if r["kind"] == "synthetic"]
        neg = {r["index"]: r for r in rows if r["kind"] == "mixed"}
        synth = [r for r in synth if r["index"] in neg]
        val = [r["logZ"] for r in actual]
        prob = [r["A"] for r in actual]
        m = np.mean([r["marginals"] for r in actual], axis=0)
        pair = np.mean([r["pairs"] for r in actual], axis=0) / COUNT
        right = sum(r["best41"] == r["true41"] for r in synth)
        ctr = sum(neg[r["index"]]["best41"] == r["true41"] for r in synth)

        def name(i):
            return AZ[i // 26] + AZ[i % 26]

        q = {
            "logZ": val,
            "A": prob,
            "difference_A": max(prob) - min(prob),
            "difference_score": max(val) - min(val),
            "marginal": {
                i + 1: dict(zip(AZ, h.tolist(), strict=True)) for i, h in zip(U, m, strict=True)
            },
            "pair45": {
                name(i): float(pair[i])
                for i in sorted(range(676), key=lambda k: -pair[k])
                if pair[i] > 0 or name(i) in ("IN", "HA")
            },
            "peak": max(r["peak"] for r in actual),
            "exchange_min": min(min(r["exchange"]) for r in actual),
            "coarse_diff": max(abs(r["logZ"] - r["coarse"]) for r in actual),
            "negative": [r["logZ"] for r in trials],
            "higher": sum(r["logZ"] >= val[0] for r in trials),
            "synth": {
                "n": len(synth),
                "wins": sum(r["logZ"] > neg[r["index"]]["logZ"] for r in synth),
                "correct": right,
                "negative_correct": ctr,
                "fixed41": sum(r["fixed"] for r in synth),
                "free_correct": sum(not r["fixed"] and r["best41"] == r["true41"] for r in synth),
            },
        }
        if relaxed:
            reg = spec[style]
            ref = np.array([[reg["marginal"][str(i + 1)][x] for x in AZ] for i in U])
            rerr = np.mean([r["marginals"] for r in relaxed], axis=0) - ref
            q.update(
                relaxed={
                    "n": len(relaxed),
                    "A": [r["A"] for r in relaxed],
                    "target_A": float(ref[U.index(40), 0]),
                    "logZ": [r["logZ"] for r in relaxed],
                    "true": float(np.log(reg["score"])),
                    "max_error": float(abs(rerr).max()),
                    "mean_tv": float(abs(rerr).sum(axis=1).mean() / 2),
                }
            )
        summary[style] = q
    return summary


def write(records):
    dest = HERE / "samples.json.gz"
    path = dest.with_suffix(".tmp")
    with gzip.GzipFile(filename=str(path), mode="wb", mtime=0) as f:
        f.write(json.dumps(records, separators=(",", ":")).encode())
    path.replace(dest)
    result = summarize(records)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


def design_runs():
    for kind, n in (("actual", 4), ("relaxed", 2), ("shuffle", 19)):
        for j in range(n):
            for s in STYLES:
                yield kind, j, s, None, None
    for index, entry in fixtures():
        for kind in ("synthetic", "mixed"):
            yield kind, 0, entry["style"], index, entry


def main():
    compile_engine()
    model, _ = material()
    designs = {s: Design(CT, s, model) for s in STYLES}
    start = perf_counter()
    records = []
    for k, (kind, j, style, idx, e) in enumerate(design_runs()):
        seed = SEED * 1000 + k
        if e is None:
            d = designs[style]
        elif kind == "synthetic":
            d = Design(e["cipher"], style, model)
        order = FULL if kind not in ("mixed", "shuffle") else draw(d.code, d.bins, Random(seed))
        arg = {"style": style, "kind": kind, "rep": j, "index": idx, "order": [v + 1 for v in order]}
        result = d.sample(seed, STEPS, BURN, COUNT, order, kind == "relaxed")
        if e is not None:
            arg.update(true41=e["plain"][40], fixed=len(d.allowed[40]) == 1)
        records.append({**arg, **result})
        if k < 18 or k % 6 == 5:
            print(
                k,
                kind,
                style,
                round(result["logZ"], 3),
                round(result["A"], 3),
                round(perf_counter() - start),
                flush=True,
            )
        if k % 3 == 2:
            write(records)
    write(records)
    print(len(records), perf_counter() - start)


if __name__ == "__main__":
    main()
