"""H276　入力ごとに同じ予算で推定し、各試行の実現例を保存する。"""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

from experiments.width_clock_remote.experiment import (
    AZ,
    CT,
    HYP,
    MODES,
    NEG,
    PARTICLES,
    REPS,
    RULE,
    SEED,
    Engine,
    compile_engine,
    evaluate,
    sample_group,
    write_gz,
)
from experiments.width_clock_remote.plants import generate


def run_group(batch):
    inputs = [{k: r[k] for k in ("code", "seed")} for r in batch]
    records = iter(evaluate(inputs))
    for row in batch:
        e = Engine(row["code"], 9)
        estimates = {}
        for name in HYP:
            answer = {}
            for mode, reps in zip(MODES, next(records), strict=True):
                hits = []
                for v, pt, d in reps:
                    if v is None:
                        hits.append(None)
                        continue
                    proof = e.encode(pt, [AZ.index(x) for x in d])
                    assert RULE.accepts(proof)
                    hits.append([v, proof])
                answer[mode] = hits
            estimates[name] = answer
        row["samples"] = estimates
    assert next(records, None) is None
    return batch


def main():
    start = perf_counter()
    compile_engine()
    plants = list(generate())
    assert len(plants) == 18
    rows = sample_group("real", CT, NEG, SEED)
    for i, p in enumerate(plants):
        rows.extend(sample_group(f"plant{i:02}", p["code"], 1, SEED + 1 + i))
    print("開始", len(rows), len(HYP), len(MODES), PARTICLES, REPS, flush=True)
    completed = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for batch in pool.map(run_group, [rows[i : i + 2] for i in range(0, len(rows), 2)]):
            completed.extend(batch)
            if len(completed) % 20 == 0 or len(completed) == len(rows):
                print("処理済み", len(completed), round(perf_counter() - start, 2), flush=True)
    write_gz(
        "samples.json.gz", {"plants": plants, "cases": completed, "particles": PARTICLES, "reps": REPS}
    )


if __name__ == "__main__":
    main()
