"""H238 実物と陰性を盲検と同じ計算量で比較し、独立乱数で精度のみ検査。"""

import gzip
import json
from random import Random

import numpy as np

from experiments.width_reverse.run import CODE
from experiments.width_sequential.runner import (
    AZ,
    HERE,
    PARTICLES,
    QUERIES,
    REPEAT,
    SEED,
    STYLES,
    aggregate,
    diagnose,
    estimate,
    material,
    shuffle,
)
from experiments.width_sequential.verify import baseline


def summarize(values):
    mean, hist = aggregate(values)
    scores = values[0, :, :, 0]
    return {
        style: {
            "z": scores[j].tolist(),
            "mean": float(mean[0, j]),
            "relative_se": float(scores[j].std(ddof=1) / np.sqrt(scores.shape[1]) / mean[0, j]),
            "marginal": {
                "=".join(map(str, q)): dict(zip(AZ, hist[0, j, k].tolist(), strict=True))
                for k, q in enumerate(QUERIES)
            },
        }
        for j, style in enumerate(STYLES)
    }


def main():
    model, _ = material()
    screening = json.loads((HERE / "screen.json").read_text())
    assert (screening["particles"], screening["repetitions"]) == (PARTICLES, REPEAT)
    assert json.loads((HERE / "verification.json").read_text())["checked"] == 144
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        bank = json.load(f)
    rng = Random(SEED + 1)
    codes = [CODE] + [shuffle(CODE, rng) for _ in range(999)]
    values = []
    for start in range(0, len(codes), 100):
        values.append(estimate(model, codes[start : start + 100], SEED * 200000 + start * 4000))
        print(start + 100, flush=True)
    v = np.concatenate(values)
    base = baseline(CODE, model)
    mean, hist = aggregate(v)
    result = {
        "actual": summarize(v),
        "baseline": base,
        "all_relative_se": diagnose(v[:, :, :, 0]),
        "control_scores": mean[1:].tolist(),
        "ranks": (mean >= mean[:1]).sum(0).tolist(),
        "ratios": (mean[0] / base).tolist(),
        "odd_even_preserved": True,
    }
    result["top_rank"] = {}
    for k, q in enumerate(QUERIES):
        key = "=".join(map(str, q))
        best = hist[0, :, k].argmax(1)
        focus = hist[:, np.arange(len(STYLES)), k, best]
        if len(q) > 1:
            focus = hist[:, :, k].sum(-1)
        result["top_rank"][key] = {
            "letter": [AZ[t] for t in best],
            "value": focus[0].tolist(),
            "rank": (focus >= focus[:1]).sum(0).tolist(),
        }
    large = [CODE] + [item["code"] for item in bank if item["index"] == 0]
    check = estimate(model, large, SEED * 300000, particles=32768, repeat=16)
    result.update(
        refined=summarize(check),
        check_mean=aggregate(check)[0].tolist(),
        check_relative_se=diagnose(check[:, :, :, 0]),
    )
    print("base", base, "ratios", result["ratios"], "ranks", result["ranks"])
    print("refined", result["check_mean"][0], flush=True)
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
