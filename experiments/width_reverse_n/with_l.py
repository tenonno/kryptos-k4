"""H258　後半の情報から40 L だけを条件に加えた感度検査。"""

from random import Random

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS

from .census import SHAPE, book, distribution, histogram, read
from .common import ACTUAL, PROFILES, PUBLIC, SEED, save
from .run import archive, draw, grade


def main():
    rng = Random(SEED + 1)
    tables = {}
    results = {}
    samples = []
    for group in GROUPS:
        full = np.zeros((32, *SHAPE), dtype=np.int64)
        prior = np.zeros(SHAPE, dtype=np.int64)
        active = np.zeros_like(prior)
        for item in ITEMS:
            if item["split"] != group:
                continue
            text = read(item)
            arr, plain, extra, _ = book(text, at40=PUBLIC[66])
            full += arr
            prior += plain
            active += extra["raw"]
            draw(item, text, rng, samples, True)
        tables[group] = {}
        results[group] = {}
        for profile, (fixed, suffix) in PROFILES.items():
            if not fixed:
                continue
            tables[group][profile] = histogram(full, True, suffix).tolist()
            results[group][profile] = {
                k: distribution(histogram(x, True, suffix))
                for k, x in (
                    ("baseline", prior),
                    ("unweighted", active),
                    ("observed", full[ACTUAL]),
                )
            }
            row = results[group][profile]
            print(
                group,
                profile,
                row["unweighted"]["total"],
                row["observed"].get("top"),
                row["observed"].get("N"),
                flush=True,
            )
    grades = grade(samples, tables)
    results["control"] = {g: {p: v[p] for p in tables[g]} for g, v in grades.items()}
    save("with_l.json", results)
    save("l_tables.json.gz", tables)
    save("l_samples.json.gz", archive(samples))


if __name__ == "__main__":
    main()
