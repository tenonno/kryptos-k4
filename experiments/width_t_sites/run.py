"""H268　実物での位置順位と刻字度数を保存した並べ替え。"""

from hashlib import sha256
from random import Random

from .sites import (
    ALL,
    BASE,
    COL,
    GROUPS,
    N_SHUFFLES,
    OTHER,
    RAW,
    SEED,
    SIZES,
    cohorts,
    detail,
    encode,
    load,
    np,
    save,
    scores,
    sites,
)


def shuffle_cipher(text, seed, strict):
    use = OTHER if strict else ALL
    out = list(text)
    for a, b in zip(use, Random(seed).sample(use, len(use)), strict=True):
        out[a] = text[b]
    return "".join(out)


def above(y, obs):
    return int((y >= obs).sum())


def table_for(values):
    return {
        "mean": float(values.mean()),
        "q05_q50_q95": np.quantile(
            values, [0.05, 0.5, 0.95], method="inverted_cdf"
        ).tolist(),
    }


def histogram(v):
    vals, counts = np.unique(v, return_counts=True)
    return dict(zip(map(str, vals.tolist()), counts.tolist(), strict=True))


def compare(values, indices):
    actual = values[0, COL]
    rank = 1 + (values[:, indices] > values[:, COL, None]).sum(1)
    worst = (values[:, indices] >= values[:, COL, None]).sum(1)
    maxima = values[:, indices].max(1)
    elsewhere = values[:, [i for i in indices if i != COL]].max(1)
    return {
        "actual": float(actual),
        "rank": [int(rank[0]), int(worst[0])],
        "higher": [ALL[j] + 1 for j in indices if values[0, j] > actual],
        "equal": [ALL[j] + 1 for j in indices if values[0, j] == actual],
        "best": [ALL[j] + 1 for j in indices if values[0, j] == maxima[0]],
        "null_ge_target": above(values[1:, COL], actual),
        "null_ge_max": above(maxima[1:], actual),
        "null_ge_elsewhere": above(elsewhere[1:], actual),
        "null_rank_as_good": int((worst[1:] <= worst[0]).sum()),
        "null_rank_last": histogram(worst[1:]),
        "null_target": table_for(values[1:, COL]),
    }


def lead_scan(leads, indices):
    n = leads[:, indices].sum(1)
    return {
        "number": int(n[0]),
        "positions": [ALL[j] + 1 for j in indices if leads[0, j]],
        "null_ge": above(n[1:], n[0]),
        "null_counts": histogram(n[1:]),
        "null": table_for(n[1:]),
    }


def by_suffix(rows, indices):
    suffixes = sorted({rows[j]["right"][:3] for j in indices})
    summary = {}
    for suffix in suffixes:
        selected = [j for j in indices if rows[j]["right"].startswith(suffix)]
        info = {
            "sites": [ALL[j] + 1 for j in selected],
            "both_T": [
                ALL[j] + 1
                for j in selected
                if all(rows[j][g]["margin"] > 0 for g in GROUPS)
            ],
        }
        for g in GROUPS:
            info[g] = {}
            for field in ("all", "left", "right"):
                values = [
                    rows[j][g] if field == "all" else rows[j][g][field]
                    for j in selected
                ]
                info[g][field] = {
                    "mean": float(np.mean([v["T"] for v in values])),
                    "lead_T": sum(v["margin"] > 0 for v in values),
                }
        summary[suffix] = info
    return summary


def main():
    check = load(BASE / "results.json")
    data = {
        "seed": SEED,
        "shuffles": N_SHUFFLES,
        "split": list(GROUPS),
        "sha256": {},
    }
    site_data = {}
    for scope, radius in SIZES.items():
        points = sites(radius)
        rows = site_data[scope] = detail(points)
        sets = cohorts(points)
        assert len(sets["full"]) == (46 if scope == "short" else 28)
        out = data[scope] = {}
        for g in GROUPS:
            assert rows[COL][g]["weights"] == check[g][scope]["weights"]
        for strict in (False, True):
            raw = [RAW] + [
                shuffle_cipher(RAW, SEED * 100000 + 2 * i + int(strict), strict)
                for i in range(N_SHUFFLES)
            ]
            digest = sha256("".join(raw[1:]).encode()).hexdigest()
            assert data["sha256"].setdefault(str(int(strict)), digest) == digest
            ciphers = encode(raw)
            leads = {}
            for g in GROUPS:
                mass, gap, _ = scores(ciphers, points, g, strict)
                leads[g] = gap > 0
                for cohort, indices in sets.items():
                    if (cohort == "strict") != strict:
                        continue
                    item = out.setdefault(cohort, {"n": len(indices)})
                    assert all(rows[j][g]["T"] == mass[0, j] for j in indices)
                    item[g] = {
                        "lead_T": lead_scan(leads[g], indices),
                        "T": compare(mass, indices),
                        "margin": compare(gap, indices),
                    }
            both = np.logical_and(*leads.values())
            for cohort, indices in sets.items():
                if (cohort == "strict") != strict:
                    continue
                item = out[cohort]
                item["both"] = lead_scan(both, indices)
                if cohort in ("strict", "full"):
                    item["next3"] = by_suffix(rows, indices)
                print(
                    scope,
                    cohort,
                    len(indices),
                    item["both"]["positions"],
                    [
                        (g, item[g]["T"]["rank"], item[g]["T"]["null_ge_target"])
                        for g in GROUPS
                    ],
                    flush=True,
                )
    save("locations.json", site_data)
    save("results.json", data)


if __name__ == "__main__":
    main()
