"""H235　二字組を越える英字遷移を用い、中央の刻字を除いて両開始を比較する。"""

import gzip
import json
import math
import os
import subprocess
import tempfile
from bisect import bisect_left, bisect_right
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from experiments.anchors_pair_weight.likelihood import data, models
from experiments.anchors_pair_weight.trials import encrypt
from experiments.anchors_replication.restore import ITEMS, clean_to_alpha, path
from k4.data import CRIB_CHARS, CRIB_MASK, K4_CIPHERTEXT, STD_ALPHABET

HERE = Path(__file__).resolve().parent
SEED = 23514
PARTICLES = 2048
REAL_NEGATIVES = 1999
PER_BOOK = 16
PRECISION = 64
HIGH = 32768
WATCH = (14, 15, 35, 46, 60, 78, 7, 47, 79)
EVENTS = (
    "14=34",
    "15=35",
    "46=78",
    "47=79",
    "46=60=78",
    "7=47=79",
    "14:15=34:35",
    "46:47=78:79",
    "60=78",
    "7=79",
    "both_pairs",
)
RUNS = {"blind": (35, 46), "edges": (36, 45)}
N = len(K4_CIPHERTEXT)
LOG10 = math.log(10)


def make_cases(pair_models):
    rng = Random(SEED)
    pairs = [[], []]
    for rec in ITEMS:
        text = clean_to_alpha(path(rec).read_bytes().decode("utf8", errors="replace"))
        assert sha256(text.encode()).hexdigest() == rec["alpha_sha256"]
        for i in sorted(rng.sample(range(0, len(text) - N + 1, N), PER_BOOK)):
            pt = "".join(CRIB_CHARS.get(k, x) for k, x in enumerate(text[i : i + N]))
            for d, model in enumerate(pair_models):
                case = encrypt(model, rng, pt)
                case.update(source=[rec["pg_id"], i + 1], group=rec["split"])
                pairs[d].append(case)
    assert len(pairs[0]) == len(pairs[1]) == 768
    return pairs


def hide(ct, limits):
    lo, hi = limits
    return ct[: lo - 1] + "?" * (hi - lo + 1) + ct[hi:]


def panels(cases, name):
    rng = Random(SEED + 1 + list(RUNS).index(name))
    real = hide(K4_CIPHERTEXT, RUNS[name])
    free = [i for i, x in enumerate(real) if i not in CRIB_CHARS and x != "?"]

    def reorder(ct):
        chars = list(ct)
        for i, j in zip(free, rng.sample(free, len(free)), strict=True):
            chars[i] = ct[j]
        return "".join(chars)

    groups = {
        "real": [real],
        "real_null": [reorder(real) for _ in range(REAL_NEGATIVES)],
    }
    for d, rows in enumerate(cases, 1):
        pts = [hide(e["cipher"], RUNS[name]) for e in rows]
        groups[f"start{d}"] = pts
        groups[f"null{d}"] = [reorder(x) for x in pts]
    return groups


def compile_filter(tmp):
    out = Path(tmp) / "filter.exe"
    subprocess.run(
        [
            "rustc",
            "-C",
            "opt-level=3",
            "-C",
            "codegen-units=1",
            str(HERE / "filter.rs"),
            "-o",
            str(out),
        ],
        check=True,
        cwd=tmp,
    )
    return out


def execute(exe, counts, pair_models, jobs):
    src = [
        CRIB_MASK,
        " ".join(map(str, counts)),
        " ".join(str(math.log(float(m.pinned))) for m in pair_models),
    ]
    for key, n, d, detail, ct in jobs:
        src.append(f"{key} {n} {d} {int(detail)} {ct}")
    completed = subprocess.run(
        [exe], check=False, input="\n".join(src) + "\n", text=True, capture_output=True
    )
    if completed.returncode:
        raise RuntimeError(completed.stderr)
    rows = []
    for line in completed.stdout.splitlines():
        state, score, reps, renew, *extra = line.split()
        rows.append(
            (state, float(score), int(reps), int(renew), list(map(float, extra)))
        )
    assert len(rows) == len(jobs)
    return rows


def fold(rows):
    result = {}
    for state, score, reps, renew, _ in rows:
        result[state] = result.get(state, 0) + 1
    return result


def diff(row):
    a, b = row
    return b[1] - a[1]


def rank(val, pool):
    if math.isnan(val):
        return None
    p = len(pool)
    return [
        (1 + bisect_right(pool, val)) / (1 + p),
        (1 + p - bisect_left(pool, val)) / (1 + p),
    ]


def compare(rows, chosen, pool):
    stats = Counter(
        n=len(rows), valid=0, won=0, ten=0, wrong_ten=0, selected=0, wrong_selected=0
    )
    for row in rows:
        val = diff(row)
        if math.isnan(val):
            continue
        delta = val if chosen == 1 else -val
        stats["valid"] += 1
        stats["won"] += int(delta > 0)
        stats["ten"] += int(delta >= LOG10)
        stats["wrong_ten"] += int(delta <= -LOG10)
        p = rank(val, pool)
        stats["selected"] += int(delta >= LOG10 and p[chosen] <= 0.005)
        stats["wrong_selected"] += int(delta <= -LOG10 and p[1 - chosen] <= 0.005)
    return dict(stats)


def serialize(row):
    return [
        {"status": s, "likelihood": math.exp(v), "repeats": r, "resamples": k}
        for s, v, r, k, _ in row
    ]


def counts_only(rows, real, index):
    # 実物を見てからの内訳。どちらも同数のときは勝ちに含めない。
    actual = (real[0][2], real[1][2])
    tally = Counter(
        n=len(rows), won=0, ties=0, wrong=0, same_as_actual=0, score_wins_ties=0
    )
    for row in rows:
        a, b = row[index][2], row[1 - index][2]
        tally["same_as_actual"] += int((row[0][2], row[1][2]) == actual)
        if a == b:
            tally["ties"] += 1
            tally["score_wins_ties"] += int(row[index][1] > row[1 - index][1])
        elif a > b:
            tally["won"] += 1
        else:
            tally["wrong"] += 1
    return dict(tally)


def summarize(groups, observed, hashes):
    real = groups["real"][0]
    sparse = sum(x[2] for x in real)

    def pool(rows):
        return sorted(diff(r) for r in rows if not math.isnan(diff(r)))

    real_rank = pool(groups["real_null"])
    synth_rank = pool(groups["null1"] + groups["null2"])
    finite_real = list(filter(math.isfinite, real_rank))
    finite_synth = list(filter(math.isfinite, synth_rank))
    out = {
        "sha256": hashes,
        "actual": serialize(real),
        "ratio": math.exp(diff(real)),
        "tails": rank(diff(real), real_rank),
        "real_null_valid": len(real_rank),
        "synthetic_null_valid": len(synth_rank),
        "conditional_finite": {
            "tails": rank(diff(real), finite_real),
            "actual_pool": [
                real_rank.count(-math.inf),
                len(finite_real),
                real_rank.count(math.inf),
            ],
            "synthetic_pool": [
                synth_rank.count(-math.inf),
                len(finite_synth),
                synth_rank.count(math.inf),
            ],
        },
        "sparse_limit": sparse,
        "groups": {},
    }
    for label, rows in groups.items():
        if label == "real":
            continue
        index = 1 if label.endswith("2") else 0
        controls = real_rank if label == "real_null" else synth_rank
        finite_controls = finite_real if label == "real_null" else finite_synth
        sparse_rows = [r for r in rows if sum(z[2] for z in r) <= sparse]
        stats = {
            "alignment": index + 1,
            "total": compare(rows, index, controls),
            "sparse": compare(sparse_rows, index, controls),
            "counts_only": counts_only(rows, real, index),
            "counts_only_sparse": counts_only(sparse_rows, real, index),
            "conditional_finite": compare(
                [r for r in rows if math.isfinite(diff(r))], index, finite_controls
            ),
            "conditional_sparse": compare(
                [r for r in sparse_rows if math.isfinite(diff(r))],
                index,
                finite_controls,
            ),
            "status_by_alignment": [fold([r[d] for r in rows]) for d in (0, 1)],
            "likelihood_no_higher": [
                sum(r[d][1] <= real[d][1] for r in rows) for d in (0, 1)
            ],
            "repeats_total": dict(Counter(sum(z[2] for z in r) for r in rows)),
            "repeats_by_alignment": [
                dict(Counter(r[d][2] for r in rows)) for d in (0, 1)
            ],
        }
        if label.startswith("start"):
            stats["by_corpus"] = {
                key: compare(
                    [
                        r
                        for r, e in zip(rows, observed[index], strict=True)
                        if e["group"] == key
                    ],
                    index,
                    controls,
                )
                for key in ("test_pt", "test_key")
            }
        out["groups"][label] = stats
    return out


def precision(measurements):
    out = []
    for rows in measurements:
        assert all(r[0] == "ok" for r in rows)
        weights = np.array([math.exp(r[1]) for r in rows])
        h = np.array([r[4] for r in rows])
        assert h.shape == (len(rows), len(EVENTS) + len(WATCH) * len(STD_ALPHABET))
        avg = weights @ h / weights.sum()
        se = np.std(weights[:, None] * (h - avg), axis=0, ddof=1) / (
            weights.mean() * math.sqrt(len(weights))
        )
        values = dict(zip(EVENTS, avg[: len(EVENTS)].tolist(), strict=True))
        errors = dict(zip(EVENTS, se[: len(EVENTS)].tolist(), strict=True))
        positions = {}
        for i, k in enumerate(WATCH):
            a = len(EVENTS) + i * 26
            p = avg[a : a + 26]
            assert np.isclose(p.sum(), 1.0)
            positions[k] = {
                "p": dict(zip(STD_ALPHABET, p.tolist(), strict=True)),
                "se": dict(zip(STD_ALPHABET, se[a : a + 26].tolist(), strict=True)),
            }
        out.append(
            {
                "likelihood": float(weights.mean()),
                "se": float(weights.std(ddof=1) / math.sqrt(len(weights))),
                "events": values,
                "event_se": errors,
                "positions": positions,
            }
        )
    a, b = out
    ratio = b["likelihood"] / a["likelihood"]
    return {
        "start": out,
        "ratio": ratio,
        "se": ratio * math.hypot(a["se"] / a["likelihood"], b["se"] / b["likelihood"]),
    }


def main():
    counts, train, _ = data()
    pair_models = models(counts)["full"]
    cases = make_cases(pair_models)
    examples = {
        "seed": SEED,
        "alphabet": STD_ALPHABET,
        "order": "AA, AB, ..., ZZ",
        "first_position": 1,
        "initial_state": "stateless",
        "trials": cases,
    }
    (HERE / "examples.json.gz").write_bytes(
        gzip.compress(json.dumps(examples, separators=(",", ":")).encode(), mtime=0)
    )
    report = {
        "seed": SEED,
        "particles": PARTICLES,
        "precision": [PRECISION, HIGH],
        "training": train,
        "runs": {},
    }
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        exe = compile_filter(tmp)
        for j, name in enumerate(RUNS):
            print(name, "begin", flush=True)
            texts = panels(cases, name)
            rng = Random(SEED + 10 + j)
            jobs = [
                (rng.getrandbits(64), PARTICLES, d, False, ct)
                for samples in texts.values()
                for ct in samples
                for d in (0, 1)
            ]
            measured = execute(exe, counts, pair_models, jobs)
            indexed = iter(measured)
            groups = {
                k: [(next(indexed), next(indexed)) for _ in v] for k, v in texts.items()
            }
            hashes = {
                k: sha256("".join(v).encode()).hexdigest() for k, v in texts.items()
            }
            out = summarize(groups, cases, hashes)
            print(name, out["actual"], out["ratio"], out["tails"], flush=True)
            rng = Random(SEED + 20 + j)
            jobs = [
                (rng.getrandbits(64), HIGH, d, True, texts["real"][0])
                for d in (0, 1)
                for _ in range(PRECISION)
            ]
            rows = execute(exe, counts, pair_models, jobs)
            out["precision"] = precision([rows[:PRECISION], rows[PRECISION:]])
            print(
                name,
                "precision",
                out["precision"]["ratio"],
                out["precision"]["se"],
                flush=True,
            )
            p = out["precision"]["ratio"]
            out["precision"]["tails"] = rank(
                math.log(p),
                sorted(diff(r) for r in groups["real_null"] if not math.isnan(diff(r))),
            )
            report["runs"][name] = out
    report["predict_35_46"] = [
        report["runs"]["edges"]["precision"]["start"][d]["likelihood"]
        / report["runs"]["blind"]["precision"]["start"][d]["likelihood"]
        / (len(STD_ALPHABET) ** 2)
        for d in (0, 1)
    ]
    (HERE / "results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    main()
