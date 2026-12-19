"""公開情報を段階ごとに切り離して採点し、同じ試料の並べ替えと比べる。"""

import subprocess
from hashlib import sha256
from math import isfinite
from statistics import median

import numpy as np

from .dataset import AZ, BACK, CORE, FOCUS, FRONT, HERE, LIMIT, MODES, REPS, N, inputs

EPS = 1e-10


def compile_engine(exe):
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "codegen-units=1",
            "-O",
            str(HERE / "engine.rs"),
            "-o",
            str(exe),
        ],
        check=True,
    )


def batch(exe, cases, start, n, opened):
    flags, labels = bytearray([255] * N), bytearray([255] * N)
    for group, indices in enumerate((CORE, FOCUS, FRONT, BACK) if opened else (CORE,)):
        for i in indices:
            flags[i] = group
            if group >= 2:
                labels[i] = AZ.index(indices[i])
    raw = bytearray([int(opened)]) + (n + 1).to_bytes(4, "little") + flags + labels
    for number, cipher in enumerate(cases, start):
        raw.extend(inputs(cipher, number, n, opened))
    data = subprocess.check_output([str(exe)], input=bytes(raw))
    return np.frombuffer(data, dtype="<f8").reshape(
        len(cases), n + 1, LIMIT, len(MODES) if opened else 2
    )


def measures(values, w):
    main = values[0, w - 1]
    assert isfinite(main)
    noise = values[1:]
    peak = noise.max(axis=1)
    z = noise[:, w - 1]
    others = np.delete(values, w - 1, axis=1)
    return {
        "log": float(main),
        "rank": 1 + int((others[0] > main + EPS).sum()),
        "tie": int((abs(others[0] - main) <= EPS).sum()),
        "at_least": int((z >= main - EPS).sum()),
        "ties": int((abs(z - main) <= EPS).sum()),
        "max_at_least": int((peak >= main - EPS).sum()),
        "null_leads": int((z > others[1:].max(axis=1) + EPS).sum()),
        "null_median": float(np.median(z)),
    }


def summarize(values, w):
    rows = {}
    for k, name in enumerate(MODES[: values.shape[-1]]):
        group = values[:, :, k]
        rows[name] = measures(group, w) | {
            "widths": [float(x) if isfinite(x) else None for x in group[0]],
            "at_least_by_width": [
                int((group[1:, j] >= base - EPS).sum()) if isfinite(base) else None
                for j, base in enumerate(group[0])
            ],
        }
    return {"tests": rows, "blind_digest": sha256(values[:, :, :2].tobytes()).hexdigest()}


def leading(row):
    return row["rank"] == 1 and row["tie"] == 0


def consolidate(cases):
    out = {}
    for name in cases[0]["tests"]:
        rows = [a["tests"][name] for a in cases]
        scores = [r["log"] for r in rows]
        out[name] = {
            "median_log": median(scores),
            "median_null_log": median(r["null_median"] for r in rows),
            "strict_wins": sum(REPS - r["at_least"] for r in rows),
            "tied": sum(r["ties"] for r in rows),
            "top_percent": sum(r["at_least"] == 0 for r in rows),
            "single_first": sum(leading(r) for r in rows),
            "shuffle_first": sum(r["null_leads"] for r in rows),
            "criterion": sum(leading(r) and r["max_at_least"] == 0 for r in rows),
            "median_rank": median(r["rank"] + 0.5 * r["tie"] for r in rows),
        }
    shifts = [s for e in cases for s in e["planted"]]
    return {
        "cases": len(cases),
        "permutations": len(cases) * REPS,
        "columns": len(shifts),
        "true_top": sum(s["top"] for s in shifts),
        "mean_weight": sum(s["weight"] for s in shifts) / len(shifts),
        "tests": out,
    }
