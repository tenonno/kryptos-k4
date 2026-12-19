"""H238 計算器への入力。公開語と除外位置を明示し、伏せた場所の刻字は送らない。"""

import gzip
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from random import Random

import numpy as np

from experiments.position36_language.run import load_data
from experiments.width_reverse.run import AZ, B, N, P, generate

HERE = Path(__file__).resolve().parent
BIN = HERE.parents[1] / "target" / ("h238.exe" if os.name == "nt" else "h238")
SEED = 23809
STYLES = {"small9": (9, 3), "free9": (9, 13), "fixed16": (16, 0), "parity": (0, 13)}
LIVE = tuple(i for i in range(N) if i not in B and not 21 <= i <= 45)
TARGETS = (14, 15, 60, 78, 7, 47, 79, 53, 88, 97)
QUERIES = [(i,) for i in TARGETS] + [(60, 78), (7, 47, 79), (47, 79), (7, 79)]
PARTICLES = 8192
REPEAT = 8


def compile_engine():
    BIN.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "rustc",
            "--edition",
            "2021",
            "-C",
            "opt-level=3",
            "-C",
            "target-cpu=native",
            str(HERE / "engine.rs"),
            "-o",
            str(BIN),
        ],
        check=True,
    )


def material():
    pi, trans, records = load_data()
    return np.vstack([trans, pi]), records


def render(code, known=B, live=LIVE):
    mask = set(known) | set(live)
    return "".join(AZ[code[i]] if i in mask else "-" for i in range(N)), "".join(
        known.get(i, "-") for i in range(N)
    )


def execute(model, entries, queries=QUERIES, particles=PARTICLES, repeat=REPEAT, workers=2):
    # 各項は (刻字と既知平文, (幅,送り上限), 乱数種)
    head = " ".join(str(float(x)) for x in model.ravel())
    tail = str(len(queries)) + " " + " ".join(",".join(map(str, seq)) for seq in queries)

    def part(batch):
        lines = [head]
        for (ct, known), (w, l), seed in batch:
            lines.extend(f"{particles} {seed + k} {w} {l} {ct} {known} {tail}" for k in range(repeat))
        data = subprocess.run(
            [str(BIN)], input="\n".join(lines).encode(), capture_output=True, check=False
        )
        if data.returncode:
            raise RuntimeError(data.stderr.decode(errors="replace"))
        return np.frombuffer(data.stdout, dtype="<f8").reshape(len(batch), repeat, 2 + 26 * len(queries))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        chunks = list(pool.map(part, [entries[i : i + 12] for i in range(0, len(entries), 12)]))
    return np.concatenate(chunks)


def estimate(model, codes, seed, known=B, live=LIVE, styles=STYLES, **kw):
    jobs = [
        (render(code, known, live), mode, seed + 1000 * (len(styles) * n + j))
        for n, code in enumerate(codes)
        for j, mode in enumerate(styles.values())
    ]
    values = execute(model, jobs, **kw)
    v = values.reshape(len(codes), len(styles), values.shape[1], -1)
    return v


def aggregate(values):
    z = values[:, :, :, 0]
    avg = z.mean(2)
    weights = z / z.sum(2, keepdims=True)
    hist = np.einsum("ijk,ijkl->ijl", weights, values[:, :, :, 2:]).reshape(*avg.shape, -1, 26)
    return avg, hist


def shuffle(code, rng, live=LIVE):
    ct = code.copy()
    for bit in (0, 1):
        ids = [i for i in live if ct[i] % 2 == bit]
        for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
            ct[i] = code[j]
    assert sorted(ct) == sorted(code)
    return ct


def positives(records, seed=SEED):
    rng = Random(seed)
    out = []
    for name, (w, l) in list(STYLES.items())[:3]:
        for n, row in enumerate(records):
            info = generate(w, l, rng)
            pt = "".join(P.get(i, x) for i, x in enumerate(row["plaintext_97"]))
            code = [
                (AZ.index(info["rows"][i % w][AZ.index(x)]) + i // w * info["shifts"][i % w]) % 26
                for i, x in enumerate(pt)
            ]
            out.append(
                {
                    **info,
                    "plain": pt,
                    "code": code,
                    "model": name,
                    "index": n,
                    "control": shuffle(code, rng),
                }
            )
    return out


def diagnose(z):
    errors = z.std(-1, ddof=1) / (np.sqrt(z.shape[-1]) * z.mean(-1))
    return {key: np.quantile(errors[:, j], [0.5, 0.9, 1]).tolist() for j, key in enumerate(STYLES)}


def summary(values, all_samples, queries=QUERIES):
    avg, hist = aggregate(values)
    result = {}
    for n, name in enumerate(STYLES):
        if name == "parity":
            continue
        ids = np.array([i for i, row in enumerate(all_samples) if row["model"] == name], int)
        win = (avg[2 * ids] > avg[2 * ids + 1]).sum(0)
        truth = np.array(
            [[AZ.index(all_samples[i]["plain"][q[0] - 1]) for q in queries if len(q) == 1] for i in ids]
        )
        local = hist[2 * ids, :, : truth.shape[1]]
        good = local.argmax(3) == truth[:, None, :]
        best = (avg[2 * ids, :3].argmax(1) == n).sum()
        result[name] = {
            "count": len(ids),
            "paired_wins": win.tolist(),
            "best": int(best),
            "top1": good.sum((0, 2)).tolist(),
            "per_target": good.sum(0).tolist(),
            "max_mean": local.max(3).mean((0, 2)).tolist(),
            "median_vs_parity": np.median(avg[2 * ids, :3] / avg[2 * ids, 3:], axis=0).tolist(),
        }
    return result


def screen():
    compile_engine()
    model, records = material()
    bank = positives(records)
    pairs = [c for x in bank for c in (x["code"], x["control"])]
    v = estimate(model, pairs, SEED * 100000)
    report = {
        "particles": PARTICLES,
        "repetitions": REPEAT,
        "queries": QUERIES,
        "styles": STYLES,
        "synthetic": summary(v, bank),
        "relative_se": diagnose(v[:, :, :, 0]),
        "likelihoods": v[:, :, :, 0].tolist(),
    }
    with gzip.GzipFile(filename=str(HERE / "samples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps(bank, separators=(",", ":")).encode())
    (HERE / "screen.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")
    print(report["relative_se"], flush=True)
    for name, r in report["synthetic"].items():
        print(name, r["paired_wins"], r["best"], r["top1"], flush=True)


if __name__ == "__main__":
    screen()
