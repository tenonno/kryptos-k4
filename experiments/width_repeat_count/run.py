"""H264　刻字対の占有数と平文対の種類数を同じ偶奇列で比べる。"""

import argparse
import gzip
import json
import os
import subprocess
import tempfile
from collections import Counter
from pathlib import Path
from time import perf_counter

from experiments.width_markov.constraints import groups, material
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 26448
N = len(CT)
SLOTS = (len(AZ) // 2) ** 2
PAIRS = N // 2
POS = range(41, 45)
H256 = HERE.parent / "width_parity_pairs"


def load(f):
    p = HERE / f
    data = p.read_bytes()
    return json.loads(gzip.decompress(data) if p.suffix == ".gz" else data)


def save(f, data):
    p = HERE / f
    if p.suffix == ".gz":
        payload = json.dumps(data, separators=(",", ":")).encode()
        p.write_bytes(gzip.compress(payload, compresslevel=6, mtime=0))
    else:
        p.write_text(json.dumps(data, indent=1) + "\n", encoding="utf8")


def observed(code, side):
    return len({code[i : i + 2] for i in range(side, N - 1, 2)})


def null_distribution(code, side):
    signs = [AZ.index(t) % 2 for t in code]
    sizes = Counter(2 * signs[i] + signs[i + 1] for i in range(side, N - 1, 2))
    ways = [1]
    for g in range(4):
        counts = [1]
        for _ in range(sizes[g]):
            new = [0] * (len(counts) + 1)
            for d, v in enumerate(counts):
                new[d] += v * d
                new[d + 1] += v * (SLOTS - d)
            counts = new
        conv = [0] * (len(ways) + len(counts) - 1)
        for i, x in enumerate(ways):
            for j, y in enumerate(counts):
                conv[i + j] += x * y
        ways = conv
    assert len(ways) == PAIRS + 1 and sum(ways) == SLOTS**PAIRS
    return {"sizes": [sizes[g] for g in range(4)], "ways": ways}


def simulate(binary, model, code, seed, number):
    q, labels = groups(code)
    fixed = [AZ.index(PUBLIC[i]) if i in PUBLIC else len(AZ) for i in range(N)]
    args = [number, seed, len(labels), *q, *fixed, *model.ravel(), *labels.astype(int).ravel()]
    raw = subprocess.run(
        [str(binary)], input=" ".join(map(str, args)), text=True, stdout=subprocess.PIPE, check=True
    )
    weights, draws, joint, letters = map(json.loads, raw.stdout.splitlines())
    return {
        "q": q,
        "seed": seed,
        "weights": weights,
        "draws": draws,
        "joint": joint,
        "letters": letters,
        "null": [null_distribution(code, s) for s in (0, 1)],
    }


def sources():
    data = load(H256 / "samples.json.gz")
    return [r for r in data["records"] if r["kind"] != "precise"], data["secrets"]


def code_id(c):
    return "".join(str((i + AZ.index(x)) % 2) for i, x in enumerate(c, 1))


def execute(binary, n):
    records, _ = sources()
    assert len(records) == 196
    model, _ = material()
    if n is None:
        start = perf_counter()
        simulate(binary, model, CT, SEED, 1 << 16)
        time = perf_counter() - start
        n = 1 << (21 if time <= 1 else (20 if time <= 2 else 19))
        print("timing", time, "n", n, flush=True)
    bank = {}
    started = perf_counter()
    for r in records:
        code = r["code"]
        tag = code_id(code)
        if tag not in bank:
            k = len(bank)
            result = simulate(binary, model, code, SEED + 1 + k, n)
            bank[tag] = result
            if k % 5 == 0:
                print("q", k + 1, "time", round(perf_counter() - started, 2), flush=True)
            if k == 0:
                save("progress.tmp.gz", result)
    save("samples.json.gz", {"samples": n, "seed": SEED, "groups": bank})
    (HERE / "progress.tmp.gz").unlink()
    print(len(bank), round(perf_counter() - started, 2))


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument("--samples", type=int, choices=[1 << k for k in (19, 20, 21)])
    requested = arg.parse_args().samples
    with tempfile.TemporaryDirectory(dir=HERE) as temp:
        binary = Path(temp) / ("draw.exe" if os.name == "nt" else "draw")
        subprocess.run(
            [
                "rustc",
                "--edition",
                "2021",
                "-C",
                "opt-level=3",
                "-C",
                "codegen-units=1",
                "-C",
                "target-cpu=native",
                str(HERE / "draw.rs"),
                "-o",
                str(binary),
            ],
            check=True,
        )
        execute(binary, requested)


if __name__ == "__main__":
    main()
