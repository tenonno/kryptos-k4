"""H266 既存のq条件付き平文と独立の乱数で、二つの区切りでの刻字を発生する。"""

import argparse
import gzip
import json
import os
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "1"

from experiments.width_repeat_count.run import (
    HERE as H264,
)
from experiments.width_repeat_count.run import (
    code_id,
    groups,
    load,
    material,
    observed,
    sources,
)
from k4.data import CRIB_CHARS as P
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 26645
SIZE = 1 + len(CT) // 2


def save(name, data):
    raw = json.dumps(data, separators=(",", ":")).encode()
    (HERE / name).write_bytes(gzip.compress(raw, compresslevel=6, mtime=0))


def build(path):
    # H264の平文抽出を変更せず、型と後向き計算だけを一時ビルドで利用する。
    header = (H264 / "draw.rs").read_text(encoding="utf8").split("fn main() {")[0]
    rs = Path(path) / "main.rs"
    rs.write_text(header + (HERE / "draw.rs").read_text(encoding="utf8"), encoding="utf8")
    target = Path(path) / ("draw.exe" if os.name == "nt" else "draw")
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-C",
            "codegen-units=1",
            "-C",
            "target-cpu=native",
            "-O",
            str(rs),
            "-o",
            str(target),
        ],
        check=True,
    )
    return target


def target(code):
    return SIZE * observed(code, 0) + observed(code, 1)


def simulate(exe, model, code, indices, n, ps, cs, reference=None):
    q, parts = groups(code)
    wanted = sorted(indices)
    # 照合用に全ての開始側周辺分布も返す。
    tags = [*wanted, *(SIZE * SIZE + j for j in range(2 * SIZE))]
    public = [AZ.index(P[i]) if i in P else len(AZ) for i in range(len(CT))]
    payload = [n, ps, cs, len(parts), *q, *public, *model.ravel(), *parts.astype(int).ravel(), *tags]
    result = subprocess.run(
        [str(exe)], input=" ".join(map(str, payload)), text=True, stdout=subprocess.PIPE, check=True
    )
    lines = iter(result.stdout.splitlines())
    examples = []
    for _ in range(3):
        marked, plain, codes, states = json.loads("[" + next(lines)[1:-1] + "]")
        examples.append(
            {
                "odd": "".join(x for x, bit in zip(AZ, marked, strict=True) if bit),
                "plain": "".join(AZ[i] for i in plain),
                "key_states": states,
                "cipher": ["".join(AZ[i] for i in t) for t in codes],
            }
        )
    draws = json.loads(next(lines))
    matrices = json.loads(next(lines))
    assert all(sum(map(sum, matrices[j])) == n for j in [0, 1, 2, 4])
    if reference is not None:
        assert draws == reference["draws"] and matrices[4] == reference["joint"]
    letters = []
    for side in [0, 1]:
        freq = {j: json.loads(next(lines)) for j in tags}
        for j in range(SIZE):
            if reference is not None:
                assert freq[SIZE * SIZE + side * SIZE + j] == reference["letters"][side][j]
        letters.append({j: freq[j] for j in wanted})
    assert next(lines, None) is None
    return {
        "plain_seed": ps,
        "cipher_seed": cs,
        "n": n,
        "matrices": matrices,
        "letters": letters,
        "examples": examples,
        "matched": reference is not None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, choices=(1 << 19, 1 << 20, 1 << 21))
    parser.add_argument("--additional", type=int, choices=(0, 7))
    args = parser.parse_args()
    previous = load("samples.json.gz")
    model, _ = material()
    records, _ = sources()
    options = defaultdict(set)
    first = {}
    for item in records:
        word = item["code"]
        name = code_id(word)
        options[name].add(target(word))
        first.setdefault(name, word)
    n = args.samples or previous["samples"]
    assert previous["samples"] == 1 << 21 and len(first) == 49 and len(records) == 196
    bank = {}
    additional = []
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        exe = build(folder)
        started = perf_counter()
        for j, (name, code) in enumerate(first.items()):
            reference = previous["groups"][name]
            ps = reference["seed"]
            cs = SEED + (j + 1) * 1000003
            entry = simulate(
                exe, model, code, options[name], n, ps, cs, reference if n == 1 << 21 else None
            )
            elapsed = perf_counter() - started
            if j == 0:
                if args.samples is None and elapsed > 12:
                    n = 1 << (19 if elapsed > 24 else 20)
                    entry = simulate(exe, model, code, options[name], n, ps, cs)
                save("preview.tmp.gz", entry)
            bank[name] = entry
            goal = target(code)
            if j % 4 == 0:
                print(
                    j + 1,
                    round(elapsed, 2),
                    n,
                    [m[goal // SIZE][goal % SIZE] for m in entry["matrices"]],
                    flush=True,
                )
        save("samples.json.gz", {"groups": bank, "additional": []})
        more = (
            args.additional
            if args.additional is not None
            else (7 if perf_counter() - started < 650 else 0)
        )
        if more:
            name = code_id(CT)
            for k in range(more):
                entry = simulate(
                    exe, model, CT, options[name], n, SEED + 500 + k, SEED + (101 + k) * 1000003
                )
                additional.append(entry)
                print("precise", k + 1, round(perf_counter() - started, 1), flush=True)
            save("samples.json.gz", {"groups": bank, "additional": additional})
    (HERE / "preview.tmp.gz").unlink()


if __name__ == "__main__":
    main()
