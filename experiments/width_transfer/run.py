"""H239　両開始に固有の保留予測。全周期を毎回比べ直す。"""

import json
import os
import subprocess
from pathlib import Path
from random import Random

import numpy as np

from k4.data import CRIB_CHARS as P
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "width_linked_digraph"
BIN = HERE.parents[1] / "target" / ("h239.exe" if os.name == "nt" else "h239")
F, H = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
HEAD = ["".join(p.get(i, "-") for i in range(len(CT))) for p in (F, H)]
SEED = 23966
SOURCES = ("actual", "first16", "second16", "both34")
KINDS = ("public", "repeat", "front")
COUNT = 9999


def compile_engine():
    BIN.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(
        ["rustc", "--edition", "2021", "-C", "opt-level=3", str(HERE / "links.rs"), "-o", str(BIN)],
        check=True,
    )


def calculate(rows):
    data = "\n".join([*HEAD, *rows]).encode()
    out = subprocess.run([str(BIN)], input=data, capture_output=True, check=False)
    if out.returncode:
        raise ValueError(out.stderr.decode())
    return np.frombuffer(out.stdout, np.uint8).reshape(len(rows), len(CT) - 1, 2)


def generate(code, kind, seed, count=COUNT):
    rng = Random(seed)
    fixed = set(F if kind == "front" else P)
    if kind == "repeat":
        seen = {}
        for i in range(0, len(CT) - 1, 2):
            j = seen.setdefault(code[i : i + 2], i)
            if i != j:
                fixed.update([i, i + 1, j, j + 1])
    groups = [[i for i, x in enumerate(code) if i not in fixed and AZ.index(x) % 2 == b] for b in (0, 1)]
    for _ in range(count):
        sample = list(code)
        for ids in groups:
            for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
                sample[i] = code[j]
        yield "".join(sample)


def measures(values):
    ok = values[:, :, 0] != 255
    good = (values[:, :, 0] % 16 > 0) & (values[:, :, 0] < 16)
    extra = good & (values[:, :, 1] > 0)
    first = ok & (ok.cumsum(axis=1) == 1)
    fixed = np.arange(len(CT) - 1)[None, :] == 23
    out = {"n": len(values), "total_extra": int(extra.sum())}
    for label, use in (("shortest", first), ("period24", fixed), ("any", ok)):
        out[label] = {
            k: int(np.any(use & mask, axis=1).sum())
            for k, mask in {
                "available": ok,
                "silent": values[:, :, 0] == 0,
                "mismatch": ok & (values[:, :, 0] >= 16),
                "correct_only": good,
                "additional": extra,
            }.items()
        }
    return out


def inspect(row):
    return {
        i + 1: {"hits": int(a % 16), "errors": int(a // 16), "extra": int(b)}
        for i, (a, b) in enumerate(row)
        if a != 255
    }


def main():
    compile_engine()
    ref = json.loads((SOURCE / "results.json").read_text())["cases"]
    assert CT == ref["actual"]["cipher"]
    report = {}
    for i, name in enumerate(SOURCES):
        code = ref[name]["cipher"]
        actual = calculate([code])
        result = {"observed": measures(actual), "periods": inspect(actual[0])}
        for j, kind in enumerate(KINDS):
            seed = SEED + 3 * i + j
            sample = list(generate(code, kind, seed))
            metrics = measures(calculate(sample))
            result[kind] = {"seed": seed, **metrics}
            print(
                name,
                kind,
                metrics["shortest"]["additional"],
                metrics["period24"]["additional"],
                metrics["any"]["additional"],
                flush=True,
            )
        report[name] = result
    (HERE / "results.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
