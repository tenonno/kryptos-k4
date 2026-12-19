"""主判定後の追加構成。対象の開示前に鍵を集め、開示後に証拠を選ぶ。"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .run import AZ, HERE, PUBLIC, TARGET, bit, masked, model, search


def allowed(cipher, require):
    labels = {x: bit(i, cipher[i - 1]) for i, x in PUBLIC.items()}
    out = {}
    for i in TARGET:
        (j,) = (j for j in PUBLIC if (i - j) % 28 == 0)
        x, y, z = PUBLIC[j], cipher[j - 1], cipher[i - 1]
        if x == y:
            candidates = {z}
        elif y == z:
            candidates = {x}
        else:
            candidates = set(AZ) - {x, z}
        if require:
            b = bit(i, z)
            candidates = {c for c in candidates if labels.get(c, b) == b}
        out[i] = "".join(sorted(candidates))
    return out


def supports(cipher, info, solutions):
    saved = {}
    results = {}
    for name, require in [("observed", False), ("all", True)]:
        limit = allowed(cipher, require)
        present = {i: set() for i in TARGET}
        patterns = set()
        count = 0
        for num, (v, alpha, key, odd) in enumerate(solutions):
            example = model(cipher, alpha, key, odd)
            assert len(example["exceptions"]) == v == info["upper"]
            letters = example["targets"]
            if require and any((x in odd) != bit(i, cipher[i - 1]) for i, x in zip(TARGET, letters)):
                continue
            count += 1
            a, b, c, d = letters
            pattern = str(int(a == c)) + str(int(b == d))
            new = pattern not in patterns
            patterns.add(pattern)
            for i, x in zip(TARGET, letters):
                assert x in limit[i]
                new |= x not in present[i]
                present[i].add(x)
            if new:
                saved[num] = example
        actual = {i: "".join(sorted(s)) for i, s in present.items()}
        missing = {i: "".join(sorted(set(limit[i]) - present[i])) for i in TARGET}
        results[name] = {
            "count": count,
            "limit": limit,
            "actual": actual,
            "missing": missing,
            "patterns": sorted(patterns),
        }
        print(name, count, missing, sorted(patterns), flush=True)
    return dict(**info, **results, examples=list(saved.values()))


def extend(binary, visible, p28, p41):
    best = 100
    alt = []
    for variant in range(1, 9):
        info, examples = search(binary, visible, 41, p41, variant=variant, budget=150_000, keep=1)
        alt.append(info)
        if info["upper"] < best:
            best = info["upper"]
            choice = examples[0]
        if best == p41:
            break
    print("41", p41, best, len(alt), flush=True)
    batch = search(binary, visible, 28, p28, variant=1, budget=30_000_000, keep=1024)
    return choice, alt, batch


def main():
    follow = sys.argv[1:] == ["--follow"]
    primary = json.loads((HERE / "results.json").read_text(encoding="utf-8"))["cases"]
    out = {}
    with tempfile.TemporaryDirectory() as td:
        binary = Path(td) / "search.exe"
        subprocess.run(
            ["rustc", "-C", "codegen-units=1", "-O", HERE / "search.rs", "-o", binary], check=True
        )
        for name, case in primary.items():
            print(name, flush=True)
            cipher = case["cipher"]
            lows = [case["periods"][p]["lower"] for p in ("28", "41")]
            if follow:
                batch = search(
                    binary, masked(cipher), 28, lows[0], variant=2, budget=60_000_000, keep=2048
                )
                out[name] = {"28": supports(cipher, *batch)}
                continue
            choice, alt, batch = extend(binary, masked(cipher), *lows)
            sample = model(cipher, *choice[1:])
            assert len(sample["exceptions"]) == choice[0]
            out[name] = {"41": {"trials": alt, "example": sample}, "28": supports(cipher, *batch)}
    dest = HERE / ("follow.json" if follow else "extended.json")
    dest.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
