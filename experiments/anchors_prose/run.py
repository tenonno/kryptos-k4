"""H203　未知位置の一致と頻度を、散文から作った合成暗号で点検する。"""

import json
from hashlib import sha256
from pathlib import Path
from random import Random

from experiments.anchors_unseen.run import (
    CODE,
    MAIN,
    NAMES,
    PINS,
    REDUCED,
    N,
    mass,
    np,
    plan,
    score,
)
from experiments.anchors_words.run import ROWS, read_books
from k4.data import STD_ALPHABET as AZ
from k4.k123 import decrypt_k3_steps

HERE = Path(__file__).resolve().parent
SEED = 20336
PLANS = [[plan(k, positions) for k in range(3)] for positions in (MAIN, REDUCED)]


def samples():
    rng = Random(SEED)
    for ident, book in read_books().items():
        source = "".join(book)
        for offset in sorted(rng.sample(range(0, len(source) - N + 1, N), 128)):
            yield str(ident), offset, source[offset : offset + N]
    plain = decrypt_k3_steps()["plaintext"]
    for offset in range(len(plain) - N + 1):
        yield "K3", offset, plain[offset : offset + N]


def plant(sample, mode, seed):
    rng = Random(seed)
    cols = PLANS[0][mode]
    w = len(cols)
    bits = rng.choice(ROWS)
    pt = [PINS.get(i, AZ.index(x)) for i, x in enumerate(sample)]
    tables = []
    shifts = []
    for j, (_, _, opts) in enumerate(cols):
        d, known = rng.choice(opts)
        row = [None] * 26
        for y, x in known.items():
            row[x] = y
        for b in (0, 1):
            letters = [x for x, c in enumerate(bits) if c == b and row[x] is None]
            ylist = [y for y in range(26) if (j + 1 + y) % 2 == b and y not in known]
            rng.shuffle(ylist)
            for x, y in zip(letters, ylist, strict=True):
                row[x] = y
        shifts.append(d)
        tables.append(row)
    code = [(tables[i % w][x] + (i // w) * shifts[i % w]) % 26 for i, x in enumerate(pt)]
    for j, row in enumerate(tables):
        line = list(AZ)
        for i in range(j, N, w):
            assert line[row[pt[i]]] == AZ[code[i]]
            d = shifts[j]
            line = line[d:] + line[:d]
    assert all(CODE[i] == code[i] for i in PINS)
    assert all(bits[x] == (i + 1 + code[i]) % 2 for i, x in enumerate(pt))
    return code


def evaluate(code, seed):
    rng = Random(seed)
    bits = [(y + i + 1) % 2 for i, y in enumerate(code)]
    result = []
    for t, keep in enumerate((MAIN, REDUCED)):
        denom = mass(keep, bits).sum()
        groups = [[i for i in keep if code[i] % 2 == b] for b in (0, 1)]
        values = []
        for k in range(20):
            trial = code.copy()
            if k:
                for group in groups:
                    seq = rng.sample(group, len(group))
                    for i, j in zip(group, seq, strict=True):
                        trial[i] = code[j]
            values.append([score(trial, cols, denom, bits)[0] for cols in PLANS[t]])
        v = np.asarray(values)
        result.append([values[0], np.sum(v[1:] >= v[0] - 1e-12, axis=0).tolist()])
    return result


def summarize(actual, rows):
    out = []
    for idx in (0, 1):
        a, rank = actual[idx]
        values = np.array([r[idx][0] for r in rows])
        trials = np.array([r[idx][1] for r in rows])
        rec = {
            "lower": np.sum(values <= np.array(a) + 1e-12, axis=0).tolist(),
            "similar_rank": np.sum(trials >= np.array(rank), axis=0).tolist(),
            "median": np.median(values, axis=0).tolist(),
            "strict_wins": (1 - trials.mean(axis=0) / 19).tolist(),
            "first": np.bincount(values.argmax(axis=1), minlength=3).tolist(),
        }
        out.append(rec)
    return out


def main():
    actual = evaluate(CODE, SEED)
    print("actual", actual, flush=True)
    rows = list(samples())
    summary = {}
    scores = {}
    for k, mode in enumerate(NAMES):
        streams = sha256()
        all_values = []
        for n, (_, _, passage) in enumerate(rows):
            seed = SEED + 100000 * k + 3 * n + 1
            code = plant(passage, k, seed)
            streams.update(bytes(code))
            all_values.append(evaluate(code, seed + 1))
        summary[mode] = {
            "books": summarize(actual, all_values[:1024]),
            "K3": summarize(actual, all_values[1024:]),
            "sha256": streams.hexdigest(),
        }
        print(mode, summary[mode]["books"][0], flush=True)
        scores[mode] = all_values
    obj = {
        "seed": SEED,
        "actual": actual,
        "summary": summary,
        "positions": [[name, i + 1] for name, i, _ in rows],
        "scores": scores,
    }
    (HERE / "results.json").write_text(json.dumps(obj, separators=(",", ":")) + "\n", encoding="utf8")
    (HERE / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
