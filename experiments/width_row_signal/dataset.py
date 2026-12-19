"""H233　公開・注目位置を消す入力処理と、鍵を伏せる散文の対照群。"""

import gzip
import json
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, LIMIT, REPS, EXTRA = 23309, 16, 99, 9999
N = len(CT)
FRONT, BACK = [dict(enumerate(word, i)) for i, word in sorted(CRIBS.items())]
FOCUS = sorted([0, 1, 12, 19, *range(34, 46), 77, 82, 92, 93])
CORE = sorted(set(range(N)) - set(PUBLIC) - set(FOCUS))
assert (len(CORE), len(FOCUS), len(FRONT), len(BACK)) == (53, 20, 13, 11)
DESIGNS = ("5", "7", "9", "11", "13", "16", "9small", "9pins")
MODES = (
    "blind",
    "small",
    "unknown",
    "add_ct",
    "complete",
    "front53",
    "pins53",
    "pins73",
    "front_gain",
    "back_gain",
)


def dump(name, obj):
    path = HERE / name
    if name.endswith(".gz"):
        raw = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()
        path.write_bytes(gzip.compress(raw, mtime=0))
    else:
        path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def load(name):
    raw = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def encrypt(plain, tag, rng):
    width = int(tag) if tag.isdecimal() else 9
    steps = list(range(width % 2, 26, 2))
    if tag == "9small":
        steps = [d for d in steps if min(d, 26 - d) <= 3]
    pins = PUBLIC if tag == "9pins" else {}
    bits = {x: (AZ.index(CT[i]) + i + 1) % 2 for i, x in pins.items()}
    free = [x for x in AZ if x not in bits]
    odd = rng.sample(free, 13 - sum(bits.values()))
    bits.update({x: int(x in odd) for x in free})
    shifts, tables = [], []
    for j in range(width):
        choices = []
        for d in steps:
            points = {
                (x, (AZ.index(CT[i]) - i // width * d) % 26) for i, x in pins.items() if i % width == j
            }
            if len({x for x, _ in points}) == len(points) == len({y for _, y in points}):
                choices.append((d, dict(points)))
        d, cell = rng.choice(choices)
        for g in (0, 1):
            symbols = [x for x in AZ if bits[x] == g and x not in cell]
            slots = [y for y in range(26) if (j + 1 + y) % 2 == g and y not in cell.values()]
            rng.shuffle(slots)
            cell.update(zip(symbols, slots, strict=True))
        shifts.append(d)
        tables.append("".join(AZ[cell[x]] for x in AZ))
    cipher = "".join(
        AZ[(AZ.index(tables[i % width][AZ.index(x)]) + i // width * shifts[i % width]) % 26]
        for i, x in enumerate(plain)
    )
    assert all(cipher[i] == CT[i] for i in pins)
    return {
        "tag": tag,
        "plaintext": plain,
        "cipher": cipher,
        "shifts": shifts,
        "tables": tables,
        "odd": "".join(x for x in AZ if bits[x]),
    }


def generate():
    from experiments.anchors_words.run import read_books

    rng = Random(SEED)
    cases = {tag: [] for tag in DESIGNS}
    for book, words in read_books().items():
        passage = "".join(words)
        starts = iter(rng.sample(range(0, len(passage) - N + 1, N), len(DESIGNS) * 16))
        for tag in DESIGNS:
            for _ in range(16):
                offset = next(starts)
                text = "".join(PUBLIC.get(j, x) for j, x in enumerate(passage[offset : offset + N]))
                cases[tag].append(encrypt(text, tag, rng) | {"book": book, "start": offset + 1})
    rows = [e for batch in cases.values() for e in batch]
    assert len(rows) == 1024
    dump(
        "examples.json.gz",
        {
            "alphabet": AZ,
            "direction": "forward",
            "first_column": 1,
            "first_row": 0,
            "seed": SEED,
            "rows": rows,
        },
    )
    return rows


def inputs(cipher, number, count, opened):
    # 53位置と20位置の乱数列を分離し、消した位置を開いても53位置の並びを変えない。
    keep = range(N) if opened else CORE
    first = bytearray([255] * N)
    for i in keep:
        first[i] = AZ.index(cipher[i])
    lines = [first.copy() for _ in range(count + 1)]
    for k, indices in enumerate((CORE, FOCUS) if opened else (CORE,)):
        rng = Random(SEED * 100000 + 2 * number + k)
        groups = [[i for i in indices if first[i] % 2 == b] for b in (0, 1)]
        for line in lines[1:]:
            for locs in groups:
                for i, j in zip(locs, rng.sample(locs, len(locs)), strict=True):
                    line[i] = first[j]
    return b"".join(lines)
