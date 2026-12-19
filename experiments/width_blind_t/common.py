"""H263　41〜44を取り出さない公開条件と可視位置。"""

import gzip
import json
import os
from hashlib import sha256
from math import comb
from pathlib import Path
from random import Random

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"


from experiments.anchors_replication.restore import clean_to_alpha, path
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 26344
SAMPLES = 2048
SHORT = tuple(range(37, 40)) + tuple(range(44, 47))
LONG = tuple(range(34, 40)) + tuple(range(44, 50))
AREAS = {"short": SHORT, "long": LONG}
TARGET = 43
T = PUBLIC[24]
I = {x: i for i, x in enumerate(AZ)}


def exposed(raw):
    return {i: raw[i] for i in (*PUBLIC, *LONG)}


def pattern(c, ids):
    return sum(((i + 1 + I[c[i]]) % 2) << j for j, i in enumerate(ids))


C = exposed(K4_CIPHERTEXT)
KNOWN = {x: (i + 1 + I[C[i]]) % 2 for i, x in PUBLIC.items()}
assert all(KNOWN[x] == (i + 1 + I[C[i]]) % 2 for i, x in PUBLIC.items())
FREE = "".join(x for x in AZ if x not in KNOWN)
NEED = 13 - sum(KNOWN.values())
PARTS = comb(len(FREE), NEED)
assert PARTS == 1716


def read(item):
    text = clean_to_alpha(path(item).read_bytes().decode("utf8", errors="replace"))
    assert sha256(text.encode()).hexdigest() == item["alpha_sha256"]
    return text


def save(name, data):
    if name.endswith(".gz"):
        buf = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        (HERE / name).write_bytes(gzip.compress(buf, mtime=0))
    else:
        (HERE / name).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


def secret(seed):
    rng = Random(seed)
    odd = set(rng.sample(FREE, NEED)) | {x for x, b in KNOWN.items() if b}
    sides = ["".join(x for x in AZ if int(x in odd) == s) for s in (0, 1)]
    alphabet = "".join(
        "".join(pair) for pair in zip(*(rng.sample(z, 13) for z in sides), strict=True)
    )
    shift = [rng.randrange((i + 1) % 2, 26, 2) for i in range(97)]
    for i, x in PUBLIC.items():
        shift[i] = (I[C[i]] - alphabet.index(x)) % 26
    return alphabet, shift


def encrypt(pt, seed):
    alphabet, shift = secret(seed)
    return "".join(AZ[(alphabet.index(x) + shift[i]) % 26] for i, x in enumerate(pt))


def shuffle(c, ids, rng):
    out = list(c)
    for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
        out[i] = c[j]
    return "".join(out)
