"""H271　43〜44の公開から移る2字と、照合する位置を決める。"""

import gzip
import json
from itertools import product
from math import comb
from pathlib import Path

from experiments.width_blind_t.common import FREE, KNOWN, NEED, PARTS, pattern, secret
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 27143
PER_BOOK = 256
N = len(CT)
TARGET = (40, 41)
GIVEN = (42, 43)
ST = "".join(PUBLIC[i - 10] for i in GIVEN)
assert CT[42:44] == CT[32:34] and ST == "ST"
assert all(KNOWN[x] == (i + 1 + AZ.index(CT[i])) % 2 for i, x in zip(GIVEN, ST, strict=True))
PAIRS = ["".join(p) for p in product(AZ, repeat=2)]
AN = PAIRS.index("AN")
SHORT = tuple(i for i in range(37, 47) if i not in TARGET + GIVEN)
EXT = tuple(i for i in range(34, 50) if i not in SHORT + TARGET + GIVEN)
LONG = SHORT + TARGET + EXT
AREAS = {
    "st": (),
    "short_hide": SHORT,
    "short": SHORT + TARGET,
    "long_hide": SHORT + EXT,
    "long": LONG,
    "target": TARGET,
}
Q = {s: pattern(CT, z) for s, z in AREAS.items()}
assert PARTS == comb(len(FREE), NEED)


def save(name, data):
    path = HERE / name
    if name.endswith(".gz"):
        path.write_bytes(gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0))
    else:
        path.write_text(json.dumps(data, indent=1) + "\n", encoding="utf8")


def load(name):
    data = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def encode(text, seed):
    alphabet, shift = secret(seed)
    for i in GIVEN:
        shift[i] = (AZ.index(CT[i]) - alphabet.index(text[i])) % 26
    return "".join(AZ[(alphabet.index(x) + k) % 26] for x, k in zip(text, shift, strict=True))
