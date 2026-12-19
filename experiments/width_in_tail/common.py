"""H254　離れた2区間を同じ窓から取得し、同じ周期鍵の合成例を作る。"""

import gzip
import json
import os
import re
import unicodedata
from hashlib import sha256
from itertools import accumulate
from pathlib import Path
from random import Random

for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from experiments.width_linked_digraph.model import Problem
from experiments.width_markov.constraints import generate
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 25478
PAIR = (92, 93)
TAIL = tuple(range(74, 79)) + tuple(range(90, 97))
CENTER = tuple(range(41, 47))
BOTH = TAIL + CENTER
POS = {len(xs): xs for xs in (PAIR, TAIL, BOTH)}
MOVABLE = tuple(i for i in TAIL if i not in (77, 78, 92, 93))
IN = PUBLIC[67] + PUBLIC[25]
MODES = ("first", "second")
NUM = {x: i for i, x in enumerate(AZ)}
ORIGINAL = {m: Problem(CT, 16, True, True, m, PUBLIC).prepare() for m in MODES}
KNOWN = {}
for mode, state in ORIGINAL.items():
    assert state.roots[44] == state.roots[92]
    assert state.roots[45] == state.roots[77] == state.roots[93]
    assert state.roots[46] == state.roots[78]
    KNOWN[mode] = PUBLIC | {
        j: state.fixed[state.roots[j]] for j in CENTER if state.roots[j] in state.fixed
    }
assert KNOWN["first"].keys() - PUBLIC.keys() == {41, 42, 43}
assert KNOWN["second"].keys() - PUBLIC.keys() == {41, 43}
assert all(set(v.values()) == set(PUBLIC.values()) for v in KNOWN.values())


def save(name, data):
    if name.endswith(".gz"):
        raw = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
        (HERE / name).write_bytes(gzip.compress(raw, mtime=0))
    else:
        (HERE / name).write_text(
            json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )


def encode(text):
    v = 0
    for x in text:
        v = v * 26 + NUM[x]
    return v


def arrays(alpha, indices):
    return np.stack([alpha[indices + i] for i in TAIL], axis=1)


class Corpus:
    def __init__(self, group):
        self.group = group
        self.bodies = {}
        self.xy = np.zeros(26**2, dtype=np.int64)
        self.context = np.zeros(26**4, dtype=np.int64)
        self.mid = np.zeros(26**4, dtype=np.int64)
        self.total = 0
        tail = []
        origin = []
        for rec in ITEMS:
            if rec["split"] != group:
                continue
            source = strip_gutenberg_boilerplate(
                path(rec).read_bytes().decode("utf8", errors="replace")
            )
            clean = (
                unicodedata.normalize("NFKD", source)
                .upper()
                .replace("'", "")
                .replace("’", "")
            )
            words = re.findall("[A-Z]+", clean)
            text = "".join(words)
            assert sha256(text.encode()).hexdigest() == rec["alpha_sha256"]
            book = rec["pg_id"]
            self.bodies[book] = text
            stops = np.zeros(len(text) + 1, dtype=bool)
            stops[list(accumulate(map(len, words)))] = True
            a = np.frombuffer(text.encode(), dtype=np.uint8) - ord(AZ[0])
            n = len(a) - 96
            self.total += n
            ix = np.flatnonzero(a[77 : 77 + n] == a[93 : 93 + n])
            tail.append(arrays(a, ix))
            origin.append(
                np.stack(
                    (np.full_like(ix, book), ix + 1, stops[ix + 97]), axis=1
                ).astype(np.int32)
            )
            pairs = a[92 : 92 + n].astype(np.int32) * 26 + a[93 : 93 + n]
            self.xy += np.bincount(pairs, minlength=26**2)
            four = (a[91 : 91 + n].astype(np.int32) * 26**2 + pairs) * 26 + a[
                94 : 94 + n
            ]
            self.context += np.bincount(four, minlength=26**4)
            ix = np.flatnonzero(
                (a[41 : 41 + n] == NUM[KNOWN["second"][41]])
                & (a[43 : 43 + n] == NUM[KNOWN["second"][43]])
            )
            k = a[ix + 42].astype(np.int32)
            for p in (44, 45, 46):
                k = k * 26 + a[ix + p]
            self.mid += np.bincount(k, minlength=26**4)
        self.tail = np.concatenate(tail)
        self.origin = np.concatenate(origin)
        assert self.xy.sum() == self.total

    def sample(self, mode, target, rng, used):
        match = (self.tail[:, 7] == NUM[IN[0]]) & (self.tail[:, 8] == NUM[IN[1]])
        picks = np.flatnonzero(match == target)
        for _ in range(256):
            book, offset, _ = self.origin[rng.choice(picks)].tolist()
            if book in used:
                continue
            src = self.bodies[book][offset - 1 : offset + 96]
            assert len(src) == 97 and src[77] == src[93]
            chars = list(src)
            for i, x in KNOWN[mode].items():
                chars[i] = x
            chars[44:47] = src[92:94] + src[78]
            example = generate("".join(chars), mode + "16", rng)
            if example:
                example["origin"] = [self.group, book, offset]
                used.add(book)
                return example
        raise ValueError("no planted case")


def shuffle(code, rng):
    chars = list(code)
    for i, j in zip(MOVABLE, rng.sample(MOVABLE, len(MOVABLE)), strict=True):
        chars[i] = code[j]
    return "".join(chars)


def inputs(books):
    rng = Random(SEED)
    result = {}
    used = set()
    for mode in MODES:
        result[mode] = {"actual": [CT, None]}
        for group, corpus in books.items():
            for target in (True, False):
                secret = corpus.sample(mode, target, rng, used)
                name = group + ("_in" if target else "_other")
                result[mode][name] = [secret["cipher"], secret]
                result[mode][name + "_shuffle"] = [shuffle(secret["cipher"], rng), None]
        for i in range(9):
            result[mode]["actual_shuffle" + str(i + 1)] = [shuffle(CT, rng), None]
    # ここからは12字の初回結果を受けた感度検査。
    rng = Random(SEED + 1)
    for mode in MODES:
        for repeat in (2, 3):
            for group, corpus in books.items():
                for target in (True, False):
                    secret = corpus.sample(mode, target, rng, used)
                    name = group + ("_in" if target else "_other") + str(repeat)
                    result[mode][name] = [secret["cipher"], secret]
                    result[mode][name + "_shuffle"] = [
                        shuffle(secret["cipher"], rng),
                        None,
                    ]
        for j in range(10, 40):
            result[mode]["actual_shuffle" + str(j)] = [shuffle(CT, rng), None]
    return result


def sources():
    return {group: Corpus(group) for group in GROUPS}
