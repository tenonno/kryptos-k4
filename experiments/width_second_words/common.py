"""H248　開示位置、合成と対照、実現例の構成。"""

import gzip
import json
import os
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

from experiments.anchors_replication.restore import ITEMS, clean_to_alpha, path
from experiments.width_linked_digraph.model import Problem, valid
from experiments.width_markov.constraints import generate
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 24841
P = 16
FRONT = min(CRIBS.items())[1]
STATE = Problem(CT, P, True, True, "second", PUBLIC).prepare()
EXTRA = {i: STATE.fixed[STATE.roots[i]] for i in (35, 41, 43)}
KNOWN = PUBLIC | EXTRA
A = PUBLIC[22]
I = {x: i for i, x in enumerate(AZ)}
SPARE = "".join(x for x in AZ if x not in PUBLIC.values())
SLOTS = range(34, 46)
BLANKS = (39, 40, 42)
assert A == AZ[0] and set(KNOWN.values()) == set(PUBLIC.values())


def bit(c, i):
    return (i + 1 + I[c[i]]) % 2


def tags(c):
    d = {x: bit(c, i) for i, x in KNOWN.items()}
    assert all(d[x] == bit(c, i) for i, x in KNOWN.items())
    return d


def fraction(c, s, first=34):
    label = tags(c)
    sides = Counter(label.values())
    weight = 1.0
    for i, x in enumerate(s, first):
        b = bit(c, i)
        if x in label:
            if label[x] != b:
                return 0.0
        else:
            weight *= (13 - sides[b]) / (26 - len(label))
            label[x] = b
            sides[b] += 1
    return weight


def windows():
    pattern = re.compile("(?=" + "".join(EXTRA.get(i, ".") for i in SLOTS) + ")")
    for entry in ITEMS:
        body = clean_to_alpha(path(entry).read_bytes().decode("utf8", errors="replace"))
        assert sha256(body.encode()).hexdigest() == entry["alpha_sha256"]
        for m in pattern.finditer(body, 34, len(body) - 51):
            j = m.start() - 34
            t = body[j : j + 97]
            assert len(t) == 97 and all(t[i] == x for i, x in EXTRA.items())
            yield (entry["split"], entry["pg_id"], j + 1, t)


def shuffle(c, rng):
    open_pos = [i for i in SLOTS if i not in KNOWN]
    result = list(c)
    for i, j in zip(open_pos, rng.sample(open_pos, len(open_pos)), strict=True):
        result[i] = c[j]
    return "".join(result)


def preserve(c, rng):
    result = list(c)
    for b in (0, 1):
        ids = [i for i in SLOTS if i not in KNOWN and I[c[i]] % 2 == b]
        for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
            result[i] = c[j]
    return "".join(result)


def cases(records):
    rng = Random(SEED)
    selected = set()
    out = {"actual": (CT, None)}
    for target in (True, False):
        pool = [w for w in records if w[2] > 100000 and (w[3][40] == A) == target]
        rng.shuffle(pool)
        taken = 0
        for g, b, j, plain in pool:
            if b in selected:
                continue
            example = generate(plain, "second16", rng)
            if not example:
                continue
            selected.add(b)
            taken += 1
            example["origin"] = [g, b, j]
            name = ("yes" if target else "no") + str(taken)
            out[name] = (example["cipher"], example)
            if taken == 3:
                break
        assert taken == 3
    for k, (c, _) in list(out.items()):
        out[k + "_shuffle"] = (shuffle(c, rng), None)
    for i in (2, 3):
        out[f"actual_shuffle{i}"] = (shuffle(CT, rng), None)
    # 初回の9例で A が全て禁じられた後に加えた、偶奇も一定の対照。
    extra_rng = Random(SEED + 1)
    for j in range(1, 16):
        out[f"actual_bit{j}"] = (preserve(CT, extra_rng), None)
    for k, (c, secret) in list(out.items()):
        if secret:
            out[k + "_bit"] = (preserve(c, extra_rng), None)
    return out


def save(name, obj):
    encoded = json.dumps(
        obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    if name.endswith(".gz"):
        (HERE / name).write_bytes(gzip.compress(encoded.encode(), mtime=0))
    else:
        (HERE / name).write_text(
            json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf8"
        )


def canonical(text):
    # 公開平文にない文字は、その窓の中の初出順で改名できる。
    labels = {}
    return "".join(
        labels.setdefault(x, SPARE[len(labels)]) if x in SPARE else x for x in text
    )


class Latin:
    def __init__(self, c):
        self.c = c
        self.bank = {}
        self.checks = {}
        self.state = self.prepare({})
        self.reason = self.state if isinstance(self.state, str) else None
        self.opts = {}
        if not self.reason:
            for i in SLOTS:
                raw = EXTRA.get(i, AZ)
                self.opts[i] = "".join(
                    x for x in raw if not isinstance(self.prepare({i: x}), str)
                )

    def prepare(self, given):
        return Problem(self.c, P, True, True, "second", KNOWN | given).prepare()

    def solve(self, s, first=34):
        assert first in (34, 39)
        if s in self.checks:
            return self.checks[s]
        state = self.prepare(dict(enumerate(s, first)))
        if isinstance(state, str):
            result = state
        else:
            w = state.sample(SEED, lambda t: True)
            if w is None:
                result = "pending"
            else:
                result = "ok"
                w["starts"] = [j for j in (0, 1) if valid(self.c, w["pt"], j)]
                assert 1 in w["starts"] and w["pt"][first : first + len(s)] == s
                self.bank[s] = w
        self.checks[s] = result
        return result

    def evidence(self):
        return {
            "codes": [
                "".join(dict.fromkeys(self.c[i : i + 2] for i in range(s, 96, 2)))
                for s in (0, 1)
            ],
            "single": [self.c[-1], self.c[0]],
            "checks": self.checks,
            "witness": self.bank,
        }
