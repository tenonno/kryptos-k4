"""H243　公開対応からの固定、除外と、その位置だけを移す対照。"""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from experiments.crib_parity_english.run import partitions
from experiments.width_linked_digraph.model import Problem
from experiments.width_sequential.runner import material
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
N = len(CT)
SEED = 24337
U = [i for i in range(N) if i not in PUBLIC]
STYLES = {"first16": (16, (0,)), "second16": (16, (1,)), "both24": (24, (0, 1))}
RULES = ("within", "together")


def groups(code):
    q = [(i + 1 + AZ.index(y)) % 2 for i, y in enumerate(code)]
    bits = {x: q[i] for i, x in PUBLIC.items()}
    assert all(bits[x] == q[i] for i, x in PUBLIC.items())
    return q, partitions(bits)


def edges(text, w, starts, known):
    labels = list(range(w))

    def join(i, j):
        a, b = labels[i % w], labels[j % w]
        if a != b:
            labels[:] = [a if x == b else x for x in labels]

    used = {}
    for i, x in known.items():
        join(i, used.setdefault((x, text[i]), i))
    for s in starts:
        stamps = {}
        for i in range(s, N - 1, 2):
            j = stamps.setdefault(text[i : i + 2], i)
            join(i, j)
            join(i + 1, j + 1)
    return [labels[i % w] for i in range(N)]


def constraints(code, style):
    w, starts = STYLES[style]
    label = style.rstrip("0123456789")
    state = Problem(code, w, True, True, label, PUBLIC).prepare()
    assert not isinstance(state, str)
    row = edges(code, w, starts, PUBLIC)
    assert len(set(row)) == len(set(state.key))
    assert len(set(zip(row, (state.key[i % w] for i in range(N)), strict=True))) == len(set(row))
    mapping = defaultdict(dict)
    for i, x in PUBLIC.items():
        mapping[row[i]][code[i]] = x
    # 空欄は同じ行で既に使われた平文字を除外する。未知マス相互の制約は含まない。
    allowed = []
    for i in range(N):
        m = mapping[row[i]]
        v = m.get(code[i])
        assert v == state.fixed.get(state.roots[i])
        allowed.append(v if v is not None else "".join(x for x in AZ if x not in m.values()))
    return row, allowed


def shuffled(code, rows, allowed, kind, rng):
    q = [(i + 1 + AZ.index(y)) % 2 for i, y in enumerate(code)]
    by = defaultdict(list)
    for i in U:
        by[q[i], rows[i] if kind == "within" else None].append(i)
    copy = allowed.copy()
    chars = list(code)
    for ids in by.values():
        for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
            chars[i] = code[j]
            copy[i] = allowed[j]
    assert sorted(chars) == sorted(code)
    return copy


def generate(text, style, rng):
    plain = "".join(PUBLIC.get(i, x) for i, x in enumerate(text))
    w, starts = STYLES[style]
    ties = edges(plain, w, starts, {})
    for trial in range(1, 10001):
        rank = "".join(rng.sample(AZ, 26))
        shifts = [2 * rng.randrange(13) + (i + 1) % 2 for i in range(w)]
        key = [shifts[ties[i]] for i in range(w)]
        c = "".join(AZ[(rank.index(x) + key[i % w]) % 26] for i, x in enumerate(plain))
        if all(
            len({(plain[i : i + 2], c[i : i + 2]) for i in range(s, N - 1, 2)})
            == len({c[i : i + 2] for i in range(s, N - 1, 2)})
            for s in starts
        ):
            return {
                "plain": plain,
                "alphabet": rank,
                "key": key,
                "cipher": c,
                "style": style,
                "trial": trial,
            }
    return None


def samples():
    rng = Random(SEED)
    _, records = material()
    collection = []
    failed = []
    for style in STYLES:
        for n, x in enumerate(records):
            rec = generate(x["plaintext_97"], style, rng)
            if rec is None:
                failed.append([style, n])
            else:
                rec["index"] = n
                collection.append(rec)
    with gzip.GzipFile(filename=str(HERE / "samples.json.gz"), mode="wb", mtime=0) as f:
        f.write(json.dumps({"bank": collection, "failed": failed}, separators=(",", ":")).encode())
    print(len(collection), failed, flush=True)
    return collection, failed


if __name__ == "__main__":
    samples()
