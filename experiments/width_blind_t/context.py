"""H263　原文で44 T が入る単語、語中位置、前後の並びを調べる。"""

import gzip
import json
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from math import comb
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as RAW
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
LONG = [i for i in range(34, 50) if not 40 <= i <= 43]
SHORT = [i for i in LONG if 37 <= i < 47]
AREAS = {"short": SHORT, "long": LONG}
Q = {i: (i + 1 + AZ.index(RAW[i])) & 1 for i in (*PUBLIC, *LONG)}
TAG = {x: Q[i] for i, x in PUBLIC.items()}
T = PUBLIC[24]
FREE = sorted(set(AZ) - TAG.keys())
N1 = 13 - sum(TAG.values())
SIZE = comb(len(FREE), N1)
STATE = np.array([TAG.get(x, -1) for x in AZ], dtype=np.int8)


def load(name):
    raw = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def masks():
    odds = [0] * 26
    for k, extra in enumerate(combinations(FREE, N1)):
        for j, x in enumerate(AZ):
            if TAG.get(x, x in extra):
                odds[j] |= 1 << k
    all_bits = (1 << SIZE) - 1
    return {i: [v if Q[i] else all_bits ^ v for v in odds] for i in LONG}


def weights(a, slots, allow):
    # 全1,716分割のうち、可視刻字を全て説明できる分割の共通部分を直接取る。
    n = len(a) - 96
    live = np.ones(n, dtype=bool)
    for j in slots:
        live &= STATE[a[j : j + n]] != 1 - Q[j]
    ids = np.flatnonzero(live)
    population = []
    possible = (1 << SIZE) - 1
    for i in ids.tolist():
        support = possible
        for j in slots:
            support &= allow[j][a[i + j]]
        population.append(support.bit_count())
    v = np.asarray(population, dtype=np.int64)
    return ids[v > 0], v[v > 0]


@lru_cache(None)
def signature(code):
    labels = [(code >> (3 * j)) & 7 for j in range(6)]
    free = sorted(set(labels) - {0, 1})
    row = np.zeros(64, dtype=np.int64)
    for bits in product((0, 1), repeat=len(free)):
        color = {0: 0, 1: 1} | dict(zip(free, bits, strict=True))
        out = sum(color[v] << j for j, v in enumerate(labels))
        k = N1 - sum(bits)
        if 0 <= k <= len(FREE) - len(bits):
            row[out] = comb(len(FREE) - len(bits), k)
    assert row.sum() == SIZE
    return row


def project(a, slots):
    # 6位置の偶奇分布を公開外の文字の初出位置に圧縮して別に数え直す。
    n = len(a) - 96
    code = np.zeros(n, dtype=np.int32)
    for j, i in enumerate(slots):
        letters = a[i : i + n]
        mark = STATE[letters]
        mark[mark < 0] = 2 + j
        for k in reversed(range(j)):
            b = slots[k]
            mark[(mark >= 2) & (letters == a[b : b + n])] = k + 2
        code += mark.astype(np.int32) << (3 * j)
    unique, pos = np.unique(code, return_inverse=True)
    counts = np.bincount(pos * 26 + a[43 : 43 + n], minlength=26 * len(unique)).reshape(
        -1, 26
    )
    assignments = np.stack([signature(int(j)) for j in unique])
    return assignments.T @ counts


def extract(rec):
    body = path(rec).read_bytes().decode("utf8", errors="replace")
    raw = unicodedata.normalize("NFKD", strip_gutenberg_boilerplate(body)).upper()
    words = re.findall("[A-Z]+", raw.replace("'", "").replace("’", ""))
    text = "".join(words)
    assert sha256(text.encode()).hexdigest() == rec["alpha_sha256"]
    return text, words


def empty():
    return {
        k: Counter()
        for k in (
            "raw",
            "mass",
            "role",
            "tokens",
            "after1",
            "after2",
            "after3",
            "before1",
            "before2",
        )
    }


def add(data, text, words, ends, a, ids, wt):
    letters = a[ids + 43]
    data["raw"].update(
        dict(zip(AZ, np.bincount(letters, minlength=26).tolist(), strict=True))
    )
    data["mass"].update(
        dict(
            zip(
                AZ,
                np.bincount(letters, weights=wt, minlength=26)
                .astype(np.int64)
                .tolist(),
                strict=True,
            )
        )
    )
    take = letters == AZ.index(T)
    t = ids[take] + 43
    k = np.searchsorted(ends, t, side="right")
    for j, p, v in zip(k.tolist(), t.tolist(), wt[take].tolist(), strict=True):
        word = words[j]
        left = ends[j] - len(word) == p
        right = ends[j] == p + 1
        role = (
            "alone"
            if left and right
            else "start"
            if left
            else "end"
            if right
            else "inside"
        )
        data["tokens"][role, word] += v
        data["role"][role] += v
        data["after1"][text[p + 1]] += v
        data["after2"][text[p + 1 : p + 3]] += v
        data["after3"][text[p + 1 : p + 4]] += v
        data["before1"][text[p - 1]] += v
        data["before2"][text[p - 2 : p]] += v


def summarize(data, baseline):
    total = sum(data["mass"].values())
    n = data["mass"][T]
    old = sum(baseline["mass"].values())
    result = {
        "total": total,
        "T": n,
        "windows": sum(data["raw"].values()),
        "raw": dict(data["raw"]),
    }
    for key in ("role", "after1", "after2", "after3", "before1", "before2"):
        assert sum(data[key].values()) == n
        result[key] = {x: v / n for x, v in data[key].most_common(16)}
    assert sum(data["tokens"].values()) == n
    result["words"] = [[a, w, v / n] for (a, w), v in data["tokens"].most_common(15)]
    if data is not baseline:
        delta = {
            k: v / total - baseline["tokens"][k] / old
            for k, v in data["tokens"].items()
        }
        result["increase"] = [
            [
                a,
                w,
                delta[a, w],
                data["tokens"][a, w] / total,
                baseline["tokens"][a, w] / old,
            ]
            for a, w in sorted(delta, key=delta.get, reverse=True)[:12]
        ]
    return result


def reduce_table(table, slots):
    reduced = np.zeros((64, 26), dtype=np.int64)
    for k, r in enumerate(table):
        idx = sum(((k >> LONG.index(i)) & 1) << j for j, i in enumerate(slots))
        reduced[idx] += r
    return reduced


def main():
    original = load("results.json")
    saved = {x["id"]: x for x in load("bookwise.json")}
    tables = load("tables.json.gz")
    out = {}
    allow = masks()
    for group in GROUPS:
        scores = {k: empty() for k in ("baseline", "short", "long")}
        projects = [SHORT, LONG[:6], LONG[6:], LONG[:3] + LONG[-3:]]
        accum = [np.zeros((64, 26), dtype=np.int64) for _ in projects]
        for rec in ITEMS:
            if rec["split"] != group:
                continue
            text, words = extract(rec)
            a = np.frombuffer(text.encode(), np.uint8) - ord(AZ[0])
            ends = np.cumsum(list(map(len, words)))
            n = len(a) - 96
            add(
                scores["baseline"],
                text,
                words,
                ends,
                a,
                np.arange(n),
                np.ones(n, dtype=np.int64),
            )
            for name, slots in AREAS.items():
                ids, wt = weights(a, slots, allow)
                check = np.bincount(a[ids + 43], weights=wt, minlength=26)
                assert np.array_equal(check, saved[rec["pg_id"]][name])
                add(scores[name], text, words, ends, a, ids, wt)
            for j, p in enumerate(projects):
                accum[j] += project(a, p)
        for j, p in enumerate(projects):
            assert np.array_equal(accum[j], reduce_table(tables[group], p))
        out[group] = {}
        for part, v in scores.items():
            factor = SIZE if part == "baseline" else 1
            assert [v["mass"][x] * factor for x in AZ] == original[group][part][
                "weights"
            ]
            out[group][part] = summarize(v, scores["baseline"])
            info = out[group][part]
            print(
                group,
                part,
                info["windows"],
                info["role"],
                info["words"][:4],
                info.get("increase", [])[:2],
                flush=True,
            )
    (HERE / "context.json").write_text(
        json.dumps(out, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
