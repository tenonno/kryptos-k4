"""H258　41 A から42を予測する場合と、ST・DTを課す場合を別々に集計する。"""

from collections import Counter
from hashlib import sha256
from random import Random

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS

from .census import SHAPE, association, book, distribution, histogram, joint, read
from .common import (
    ACTUAL,
    AZ,
    CT,
    FOCUS,
    FRONT,
    LEFT,
    NO_LEFT,
    NUM,
    PROFILES,
    PUBLIC,
    SEED,
    SIZE,
    ST,
    TARGET,
    TOTAL,
    A,
    N,
    Q,
    candidates,
    encrypt,
    key,
    mix,
    pattern,
    read_left,
    read_suffix,
    save,
    visible,
)


def reductions():
    # 38〜44はすべて異なる列。同じ列の前半公開対応と、窓の1字を同時に確認。
    result = {}
    for i in FOCUS:
        b = (NUM[NO_LEFT[i]] + i + 1) % 2
        base = [x for x in AZ if Q.get(x, b) == b]
        legal = [x for x in base if any(candidates(NO_LEFT, FRONT | {i: x}, i % 9))]
        assert base == legal
        result[i + 1] = "".join(legal)
    assert len({i % 9 for i in (*FOCUS, LEFT, TARGET)}) == 7
    return result


def draw(entry, text, rng, samples, with_l=False):
    # 抽出時は指定平文字の条件だけを使い、42を参照しない。
    x = np.frombuffer(text.encode(), dtype=np.uint8)
    n = len(text) - 96
    for label, (left, suffix) in PROFILES.items():
        eligible = np.ones(n, dtype=bool)
        if with_l:
            if not left:
                continue
            eligible &= x[39 : 39 + n] == ord(PUBLIC[66])
        if left:
            eligible &= x[LEFT : LEFT + n] == ord(A)
        for i, y in enumerate(suffix, 44 - len(suffix)):
            eligible &= x[i : i + n] == ord(y)
        ids = np.flatnonzero(eligible)
        for j in rng.sample(range(len(ids)), min(SIZE, len(ids))):
            offset = int(ids[j])
            plain = "".join(
                PUBLIC.get(i, x) for i, x in enumerate(text[offset : offset + 97])
            )
            seed = (SEED + int(with_l)) * 1000000 + len(samples)
            c = encrypt(plain, key(seed, suffix, with_l))
            other = mix(c, suffix, rng, with_l)
            assert all(c[i] == x for i, x in NO_LEFT.items() if i in FRONT)
            assert not left or c[LEFT] == CT[LEFT]
            assert not with_l or c[39] == NO_LEFT[39]
            assert not suffix or c[44 - len(suffix) : 44] == "".join(
                NO_LEFT[i] for i in range(44 - len(suffix), 44)
            )
            samples.append(
                [
                    entry["split"],
                    entry["pg_id"],
                    offset + 1,
                    label,
                    seed,
                    plain[TARGET],
                    c,
                    other,
                ]
            )


def predict(code, profile, reference):
    left, suffix = PROFILES[profile]
    obs = visible(code, left)
    assert read_left(obs) == (A if left else None)
    if suffix == ST:
        assert read_suffix(obs) == ST
    bits = pattern(obs)
    weights = reference[profile][bits]
    if not max(weights):
        return bits, None
    return bits, AZ[max(range(26), key=weights.__getitem__)]


def archive(samples):
    # 原文と鍵種から再生できる97字列は、全長の照合値と採点した5刻字に絞って保存。
    check = sha256()
    records = []
    for *params, positive, negative in samples:
        check.update((positive + negative).encode())
        records.append(
            params + ["".join(c[i] for i in FOCUS) for c in (positive, negative)]
        )
    return {"sha256": check.hexdigest(), "rows": records}


def grade(samples, tables):
    out = {
        g: {
            p: {"positive": Counter(), "negative": Counter(), "paired": Counter()}
            for p in PROFILES
        }
        for g in GROUPS
    }
    for g, _, _, profile, _, truth, c, shuffled in samples:
        ref = tables[GROUPS[1 - GROUPS.index(g)]]
        pair = {}
        counts = out[g][profile]
        for strand, code in (("positive", c), ("negative", shuffled)):
            bits, x = predict(code, profile, ref)
            row = counts[strand]
            row["n"] += 1
            row["true_N"] += truth == N
            row["available"] += x is not None
            row["hit"] += x == truth
            row["guess_N"] += x == N
            row["correct_N"] += x == truth == N
            if bits == ACTUAL:
                row["same_pattern"] += 1
                row["same_hit"] += x == truth
                row["same_N"] += truth == N
            pair[strand] = (bits, x)
        b, p = pair["positive"]
        t, q = pair["negative"]
        counts["paired"]["unchanged_bits"] += b == t
        counts["paired"]["gain"] += p == truth and q != truth
        counts["paired"]["loss"] += p != truth and q == truth
    return out


def main():
    rng = Random(SEED)
    samples = []
    docs = {
        "seed": SEED,
        "splits": TOTAL,
        "front": {str(i + 1): x for i, x in FRONT.items()},
        "actual_pattern": ACTUAL,
        "visible": [i + 1 for i in FOCUS],
        "legal": reductions(),
    }
    books = []
    tables = {}
    for g in GROUPS:
        full = np.zeros((32, *SHAPE), dtype=np.int64)
        plain = np.zeros(SHAPE, dtype=np.int64)
        restricted = np.zeros_like(plain)
        base = np.zeros_like(plain)
        detail = np.zeros((2, 26, 26), dtype=np.int64)
        for entry in ITEMS:
            if entry["split"] != g:
                continue
            text = read(entry)
            z, raw, x, pair = book(text)
            full += z
            plain += raw
            restricted += x["raw"]
            base += x["q41"]
            detail += x["detail"]
            row = {"id": entry["pg_id"], "group": g, "windows": len(pair), "pred": {}}
            for label, args in PROFILES.items():
                row["pred"][label] = [
                    histogram(v, *args).tolist() for v in (z[ACTUAL], raw, x["raw"])
                ]
            books.append(row)
            draw(entry, text, rng, samples)
            if len(books) % 8 == 0:
                print(g, len(books), len(samples), flush=True)
        predicted = {}
        tables[g] = {}
        for name, args in PROFILES.items():
            counts = [b["pred"][name] for b in books if b["group"] == g]
            ranks = np.array([c[0] for c in counts])
            weight = histogram(full[ACTUAL], *args)
            assert np.array_equal(weight, ranks.sum(0))
            tables[g][name] = histogram(full, *args).tolist()
            predicted[name] = {
                "observed": distribution(weight),
                "baseline": distribution(histogram(plain, *args)),
                "unweighted": distribution(histogram(restricted, *args)),
                "books": int((ranks.sum(1) > 0).sum()),
                "N_first": int(
                    (
                        ranks[:, NUM[N]] > np.delete(ranks, NUM[N], axis=1).max(axis=1)
                    ).sum()
                ),
            }
            r = predicted[name]
            print(
                name,
                r["observed"]["N"],
                r["observed"]["top"][:2],
                r["baseline"]["N"],
                r["N_first"],
                flush=True,
            )
        extra = {}
        for on, suffix in PROFILES.values():
            if on:
                continue
            extra[suffix or "none"] = {
                "q41_only": distribution(histogram(base, False, suffix)),
                "hide41": association(joint(full[ACTUAL], suffix)),
                "keep41": association(joint(base, suffix)),
            }
        docs[g] = {
            "windows": int(plain.sum()),
            "profiles": predicted,
            "association": extra,
            "detail_44T": detail.tolist(),
            "joint": full[ACTUAL].tolist(),
        }
    save("results.json", docs)
    save("bookwise.json.gz", books)
    save("tables.json.gz", tables)
    save("samples.json.gz", archive(samples))
    save("control.json", grade(samples, tables))


if __name__ == "__main__":
    main()
