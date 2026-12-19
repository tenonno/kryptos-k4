"""H258　可視位置の同字関係を圧縮して全分布を再計算。合成を列ごとに再暗号化。"""

import gzip
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate, product
from math import comb
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, K4_CIPHERTEXT, check_cribs
from k4.data import STD_ALPHABET as AZ

from .common import encrypt, key, pattern, read_left, read_suffix, visible

HERE = Path(__file__).resolve().parent
FRONT = dict(enumerate(min(CRIBS.items())[1], min(CRIBS)))
FOCUS = [37, 38, 39, 42, 43]
SIDE = {x: (i + 1 + AZ.index(K4_CIPHERTEXT[i])) % 2 for i, x in FRONT.items()}
FREE = 26 - len(SIDE)
NEED = 13 - sum(SIDE.values())
SIDES = [(i + 1 + AZ.index(K4_CIPHERTEXT[i])) % 2 for i in FOCUS + [40]]
INDEX = sum(int(z) << k for k, z in enumerate(SIDES[:5]))
I = AZ.index
A, N, S, T, D = PUBLIC[22], PUBLIC[25], PUBLIC[32], PUBLIC[33], AZ[3]
ST = S + T
STATS = Counter()


def load(name):
    data = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def guard(doc):
    class Restricted:
        def __init__(self, left):
            self.allowed = set(FRONT) | set(FOCUS) | ({40} if left else set())

        def __getitem__(self, i):
            assert i in self.allowed and i != 41
            return K4_CIPHERTEXT[i]

    for left in (False, True):
        obs = visible(Restricted(left), left)
        assert pattern(obs) == INDEX
        assert read_left(obs) == (A if left else None)
        assert read_suffix(obs) == ST
        for y in AZ:
            raw = obs | {41: y}
            if not left:
                raw[40] = y
            assert visible(raw, left) == obs
            STATS["masked_checks"] += 1
    for i in FOCUS + [40]:
        peers = [j for j in FRONT if (i - j) % 9 == 0]
        possible = set()
        for d in range(-25, 0, 2):
            reverse = {}
            for j in peers:
                y = AZ[(I(K4_CIPHERTEXT[j]) + d * ((j - i) // 9)) % 26]
                reverse.setdefault(y, set()).add(FRONT[j])
            if any(len(v) != 1 for v in reverse.values()) or len(reverse) != len(
                {FRONT[j] for j in peers}
            ):
                continue
            possible |= reverse.get(
                K4_CIPHERTEXT[i], set(AZ) - {FRONT[j] for j in peers}
            )
        b = (i + 1 + I(K4_CIPHERTEXT[i])) % 2
        result = "".join(x for x in AZ if x in possible and SIDE.get(x, b) == b)
        assert result == (A if i == 40 else doc["legal"][str(i + 1)])


def alphabet():
    # 公開文字には0と1、公開外には同じ文字の最初の可視位置を付ける。
    # 得られるラベル順に群を割り当て、余った文字の組合せ数だけ足す。
    rows = np.zeros((7**5, 32), dtype=np.int64)
    left = np.zeros((7**5, 8), dtype=np.int64)
    for idx, seq in enumerate(product(range(7), repeat=5)):
        if any(v >= 2 and seq.index(v) != v - 2 for v in seq):
            continue
        tokens = sorted(set(seq) - {0, 1})
        for bits in product(range(2), repeat=len(tokens)):
            values = dict(zip(tokens, bits, strict=True)) | {0: 0, 1: 1}
            k = sum(values[v] << n for n, v in enumerate(seq))
            rows[idx, k] = comb(FREE - len(tokens), NEED - sum(bits))
            if k == INDEX:
                for s, b in values.items():
                    if b == SIDES[5]:
                        left[idx, s] = rows[idx, k]
                left[idx, 7] = comb(FREE - len(tokens) - 1, NEED - sum(bits) - SIDES[5])
        assert rows[idx].sum() == comb(FREE, NEED)
    return rows, left


def signature(x):
    n = len(x) - 96
    tag = np.array([SIDE.get(u, -1) for u in AZ], dtype=np.int16)
    letters = [x[i : i + n] for i in FOCUS + [40]]
    code = np.zeros(n, dtype=np.int32)
    for j, c in enumerate(letters):
        extra = tag[c]
        extra[extra < 0] = j + 2
        for k in reversed(range(j)):
            ok = (c == letters[k]) & (extra >= 2)
            extra[ok] = k + 2
        if j != 5:
            code = code * 7 + extra
    return code, extra


def part(cube, name):
    prefix, suffix = name.split("_")
    mask = {"none": [0, 1, 2, 3], "T": [1, 2, 3], "ST": [2], "DT": [3]}[suffix]
    both = np.take(cube, mask, axis=-3).sum(axis=-3)
    return both[..., I(A), :] if prefix == "A" else both.sum(axis=-2)


def tally(a, q, w):
    n = len(a) - 96
    y = a[42 : 42 + n]
    z = a[43 : 43 + n]
    tail = np.select((z != I(T), y == I(S), y == I(D)), (0, 2, 3), default=1)
    stamp = (tail * 26 + a[40 : 40 + n]) * 26 + a[41 : 41 + n]
    unique, ids = np.unique(q, return_inverse=True)
    bins = ids * 2704 + stamp
    counts = np.bincount(bins, minlength=len(unique) * 2704).reshape(len(unique), 2704)
    table = w[unique].astype(float).T @ counts
    return table.astype(np.int64).reshape(32, 4, 26, 26), stamp


def boundary(text, bounds, a, weight, output):
    n = len(text) - 96
    active = (a[40 : 40 + n] == I(A)) & (a[43 : 43 + n] == I(T)) & (weight > 0)
    live = a[42 : 42 + n]
    for j in np.flatnonzero(active & ((live == I(S)) | (live == I(D)))).tolist():
        token = text[j + 40 : j + 44]
        markers = [j + k in bounds for k in range(40, 45)]
        for label in (token, text[j + 39] + token):
            if len(label) > 4 and label[0] != PUBLIC[66]:
                continue
            obj = output[label]
            obj["occurrences"] += 1
            w = int(weight[j])
            obj["mass"] += w
            for k, b in enumerate(markers):
                if b:
                    obj["end_" + str(40 + k)] += w
            if markers[0] and not markers[1] and markers[2]:
                obj["word_41_42"] += w
            if markers[0] and not markers[1] and not markers[2] and markers[3]:
                obj["word_41_43"] += w


def recalc(doc, added, refs, blobs):
    bybook = {v["id"]: v for v in load("bookwise.json.gz")}
    rows, left = alphabet()
    output = {}
    for group in GROUPS:
        full = np.zeros((32, 4, 26, 26), dtype=np.int64)
        extra = np.zeros_like(full)
        q41 = np.zeros_like(full[0])
        detail = np.zeros((2, 26, 26), dtype=np.int64)
        bounds = defaultdict(Counter)
        for e in ITEMS:
            if e["split"] != group:
                continue
            raw = strip_gutenberg_boilerplate(
                path(e).read_bytes().decode("utf8", errors="replace")
            )
            words = re.findall(
                "[A-Z]+",
                unicodedata.normalize("NFKD", raw)
                .upper()
                .replace("'", "")
                .replace("’", ""),
            )
            text = "".join(words)
            assert sha256(text.encode()).hexdigest() == e["alpha_sha256"]
            blobs[e["pg_id"]] = text
            x = np.frombuffer(text.encode(), np.uint8) - ord(AZ[0])
            n = len(text) - 96
            q, t = signature(x)
            tally32, idx = tally(x, q, rows)
            full += tally32
            weight = rows[q, INDEX]
            boundary(text, set(accumulate(map(len, words))), x, weight, bounds)
            fixed = (x[39 : 39 + n] == I(PUBLIC[66])) & (x[40 : 40 + n] == I(A))
            u, ix = np.unique(q[fixed], return_inverse=True)
            mat = np.bincount(ix * 2704 + idx[fixed], minlength=len(u) * 2704).reshape(
                len(u), 2704
            )
            extra += (
                (rows[u].astype(float).T @ mat).astype(np.int64).reshape(32, 4, 26, 26)
            )
            np.add.at(q41.reshape(-1), idx, left[q, t])
            good = x[43 : 43 + n] == I(T)
            np.add.at(
                detail,
                (
                    (x[40 : 40 + n][good] == I(A)).astype(np.int32),
                    x[41 : 41 + n][good],
                    x[42 : 42 + n][good],
                ),
                weight[good],
            )
            plain = np.bincount(idx, minlength=2704).reshape(4, 26, 26)
            count = np.bincount(idx[weight > 0], minlength=2704).reshape(4, 26, 26)
            for label, expected in bybook[e["pg_id"]]["pred"].items():
                for basis, observed in zip(
                    (tally32[INDEX], plain, count), expected, strict=True
                ):
                    assert np.array_equal(part(basis, label), observed)
            STATS["windows"] += n
        assert np.array_equal(full[INDEX], doc[group]["joint"])
        assert np.array_equal(detail, doc[group]["detail_44T"])
        for flag, array in ((False, full), (True, extra)):
            for label, table in refs[flag][group].items():
                expected = part(array, label)
                assert np.array_equal(expected, table)
                record = added[group][label] if flag else doc[group]["profiles"][label]
                assert np.array_equal(expected[INDEX], record["observed"]["weights"])
                assert np.array_equal(
                    expected.sum(axis=0),
                    np.array(record["baseline"]["weights"]) * comb(FREE, NEED),
                )
                STATS["distributions"] += 32
        for ending, row in doc[group]["association"].items():
            assert np.array_equal(
                row["q41_only"]["weights"], part(q41, "hidden_" + ending)
            )
        output[group] = bounds
        print(group, STATS, flush=True)
    return output


def test_samples(archive, ref, expected, blobs, flag):
    rows = archive["rows"]
    digest = sha256()
    check = {
        g: {
            p: {"positive": Counter(), "negative": Counter(), "paired": Counter()}
            for p in ref[g]
        }
        for g in GROUPS
    }
    seen = Counter()
    for group, book, start, name, seed, truth, used, shuffled in rows:
        prefix, suffix = name.split("_")
        suffix = "" if suffix == "none" else suffix
        original = blobs[book][start - 1 : start + 96]
        assert len(original) == 97 and original[41] == truth
        assert (not flag or original[39] == PUBLIC[66]) and (
            prefix == "hidden" or original[40] == A
        )
        assert original[44 - len(suffix) : 44] == suffix
        plain = "".join(PUBLIC.get(i, x) for i, x in enumerate(original))
        assert check_cribs(plain) == (24, 24)
        # 秘密鍵を記録種から展開。再暗号化は列ごとに切り出し、基本表置換の後に回す。
        secret = key(seed, suffix, flag)
        c = encrypt(plain, secret)
        assert "".join(c[i] for i in FOCUS) == used
        changed = list(c)
        for i, y in zip(FOCUS, shuffled, strict=True):
            changed[i] = y
        negative = "".join(changed)
        digest.update((c + negative).encode())
        odd = None
        for j, (delta, alphabet) in enumerate(secret):
            assert delta % 2 and sorted(alphabet) == list(AZ)
            side = {x for x, v in zip(AZ, alphabet, strict=True) if (I(v) + j + 1) % 2}
            assert len(side) == 13 and (odd is None or side == odd)
            odd = side
            start_letters = plain[j::9].translate(str.maketrans(AZ, alphabet))
            turns = range(0, delta * len(start_letters), delta)
            cipher = "".join(
                AZ[(I(x) + phase) % 26]
                for x, phase in zip(start_letters, turns, strict=True)
            )
            assert cipher == c[j::9]
        fixed = set(FRONT) | set(range(44 - len(suffix), 44))
        if flag:
            fixed.add(39)
        if prefix == "A":
            fixed.add(40)
        assert all(c[j] == K4_CIPHERTEXT[j] for j in fixed)
        assert sorted(c) == sorted(negative)
        mobile = set(FOCUS) - fixed
        assert all(negative[k] == c[k] for k in range(97) if k not in mobile)
        seen[book, name, start] += 1
        refgroup = next(x for x in GROUPS if x != group)
        summary = check[group][name]
        pair = []
        bits = []
        for k, text in zip(("positive", "negative"), (c, negative), strict=True):
            label = int(
                "".join(str((i + 1 + I(text[i])) % 2) for i in reversed(FOCUS)), 2
            )
            weights = ref[refgroup][name][label]
            guess = AZ[weights.index(max(weights))] if sum(weights) else None
            dest = summary[k]
            dest["n"] += 1
            dest["true_N"] += truth == N
            dest["available"] += guess is not None
            dest["hit"] += guess == truth
            dest["guess_N"] += guess == N
            dest["correct_N"] += guess == truth == N
            if label == INDEX:
                dest["same_pattern"] += 1
                dest["same_hit"] += guess == truth
                dest["same_N"] += truth == N
            bits.append(label)
            pair.append(guess == truth)
        summary["paired"]["unchanged_bits"] += bits[0] == bits[1]
        summary["paired"]["gain"] += pair == [True, False]
        summary["paired"]["loss"] += pair == [False, True]
    assert max(seen.values()) == 1 and check == expected
    assert digest.hexdigest() == archive["sha256"]
    STATS["additional_secrets" if flag else "main_secrets"] += len(rows)
    return {
        p: {
            k: dict(sum((Counter(expected[g][p][k]) for g in GROUPS), Counter()))
            for k in ("positive", "negative", "paired")
        }
        for p in ref[GROUPS[0]]
    }


def main():
    doc = load("results.json")
    added = load("with_l.json")
    guard(doc)
    refs = {False: load("tables.json.gz"), True: load("l_tables.json.gz")}
    blobs = {}
    bounds = recalc(doc, added, refs, blobs)
    main = test_samples(
        load("samples.json.gz"), refs[False], load("control.json"), blobs, False
    )
    supplement = test_samples(
        load("l_samples.json.gz"), refs[True], added["control"], blobs, True
    )
    result = {
        "counts": STATS,
        "main": main,
        "additional": supplement,
        "boundaries": bounds,
    }
    (HERE / "verification.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf8"
    )
    print(STATS, flush=True)


if __name__ == "__main__":
    main()
