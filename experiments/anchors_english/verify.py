"""H187　各綴りを許す分割の組合せ数による別計算と合成暗号の全件照合。"""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
import json
import re
from collections import Counter
from hashlib import sha256
from itertools import permutations
from math import comb
from pathlib import Path
from random import Random

import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "running_key_followup"
SEED = 18736
D, N = len(AZ), len(CT)
INDEX = {x: i for i, x in enumerate(AZ)}
LETTERS = np.arange(D)
with np.load(SOURCE / "audit/train_lm.npz") as data:
    L = [np.exp(data[f"ll{n}"].astype(float)) / D for n in range(1, 5)]
OUT = json.loads((HERE / "results.json").read_text("utf8"))
MODES = ("local", "shuffle", "target", "english")
CHECKS = Counter()


def bit(code, i):
    return (i + 1 + INDEX[code[i]]) % 2


def groups(code, known):
    a = np.full(26, -1, dtype=int)
    for i, x in known.items():
        rank = INDEX[x]
        value = bit(code, i)
        assert a[rank] in (value, -1)
        a[rank] = value
    return a


def count_matrix(g):
    left = D - np.count_nonzero(g >= 0)
    need = 13 - np.count_nonzero(g == 1)
    return np.array(
        [
            [comb(left - u - v, need - v) if 0 <= need - v <= left - u - v else 0 for v in range(6)]
            for u in range(6)
        ]
    )


def marginal(context, g, pattern):
    """最後の文字の直前までを一括列挙し、各綴りに両立する分割数を掛ける。"""
    counts = count_matrix(g)
    permitted = [LETTERS if b is None else LETTERS[g != 1 - b] for b in pattern[:-1]]
    paths = [v.ravel() for v in np.meshgrid(*permitted, indexing="ij")] if permitted else []
    history = [INDEX[ch] for ch in context]
    mass = np.ones(paths[0].size if paths else 1)
    z = np.zeros(len(mass), dtype=int)
    needed = [z.copy(), z.copy()]
    unknown = []
    for j, x in enumerate(paths):
        last = history[-3:]
        mass *= L[len(last)][tuple(last + [x])]
        history.append(x)
        q = pattern[j]
        if q is None:
            continue
        novel = g[x] == -1
        for k, prev in enumerate(paths[:j]):
            if pattern[k] is None:
                continue
            if pattern[k] != q:
                mass[x == prev] = 0
            novel &= x != prev
        needed[q] += novel
        unknown.append((x, novel, q))
    t = L[min(3, len(history))][tuple(history[-3:])]
    if not paths:
        t = t.reshape(1, -1)
    u, v = needed
    existing = counts[u, v] * mass
    q = pattern[-1]
    answer = existing @ t
    if q is not None:
        answer[g == 1 - q] = 0
        extra = counts[u + 1 - q, v + q] * mass
        answer[g < 0] = (extra @ t)[g < 0]
        # 未確定文字が再出現したら、追加して数えた分を取り消して既出の条件に戻す。
        for x, novel, b in unknown:
            diff = (existing - extra) if b == q else -extra
            values = np.where(novel, diff, 0.0) * t[np.arange(len(t)), x]
            answer += np.bincount(x, weights=values, minlength=D)
    assert np.all(answer >= -1e-9) and answer.sum() > 0
    return answer / answer.sum()


def compare(forecast, expected):
    err = float(np.max(np.abs(forecast - np.array(expected["A_to_Z"]))))
    CHECKS["worst"] = max(CHECKS["worst"], err)
    CHECKS["real"] += 1
    assert err < 1e-11, err
    assert "".join(AZ[i] for i in np.argsort(-forecast, kind="stable")[:3]) == expected["order"][:3]


def test_actual():
    fixed = groups(CT, PUBLIC)
    assert count_matrix(fixed)[0, 0] == OUT["real"]["partitions"]
    move = [i for i in range(N) if i not in PUBLIC and i not in (35, 77)]
    for start, d in [(34, 2), (74, 4)]:
        r = OUT["real"][str(start + d)]
        ctx = "".join(PUBLIC[i] for i in range(start - 3, start))
        b = [bit(CT, i) for i in range(start, start + d)]
        assert b == r["bits"] and r["context"] == ctx
        for m, obs in [("local", b), ("english", [None] * d), ("target", [None] * (d - 1) + b[-1:])]:
            compare(marginal(ctx, fixed, obs), r[m])
        # 71個から1個または3個を順に取る全パターンを直接数える。
        frequencies = Counter(
            tuple((start + j + 1 + INDEX[CT[i]]) % 2 for j, i in enumerate(indices))
            for indices in permutations(move, d - 1)
        )
        total = sum(frequencies.values())
        upper = 0
        assert len(frequencies) == len(r["shuffles"])
        for row in r["shuffles"]:
            seq = row["bits"]
            n = frequencies[tuple(seq[:-1])]
            assert n and abs(n / total - row["weight"]) < 1e-12 and seq[-1] == b[-1]
            compare(marginal(ctx, fixed, seq), row["local"])
            if max(row["local"]["A_to_Z"]) >= max(r["local"]["A_to_Z"]) - 1e-12:
                upper += n
        assert abs(upper / total - r["shuffle_upper"]) < 1e-12
    for key, start in [("first_four", 63), ("last_four", 70)]:
        r = OUT["holdout"][key]
        public = {i: x for i, x in PUBLIC.items() if i < start}
        ctx = "" if start == 63 else "".join(public[i] for i in range(start - 3, start))
        fixed = groups(CT, public)
        assert r["context"] == ctx and r["partitions"] == count_matrix(fixed)[0, 0]
        for d in range(1, 5):
            b = [bit(CT, i) for i in range(start, start + d)]
            trial = r["predictions"][str(start + d)]
            assert trial["truth"] == PUBLIC[start + d - 1]
            for m, obs in [("local", b), ("english", [None] * d), ("target", [None] * (d - 1) + b[-1:])]:
                compare(marginal(ctx, fixed, obs), trial[m])


def encode(plain, known, fixed, seed):
    rng = Random(seed)
    odds = rng.sample(AZ, 13)
    alpha = ["".join(x for x in AZ if (x in odds) == q) for q in (False, True)]
    code, inverse = [], []
    for i, x in enumerate(plain, 1):
        key = rng.randrange(13)
        shifted = [s[-key:] + s[:-key] for s in alpha]
        a, b = shifted[i % 2], shifted[1 - i % 2]
        # 刻字順の表を1位置ずつ実際に作る。
        alphabet = "".join(u + v for u, v in zip(a, b))
        assert sorted(alphabet) == list(AZ)
        y = AZ[alphabet.index(x)]
        code.append(y)
        inverse.append(alphabet[INDEX[y]])
    assert "".join(inverse) == plain
    locations = sorted(set(range(len(plain))) - set(known) - set(fixed))
    perm = list(locations)
    rng.shuffle(perm)
    other = code.copy()
    for i, j in zip(locations, perm):
        other[i] = code[j]
    assert sorted(code) == sorted(other)
    CHECKS["encrypted"] += 1
    return "".join(code), "".join(other)


def forecast(rows, text, ct, sh, pins, start, d):
    g = groups(ct, pins)
    ctx = text[start - 3 : start]
    assert all(i in pins for i in range(start - 3, start))
    patterns = [[bit(code, i) for i in range(start, start + d)] for code in (ct, sh)]
    patterns += [[None] * (d - 1) + patterns[0][-1:], [None] * d]
    truth = text[start + d - 1]
    compatible = (
        (g[INDEX["I"]] == g[INDEX["O"]] == patterns[0][-1])
        if d == 2
        else g[INDEX["N"]] == patterns[0][-1]
    )
    base = marginal(ctx, g, patterns[-1])
    forecast = []
    for k, p in enumerate(patterns):
        if k == 2:
            u = count_matrix(g)
            q = base * np.where(g == -1, u[1 - p[-1], p[-1]], (g == p[-1]) * u[0, 0])
            q = q / q.sum()
        elif k == 3:
            q = base
        elif k == 1 and p == patterns[0]:
            q = forecast[0]
        else:
            q = marginal(ctx, g, p)
        forecast.append(q)
    rows.append((truth, compatible, np.array(forecast)))


def statistics(rows, expected, d):
    truth = np.array([x[0] for x in rows])
    like = np.array([x[1] for x in rows], dtype=bool)
    answers = np.array([INDEX[x] for x in truth])
    assert len(rows) == expected["samples"]
    for mode, m in enumerate(MODES):
        data = expected[m]
        forecasts = np.array([x[2][mode] for x in rows])
        assigned = forecasts[np.arange(len(rows)), answers]
        rank = (forecasts >= assigned[:, None] - 1e-12).sum(axis=1)
        assert int((rank == 1).sum()) == data["top1"] and int((rank <= 3).sum()) == data["top3"]
        assert abs(np.log(assigned).mean() - data["log"]) < 1e-11
        match = np.isin(truth, ["O", "I"]) if d == 2 else np.ones(len(truth), dtype=bool)
        pos = truth == ("O" if d == 2 else "N")
        score = forecasts[:, INDEX["N"]]
        if d == 2:
            divider = forecasts[:, INDEX["I"]] + forecasts[:, INDEX["O"]]
            score = np.divide(forecasts[:, INDEX["O"]], divider, out=np.zeros(len(rows)), where=match)
        score = np.round(score, 10)
        for label, subset in [("all", match), ("compatible", match & like)]:
            yes, no = score[pos & subset], score[~pos & subset]
            r = data[label]
            assert (len(yes), len(no)) == (r["positive"], r["negative"])
            if len(yes) and len(no):
                auc = ((yes[:, None] > no) + 0.5 * (yes[:, None] == no)).mean()
                assert abs(auc - r["auc"]) < 1e-12
            if d == 2:
                assert (
                    r["binary_correct"]
                    == (yes > 0.5).sum() + (no < 0.5).sum() + 0.5 * (score[subset] == 0.5).sum()
                )


def test_books():
    bookdir = SOURCE / "clue_blind"
    info = json.loads((bookdir / "corpus_manifest.json").read_text("utf8"))
    train = json.loads((SOURCE / "audit/corpus_manifest.json").read_text("utf8"))["train"]
    authors = {m["author"] for m in train}
    t = OUT["test"]
    rows = {2: [], 4: []}
    counts = {2: Counter(), 4: Counter()}
    checksum = sha256()
    for book in info["books"]:
        if book["author"] in authors:
            continue
        ident = str(book["pg_id"])
        raw = (bookdir / f"corpus_cache/pg{ident}.txt").read_bytes()
        assert sha256(raw).hexdigest() == book["raw_sha256"]
        content = raw.decode("utf8", errors="replace")
        body = content[
            content.index("***", content.index("*** START OF") + 3) + 3 : content.rindex("*** END OF")
        ]
        words = re.findall("[A-Za-z]+", body)
        text = "".join(words).upper()
        assert len(text) == book["clean_alpha_len"]
        ptr, ends = 0, set()
        for word in words:
            ptr += len(word)
            ends.add(ptr)
            for j, d in [(34, 2), (74, 4)]:
                tail = "".join(PUBLIC[i] for i in range(j - 3, j))
                if ptr + d <= len(text) and word.upper().endswith(tail):
                    counts[d][text[ptr + d - 1]] += 1
        starts = []
        for i in sorted(ends):
            if (
                i >= 34
                and i + 63 <= len(text)
                and i + 40 in ends
                and (not starts or starts[-1] + 97 <= i - 34)
            ):
                starts.append(i - 34)
        offsets = sorted(Random(SEED + int(ident)).sample(starts, min(len(starts), 512)))
        assert offsets == t["offsets"][ident]
        for i in offsets:
            pt = text[i : i + N]
            pins = {j: pt[j] for j in PUBLIC}
            c, h = encode(pt, pins, [35, 77], SEED * 10000 + len(rows[2]))
            checksum.update((pt + c + h).encode())
            forecast(rows[2], pt, c, h, pins, 34, 2)
            forecast(rows[4], pt, c, h, pins, 74, 4)
        print(ident, len(offsets), flush=True)
    assert checksum.hexdigest() == t["digest"]
    for j, d in [("36", 2), ("78", 4)]:
        assert dict(counts[d]) == t["suffix_counts"][j]
        statistics(rows[d], t["scores"][j], d)


def test_plaques():
    payload = build_k123_payload()
    n = 0
    for name in ("k1", "k2", "k3"):
        entry = payload[name]
        text = entry["plaintext"]
        words = re.findall("[A-Z]+", entry["readable_plaintext"])
        assert "".join(words) == text
        for d, width in ((2, 13), (4, 11)):
            j, rows = 0, []
            for word in words:
                j += len(word)
                if j >= width and j + d <= len(text):
                    pins = dict(enumerate(text[j - width : j], j - width))
                    c, h = encode(text, pins, [j + d - 1], SEED * 20000 + n)
                    assert (
                        sha256((text + c + h).encode()).hexdigest()
                        == OUT["k123"]["digests"][f"{name}_{d}_{j}"]
                    )
                    forecast(rows, text, c, h, pins, j, d)
                    n += 1
            statistics(rows, OUT["k123"]["scores"][name][str(d)], d)
    assert len(OUT["k123"]["digests"]) == n


if __name__ == "__main__":
    test_actual()
    print("実物", dict(CHECKS), flush=True)
    test_plaques()
    test_books()
    print("全合成と対照の順位・平均対数確率・AUC一致", dict(CHECKS))
