"""H220　本文・偶奇の暗号化・集計と、抽出例の確率を別計算で検算。"""

import json
import re
from collections import Counter, defaultdict
from hashlib import sha256
from math import comb
from pathlib import Path
from random import Random

from experiments.anchors_breaks.run import SEED as KEY_SEED
from experiments.anchors_our_plan.language import GRID, artificial, joint, np, train
from experiments.anchors_replication.restore import ITEMS, clean_to_alpha, path
from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS, K4_CIPHERTEXT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FOCUS = AZ.index("P")
RANGE = range(len(K4_CIPHERTEXT))
GAPS = [34, 36, 37, 38]


def controls(text, pins, serial):
    a, b = artificial(text, pins, [], serial)
    rng = Random(KEY_SEED * 10000 + serial)
    alpha = "".join(rng.sample(AZ, len(AZ)))
    shifts = [rng.randrange(13) for _ in RANGE]
    code = []
    for pos, letter in enumerate(text, 1):
        row = alpha.index(letter)
        r = (row // 13 + pos) % 2
        output = AZ[r::2]
        d = shifts[pos - 1]
        code.append((output[d:] + output[:d])[row % 13])
    assert "".join(code) == a
    free = [i for i in RANGE if i not in pins]
    assert Counter(a[i] for i in free) == Counter(b[i] for i in free)
    rng.shuffle(free)
    assert all(a[i] == b[j] for i, j in zip(free, sorted(free), strict=True))
    assert all(a[i] == b[i] for i in pins)
    return a, b


def ratio(ct, pins):
    # 指定文字に矛盾しない2分割の数を直接組合せで数える。
    bits = [(AZ.index(c) + i + 1) % 2 for i, c in enumerate(ct)]
    tags = {x: bits[i] for i, x in pins.items()}
    assert all(tags[x] == bits[i] for i, x in pins.items())
    free = 26 - len(tags)
    ones = 13 - sum(tags.values())
    pool = np.array([tags.get(x, -1) for x in AZ])
    seen = np.zeros((2, GRID.shape[1]), dtype=np.int8)
    possible = np.ones(GRID.shape[1], dtype=bool)
    for j, (pos, x) in enumerate(zip(GAPS, GRID, strict=True)):
        q = bits[pos]
        status = pool[x]
        possible &= (status == -1) | (status == q)
        novel = status == -1
        for i in range(j):
            duplicate = GRID[i] == x
            if bits[GAPS[i]] != q:
                possible &= ~duplicate
            novel &= ~duplicate
        seen[q] += novel
    counts = np.zeros((5, 5))
    for a in range(5):
        for b in range(5):
            if a + b <= free and b <= ones:
                counts[a, b] = comb(free - a - b, ones - b) / comb(free, ones)
    return counts[seen[0], seen[1]] * possible


def predict_p(model, text, pins, stop, rows, ct, shuf):
    # 原文の既知区間から39を指定する経路としない経路の確率を求める。
    dist = np.zeros(model.n)
    for h, v in model.visible(text[21:34]).items():
        dist[h] = v
    for j in range(34, 38):
        dist = model.advance(dist, pins.get(j))
    num = model.advance(dist, "P")
    den = model.advance(dist)
    for x in text[39:stop]:
        num = model.advance(num, x)
        den = model.advance(den, x)
    assert abs(num.sum() / den.sum() - rows["language"]["p"]) < 1e-11
    mass = joint(model, pins, end=stop).sum(axis=0)
    for name, cipher in (("parity", ct), ("shuffle", shuf)):
        w = mass * ratio(cipher, pins)
        assert abs(w[FOCUS::26].sum() / w.sum() - rows[name]["p"]) < 1e-11


def verify_counts(doc):
    for key, tables in doc["summary"].items():
        rows = [r for r in doc["records"] if key in r]
        for label, calc in tables.items():

            def cond(x, label=label, key=key):
                return {
                    "all": True,
                    "test_pt": x["group"] == "test_pt",
                    "test_key": x["group"] == "test_key",
                    "near": x[key]["near"],
                    "start40": x["word_start"],
                    "capital": x["cap"],
                    "lowercase": not x["cap"],
                    "joined": not any(40 <= i <= 43 for i in x["breaks"]),
                    "cross": any(40 <= i <= 43 for i in x["breaks"]),
                    "overlap": x["overlap"],
                }[label]

            sub = [r for r in rows if cond(r)]
            assert calc["letters"] == Counter(r["answers"] for r in sub)
            assert (
                len(sub) == calc["n"]
                and len({r["book"] for r in sub}) == calc["volumes"]
            )
            for method in ("language", "parity", "shuffle"):
                threshold = doc["targets"][key][
                    "language" if method == "language" else "parity"
                ]
                for truth in ("P", "non_P"):
                    cells = [
                        r[key][method]
                        for r in sub
                        if (r["answers"] == "P") == (truth == "P")
                    ]
                    q = calc[method][truth]
                    assert (
                        len(cells) == q["n"]
                        and sum(x["top"] for x in cells) == q["top"]
                    )
                    assert sum(x["p"] >= 0.9 for x in cells) == q["high"]
                    assert sum(x["p"] >= threshold for x in cells) == q["as_high"]


def main():
    doc = json.loads((HERE / "results.json").read_text())
    previous = json.loads(
        (HERE.parent / "anchors_replication/results.json").read_text()
    )
    previous_positions = {(item[1], item[2]) for item in previous["positions"]}
    meta = {r["book"]: r for r in doc["source"]}
    verify_counts(doc)
    # 既知位置と同じ字を使う位置の番号で、対象の綴りと実物の群を照合。
    suffix = "".join(CRIB_CHARS[i - 1] for i in (67, 23, 69, 33, 34))
    tags = {x: (AZ.index(K4_CIPHERTEXT[j]) + j + 1) % 2 for j, x in CRIB_CHARS.items()}
    wanted = (AZ.index(K4_CIPHERTEXT[38]) + 39) % 2
    excluded = "".join(x for x in AZ if tags.get(x, wanted) != wanted)
    allowed = {"target_group": wanted, "excluded_by_public": excluded}
    for key in (suffix[:4], suffix):
        entries = [
            r for r in doc["records"] if key in r and r["answers"] not in excluded
        ]
        allowed[key] = dict(Counter(r["answers"] for r in entries))
    texts = []
    for rec in ITEMS:
        book = rec["pg_id"]
        if not meta[book]["valid"]:
            continue
        raw = path(rec).read_bytes()
        assert sha256(raw).hexdigest() == meta[book]["raw"]
        text = clean_to_alpha(raw.decode("utf8", errors="replace"))
        assert sha256(text.encode()).hexdigest() == rec["alpha_sha256"]
        for found in re.finditer("(?=" + suffix[:4] + ")", text):
            start = found.start() - 39
            if start < 0 or start + 97 > len(text):
                continue
            details = doc["records"][len(texts)]
            assert (details["book"], details["start"]) == (book, start + 1)
            assert details["overlap"] == ((book, start + 1) in previous_positions)
            assert details["answers"] == text[start + 38]
            assert details["fragment"] == text[start + 37 : start + 44]
            texts.append(text[start : start + 97])
    assert len(texts) == len(doc["records"])
    model, training = train(read_books(), False)
    assert training == doc["training"]
    buckets = defaultdict(int)
    sampled = total = 0
    for i, (row, text) in enumerate(zip(doc["records"], texts, strict=True)):
        for stop in (43, 44):
            if stop == 44 and text[43] != suffix[-1]:
                assert suffix not in row
                continue
            pins = {j: text[j] for j in set(CRIB_CHARS) | {35} | set(range(39, stop))}
            ct, shuf = controls(text, pins, doc["seed"] + i)
            src = row[text[39:stop]]
            assert src["near"] == (
                "P" not in pins.values()
                and (AZ.index(ct[38]) - AZ.index(ct[39])) % 2 == 0
            )
            total += 1
            label = (stop, row["group"], row["answers"] == "P")
            buckets[label] += 1
            if buckets[label] <= 2 or (
                row["answers"] != "P"
                and max(src[n]["p"] for n in ("language", "parity")) >= 0.9
            ):
                predict_p(model, text, pins, stop, src, ct, shuf)
                sampled += 1
    (HERE / "eligibility.json").write_text(json.dumps(allowed, indent=1) + "\n", "utf8")
    print(
        "verified",
        len(meta),
        "books",
        len(texts),
        "positions",
        total,
        "ciphers",
        sampled,
        "scores",
    )


if __name__ == "__main__":
    main()
