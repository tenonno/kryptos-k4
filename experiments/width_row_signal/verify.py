"""H233　実物・合成・並べ替えの全得点を独立実装で再計算し、全鍵を97字照合する。"""

import gzip
import json
import subprocess
import tempfile
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
from math import comb, factorial, log, prod
from pathlib import Path
from random import Random
from statistics import median

import numpy as np

from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS, CRIBS, K4_CIPHERTEXT, STD_ALPHABET, check_cribs

# 比較元の全数値だけを呼び戻す。集計、再暗号化、再計算には使わない。
from .scores import batch, compile_engine

HERE = Path(__file__).resolve().parent
ALPHABET = STD_ALPHABET
PUBLIC = CRIB_CHARS
F = dict(enumerate(CRIBS[min(CRIBS)], min(CRIBS)))
TESTS = (
    "blind",
    "small",
    "unknown",
    "add_ct",
    "complete",
    "front53",
    "pins53",
    "pins73",
    "front_gain",
    "back_gain",
)
FOCUS = {x - 1 for x in [1, 2, 13, 20, *range(35, 47), 78, 83, 93, 94]}
GROUPS = bytes(2 if i in F else 3 if i in PUBLIC else 1 if i in FOCUS else 0 for i in range(97))
CORE = [i for i, group in enumerate(GROUPS) if group == 0]
LABELS = bytes(ALPHABET.index(PUBLIC[i]) if i in PUBLIC else 255 for i in range(97))
EPS = 1e-10


def read(filename):
    data = (HERE / filename).read_bytes()
    return json.loads(gzip.decompress(data) if filename.endswith(".gz") else data)


def check_examples():
    obj = read("examples.json.gz")
    books = {n: "".join(parts) for n, parts in read_books().items()}
    assert obj["alphabet"] == ALPHABET and obj["direction"] == "forward"
    assert obj["first_column"] == 1 and obj["first_row"] == 0 and obj["seed"] == 23309
    hits = Counter()
    offsets = set()
    rows = obj["rows"]
    expected = ("5", "7", "9", "11", "13", "16", "9small", "9pins")
    for n, e in enumerate(rows):
        book = e["book"]
        start = e["start"] - 1
        assert (book, start) not in offsets and start % 97 == 0
        offsets.add((book, start))
        tag = e["tag"]
        assert tag == expected[n // 128]
        hits[book, tag] += 1
        p = e["plaintext"]
        c = e["cipher"]
        assert len(p) == len(c) == 97 and check_cribs(p) == (24, 24)
        assert all(i in PUBLIC or x == books[book][start + i] for i, x in enumerate(p))
        if tag == "9pins":
            assert all(c[i] == K4_CIPHERTEXT[i] for i in PUBLIC)
        width = 9 if tag in ("9pins", "9small") else int(tag)
        assert width == len(e["shifts"]) == len(e["tables"])
        assert len(set(e["odd"])) == 13
        restored = [""] * 97
        for j, (table, d) in enumerate(zip(e["tables"], e["shifts"], strict=True)):
            assert "".join(sorted(table)) == ALPHABET and d in range(26) and (d + width) % 2 == 0
            if tag == "9small":
                assert d in (1, 3, 23, 25)
            names = dict(zip(ALPHABET, table, strict=True))
            wheel = ALPHABET
            assert all(
                (x in e["odd"]) == ((ALPHABET.index(y) + j + 1) % 2 == 1) for x, y in names.items()
            )
            for i in range(j, 97, width):
                restored[i] = wheel[ALPHABET.index(names[p[i]])]
                wheel = wheel[d:] + wheel[:d]
        assert "".join(restored) == c
    assert len(rows) == 1024 and all(hits[b, t] == 16 for b in books for t in expected)
    return rows


def reorder(text, number, t):
    code = bytes(map(ALPHABET.index, text))
    selections = [list(range(97)) for _ in range(t)]
    for section in range(2):
        rng = Random(2330900000 + 2 * number + section)
        for selection in selections[1:]:
            for odd in (False, True):
                slots = [j for j in range(97) if GROUPS[j] == section and bool(code[j] % 2) == odd]
                perm = rng.sample(range(len(slots)), len(slots))
                for i, ix in enumerate(perm):
                    selection[slots[i]] = slots[ix]
    expected = list(range(97))
    assert all(sorted(s) == expected for s in selections)
    return np.frombuffer(code, dtype=np.uint8)[np.asarray(selections, dtype=np.int16)]


def recount(exe, rows):
    t = rows.shape[1]
    raw = t.to_bytes(4, "little") + LABELS + GROUPS + rows.tobytes()
    replay = subprocess.check_output([str(exe)], input=raw)
    scores = np.frombuffer(replay, dtype="<f8").reshape(len(rows), 16, t, 10).transpose(0, 2, 1, 3)
    with np.errstate(divide="ignore"):
        return np.log(scores)


def recheck_totals(obs, width, scores):
    actual = scores[0]
    noise = scores[1:]
    for i, key in enumerate(TESTS):
        row = obs["tests"][key]
        z = actual[:, i]
        top = z[width - 1]
        assert abs(row["log"] - top) < 1e-11
        assert len(row["widths"]) == len(row["at_least_by_width"]) == 16
        for k, y in enumerate(z):
            if y == -np.inf:
                assert row["widths"][k] is row["at_least_by_width"][k] is None
                continue
            assert abs(y - row["widths"][k]) < 1e-11
            assert row["at_least_by_width"][k] == np.count_nonzero(noise[:, k, i] - y >= -EPS)
        sample = noise[:, width - 1, i]
        assert row["rank"] == 1 + np.count_nonzero(z - top > EPS)
        assert row["tie"] == np.count_nonzero(np.abs(z - top) <= EPS) - 1
        assert row["at_least"] == np.count_nonzero(sample - top >= -EPS)
        assert row["ties"] == np.count_nonzero(np.abs(sample - top) <= EPS)
        assert row["max_at_least"] == np.count_nonzero(np.any(noise[:, :, i] - top >= -EPS, axis=1))
        lead_count = (noise[:, :, i] - sample[:, None] >= -EPS).sum(axis=1)
        assert row["null_leads"] == np.count_nonzero(lead_count == 1)
        assert abs(row["null_median"] - median(sample)) < 1e-11


def check_group(data, rows):
    assert data["cases"] == len(rows) == 128 and data["permutations"] == 99 * 128
    weights = [item["weight"] for e in rows for item in e["planted"]]
    assert len(weights) == data["columns"]
    assert abs(sum(weights) / len(weights) - data["mean_weight"]) < 1e-14
    assert sum(x["top"] for e in rows for x in e["planted"]) == data["true_top"]
    for view, values in data["tests"].items():
        sample = [e["tests"][view] for e in rows]
        leaders = [v for v in sample if (v["rank"], v["tie"]) == (1, 0)]
        assert values == {
            "median_log": median(v["log"] for v in sample),
            "median_null_log": median(v["null_median"] for v in sample),
            "strict_wins": data["permutations"] - sum(v["at_least"] for v in sample),
            "tied": sum(v["ties"] for v in sample),
            "top_percent": len([v for v in sample if v["at_least"] < 1]),
            "single_first": len(leaders),
            "shuffle_first": sum(v["null_leads"] for v in sample),
            "criterion": len([v for v in leaders if v["max_at_least"] < 1]),
            "median_rank": median((2 * v["rank"] + v["tie"]) / 2 for v in sample),
        }


def cells(code, width):
    out = []
    for j in range(width):
        places = [i for i in CORE if i % width == j]
        acc = {}
        for d in range(width % 2, 26, 2):
            groups = Counter((code[i] + (i // width) * (26 - d)) % 26 for i in places)
            acc[d] = (
                prod(factorial(m) for m in groups.values()),
                sum(comb(m, 2) for m in groups.values()),
            )
        out.append(acc)
    return out


def check_planted(reference, known, code):
    w = reference["width"]
    assert len(known["shifts"]) == w
    for col, item, d in zip(cells(code, w), reference["planted"], known["shifts"], strict=True):
        value = col[d][0]
        assert item["weight"] == value / sum(x[0] for x in col.values())
        assert item["top"] == all(k == d or v[0] < value for k, v in col.items())


def check_forecasts(blind, reported, rows):
    code = rows[0].tolist()
    listing = cells(code, 9)
    pinned = {}
    unique = {}
    match = {}
    for j, cell in enumerate(listing):
        opts = blind["columns"][j]
        assert cell == {a["step"]: (a["weight"], a["pairs"]) for a in opts}
        denom = sum(k for k, _ in cell.values())
        for a, b in combinations([i for i in CORE if i % 9 == j], 2):
            for d, (k, _) in cell.items():
                if (code[b] - code[a] - (b // 9 - a // 9) * d) % 26 == 0:
                    match[a + 1, b + 1] = (d, k / denom)
        col = reported["columns"][j]
        assert col["column"] == j + 1
        for group, pins in (("front", F), ("public", PUBLIC)):
            valid = []
            for d in range(1, 26, 2):
                pairs = {(x, (code[i] - i // 9 * d) % 26) for i, x in pins.items() if i % 9 == j}
                if len(dict(pairs)) == len({v for _, v in pairs}) == len(pairs):
                    valid.append(d)
            assert valid == col[group]
        if len(col["public"]) == 1:
            d = col["public"][0]
            unique[j] = d
            value = cell[d][0]
            assert col["rank"] == 1 + sum(v > value for v, _ in cell.values())
            assert col["same_weight"] == sum(v == value for v, _ in cell.values())
            pinned[j] = []
    assert match == {tuple(a["sites"]): (a["step"], a["probability"]) for a in blind["same_cells"]}
    four = []
    for event in reported["transfers"]:
        a, b = event["source"] - 1, event["site"] - 1
        j = a % 9
        assert PUBLIC[a] == event["letter"] and K4_CIPHERTEXT[b] == event["cipher"]
        assert b % 9 == j and event["step"] == unique[j]
        predictions = {
            ALPHABET[(code[a] + (b // 9 - a // 9) * d) % 26]: v[0] for d, v in listing[j].items()
        }
        assert (
            predictions == event["prediction"]
            and predictions[event["cipher"]] == listing[j][unique[j]][0]
        )
        four.append(j)
    for trial in rows.tolist():
        for j, col in enumerate(cells(trial, 9)):
            if j in unique:
                pinned[j].append(Fraction(13 * col[unique[j]][0], sum(v for v, _ in col.values())))
    for label, which in (("four", four), ("all", list(pinned))):
        pinned[label] = [prod(terms) for terms in zip(*(pinned[j] for j in which), strict=True)]
    for key, seq in pinned.items():
        entry = reported["joint"][key] if isinstance(key, str) else reported["columns"][key]
        assert str(seq[0]) == entry["fraction"] and float(seq[0]) == entry["ratio"]
        assert sum(v > seq[0] for v in seq) == entry["at_least"] - entry["ties"]
        assert seq.count(seq[0]) == entry["ties"] + 1


def exact(code, w):
    # 53刻字について分母も整数のまま幅の倍率を求める。
    result = Fraction(1)
    for j, options in enumerate(cells(code, w)):
        sizes = Counter((i + code[i]) % 2 for i in CORE if i % w == j)
        denom = prod(prod(range(13, 13 + n)) for n in sizes.values())
        result *= Fraction(13 ** sum(sizes.values()) * sum(v for v, _ in options.values()), 13 * denom)
    return result


def compare(first, second, cases, number, records, t):
    texts = [c["cipher"] for c in cases]
    trials = np.array([reorder(s, i, t) for i, s in enumerate(texts, number)])
    replay = recount(second, trials)
    original = batch(first, texts, number, t - 1, True)
    assert np.array_equal(np.isfinite(replay), np.isfinite(original))
    finite = np.isfinite(replay)
    error = np.max(np.abs(replay[finite] - original[finite]))
    assert error < 1e-11
    for i, (entry, case) in enumerate(zip(records, cases, strict=True)):
        assert sha256(original[i, :, :, :2].tobytes()).hexdigest() == entry["blind_digest"]
        w = entry.get("width", 9)
        recheck_totals(entry, w, replay[i])
        if number == 0:
            recheck_totals(entry["first99"], 9, replay[0, :100])
            assert (
                sha256(original[0, :100, :, :2].tobytes()).hexdigest()
                == entry["first99"]["blind_digest"]
            )
            for a in range(1, 17):
                assert (
                    abs(log(float(exact(trials[0, 0].tolist(), a))) - original[0, 0, a - 1, 0]) < 1e-11
                )
        else:
            assert entry["index"] == number + i and entry["tag"] == case["tag"]
            check_planted(entry, case, trials[i, 0].tolist())
            assert abs(log(float(exact(trials[i, 0].tolist(), w))) - replay[i, 0, w - 1, 0]) < 1e-11
    return float(error), trials


def main():
    known = check_examples()
    print("97字再暗号化", len(known), "件", flush=True)
    results = read("results.json")
    power = read("power.json")
    scores = read("scores.json.gz")
    blind = read("blind.json")
    assert results["core"] == [i + 1 for i in CORE] and results["focus"] == [
        i + 1 for i in sorted(FOCUS)
    ]
    assert power["blind_hashes"] == [s["blind_digest"] for s in scores]
    assert blind["blind_digest"] == results["actual"]["blind_digest"]
    for key in ("blind", "small"):
        assert blind["tests"][key] == results["actual"]["tests"][key]
    with tempfile.TemporaryDirectory(prefix="h233_verify_") as temp:
        first = Path(temp) / "engine.exe"
        second = Path(temp) / "replay.exe"
        compile_engine(first)
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "-C",
                "codegen-units=1",
                "-O",
                str(HERE / "replay.rs"),
                "-o",
                str(second),
            ],
            check=True,
        )
        error, rows = compare(first, second, [{"cipher": K4_CIPHERTEXT}], 0, [results["actual"]], 10000)
        check_forecasts(blind, results["predictions"], rows[0])
        print("実物・並べ替え・予測", error, flush=True)
        for start in range(0, len(known), 128):
            tag = known[start]["tag"]
            part = scores[start : start + 128]
            delta, _ = compare(first, second, known[start : start + 128], start + 1, part, 100)
            check_group(results["conditions"][tag], part)
            check_group(power["conditions"][tag], part)
            error = max(error, delta)
            print(tag, "全得点の対数差", delta, flush=True)
    count = 10000 + 100 * len(known)
    report = {
        "reencrypted": len(known),
        "stream_count": count,
        "scores": count * 16 * 10,
        "max_abs_log_error": error,
        "exact_fractions": 16 + len(known),
        "verification": "ok",
    }
    (HERE / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
