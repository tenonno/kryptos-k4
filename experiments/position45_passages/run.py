"""公開語と指定範囲が同じ鍵で説明できる連続英文を調べる。"""

import json
import random
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from experiments.position36_joint.run import (
    attempt,
    duplicates,
    pair_collision,
    propagate,
)
from experiments.position36_parity.run import prepare, sample, setup
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "running_key_followup"
MODES = ("small", "nine", "latin")
MOVE = (37, 38, 39, 40, 46, 47)
SEED, N, D = 17845, len(CT), len(AZ)


def books():
    trained = json.loads((SOURCE / "audit/corpus_manifest.json").read_text("utf8"))["train"]
    root = SOURCE / "clue_blind"
    catalog = json.loads((root / "corpus_manifest.json").read_text("utf8"))["books"]
    data = {}
    for book in catalog:
        if book["author"] in {r["author"] for r in trained}:
            continue
        ident = book["pg_id"]
        raw = (root / f"corpus_cache/pg{ident}.txt").read_bytes()
        assert sha256(raw).hexdigest() == book["raw_sha256"]
        content = raw.decode("utf8", errors="replace")
        start = re.search(
            r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", content, re.IGNORECASE
        )
        stop = re.search(
            r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", content, re.IGNORECASE
        )
        text = re.sub(
            "[^a-zA-Z]", "", content[start.end() if start else 0 : stop.start() if stop else None]
        ).upper()
        assert len(text) == book["clean_alpha_len"]
        data[ident] = text
    assert len(data) == 7
    return data


def passages(data):
    words = defaultdict(list)
    for ident, text in data.items():
        for hit in re.finditer("NST", text):
            i = hit.start() - 4
            if 0 <= i <= len(text) - 11:
                words[text[i : i + 11]].append((ident, i))
    return words


def plant(mode, pool, rng):
    for _ in range(50000):
        word = rng.choice(pool)
        p = [PUBLIC.get(i, rng.choice(AZ)) for i in range(N)]
        p[37:48] = word
        p[92:94] = p[44:46]
        pt = "".join(p)
        if len({pt[i : i + 2] for i in range(0, N, 2)}) != (N + 1) // 2 - 2:
            continue
        colors = set(rng.sample(AZ, 13))
        if mode == "latin":
            abc = [""] * D
            for t in (0, 1):
                abc[t::2] = rng.sample([x for x in AZ if (x in colors) == t], 13)
            key = [rng.randrange(i % 2, D, 2) for i in range(16)]
            key[10:12] = key[:2]
            ct = "".join(AZ[(abc.index(x) + key[i % 16]) % D] for i, x in enumerate(pt))
        else:
            steps = rng.choices([-3, -1, 1, 3], k=9)
            rows = [{} for _ in steps]
            for i, j in [(32, 42), (33, 43), (44, 92), (45, 93)]:
                assert pt[i] == pt[j]
                y = rng.randrange((i + (pt[i] in colors)) % 2, D, 2)
                for pos in (i, j):
                    rows[pos % 9][pt[pos]] = (y - (pos // 9) * steps[pos % 9]) % D
            if any(len(set(row.values())) < len(row) for row in rows):
                continue
            for j, row in enumerate(rows):
                for bit in (0, 1):
                    letters = [x for x in AZ if x not in row and (x in colors) == bit]
                    available = [v for v in range((j + bit) % 2, D, 2) if v not in row.values()]
                    assert len(letters) == len(available)
                    row.update(zip(letters, rng.sample(available, len(letters))))
            ct = "".join(AZ[(rows[i % 9][x] + (i // 9) * steps[i % 9]) % D] for i, x in enumerate(pt))
        pairs = {(pt[i : i + 2], ct[i : i + 2]) for i in range(0, N, 2)}
        if len({x for x, y in pairs}) == len(pairs) == len({y for x, y in pairs}):
            return ct, word
    raise RuntimeError("合成件数不足")


def shuffle(ct, rng):
    result = list(ct)
    for i, j in zip(MOVE, rng.sample(MOVE, len(MOVE))):
        result[i] = ct[j]
    return "".join(result)


def pins(word):
    edge = (len(word) - 11) // 2
    return PUBLIC | dict(enumerate(word, 37 - edge)) | dict(enumerate(word[7 + edge : 9 + edge], 92))


def colors_ok(code, assignments):
    labels = {}
    for i, x in assignments.items():
        q = (i + AZ.index(code[i])) % 2
        if labels.setdefault(x, q) != q:
            return False
    return all(list(labels.values()).count(k) <= 13 for k in range(2))


def check(ct, info, word, mode, seed):
    given = pins(word)
    if mode == "latin":
        state = prepare(info, given)
        if isinstance(state, str):
            return False
        return sample(info, state, seed)
    state = propagate(ct, given, 3 if mode == "small" else 13)
    if not state:
        return False
    steps = state[-1]
    for i, k in duplicates(ct):
        if (i - k) % 9 == 0:
            j = i % 9
            steps[j] = [d for d in steps[j] if d * ((i - k) // 9) % D == 0]
    if not all(steps) or pair_collision(ct, state):
        return False
    return attempt(ct, state, random.Random(seed))


def test(ct, words, data, seed, lib):
    info = setup(ct, "p16+first")
    valid = {w: spots for w, spots in words.items() if colors_ok(ct, pins(w))}
    report = {"compatible_color": len(valid)}
    for mode in MODES:
        out = {}
        current = valid
        for edge in range(4):
            found, unknown = [], []
            longer = defaultdict(list)
            for i, (word, spots) in enumerate(current.items()):
                record = check(ct, info, word, mode, seed + i)
                if record is False:
                    continue
                if record is None:
                    unknown.append(word)
                    continue
                assert record["plaintext"][37 - edge : 48 + edge] == word
                found.append(word)
                lib.append({"mode": mode, "word": word, "example": record})
                for ident, j in spots:
                    if j - edge > 0 and j + 11 + edge < len(data[ident]):
                        nxt = data[ident][j - edge - 1 : j + 12 + edge]
                        if colors_ok(ct, pins(nxt)):
                            longer[nxt].append((ident, j))
            out[11 + 2 * edge] = {
                "words": sorted(found),
                "pending": sorted(unknown),
                "pairs": sorted({w[7 + edge : 9 + edge] for w in found}),
            }
            current = longer
        report[mode] = out
    return report


def main():
    data = books()
    windows = passages(data)
    meta = {
        "lengths": {k: len(v) for k, v in data.items()},
        "count": sum(map(len, windows.values())),
        "unique": len(windows),
        "seed": SEED,
    }
    print(meta, flush=True)
    rng = random.Random(SEED)
    jobs = [("actual", CT, None)]
    jobs.extend(("actual_shuffle", shuffle(CT, rng), None) for _ in range(19))
    for mode in ["small", "latin"]:
        for _ in range(3):
            ct, word = plant(mode, list(windows), rng)
            jobs.extend([(mode, ct, word), ("control", shuffle(ct, rng), None)])
    trials, library = [], {}
    for k, (name, ct, word) in enumerate(jobs):
        lib = []
        report = test(ct, windows, data, SEED + 10000 * k, lib)
        trials.append(dict(origin=name, ct=ct, answer=word, **report))
        if lib:
            library[k] = lib
        print(
            k,
            name,
            report["compatible_color"],
            [
                (len(report[m][11]["words"]), sum(len(d["pending"]) for d in report[m].values()))
                for m in MODES
            ],
            flush=True,
        )
        if word:
            assert word in report[name][11]["words"] + report[name][11]["pending"]
    for name, obj in [("results", dict(**meta, trials=trials)), ("examples", library)]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
