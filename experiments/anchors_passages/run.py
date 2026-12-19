"""H214　同じ4字を含む8冊の窓を段階的に長くする。"""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from experiments.anchors_clusters.run import patterns
from experiments.anchors_progression_range.columns import Grid, Mode
from experiments.anchors_progression_range.verify import unpack
from experiments.anchors_prose.run import plant
from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 21436
REGIONS = [(36, 42), (35, 43), (35, 46), (35, 63), (1, 97)]
MODES = [Mode(q, p, limit) for q in (False, True) for p in (False, True) for limit in (3, 13)]
MATCH = {i: row[AZ.index(CT[i])] for i, row in patterns()["progress9"].items() if AZ.index(CT[i]) in row}


def load_windows():
    samples = []
    for book, words in read_books().items():
        full = "".join(words)
        target = min(MATCH)
        j = full.find(MATCH[target], target)
        while j != -1:
            off = j - target
            if off + 97 <= len(full) and all(full[off + i] == x for i, x in MATCH.items()):
                text = list(full[off : off + 97])
                for i, x in PUBLIC.items():
                    text[i] = x
                samples.append((book, off + 1, "".join(text)))
            j = full.find(MATCH[target], j + 1)
    prev = json.loads((HERE.parent / "anchors_contact_language/literal.json").read_text())
    assert [(t["book"], t["start"], t["35_46"]) for t in prev] == [
        (b, j, txt[34:46]) for b, j, txt in samples
    ]
    return samples


def cases(texts):
    rng = Random(SEED)

    def shuffle(ct):
        out = list(ct)
        for q in (0, 1):
            a = [
                i
                for i, x in enumerate(ct)
                if i not in PUBLIC and i not in MATCH and AZ.index(x) % 2 == q
            ]
            for i, j in zip(a, rng.sample(a, len(a)), strict=True):
                out[i] = ct[j]
        return "".join(out)

    yield "actual", CT, None
    for _ in range(3):
        yield "actual_shuffle", shuffle(CT), None
    for k, label in enumerate(("small", "full")):
        for i in rng.sample(range(len(texts)), 2):
            code = plant(texts[i][-1], k, SEED + i + k * 1000)
            ct = "".join(AZ[y] for y in code)
            assert all(ct[j] == CT[j] for j in MATCH)
            yield label, ct, i
            yield "shuffle", shuffle(ct), None


def check(w, ct, pins, mode):
    block = {
        "pair_outputs": "".join(dict.fromkeys(ct[i : i + 2] for i in range(0, 96, 2))),
        "last": ct[-1],
    }
    steps, parity, pairs, _ = unpack(w, block, ct, 9, {i + 1: x for i, x in pins.items()}, False)
    assert steps <= set(mode.steps(9)) and (parity or not mode.parity) and (pairs or not mode.pairs)


def group_by(texts, start, end):
    unique = defaultdict(list)
    for idx, (_, _, txt) in enumerate(texts):
        unique[txt[start - 1 : end]].append(idx)
    return list(unique.items())


def main():
    texts = load_windows()
    trials = []
    bank = []
    for idx, (origin, ct, truth) in enumerate(cases(texts)):
        g = Grid(ct, 9)
        rng = Random(SEED + idx)
        rows = {}
        for mode in MODES:
            groups = {}
            eligible = set(range(len(texts)))
            for start, stop in REGIONS:
                accepted = {}
                pending = []
                found = set()
                for word, windows in group_by(texts, start, stop):
                    if not eligible.intersection(windows):
                        continue
                    pins = PUBLIC | dict(enumerate(word, start - 1))
                    answer = g.solve(mode, pins, rng, [])
                    if answer is None:
                        pending.extend(windows)
                    elif answer:
                        check(answer, ct, pins, mode)
                        accepted[windows[0]] = len(bank)
                        found.update(windows)
                        bank.append(answer)
                eligible = found | set(pending)
                groups[f"{start}-{stop}"] = {
                    "windows": len(found),
                    "distinct": len(accepted),
                    "references": accepted,
                    "pending": pending,
                    "planted": truth in found if truth is not None else None,
                }
            rows[mode.label] = groups
        print(
            idx,
            origin,
            len(bank),
            len(g.sat),
            {k: [v["windows"] for v in mode.values()] for k, mode in rows.items()} if idx == 0 else "",
            flush=True,
        )
        trials.append({"origin": origin, "cipher": ct, "truth": truth, "checks": rows, "solver": g.sat})
    meta = {
        "seed": SEED,
        "orientation": "forward",
        "alphabet": AZ,
        "width": 9,
        "first_position": 1,
        "initial_row": 0,
        "source": [[b, j] for b, j, _ in texts],
        "trials": trials,
    }
    (HERE / "results.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (HERE / "witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(bank, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
