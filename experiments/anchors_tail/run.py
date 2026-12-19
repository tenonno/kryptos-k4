"""H201　末尾5文字を覆う語の列を辞書・学習資料から集めて鍵を構成。"""

import json
from collections import Counter, defaultdict
from itertools import accumulate
from pathlib import Path
from random import Random

from experiments.anchors_chains.run import lexicon
from experiments.anchors_endings.run import finish
from experiments.anchors_progression_range.columns import Grid, Mode
from experiments.anchors_progression_range.verify import PUBLIC as ONE_BASED
from experiments.anchors_progression_range.verify import unpack
from experiments.anchors_words.run import read_books
from experiments.position45_equalities.run import state_for
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 20193
CAP = 150000
MODES = {"small": 3, "nine": 13}
KINDS = ("single5", "single_long", "multi5", "multi_long")
N = len(CT)


def results(name):
    return json.loads((HERE.parent / name / "results.json").read_text("utf8"))["trials"]


def tails(book):
    for end in range(1, len(book) + 1):
        start = end
        count = 0
        while start and count < 5:
            start -= 1
            count += len(book[start])
        if count >= 5:
            yield tuple(book[start:end])


def kind(words):
    return KINDS[2 * (len(words) > 1) + (sum(map(len, words)) > 5)]


def phrases(vocab, test):
    counts = Counter()
    for num, book in read_books().items():
        if num not in test:
            counts.update(seq for seq in tails(book) if all(w in vocab for w in seq))
    bank = defaultdict(list)
    for seq in sorted(counts):
        bank["".join(seq)].append(seq)
    # 5字以上の単語は全てこの形で1回以上現れる。
    assert {w for w in vocab if len(w) >= 5} == {s[0] for s in counts if len(s) == 1}
    coverage = {}
    for num, book in test.items():
        summary = defaultdict(Counter)
        for seq in tails(book):
            record = summary[kind(seq)]
            record["total"] += 1
            record["dictionary"] += all(w in vocab for w in seq)
            record["exact"] += seq in counts
        coverage[num] = summary
    return counts, bank, coverage


def completions(vocab, links):
    obj = results("anchors_gap")[0]
    assert obj["cipher"] == CT
    lookup = defaultdict(list)
    for word in sorted(vocab):
        for k in range(1, len(word) + 1):
            lookup[word[:k]].append(word)
    return {
        mode: [
            full
            for txt in sorted(obj["conditions"][mode]["accepted"])
            for full in sorted(finish(txt, vocab, links, lookup))
        ]
        for mode in MODES
    }


def preselect(ct, mode, grid, form, fulls, stage):
    # H199の対照の完全な一覧は非保存。必要条件を再実行し成立件数と照合する。
    assert not stage["pending"] and not stage["capped"] and len(fulls) == stage["count"]
    by_pair = defaultdict(list)
    for full in fulls:
        pins = PUBLIC | dict(enumerate(full, 34))
        if grid.state(form, pins, None, None) and state_for(ct, None, mode, pins):
            by_pair[full[10:12]].append(full)
    upper = {s for seq in by_pair.values() for s in seq}
    assert sorted(by_pair) == stage["pairs"] and len(upper) == stage["found"]
    if "accepted" in stage:
        assert upper == {s for s, _ in stage["accepted"]}
    return by_pair


def summary(rows):
    spellings = {"".join(words) for words in rows}
    last = sorted({tail[-5:] for tail in spellings})
    starts = Counter()
    for words in rows:
        for length in accumulate(map(len, reversed(words))):
            if length <= 5:
                starts[N + 1 - length] += 1
    return {
        "phrases": len(rows),
        "spellings": len(spellings),
        "last5": len(last),
        "last3": len({s[-3:] for s in last}),
        "pairs": sorted({s[:2] for s in last}),
        "letters": ["".join(sorted({s[i] for s in last})) for i in (-3, -2, -1)],
        "starts": {i: starts[i] for i in range(93, 98)},
    }


def segment(s, vocab):
    if not s:
        yield ()
    for k in range(1, len(s) + 1):
        if s[:k] in vocab:
            for rest in segment(s[k:], vocab):
                yield (s[:k], *rest)


def check(t, idx, mode, fulls, counts, bank, vocab):
    ct = t["cipher"]
    grid = Grid(ct, 9)
    form = Mode(True, True, MODES[mode])
    fixed = t["conditions"][mode]
    by_pair = preselect(ct, mode, grid, form, fulls, fixed["finish"])
    rng = Random(SEED + idx)
    blocks = {"pair_outputs": "".join(grid.reps), "last": ct[-1]}
    proofs = {}
    selected = {}
    count = 0
    pending = []
    capped = False
    labels = {x: grid.q[i] for i, x in PUBLIC.items()}
    for tail in sorted(bank):
        pair = tail[-5:-3]
        if pair not in by_pair:
            continue
        tags = labels.copy()
        suffix = dict(enumerate(tail, N - len(tail)))
        if any(tags.setdefault(x, grid.q[i]) != grid.q[i] for i, x in suffix.items()):
            continue
        for full in by_pair[pair]:
            if any(tags.get(x, grid.q[i]) != grid.q[i] for i, x in enumerate(full, 34)):
                continue
            if count >= CAP:
                capped = True
                break
            count += 1
            pins = PUBLIC | dict(enumerate(full, 34)) | suffix
            proof = grid.solve(form, pins, rng, [])
            if proof is False:
                continue
            if proof is None:
                pending.append((full, tail))
                continue
            assert proof["pairs"] and proof["odd"]
            assert all(proof["pt"][i] == x for i, x in pins.items())
            shifts, _, _, _ = unpack(proof, blocks, ct, 9, ONE_BASED, both=False)
            assert shifts <= set(form.steps(9))
            selected[tail] = full
            proofs.setdefault(tail if idx == 0 else pair, (full, tail, proof))
            break
        if capped:
            break
    rows = [seq for tail in selected for seq in bank[tail]]
    stats = {k: summary([s for s in rows if kind(s) == k]) for k in KINDS}
    stats["any"] = summary(rows)
    result = {
        "tests": count,
        "pending": pending,
        "capped": capped,
        "solver": Counter(grid.sat),
        "stats": stats,
    }
    single = sorted(s[0] for s in rows if kind(s) == "single5")
    if idx == 0:
        assert single == sorted({w for _, w in fixed["both"]["accepted"]})
        result["accepted"] = {" ".join(seq): [counts[seq], selected["".join(seq)]] for seq in rows}
        result["resegment"] = {
            w: {" ".join(seq): counts[seq] for seq in segment(w, vocab) if len(seq) > 1} for w in single
        }
    if t["truth"]:
        full, tail = t["truth"]
        result["planted_tail"] = tail in single
        result["planted_full"] = full in by_pair[tail[:2]]
        assert fixed["both"]["recovered"]
    return result, {"blocks": blocks, "proofs": proofs}


def main():
    vocab, links, _, test = lexicon()
    counts, bank, coverage = phrases(vocab, test)
    fulls = completions(vocab, links)
    trials = results("anchors_endings")
    assert trials[0]["cipher"] == CT
    obj = {
        "seed": SEED,
        "cap": CAP,
        "n_words": len(vocab),
        "n_spellings": len(bank),
        "language": Counter(map(kind, counts)),
        "coverage": coverage,
        "trials": [],
    }
    keys = {
        "alphabet": AZ,
        "width": 9,
        "column_start": 1,
        "initial_shift": 0,
        "direction": "forward",
        "pair_start": 1,
        "keys": {},
    }
    print("language", obj["language"], obj["n_spellings"], flush=True)
    for idx, t in enumerate(trials):
        trial = {"source": t["source"], "conditions": {}}
        for mode in MODES:
            r, proofs = check(t, idx, mode, fulls[mode], counts, bank, vocab)
            trial["conditions"][mode] = r
            keys["keys"][f"{idx}_{mode}"] = proofs
            print(
                idx,
                mode,
                r["tests"],
                len(r["pending"]),
                r["capped"],
                [v["phrases"] for v in r["stats"].values()],
                r["stats"]["any"]["pairs"],
                flush=True,
            )
        obj["trials"].append(trial)
    for name, data in (("results", obj), ("examples", keys)):
        (HERE / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
