"""H199　語を途中で切らずに書き、末尾の語を合わせる。"""

import json
from collections import defaultdict
from pathlib import Path
from random import Random

from experiments.anchors_chains.run import lexicon
from experiments.anchors_gap.run import SEED as GAP_SEED
from experiments.anchors_gap.run import one as gap
from experiments.anchors_progression_range.columns import Grid, Mode
from experiments.position36_parity.run import setup
from experiments.position45_equalities.run import make, state_for
from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 19936
MODES = ("small", "nine")
CHANGE = (*range(46, 57), *range(94, 97))
CAP = 150000


def finish(txt, vocab, links, lookup):
    stack = [(0, (), 0)]
    answers = {}
    while stack:
        pos, seq, n = stack.pop()
        tail = txt[pos:]
        after = links.get(seq[-1], set()) if seq else vocab
        for w in lookup[tail]:
            miss = n + (w not in after)
            if miss <= 1:
                answers.setdefault(txt + w[len(tail) :], " ".join((*seq, w)))
        for j in range(pos + 1, len(txt)):
            w = txt[pos:j]
            if w in vocab:
                miss = n + (w not in after)
                if miss <= 1:
                    stack.append((j, (*seq, w), miss))
    return answers


def inputs():
    vocab, links, _, _ = lexicon()
    by_prefix = defaultdict(list)
    ending = defaultdict(list)
    for w in sorted(vocab):
        for k in range(1, len(w) + 1):
            by_prefix[w[:k]].append(w)
        if len(w) == 5:
            ending[w[:2]].append(w)
    choices = {}
    for mode in MODES:
        obj, bank = gap(CT, mode, vocab, links, GAP_SEED)
        texts = sorted(obj["accepted"])
        assert not obj["limited"] and not obj["pending"]
        endings = {s: finish(s, vocab, links, by_prefix) for s in texts}
        assert all(endings.values())
        choices[mode] = (texts, endings, bank)
    return choices, ending


def positives(choices, ending, rng):
    _, completions, bank = choices["small"]
    for _ in range(10000):
        pair = rng.choice(sorted(bank))
        proof = bank[pair]
        prefix = proof["plaintext"][34:46]
        full = rng.choice(sorted(completions[prefix]))
        if not ending[pair]:
            continue
        last = rng.choice(ending[pair])
        plain = list(proof["plaintext"])
        plain[34 : 34 + len(full)] = full
        plain[92:] = last
        pt = "".join(plain)
        encrypted = []
        for i, x in enumerate(pt):
            base = proof["tables"][i % 9][AZ.index(x)]
            encrypted.append(AZ[(AZ.index(base) + proof["steps"][i % 9] * (i // 9)) % 26])
        ct = "".join(encrypted)
        assert all(a == b or i in CHANGE for i, (a, b) in enumerate(zip(CT, ct, strict=True)))
        pt_words = {pt[i : i + 2] for i in range(0, 96, 2)}
        ct_words = {ct[i : i + 2] for i in range(0, 96, 2)}
        mapping = {(pt[i : i + 2], ct[i : i + 2]) for i in range(0, 96, 2)}
        if ct != CT and len(pt_words) == len(ct_words) == len(mapping):
            yield ct, (full, last)


def cases(choices, ending):
    rng = Random(SEED)

    def shuffle(ct):
        out = list(ct)
        for i, j in zip(CHANGE, rng.sample(CHANGE, len(CHANGE)), strict=True):
            out[i] = ct[j]
        return "".join(out)

    yield "actual", CT, None
    for _ in range(3):
        yield "actual_shuffle", shuffle(CT), None
    done = set()
    for ct, truth in positives(choices, ending, rng):
        if truth[0][:12] in done:
            continue
        done.add(truth[0][:12])
        yield "positive", ct, truth
        yield "shuffle", shuffle(ct), None
        if len(done) == 3:
            return
    raise RuntimeError("insufficient positives")


def check(ct, mode, choice, ending, seed):
    texts, completions, _ = choice
    info = setup(ct, "p16+first")
    grid = Grid(ct, 9)
    form = Mode(True, True, 3 if mode == "small" else 13)
    proofs = {}
    result = {}
    success = {}

    def inspect(seq, stage):
        accepted = []
        pending = []
        bank = {}
        count = 0
        capped = False
        for full, last in seq:
            if count == CAP:
                capped = True
                break
            count += 1
            pins = PUBLIC | dict(enumerate(full, 34)) | dict(enumerate(last, 92))
            if grid.state(form, pins, None, None) is None:
                continue
            state = state_for(ct, info, mode, pins)
            if state is None:
                continue
            proof = make(ct, info, mode, state, seed + count)
            if proof is None:
                pending.append((full, last))
                continue
            verify(ct, mode, proof)
            assert all(proof["plaintext"][i] == x for i, x in pins.items())
            accepted.append((full, last))
            bank.setdefault(full[10:12], proof)
        proofs[stage] = bank
        success[stage] = accepted
        result[stage] = {
            "count": count,
            "capped": capped,
            "pending": pending,
            "accepted": accepted,
            "unique": len({s[:12] for s, t in accepted}),
            "pairs": sorted(bank),
        }

    inspect(((s, "") for txt in texts for s in sorted(completions[txt])), "finish")
    inspect(((txt, last) for txt in texts for last in ending[txt[-2:]]), "last")
    by_text = defaultdict(list)
    for prefix, last in success["last"]:
        by_text[prefix].append(last)
    inspect(((s, last) for s, _ in success["finish"] for last in by_text[s[:12]]), "both")
    return result, proofs


def main():
    choices, ending = inputs()
    trials = []
    keys = {}
    print(
        "prefixes, completions",
        [(len(rows), sum(map(len, c.values()))) for rows, c, _ in choices.values()],
        flush=True,
    )
    for k, (source, ct, truth) in enumerate(cases(choices, ending)):
        entry = {}
        for mode in MODES:
            r, keys[f"{k}_{mode}"] = check(ct, mode, choices[mode], ending, SEED + 1000000 * k)
            for step, row in r.items():
                if truth and step == "both":
                    row["recovered"] = truth in row["accepted"]
                row["found"] = len(row["accepted"])
                if k:
                    del row["accepted"]
            entry[mode] = r
            print(
                k,
                mode,
                [
                    (v["count"], v["found"], v["unique"], len(v["pairs"]), len(v["pending"]))
                    for v in r.values()
                ],
                r["both"].get("recovered"),
                flush=True,
            )
        trials.append({"source": source, "cipher": ct, "truth": truth, "conditions": entry})
    used = {
        s
        for row in trials[0]["conditions"].values()
        for key in ("finish", "both")
        for s, _ in row[key]["accepted"]
    }
    spelling = {s: choices["nine"][1][s[:12]][s] for s in sorted(used)}
    for name, obj in [
        ("results", {"seed": SEED, "trials": trials, "words": spelling}),
        ("examples", keys),
    ]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
