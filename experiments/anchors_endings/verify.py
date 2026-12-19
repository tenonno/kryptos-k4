"""H199　最終語が始まる位置を先に選び、語の完結から全候補を再列挙する。"""

import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from experiments.anchors_chains.run import lexicon
from experiments.anchors_gap.verify import upper
from experiments.position36_joint.run import pair_collision, propagate
from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT

HERE = Path(__file__).resolve().parent


def load(name):
    return json.loads((HERE / (name + ".json")).read_text())


def completions(txt, vocab, links):
    paths = [set() for _ in txt]
    paths[0].add(())
    for j in range(1, 12):
        for i in range(j):
            if txt[i:j] in vocab:
                paths[j].update((*seq, txt[i:j]) for seq in paths[i])
    for w in vocab:
        for j, prefixes in enumerate(paths):
            if (
                prefixes
                and w.startswith(txt[j:])
                and any(
                    sum(b not in links.get(a, set()) for a, b in pairwise((*words, w))) <= 1
                    for words in prefixes
                )
            ):
                yield txt[:j] + w


def evaluate(limit, vocab, links):
    prefixes = upper(limit, vocab, links)

    def valid(s, last):
        state = propagate(CT, PUBLIC | dict(enumerate(s, 34)) | dict(enumerate(last, 92)), limit)
        return state is not None and not pair_collision(CT, state)

    finish = set()
    last = set()
    both = set()
    by_first = defaultdict(set)
    for w in vocab:
        if len(w) == 5:
            by_first[w[:2]].add(w)
    for text in prefixes:
        complete = {s for s in completions(text, vocab, links) if valid(s, "")}
        words = {w for w in by_first[text[-2:]] if valid(text, w)}
        finish.update((s, "") for s in complete)
        last.update((text, w) for w in words)
        both.update((s, w) for s in complete for w in words if valid(s, w))
    return {"finish": finish, "last": last, "both": both}


def main():
    vocab, links, _, _ = lexicon()
    obj = load("results")
    keys = load("examples")
    total = 0
    for idx, t in enumerate(obj["trials"]):
        for mode, rows in t["conditions"].items():
            if idx == 0:
                calc = evaluate(3 if mode == "small" else 13, vocab, links)
            for stage, r in rows.items():
                assert not r["capped"] and not r["pending"]
                bank = keys[f"{idx}_{mode}"][stage]
                assert sorted(bank) == r["pairs"]
                for xy, key in bank.items():
                    verify(t["cipher"], mode, key)
                    pt = key["plaintext"]
                    assert pt[44:46] == pt[92:94] == xy
                    total += 1
                if idx == 0:
                    actual = set(map(tuple, r["accepted"]))
                    print(mode, stage, len(actual), len(calc[stage]), sorted(calc[stage] - actual)[:5])
                    assert actual == calc[stage]
                if t["truth"] and stage == "both":
                    assert r["recovered"]
    for text, line in obj["words"].items():
        words = line.split()
        assert text == "".join(words) and set(words) <= vocab
        assert sum(b not in links.get(a, set()) for a, b in pairwise(words)) <= 1
    print("examples", total)


if __name__ == "__main__":
    main()
