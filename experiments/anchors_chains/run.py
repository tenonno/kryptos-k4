"""単語対だけを手掛かりに公開語の次の12字を制限する。"""

import json
import random
import re
from bisect import bisect_left
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

from experiments.anchors_words.run import data, read_books
from experiments.position36_parity.run import prepare, setup
from experiments.position45_equalities.run import make, state_for
from experiments.position45_passages.run import colors_ok
from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SEED = 18936
MODES = ("small", "nine", "latin")
START = 34
END = 46
SIZE = END - START
MOVING = range(START, 41)


def lexicon():
    freq, test = data()
    source = read_books()
    links = defaultdict(set)
    choices = set()
    for num, book in source.items():
        if num in test:
            continue
        for x, y in pairwise(book):
            if x in freq and y in freq:
                links[x].add(y)
        for i in range(len(book)):
            phrase = ""
            for j in range(i, min(i + SIZE, len(book))):
                if book[j] not in freq:
                    break
                phrase += book[j]
                if len(phrase) >= SIZE:
                    if phrase[7:10] == "NST":
                        choices.add(phrase[:SIZE])
                    break
    return set(freq), dict(links), sorted(choices), test


def contains(prefix, word_set, after, ordered):
    waiting = {(0, None)}
    while waiting:
        offset, prev = waiting.pop()
        words = word_set if not prev else after.get(prev, set())
        k = prefix[offset:]
        for length in range(1, len(k)):
            w = k[:length]
            if w in words:
                waiting.add((offset + length, w))
        collection = ordered.get(prev, [])
        j = bisect_left(collection, k)
        if j < len(collection) and collection[j].startswith(k):
            return True
    return False


def coverage(vocab, links, test):
    all_books = {**test}
    for k, doc in build_k123_payload().items():
        if k in ("k1", "k2", "k3"):
            all_books[k] = re.findall("[A-Z]+", doc["readable_plaintext"])
    ordered = {x: sorted(words) for x, words in links.items()}
    ordered[None] = sorted(vocab)
    stats = {}
    for num, book in all_books.items():
        total = good = 0
        for i in range(len(book)):
            prefix = "".join(book[i : i + SIZE])[:SIZE]
            if len(prefix) == SIZE:
                total += 1
                good += contains(prefix, vocab, links, ordered)
        stats[num] = [good, total]
    return stats


def synth(mode, pool, rng):
    for _ in range(40000):
        s = rng.choice(pool)
        pt = [PUBLIC.get(i, rng.choice(AZ)) for i in range(len(CT))]
        pt[START:END] = s
        pt[92:94] = pt[44:46]
        pt = "".join(pt)
        if len({pt[i : i + 2] for i in range(0, 96, 2)}) != 46:
            continue
        order = rng.sample(AZ, 26)
        if mode == "latin":
            shifts = [rng.randrange(i % 2, 26, 2) for i in range(16)]
            shifts[10:12] = shifts[:2]
            code = "".join(AZ[(order.index(x) + shifts[i % 16]) % 26] for i, x in enumerate(pt))
        else:
            shifts = rng.choices([-3, -1, 1, 3], k=9)
            rows = [{} for _ in range(9)]
            for i, k in [(32, 42), (33, 43), (44, 92), (45, 93)]:
                y = rng.randrange((order.index(pt[i]) + i) % 2, 26, 2)
                for j in (i, k):
                    rows[j % 9][pt[j]] = (y - shifts[j % 9] * (j // 9)) % 26
            if any(len(set(r.values())) != len(r) for r in rows):
                continue
            for j, r in enumerate(rows):
                for t in (0, 1):
                    free = [x for x in order[t::2] if x not in r]
                    unused = [y for y in range((t + j) % 2, 26, 2) if y not in r.values()]
                    rng.shuffle(unused)
                    r.update(zip(free, unused, strict=True))
            code = "".join(
                AZ[(rows[i % 9][x] + shifts[i % 9] * (i // 9)) % 26] for i, x in enumerate(pt)
            )
        keys = {(pt[i : i + 2], code[i : i + 2]) for i in range(0, 96, 2)}
        if len(keys) == len({a for a, b in keys}) == len({b for a, b in keys}):
            return code, s
    raise RuntimeError("No positive")


def queries(pool):
    rng = random.Random(SEED)

    def shuffle(ct):
        out = list(ct)
        for i, k in zip(MOVING, rng.sample(MOVING, len(MOVING))):
            out[i] = ct[k]
        return "".join(out)

    yield "actual", CT, None
    for _ in range(3):
        yield "actual_shuffle", shuffle(CT), None
    for mode in ("small", "latin"):
        for _ in range(3):
            ct, truth = synth(mode, pool, rng)
            yield mode, ct, truth
            yield "shuffle", shuffle(ct), None


def domains(ct, info, mode):
    state = state_for(ct, info, mode, PUBLIC)
    if not state:
        return []
    if mode != "latin":
        return [state[1][i] for i in range(START, END)]
    return [
        {x for x in AZ if not isinstance(prepare(info, PUBLIC | {i: x}), str)} for i in range(START, END)
    ]


def generate(ct, opts, vocab, links):
    """前の語まで同じ入力状態はまとめる。途中の語は完結を要求し、末語だけ前方一致。"""
    allowed = []
    for i in range(SIZE):
        allowed.append({w for w in vocab if all(x in chars for x, chars in zip(w, opts[i:]))})
    seen = set()
    complete = {}
    stack = [("", ())]
    steps = 0
    while stack:
        prefix, history = stack.pop()
        k = len(prefix)
        candidates = allowed[k] if k == 0 else allowed[k] & links.get(history[-1], set())
        for word in sorted(candidates):
            if steps >= 5000000 or len(complete) >= 10000:
                return steps, complete, True
            steps += 1
            letters = (prefix + word)[:SIZE]
            signature = (letters, word)
            if signature in seen or not colors_ok(ct, PUBLIC | dict(enumerate(letters, START))):
                continue
            seen.add(signature)
            if len(letters) == SIZE:
                complete.setdefault(letters, history + (word,))
            else:
                stack.append((letters, history + (word,)))
    return steps, complete, False


def one(ct, mode, vocab, links, seed):
    info = setup(ct, "p16+first")
    opts = domains(ct, info, mode)
    if opts:
        steps, complete, limited = generate(ct, opts, vocab, links)
    else:
        steps, complete, limited = 0, {}, False
    saved, names, pending = {}, {}, []
    for i, (txt, words) in enumerate(sorted(complete.items())):
        fixed = PUBLIC | dict(enumerate(txt, START))
        state = state_for(ct, info, mode, fixed)
        if state is None:
            continue
        proof = make(ct, info, mode, state, seed + i)
        if proof is None:
            pending.append(txt)
            continue
        verify(ct, mode, proof)
        assert proof["plaintext"][START:END] == txt
        names[txt] = " ".join(words)
        saved.setdefault(txt[-2:], proof)
    return {
        "steps": steps,
        "eligible": len(complete),
        "limited": limited,
        "pending": pending,
        "accepted": names,
        "pairs": sorted(saved),
    }, saved


def save(meta, proofs):
    for index, trial in enumerate(meta["trials"]):
        for obj in trial["conditions"].values():
            obj["count"] = len(obj["accepted"])
            obj["recovered"] = trial["truth"] in obj["accepted"] if trial["truth"] else None
            if index:
                del obj["accepted"]
    for name, obj in [("results", meta), ("examples", proofs)]:
        (HERE / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf8")


def main():
    vocab, links, pool, test = lexicon()
    meta = {
        "count": len(vocab),
        "links": sum(map(len, links.values())),
        "planted_pool": len(pool),
        "seed": SEED,
    }
    print(meta, flush=True)
    results, proofs = [], {}
    for k, (origin, ct, truth) in enumerate(queries(pool)):
        by_mode = {}
        for mode in MODES:
            result, bank = one(ct, mode, vocab, links, SEED + k * 100000)
            by_mode[mode] = result
            if bank:
                proofs[str(k) + "_" + mode] = bank
            print(
                k,
                mode,
                result["steps"],
                result["eligible"],
                len(result["accepted"]),
                len(result["pending"]),
                result["limited"],
                len(bank),
                flush=True,
            )
        results.append({"origin": origin, "cipher": ct, "truth": truth, "conditions": by_mode})
    meta["trials"] = results
    meta["coverage"] = coverage(vocab, links, test)
    print(meta["coverage"], flush=True)
    save(meta, proofs)


if __name__ == "__main__":
    main()
