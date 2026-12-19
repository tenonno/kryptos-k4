"""H198　未知の語対を一度だけ許す。"""

import json
import re
from bisect import bisect_left
from pathlib import Path

from experiments.anchors_chains.run import SIZE, START, domains, lexicon, queries
from experiments.position36_parity.run import setup
from experiments.position45_equalities.run import make, state_for
from experiments.position45_passages.run import colors_ok
from experiments.position45_passages.verify import verify
from k4.data import CRIB_CHARS as PUBLIC
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SEED = 19836


def generate(ct, opts, vocab, links):
    if not opts:
        return 0, {}, False
    allowed = [
        {w for w in vocab if all(x in chars for x, chars in zip(w, opts[i:]))} for i in range(SIZE)
    ]
    states = set()
    complete = {}
    stack = [("", (), 0)]
    steps = 0
    while stack:
        prefix, history, miss = stack.pop()
        current = allowed[len(prefix)]
        following = links.get(history[-1], set()) if history else current
        normal = current & following
        gaps = (current - normal) if not miss else set()
        for word in sorted(normal) + sorted(gaps):
            if steps >= 3000000 or len(complete) >= 10000:
                return steps, complete, True
            steps += 1
            new_miss = len(history) if word in gaps else miss
            txt = (prefix + word)[:SIZE]
            if txt in complete:
                continue
            signature = (txt, word, bool(new_miss))
            if signature in states or not colors_ok(ct, PUBLIC | dict(enumerate(txt, START))):
                continue
            states.add(signature)
            if len(txt) == SIZE:
                complete[txt] = (" ".join((*history, word)), new_miss)
            else:
                stack.append((txt, (*history, word), new_miss))
    return steps, complete, False


def one(ct, mode, vocab, links, seed):
    info = setup(ct, "p16+first")
    steps, complete, limited = generate(ct, domains(ct, info, mode), vocab, links)
    saved, names, pending = {}, {}, []
    for i, (txt, words) in enumerate(sorted(complete.items())):
        state = state_for(ct, info, mode, PUBLIC | dict(enumerate(txt, START)))
        if not state:
            continue
        proof = make(ct, info, mode, state, seed + i)
        if not proof:
            pending.append(txt)
            continue
        verify(ct, mode, proof)
        assert proof["plaintext"][START : START + SIZE] == txt
        names[txt] = words
        saved.setdefault(txt[-2:], proof)
    return {
        "steps": steps,
        "eligible": len(complete),
        "limited": limited,
        "pending": pending,
        "count": len(names),
        "accepted": names,
        "pairs": sorted(saved),
    }, saved


def contains(txt, vocab, links, ordered):
    options = [(0, None, True)]
    while options:
        i, prev, budget = options.pop()
        allowed = links.get(prev, set()) if prev else vocab
        words = ordered.get(None if budget else prev, [])
        tail = txt[i:]
        k = bisect_left(words, tail)
        if k < len(words) and words[k].startswith(tail):
            return True
        for j in range(i + 1, SIZE):
            w = txt[i:j]
            if w in allowed:
                options.append((j, w, budget))
            elif budget and w in vocab:
                options.append((j, w, False))
    return False


def coverage(vocab, links, test):
    other = dict(test)
    for k, doc in build_k123_payload().items():
        if k in ("k1", "k2", "k3"):
            other[k] = re.findall("[A-Z]+", doc["readable_plaintext"])
    ordered = {k: sorted(v) for k, v in links.items()}
    ordered[None] = sorted(vocab)
    result = {}
    for num, book in other.items():
        total = good = 0
        for i in range(len(book)):
            txt = "".join(book[i : i + SIZE])[:SIZE]
            if len(txt) == SIZE:
                total += 1
                good += contains(txt, vocab, links, ordered)
        result[num] = [good, total]
    return result


def main():
    vocab, links, pool, test = lexicon()
    cases = []
    proofs = {}
    for k, (origin, ct, truth) in enumerate(queries(pool)):
        if k >= 10:
            break
        results = {}
        for mode in ("small", "nine"):
            result, examples = one(ct, mode, vocab, links, SEED + 100000 * k)
            if truth:
                result["recovered"] = truth in result["accepted"]
            if k:
                del result["accepted"]
            results[mode] = result
            proofs[f"{k}_{mode}"] = examples
            print(
                k,
                mode,
                result["steps"],
                result["eligible"],
                result["count"],
                len(examples),
                result["limited"],
                len(result["pending"]),
                result.get("recovered"),
                flush=True,
            )
        cases.append({"origin": origin, "cipher": ct, "truth": truth, "conditions": results})
    obj = {"trials": cases, "coverage": coverage(vocab, links, test), "seed": SEED}
    print(obj["coverage"], flush=True)
    for name, value in [("results", obj), ("examples", proofs)]:
        (HERE / f"{name}.json").write_text(json.dumps(value, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
