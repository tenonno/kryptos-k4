"""H216　実際の英文にある4窓と URP 指定で、2表の全割当を調べる。"""

import gzip
import json
from collections import Counter
from pathlib import Path
from random import Random

from experiments.anchors_shared_columns.algebra import BLOCKS, Problem, build, split
from experiments.anchors_shared_columns.run import ALT, CUT, POOL, PROTECTED, SINGLE
from experiments.anchors_shared_columns.verify import class_of
from experiments.anchors_shared_words.probe import inspect
from experiments.anchors_shared_words.run import synthetic
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT

HERE = Path(__file__).resolve().parent
SEED = 21637
SUFFIXES = ("", "IN", "HA", "RA")


def windows():
    root = HERE.parent / "anchors_passages"
    case = json.loads((root / "results.json").read_text(encoding="utf8"))["trials"][0]
    bank = json.loads(gzip.decompress((root / "witnesses.json.gz").read_bytes()))
    assert case["cipher"] == CT
    groups = [case["checks"][k]["35-43"] for k in ("both_small", "both_all")]
    texts = [{bank[j]["pt"][34:43] for j in row["references"].values()} for row in groups]
    assert texts[0] == texts[1] and len(texts[0]) == 4
    assert all(s[1:] == "OURPLANS" for s in texts[0])
    return sorted(texts[0])


def cases(words):
    rng = Random(SEED)
    cases = {"real": CT}
    truth = {}
    for name, mask, front, pair in (
        ("one", SINGLE, words[0], "IN"),
        ("two", ALT, words[1], "HA"),
    ):
        word = front + PUBLIC[33] + pair + "/" + pair
        cases[name], truth[name] = synthetic(rng, mask, word)
    hidden = sorted(set(range(97)) - set(PUBLIC) - PROTECTED - set(range(34, 43)))
    for name, c in list(cases.items()):
        out = list(c)
        for i, j in zip(hidden, rng.sample(hidden, len(hidden)), strict=True):
            out[i] = c[j]
        cases[name + "_shuffle"] = "".join(out)
    return cases, truth


def pins(key):
    word, pair = key.split("/")
    return (
        PUBLIC
        | dict(enumerate(word, 34 if len(word) == 9 else 36))
        | dict(enumerate(pair, 44))
        | dict(enumerate(pair, 92))
    )


def test(p, mask, small, rng):
    st = build(p, mask, small)
    if isinstance(st, str):
        return st, None
    quick = inspect(st, rng)
    if quick is False:
        return "branches", None
    if quick:
        return "ok", quick
    sample = st.sample(rng, 256)
    if sample:
        return "ok", sample
    answer, _ = split(p, mask, small, rng, st, budget=80)
    if answer is False:
        return "branches", None
    if answer:
        return "ok", answer
    answer = st.sample(rng, 2840)
    if answer:
        return "ok", answer
    from experiments.anchors_shared_words.exact import complete

    return complete(st)


def measure(texts, c, small, samples):
    rng = Random(SEED)
    records = {}
    totals = Counter()
    summary = {}
    for front in ["URP", *texts]:
        detail = {}
        for pair in SUFFIXES:
            key, _ = class_of(front + "/" + pair)
            if key not in records:
                pool = POOL
                parents = []
                if pair:
                    parents.append(front + "/")
                if front != "URP":
                    parents.append("URP/" + pair)
                for w in parents:
                    prev = records[class_of(w)[0]]
                    pool = [m for m in pool if m in prev["ok"] or m in prev["pending"]]
                p = Problem(c, pins(key))
                ok = {}
                pending = []
                for mask in pool:
                    status, model = test(p, mask, small, rng)
                    totals[status] += 1
                    if model:
                        ok[mask] = len(samples)
                        samples.append(model)
                    elif status == "pending":
                        pending.append(mask)
                records[key] = {"ok": ok, "pending": pending}
            row = records[key]
            ok = row["ok"]
            detail[pair or "any"] = {
                "masks": len(ok),
                "single": SINGLE in ok,
                "cut6": CUT in ok,
                "one_cut": sorted(k for k in ok if k != SINGLE and "10" not in k),
                "alternating": ALT in ok,
                "pending": row["pending"],
            }
        summary[front] = detail
    return {"summary": summary, "records": records, "visits": totals}


def main():
    words = windows()
    data, truth = cases(words)
    output = {"seed": SEED, "words": words, "cases": {}}
    saved = {
        "direction": "左から右に9列。行番号0から。初期値bと送りdはAを0。pairsは平文対初出順、単字はlast。",
        "truth": truth,
        "cases": {},
    }
    for name, c in data.items():
        samples = []
        obj = {"cipher": c}
        for scope in ("small", "all"):
            ans = measure(words, c, scope == "small", samples)
            print(name, scope, dict(ans["visits"]), flush=True)
            for text, row in ans["summary"].items():
                print(
                    text,
                    [(x["masks"], x["cut6"], x["alternating"], len(x["pending"])) for x in row.values()],
                    flush=True,
                )
            obj[scope] = ans
        output["cases"][name] = obj
        saved["cases"][name] = {
            "samples": samples,
            "pairs": "".join(dict.fromkeys(c[i : i + 2] for i in BLOCKS)),
            "last": c[-1],
        }
    (HERE / "results.json").write_text(json.dumps(output, indent=1) + "\n", encoding="utf8")
    (HERE / "examples.json.gz").write_bytes(
        gzip.compress(
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )


if __name__ == "__main__":
    main()
