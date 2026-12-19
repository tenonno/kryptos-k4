"""H215　言語だけ・偶奇・9列を分けて37〜39字目を比較する。"""

import gc
import gzip
import json

from experiments.anchors_words.run import read_books

from .language import (
    AZ,
    COUNT,
    CT,
    HERE,
    NUM,
    PINS,
    SEED,
    START,
    S,
    encode,
    evaluate,
    joint,
    np,
    parity,
    spell,
    train,
)


def earlier():
    data = json.loads((HERE.parent / "anchors_passages/results.json").read_text())
    result = data["trials"][0]["checks"]["both_all"]["35-43"]
    cases = json.loads((HERE.parent / "anchors_contact_language/literal.json").read_text())
    previous = [cases[int(i)] for i in result["references"]]
    assert result["windows"] == len(previous)
    (target,) = {p["35_46"][2:5] for p in previous}
    return previous, target


def segment(model, letters):
    # 最も重い空白配置を例示する。採点は全ての配置を合算してから行う。
    p, nxt = model.p, model.next
    states = {0: (1.0, "")}
    for x in letters:
        k = NUM[x]
        updated = {}
        for h, (w, s) in states.items():
            for blank in (0, 1) if s else (0,):
                a = nxt[h, S] if blank else h
                v = w * (p[h, S] if blank else 1) * p[a, k]
                word = s + " " * blank + x
                after = nxt[a, k]
                if after not in updated or updated[after][0] < v:
                    updated[after] = (v, word)
        states = updated
    return max(states.values())[1]


def report(model, weights, reference, start, end, limit=8):
    suffix = "".join(PINS[i] for i in range(39, end))
    prev = "".join(PINS[i] for i in range(start, 34))
    values = weights.reshape(2, 26, -1)
    total = values.sum()
    if total == 0:
        return {"empty": True}
    mass = values.sum(axis=(0, 1)) / total
    ref = encode(reference)

    def record(i):
        data = values[:, :, i]
        amounts = data.sum(axis=0)
        first = int(amounts.argmax())
        close = spell(int(i), 3)
        exact = prev + AZ[first] + PINS[35] + close + suffix
        return {
            "letters": close,
            "p": float(mass[i]),
            "rank": int(1 + (mass > mass[i]).sum()),
            "start": float(data[1].sum() / data.sum()) if mass[i] else None,
            "first": "".join(AZ[j] for j in np.argsort(-amounts) if amounts[j] > 0),
            "best35": AZ[first] if mass[i] else None,
            "best35_share": float(amounts[first] / amounts.sum()) if mass[i] else None,
            "example": segment(model, exact) if mass[i] else None,
        }

    by35 = values.sum(axis=(0, 2)) / total
    ungrouped = weights.sum(axis=0) / total
    raw = []
    for index in np.argsort(-ungrouped, kind="stable")[:limit]:
        if ungrouped[index] <= 0:
            continue
        q = spell(int(index))
        word = q[0] + PINS[35] + q[1:] + suffix
        raw.append(
            {
                "text": word,
                "p": float(ungrouped[index]),
                "example": segment(model, prev + word),
            }
        )
    return {
        "triples": int(np.count_nonzero(mass)),
        "joint": raw,
        "start": float(values[1].sum() / total),
        "35": by35.tolist(),
        "top": [record(i) for i in np.argsort(-mass, kind="stable")[:limit] if mass[i] > 0],
        "reference": record(ref),
        "per_position": [
            mass.reshape(26, 26, 26).sum(axis=ax).tolist() for ax in ((1, 2), (0, 2), (0, 1))
        ],
    }


def evaluate_actual(model, restricted, ref, masks):
    profiles = {}
    for title, start, end in (
        ("whole", START, 44),
        ("through43", START, 43),
        ("last3", 31, 44),
    ):
        if restricted and title != "whole":
            continue
        base = joint(model, PINS, start, end)
        for name, method in masks.items():
            out = base * method
            pack = report(model, out, ref, start, end)
            if title == "whole" and not restricted:
                for g, label in enumerate(("inside", "break")):
                    selected = np.zeros_like(out)
                    selected[g] = out[g]
                    pack[label] = report(model, selected, ref, start, end, 4)
            profiles[title + "_" + name] = pack
    return profiles


def trial_score(model, ref, trials, raw):
    weights = joint(model, PINS)
    for k, t in enumerate(trials):
        t["english"] = {}
        for name, m in (
            ("parity", parity(t["cipher"], PINS)),
            ("small", raw[k, 0]),
            ("all", raw[k, 1]),
        ):
            scores = (weights * m).reshape(2, 26, -1).sum(axis=(0, 1))
            if scores.sum() == 0:
                continue
            scores /= scores.sum()
            index = int(scores.argmax())
            t["english"][name] = {
                "first": spell(index, 3),
                "p": float(scores[index]),
                "reference": float(scores[encode(ref)]),
            }


def summarize(rows):
    output = {}
    for group, eligible in (
        ("held", lambda s: s != "K123"),
        ("K123", lambda s: s == "K123"),
    ):
        stats = {"n": sum(eligible(r["book"]) for r in rows)}
        for name in ("english", "parity", "shuffle"):
            data = np.array([r["scores"][name] for r in rows if eligible(r["book"])])
            stats[name] = {
                "hits": int((data[:, 0] == 1).sum()),
                "top10": int((data[:, 0] <= 10).sum()),
                "confidence": float(data[:, 1].mean()),
                "support": int((data[:, 2] > 0).sum()),
                "first39": int((data[:, 3] == 1).sum()),
                "high39": int((data[:, 4] >= 0.9).sum()),
                "correct_high39": int(((data[:, 4] >= 0.9) & (data[:, 3] == 1)).sum()),
            }
        output[group] = stats
    return output


def main():
    books = read_books()
    trials = json.loads((HERE / "columns.json").read_text())
    raw = np.unpackbits(
        np.frombuffer(gzip.decompress((HERE / "feasible.gz").read_bytes()), dtype=np.uint8)
    ).reshape(len(trials), 2, COUNT)
    assert trials[0]["cipher"] == CT and all(
        not r["pending"] for t in trials for r in t["conditions"].values()
    )
    masks = {
        "language": 1,
        "parity": parity(CT, PINS),
        "small": raw[0, 0],
        "all": raw[0, 1],
    }
    previous, ref = earlier()
    results = {"seed": SEED, "source": previous, "reference": ref}
    for index, name in enumerate(("primary", "dictionary")):
        model, meta = train(books, index == 1)
        scores = evaluate_actual(model, index == 1, ref, masks)
        print(name, meta, flush=True)
        for p, t in scores.items():
            print(
                p,
                " ".join(f"{v['letters']} {v['p']:.3f}" for v in t["top"][:4]),
                t["reference"]["rank"],
                t["reference"]["p"],
                flush=True,
            )
        results[name] = {"model": meta, "real": scores}
        if index == 0:
            rows = evaluate(model, books)
            results["holdout"] = {"summary": summarize(rows), "rows": rows}
            trial_score(model, ref, trials, raw)
            results["controls"] = [{"source": r["source"], "predictions": r["english"]} for r in trials]
            print(results["holdout"]["summary"], flush=True)
        del model
        gc.collect()
    (HERE / "results.json").write_text(json.dumps(results, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
