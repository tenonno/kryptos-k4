"""H242　実物と対照で英文、偶奇、方格の上位と全長の鍵を記録する。"""

import gc
import gzip
import json
from functools import lru_cache

from experiments.anchors_breaks.run import Model, read_books
from experiments.anchors_new_books.run import material

from .common import (
    AZ,
    BLANKS,
    CT,
    HERE,
    KNOWN,
    PUBLIC,
    SEED,
    STATE,
    P,
    encode,
    mask,
    tests,
)
from .language import joint, long_search, marginal, spaced
from .latin import Latin


def examine(model, tools, records, name):
    raw = {a: joint(model, a, KNOWN) for a in ("io", "last")}
    english = {a: marginal(w, a) for a, w in raw.items()}
    longest = long_search(model, CT, "english")

    @lru_cache(None)
    def gap(area, text):
        return spaced(model, area, text)

    result = {}
    for trial, (c, secret) in records.items():
        latin = tools[trial]
        local = {}
        for area, values in raw.items():
            posterior = values * mask(c, KNOWN, BLANKS[area])
            one = {
                "english": english[area],
                "parity": marginal(posterior, area),
                "latin": latin.pick(area, values),
            }
            for group in ("english", "parity"):
                one[group]["spaces"] = [gap(area, t) for t, _ in one[group]["top"]]
            for r in one["latin"]["top"]:
                r["spaces"] = gap(area, r["text"])
            if secret:
                seed = encode(secret["pt"], area)
                assert posterior[seed] > 0
                one["truth"] = {
                    s: {
                        "rank": int(1 + (v > v[seed]).sum()),
                        "p": float(v[seed] / v.sum()),
                    }
                    for s, v in (("english", values), ("parity", posterior))
                }
            local[area] = one
        long = {
            "english": longest,
            "parity": long_search(model, c, "parity"),
            "latin": long_search(model, c, "latin", latin),
            "combined": long_search(model, c, "latin", latin, raw["last"]),
        }
        for key, group in long.items():
            for row in group["top"]:
                row["spaces"] = gap("long", row["text"])
                if key == "latin":
                    cont = latin.pick(
                        "last", raw["last"], dict(enumerate(row["text"], 34))
                    )
                    row["extension"] = cont
                    for item in cont["top"]:
                        item["spaces"] = gap("last", item["text"])
                elif key == "combined":
                    row["tail"]["spaces"] = gap("last", row["tail"]["text"])
        result[trial] = {"local": local, "long": long}
        print(
            name,
            trial,
            [
                (
                    k,
                    v.get("popped", 0),
                    v.get("tested", 0),
                    v.get("finished"),
                    v["top"][0]["spaces"] if v["top"] else "-",
                )
                for k, v in long.items()
            ],
            flush=True,
        )
    gap.cache_clear()
    return result


def main(without_numbers=False):
    from .material import diagnostic, reduced

    records = tests()
    tools = {k: Latin(c) for k, (c, _) in records.items()}
    variants = {}
    for name in ("original", "test_pt", "test_key"):
        if without_numbers:
            model, info = reduced(name)
        elif name == "original":
            docs = read_books()
            subset = list(docs.values())[:6]
            model = Model(subset)
            info = {"pg": list(docs)[:6], "words": sum(map(len, subset))}
            del docs, subset
        else:
            model, info = material(name)
        trials = examine(model, tools, records, name)
        variants[name] = {"model": info, "trials": trials}
        del model
        gc.collect()
    witnesses = {}
    metadata = {}
    for k, (c, secret) in records.items():
        latin = tools[k]
        table = {
            "codes": [
                "".join(dict.fromkeys(c[i : i + 2] for i in range(s, len(c) - 1, 2)))
                for s in (0, 1)
            ],
            "single": [c[-1], c[0]],
            "secret": secret,
            "bank": latin.witnesses,
            "rejected": [
                [{i + 1: x for i, x in z}, reason]
                for z, reason in latin.cache.items()
                if isinstance(reason, str)
            ],
        }
        witnesses[k] = table
        metadata[k] = latin.info() | {"cipher": c}
    output = {
        "seed": SEED,
        "alphabet": AZ,
        "direction": "forward",
        "first": 1,
        "period": P,
        "new": {i + 1: x for i, x in KNOWN.items() if i not in PUBLIC},
        "rows": [i + 1 for i in STATE.key],
        "relations": [
            [j + 1 for j, t in enumerate(STATE.roots) if t == key]
            for key in dict.fromkeys(STATE.roots)
            if key not in STATE.fixed and STATE.roots.count(key) > 1
        ],
        "cases": metadata,
        "models": variants,
    }
    prefix = "reduced_" if without_numbers else ""
    if without_numbers:
        output["counts"] = diagnostic()
    (HERE / f"{prefix}keys.json.gz").write_bytes(
        gzip.compress(json.dumps(witnesses, separators=(",", ":")).encode(), mtime=0)
    )
    (HERE / f"{prefix}results.json").write_text(
        json.dumps(output, indent=1, allow_nan=False) + "\n", "utf8"
    )


if __name__ == "__main__":
    import sys

    main("--without-numbers" in sys.argv)
