"""H220　本文中の LANS・LANST の直前1字をH215で予測する。"""

import json
import unicodedata
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments.anchors_our_plan.language import (
    AZ,
    CT,
    NUM,
    PINS,
    artificial,
    bit,
    joint,
    parity,
    train,
)
from experiments.anchors_our_plan.language import (
    HERE as OLD,
)
from experiments.anchors_replication.restore import (
    GROUPS,
    ITEMS,
    clean_to_alpha,
    path,
)
from experiments.anchors_words.run import read_books
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from k4.data import CRIB_CHARS

HERE = Path(__file__).resolve().parent
SEED = 22039
N = len(CT)
PROBE = 38
START = PROBE + 1
FOCUS = "P"
FORMS = {k: "".join(PINS[i] for i in range(START, k)) for k in (43, 44)}
METHODS = ("language", "parity", "shuffle")
HIGH = 0.9
assert bit(CT, PROBE) != bit(CT, START) and FOCUS not in PINS.values()


def alphabet(text):
    """各英字の手前の境界と、その語の最初の文字の大文字・小文字を残す。"""
    surface = unicodedata.normalize("NFKD", strip_gutenberg_boilerplate(text))
    raw = []
    start = bytearray()
    capitals = bytearray()
    boundary = True
    upper = False
    for x in surface:
        expanded = x.upper()
        if len(expanded) == 1 and expanded in AZ:
            if boundary:
                upper = x.isupper()
            raw.append(expanded)
            start.append(boundary)
            capitals.append(upper)
            boundary = False
        elif any(c in AZ for c in expanded):
            for c in expanded:
                if c in AZ:
                    if boundary:
                        upper = x.isupper()
                    raw.append(c)
                    start.append(boundary)
                    capitals.append(upper)
                    boundary = False
        elif x not in "'’" and not unicodedata.combining(x):
            boundary = True
    alpha = "".join(raw)
    assert clean_to_alpha(text) == alpha
    return alpha, start, capitals


def sources():
    meta = []
    windows = []
    for rec in ITEMS:
        volume = rec["pg_id"]
        entry = {"book": volume, "group": rec["split"], "valid": False}
        meta.append(entry)
        if not path(rec).is_file():
            continue
        data = path(rec).read_bytes()
        alpha, bound, cap = alphabet(data.decode("utf8", errors="replace"))
        fingerprint = sha256(alpha.encode()).hexdigest()
        if fingerprint != rec["alpha_sha256"] or len(alpha) != rec["alpha_len"]:
            continue
        entry.update(
            valid=True,
            raw=sha256(data).hexdigest(),
            alpha=fingerprint,
            letters=len(alpha),
        )
        ix = alpha.find(FORMS[43], START)
        while ix >= 0:
            offset = ix - START
            if offset + N > len(alpha):
                break
            pt = alpha[offset : offset + N]
            info = {
                "book": volume,
                "group": rec["split"],
                "start": offset + 1,
                "answers": pt[PROBE],
                "overlap": pt[35] == PINS[35],
                "fragment": pt[37:44],
                "word_start": bool(bound[ix]),
                "cap": bool(cap[ix]),
                "breaks": [i + 1 for i in range(37, 44) if bound[offset + i]],
            }
            windows.append((info, pt))
            ix = alpha.find(FORMS[43], ix + 1)
    return meta, windows


def settings():
    saved = json.loads((OLD / "results.json").read_text("utf8"))
    prior = saved["primary"]["real"]
    targets = {}
    for stop, key in ((43, "through43"), (44, "whole")):
        targets[FORMS[stop]] = {
            m: prior[f"{key}_{m}"]["per_position"][2][NUM[FOCUS]]
            for m in ("language", "parity")
        }
    return targets


def predict(model, pt, stop, serial):
    fixed = {i: pt[i] for i in CRIB_CHARS}
    fixed.update({i: pt[i] for i in range(START, stop)})
    fixed[35] = pt[35]
    ct, negative = artificial(pt, fixed, [], SEED + serial)
    assert Counter(ct) == Counter(negative) and all(ct[i] == negative[i] for i in fixed)
    language = joint(model, fixed, end=stop).sum(axis=0)
    group_match = bit(ct, PROBE) != bit(ct, START)
    result = {
        "near": FOCUS not in fixed.values() and group_match,
        "p_seen": FOCUS in fixed.values(),
        "opposite_l": group_match,
    }
    for name, code in zip(METHODS, (None, ct, negative), strict=True):
        raw = language if code is None else language * parity(code, fixed)
        prob = raw.reshape(-1, 26).sum(axis=0)
        prob /= prob.sum()
        ix = NUM[FOCUS]
        result[name] = {
            "p": float(prob[ix]),
            "top": bool((prob >= prob[ix]).sum() == 1),
            "first": AZ[int(prob.argmax())],
            "truth": float(prob[NUM[pt[PROBE]]]),
        }
        if name != "shuffle":
            assert result[name]["truth"] > 0
    return result


def summarize(rows, key, targets):
    record = {
        "n": len(rows),
        "volumes": len({r["book"] for r in rows}),
        "letters": dict(Counter(r["answers"] for r in rows).most_common()),
        "overlap": sum(r["overlap"] for r in rows),
        "hits": sum(r["answers"] == FOCUS for r in rows),
    }
    for name in METHODS:
        base = targets[key]["parity" if name == "shuffle" else name]
        stats = {}
        for label, yes in (("P", True), ("non_P", False)):
            items = [r[key][name] for r in rows if (r["answers"] == FOCUS) == yes]
            stats[label] = {
                "n": len(items),
                "eligible": sum(t["p"] > 0 for t in items),
                "top": sum(t["top"] for t in items),
                "high": sum(t["p"] >= HIGH for t in items),
                "as_high": sum(t["p"] >= base for t in items),
                "mean": sum(t["p"] for t in items) / len(items) if items else None,
            }
        record[name] = stats
    return record


def main():
    targets = settings()
    books, windows = sources()
    print(
        "matched",
        sum(v["valid"] for v in books),
        len(windows),
        sum(pt[START:44] == FORMS[44] for _, pt in windows),
        flush=True,
    )
    model, training = train(read_books(), False)
    saved = []
    for serial, (info, pt) in enumerate(windows):
        for stop, key in FORMS.items():
            if pt[START:stop] == key:
                info[key] = predict(model, pt, stop, serial)
        saved.append(info)
        if (serial + 1) % 100 == 0:
            print(serial + 1, flush=True)
    summaries = {}
    for key in FORMS.values():
        subset = [r for r in saved if key in r]
        slices = {
            "all": subset,
            **{g: [r for r in subset if r["group"] == g] for g in GROUPS},
            "near": [r for r in subset if r[key]["near"]],
            "start40": [r for r in subset if r["word_start"]],
            "joined": [r for r in subset if not set(r["breaks"]) & set(range(40, 44))],
            "cross": [r for r in subset if set(r["breaks"]) & set(range(40, 44))],
            "capital": [r for r in subset if r["cap"]],
            "lowercase": [r for r in subset if not r["cap"]],
            "overlap": [r for r in subset if r["overlap"]],
        }
        summaries[key] = {
            label: summarize(part, key, targets) for label, part in slices.items()
        }
        print(key, summaries[key]["all"], flush=True)
    data = {
        "seed": SEED,
        "targets": targets,
        "training": training,
        "source": books,
        "summary": summaries,
        "records": saved,
    }
    (HERE / "results.json").write_text(json.dumps(data, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
