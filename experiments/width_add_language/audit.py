"""H247　13個から4個を順に選ぶ素朴な列挙と、重み・確率の別集計。"""

import gzip
import json
import math
import tempfile
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.position36_global.verify import SEGMENTS, UNUSED, language
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import STD_ALPHABET as AZ

from .common import EVENTS, HERE, compile_rust, constant, excluded, pack, sample
from .margins import weighted
from .verify import check_example, read_keys, restore, scores

FACT = math.factorial(13)


def equal(a, b):
    return math.isclose(a, b, rel_tol=2e-8, abs_tol=1e-12)


def miniature(exe, w, view, variant):
    # 採点区間の外に未定文字が2種ある場合と、同じ文字が対内で再登場する場合を含む。
    text = [PUBLIC.get(i, AZ[0]) for i in range(97)]
    for j, seq in [
        (2, [0, 1]),
        (35, [0, 1, 1, 0, 1, 0, 2, 3]),
        (45, [2, 2] if variant else [3, 1]),
        (78, [1]),
    ]:
        text[j - 1 : j - 1 + len(seq)] = [UNUSED[t] for t in seq]
    if variant:
        text[39] = PUBLIC[27]
        text[44] = PUBLIC[24]
        text[45] = UNUSED[3]
    pt = "".join(text)
    letters = np.array(list(permutations([AZ.index(a) for a in UNUSED], 4)), dtype=np.int32)
    decoded = np.empty((97, len(letters)), dtype=np.int32)
    for j, a in enumerate(pt):
        decoded[j] = letters[:, UNUSED.index(a)] if a in UNUSED else AZ.index(a)
    totals = np.zeros(len(letters), dtype=np.int64)
    for section in SEGMENTS[::2] if view == "outside" else SEGMENTS:
        history = []
        for i in section:
            history = [*history[-3:], decoded[i]]
            if view != "omit" or not 40 <= i < 45:
                totals += w[len(history) - 1][tuple(history)]
    high = int(totals.max())
    offset = constant(w, view)
    row = {"upper": pack(pt, view, w)[1] - offset, "value": high, "index": 0}
    copies = math.factorial(9)
    assert copies * len(letters) == FACT
    masses = np.exp((totals - high) / 1e6) * copies
    for depth in (15, 31):
        active = totals >= high - depth * 10**6
        got = weighted(exe, pt, view, w, offset, high, row, depth, 10)
        assert got["included"] == copies * int(active.sum())
        assert equal(got["mass"], float(masses[active].sum()))
        assert float(masses[~active].sum()) <= got["loss"] + 1e-9
        for positions in EVENTS:
            tag = "-".join(map(str, positions))
            recorded = got["events"][tag]
            summed = Counter()
            maximum = {}
            for j in np.flatnonzero(active):
                v = "".join(AZ[decoded[i - 1, j]] for i in positions)
                summed[v] += masses[j]
                maximum[v] = max(maximum.get(v, -(10**12)), totals[j])
            assert summed.keys() == recorded.keys()
            for letters0, (mass, top) in recorded.items():
                assert equal(mass, summed[letters0]) and top == maximum[letters0]
    return len(letters)


def validate_per_key(data, entries, base, view):
    count = 0
    maxima = 0
    leaders = {r["index"] for r in sorted(data["rows"], key=lambda r: -r["value"])[:50]}
    for r, line in zip(entries, data["rows"], strict=True):
        step = 27.5 if view == "outside" and line["index"] in leaders else base
        assert r["index"] == line["index"]
        assert r["included"] + sum(r["buckets"].values()) == FACT
        assert equal(r["loss"], sum(v * math.exp(-int(k) / 8) for k, v in r["buckets"].items()))
        if not r["events"]:
            assert not r["mass"] and not r["included"]
            assert line["value"] < data["top"] - step * 10**6
            continue
        maxima += 1
        count += r["included"]
        assert r["depth"] == step
        for v in r["events"].values():
            assert max(x[1] for x in v.values()) == line["value"]
            assert equal(sum(x[0] for x in v.values()), r["mass"])
            assert min(x[1] for x in v.values()) >= data["top"] - step * 10**6
        assert r["mass"] + 1e-9 >= line["ties"] * math.exp((line["value"] - data["top"]) / 1e6)
    return maxima, count


def independent(records, raw, cols, table_weight):
    n = Counter(cols)
    correct = [1 / n[v] if table_weight else 1 for v in cols]
    known = math.fsum(a * v["mass"] for a, v in zip(correct, raw))
    loss = math.fsum(a * v["loss"] for a, v in zip(correct, raw))
    assert equal(records["mass"], known) and equal(records["loss"], loss)
    assert equal(records["width"], loss / (known + loss))
    counts = defaultdict(Counter)
    for w, v in zip(correct, raw):
        for name, series in v["events"].items():
            for label, pair in series.items():
                cnt = w * pair[0]
                counts[name][label] += cnt
                if "-" in name:
                    for target, symbol in zip(name.split("-"), label, strict=True):
                        counts[target][symbol] += cnt
    assert records["events"].keys() == counts.keys()
    for tag, counter in counts.items():
        assert counter.keys() == records["events"][tag].keys()
        assert equal(sum(counter.values()), known)
        for text, z in counter.items():
            lo, hi = records["events"][tag][text]
            assert equal(lo * (known + loss), z)
            assert equal(hi * (known + loss), z + loss)
    high = max(a * v["mass"] for a, v in zip(correct, raw))
    j, lo, hi = records["leaders"][0]
    assert equal(high, raw[j - 1]["mass"] * correct[j - 1])
    assert equal(lo * (known + loss), high) and equal(hi * (known + loss), high + loss)


def remove(rows, cols, first, whole):
    chosen = [r for j, r in enumerate(rows) if (cols[j] != cols[first] if whole else j != first)]
    s = math.fsum(r["mass"] for r in chosen)
    limit = math.fsum(r["loss"] for r in chosen)
    marginal = defaultdict(Counter)
    for r in chosen:
        for pair, (value, _) in r["events"].get("41-42", {}).items():
            for tag, a in zip(("41", "42", "pair"), (*pair, pair)):
                marginal[tag][a] += value
    return {
        "retained": len(chosen),
        "mass": s,
        "loss": limit,
        "width": limit / (s + limit),
        "events": {
            t: {k: [z / (s + limit), (z + limit) / (s + limit)] for k, z in count.most_common()}
            for t, count in marginal.items()
        },
    }


def key_breakdown(data, entries):
    # 代表補完の重みを1とした場合、同じ鍵の全補完が何個分に相当するか。
    selected = {data["leader"]} | {r["index"] for r in sorted(entries, key=lambda r: -r["mass"])[:10]}
    best_pairs = set()
    results = {}
    for i, r in enumerate(entries, 1):
        top = data["rows"][i - 1]
        for pair, (_, value) in r["events"].get("41-42", {}).items():
            if value == data["top"]:
                best_pairs.add(pair)
        if i not in selected:
            continue
        unit = math.exp((top["value"] - data["top"]) / 10**6)
        results[i] = {
            "max": top["value"],
            "ties": top["ties"],
            "mass": r["mass"],
            "omitted_at_most": r["loss"],
            "relative": [r["mass"] / unit, (r["mass"] + r["loss"]) / unit],
        }
    assert best_pairs
    return {"best_pairs": sorted(best_pairs), "key_mass": results}


def main():
    src = json.loads((HERE / "results.json").read_text("utf8"))
    integrals = json.loads(gzip.decompress((HERE / "integrals.json.gz").read_bytes()))
    margins = json.loads((HERE / "margins.json").read_text("utf8"))
    w = language()
    keys = read_keys()
    cols = [k[0] for k in keys]
    tests = {}
    audit = {"tests": tests}
    with tempfile.TemporaryDirectory(prefix="k4_247_audit_") as folder:
        exe = compile_rust(HERE / "weights.rs", Path(folder) / "test.exe")
        audit["small"] = [
            miniature(exe, w, view, case) for view in ("all", "outside", "omit") for case in (0, 1)
        ]
    for name, case in src["cases"].items():
        summary = tests[name] = {}
        for view in ("all", "outside", "omit"):
            data = case[view]
            filled = integrals[name][view]
            current = margins[name][view]
            assert not current["timeout"]
            n, count = validate_per_key(data, filled, current["depth"], view)
            assert count == current["included"]
            for code in ("keys", "tables"):
                independent(current[code], filled, cols, code == "tables")
            selected = max(range(len(keys)), key=lambda j: filled[j]["mass"])
            y, shifts, original, free, ref = keys[selected]
            stub = original | dict(zip(free, UNUSED, strict=True))
            key = {"x": "".join(stub[j] for j in range(26)), "y": y, "k": shifts, "reference": ref}
            order = data["rows"][selected]["order"]
            record = sample(key, case["cipher"], order, w)
            x, text = restore(keys[selected], case["cipher"], order)
            check_example(keys[selected], case["cipher"], record["example"], x, text)
            assert scores(text, w) == record["segments"]
            item = summary[view] = {
                "included_keys": n,
                "peak_key": selected + 1,
                **key_breakdown(data, filled),
                "sensitive_terms": excluded(text, w),
                "without_key": remove(filled, cols, selected, False),
                "without_output": remove(filled, cols, selected, True),
                **record,
            }
            print(
                name,
                view,
                n,
                selected + 1,
                text[34:47],
                list(item["without_key"]["events"].get("pair", {}).items())[:2],
                flush=True,
            )
    (HERE / "audit.json").write_text(json.dumps(audit, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
