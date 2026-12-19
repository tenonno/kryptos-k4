"""H247　割当の同時分布を上界付きで積分する。"""

import gzip
import json
import math
import struct
import subprocess
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter

from .common import (
    AZ,
    EVENTS,
    HERE,
    LIMIT,
    OTHER,
    PERMS,
    VIEWS,
    bank,
    coefficients,
    compile_rust,
    constant,
    decode,
    pack,
)

SCALE = 1_000_000


def tag(pos):
    return "-".join(map(str, pos))


def weighted(exe, pt, view, w, offset, global_top, entry, depth, time_limit):
    def index(j):
        a = pt[j - 1]
        return 26 + OTHER.index(a) if a in OTHER else AZ.index(a)

    stream, highest = pack(pt, view, w)
    assert highest == offset + entry["upper"]
    args = [
        global_top + offset,
        entry["value"] + offset,
        global_top + offset - int(depth * SCALE),
        *map(AZ.index, OTHER),
        len(EVENTS),
    ]
    for pos in EVENTS:
        args.extend([index(pos[0]), index(pos[-1])])
    head = struct.pack(f"<{len(args)}q", *args)
    lines = subprocess.check_output([exe], input=head + stream, timeout=time_limit).splitlines()
    included, leaves, nodes, checked = map(int, lines[0].split())
    buckets = {}
    events = {tag(pos): {} for pos in EVENTS}
    for line in lines[1:]:
        values = line.split()
        if values[0] == b"b":
            b, v = map(int, values[1:])
            buckets[b] = v
        else:
            k, i, j = map(int, values[1:4])
            pos = EVENTS[k]
            text = (AZ[i] + AZ[j])[: len(pos)]
            events[tag(pos)][text] = [float(values[4]), int(values[5]) - offset]
    assert checked == PERMS == included + sum(buckets.values())
    totals = [math.fsum(a for a, _ in record.values()) for record in events.values()]
    assert all(math.isclose(totals[0], v, rel_tol=1e-8) for v in totals)
    assert all(max(b for _, b in record.values()) == entry["value"] for record in events.values())
    error = math.fsum(cnt * math.exp(-b / 8) for b, cnt in buckets.items())
    return {
        "index": entry["index"],
        "depth": depth,
        "included": included,
        "leaves": leaves,
        "nodes": nodes,
        "mass": totals[0],
        "loss": error,
        "buckets": buckets,
        "events": events,
    }


def bound_only(row, top):
    gap = min(1024, (top - row["value"]) * 8 // SCALE)
    return {
        "index": row["index"],
        "depth": 0,
        "included": 0,
        "leaves": 0,
        "nodes": 0,
        "mass": 0.0,
        "loss": PERMS * math.exp(-gap / 8),
        "buckets": {gap: PERMS},
        "events": {},
    }


def summarize(keys, entries, by_table):
    counts = Counter(k["y"] for k in keys)
    masses = defaultdict(Counter)
    totals = []
    losses = []
    winners = []
    for key, r in zip(keys, entries, strict=True):
        n = counts[key["y"]] if by_table else 1
        totals.append(r["mass"] / n)
        losses.append(r["loss"] / n)
        winners.append(r["mass"] / n)
        for label, series in r["events"].items():
            for text, (value, _) in series.items():
                masses[label][text] += value / n
                if len(text) > 1:
                    for i, x in zip(label.split("-"), text, strict=True):
                        masses[i][x] += value / n
    mass = math.fsum(totals)
    loss = math.fsum(losses)
    scale = mass + loss
    assert all(math.isclose(math.fsum(freq.values()), mass, rel_tol=1e-8) for freq in masses.values())

    def bounds(t):
        return [t / scale, (t + loss) / scale]

    ranking = sorted(range(len(winners)), key=lambda k: -winners[k])
    return {
        "mass": mass,
        "loss": loss,
        "width": loss / scale,
        "leaders": [[k + 1, *bounds(winners[k])] for k in ranking[:10]],
        "events": {
            label: {x: bounds(v) for x, v in freq.most_common()} for label, freq in masses.items()
        },
    }


def analyze(exe, keys, case, view, w, depth):
    start = perf_counter()
    source = case[view]
    top = source["top"]
    offset = constant(w, view)
    entries = [bound_only(row, top) for row in source["rows"]]
    partial = False
    for j, row in enumerate(sorted(source["rows"], key=lambda row: -row["value"])):
        if row["value"] < top - depth * SCALE:
            break
        remaining = LIMIT - (perf_counter() - start)
        if remaining < 0.05:
            partial = True
            break
        k = row["index"] - 1
        pt = decode(keys[k], case["cipher"])
        margin = 27.5 if view == "outside" and j < 50 else depth
        if row["value"] < top - margin * SCALE:
            continue
        try:
            entries[k] = weighted(exe, pt, view, w, offset, top, row, margin, remaining)
        except subprocess.TimeoutExpired:
            partial = True
            break
        if (j + 1) % 50 == 0:
            print(
                j + 1,
                round(perf_counter() - start, 2),
                sum(e["mass"] for e in entries),
                sum(e["loss"] for e in entries),
                flush=True,
            )
    return {
        "view": view,
        "depth": depth,
        "timeout": partial,
        "included": sum(e["included"] for e in entries),
        "keys": summarize(keys, entries, False),
        "tables": summarize(keys, entries, True),
    }, entries


def main():
    keys = bank()
    w = coefficients()
    cases = json.loads((HERE / "results.json").read_text("utf8"))["cases"]
    results = {k: {} for k in cases}
    allrows = {k: {} for k in cases}
    supplement = "--omit-only" in sys.argv or "--sensitivity" in sys.argv
    if supplement:
        results = json.loads((HERE / "margins.json").read_text("utf8"))
        allrows = json.loads(gzip.decompress((HERE / "integrals.json.gz").read_bytes()))
    with tempfile.TemporaryDirectory(prefix="k4_247_") as tmp:
        exe = compile_rust(HERE / "weights.rs", Path(tmp) / "weights.exe")
        for view in VIEWS:
            if supplement and (view == "all" or ("--omit-only" in sys.argv and view != "omit")):
                continue
            for name, case in cases.items():
                print(view, name, flush=True)
                depth = {"all": 31, "outside": 30, "omit": 32.5}[view]
                result, entries = analyze(exe, keys, case, view, w, depth)
                results[name][view] = result
                allrows[name][view] = entries
                print(
                    result["included"],
                    result["keys"]["width"],
                    result["tables"]["width"],
                    list(result["keys"]["events"]["41-42"].items())[:3],
                    flush=True,
                )
                (HERE / "margins.json").write_text(json.dumps(results, indent=1) + "\n", encoding="utf8")
                stream = json.dumps(allrows, separators=(",", ":")).encode()
                (HERE / "integrals.json.gz").write_bytes(gzip.compress(stream, mtime=0))


if __name__ == "__main__":
    main()
