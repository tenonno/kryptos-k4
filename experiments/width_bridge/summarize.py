"""H262　外側の標本を合わせてから4文字の順位を求める。"""

import gzip
import json
from collections import Counter

import numpy as np

from experiments.width_bridge.model import AZ, HERE
from experiments.width_parity_pairs.run import CT, fixtures, material


def focus(vector, letter):
    v = np.array(vector)
    n = v[AZ.index(letter)]
    return {
        "top": AZ[int(v.argmax())],
        "p_top": float(v.max()),
        "letter": letter,
        "p": float(n),
        "rank": 1 + int((v > n + 1e-14).sum()),
    }


def combined(cases, t):
    p = np.array([item["ratio"] for item in cases])

    def avg(k, extra=None):
        weight = p if extra is None else p * np.array(extra)
        return np.average([e[k] for e in cases], weights=weight, axis=0)

    letters = {str(i + 41): focus(avg(str(i + 41)), x) for i, x in enumerate("ANST")}
    out = {"letters": letters, "ratio": float(p.mean()), "n": len(p), "each": p.tolist()}
    t3 = np.linalg.matrix_power(t, 3)
    joint = np.einsum("ad,ab,bc,cd->abcd", avg("ends") / t3, t, t, t)
    assert abs(joint.sum() - 1) < 1e-10
    out["groups"] = {}
    for word in cases[0]["groups"]:
        dist = joint if len(word) == 4 else joint.sum((0, 1) if word == "ST" else (2, 3))
        val = dist[tuple(AZ.index(x) for x in word)]
        assert abs(val - np.average([e["groups"][word][0] for e in cases], weights=p)) < 1e-12
        out["groups"][word] = [float(val), int((dist > val + 1e-14).sum()) + 1]
    for i, (key, x) in enumerate([("41", "H"), ("44", "T")]):
        k = AZ.index(x)
        end = avg(key)
        raw = [e[key][k] for e in cases]
        info = {
            "total": focus(end, x),
            "min": min(raw),
            "max": max(raw),
            "top_count": sum(int(np.argmax(e[key]) == k) for e in cases),
            "prior": focus(avg("prior", [e["outside"] for e in cases])[i], x),
        }
        if "reuse" in cases[0]:
            r = avg("reuse")[i]
            new = (end - r) / (1 - r.sum())
            info.update(
                already=float(r.sum()),
                share=float(r[k] / end[k]),
                unused=focus(new, x),
                unused_first=sum(int(np.argmax(np.array(e[key]) - e["reuse"][i]) == k) for e in cases),
                cipher=focus(avg("cipher")[i], CT[int(key) - 1]),
            )
        out[key] = info
    return out


def analyze(rows):
    t = material()[0][:26]
    tests = fixtures()
    data = []
    for s in [0, 1]:
        actual = rows[0]["cases"][s]
        neg = [r["cases"][s] for r in rows if r["kind"] == "negative"]
        available = [z for z in neg if z["status"] == "ok"]
        control = {
            "status": dict(Counter(z["status"] for z in neg)),
            "wins": sum(int(np.argmax(z["44"]) == AZ.index("T")) for z in available),
            "upper": sum(z["44"][AZ.index("T")] >= actual["44"][AZ.index("T")] for z in available),
        }
        detail = {"primary": combined([actual], t), "negative": control}
        for kind in ["synthetic", "mixed"]:
            pairs = [
                (r["cases"][s], tests[r["index"]])
                for r in rows
                if r["kind"] == kind and tests[r["index"]]["start"] == s
            ]
            ready = [(a, b) for a, b in pairs if a["status"] == "ok"]
            hits = {
                str(i): sum(int(AZ[int(np.argmax(a[str(i)]))] == b["plain"][i - 1]) for a, b in ready)
                for i in range(41, 45)
            }
            detail[kind] = {"count": len(pairs), "ready": len(ready), "hits": hits}
        fine = [r["cases"][s] for r in rows if r["kind"] == "precise"]
        if fine:
            detail["precise"] = combined(fine, t)
        data.append(detail)
    return data


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        rows = json.load(f)
    assert len(rows) == 204
    summary = analyze(rows)
    (HERE / "results.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    for v in summary:
        print(v["negative"], v["synthetic"], v["mixed"])
        print(v["precise"])


if __name__ == "__main__":
    main()
