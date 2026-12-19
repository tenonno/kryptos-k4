"""H243　両側の履歴をつなげて再計算し、秘密の方格と二字組から全97字を照合。"""

import gzip
import json
from itertools import combinations

import numpy as np

from experiments.width_markov.constraints import (
    AZ,
    CT,
    HERE,
    PUBLIC,
    STYLES,
    N,
    U,
    material,
)
from k4.data import check_cribs


def synthetic(rec):
    code = rec["cipher"]
    pt = rec["plain"]
    assert check_cribs(pt) == (len(PUBLIC), len(PUBLIC))
    w, starts = STYLES[rec["style"]]
    alpha = rec["alphabet"]
    assert "".join(sorted(alpha)) == AZ
    rebuilt = [""] * N
    for j, step in enumerate(rec["key"]):
        wheel = AZ[step:] + AZ[:step]
        table = str.maketrans(alpha, wheel)
        assert pt[j::w].translate(table) == code[j::w]
    for start in starts:
        pairs = {}
        for i in range(start, N - 1, 2):
            pairs.setdefault(pt[i : i + 2], code[i : i + 2])
        assert len(set(pairs.values())) == len(pairs)
        single = 0 if start else N - 1
        rebuilt[single] = code[single]
        for i in range(start, N - 1, 2):
            rebuilt[i : i + 2] = pairs[pt[i : i + 2]]
        assert "".join(rebuilt) == code


def verify_masks(style, alpha):
    w, starts = STYLES[style]
    same = np.eye(w, dtype=bool)
    for i, j in combinations(range(N), 2):
        if CT[i] == CT[j] and i in PUBLIC and j in PUBLIC and PUBLIC[i] == PUBLIC[j]:
            same[i % w, j % w] = same[j % w, i % w] = True
    for s in starts:
        for i, j in combinations(range(s, N - 1, 2), 2):
            if CT[i : i + 2] == CT[j : j + 2]:
                for a in (0, 1):
                    u, v = (i + a) % w, (j + a) % w
                    same[u, v] = same[v, u] = True
    for t in range(w):
        same |= same[:, t : t + 1] & same[t : t + 1, :]
    for i in U:
        allow = set(AZ)
        for j, x in PUBLIC.items():
            if same[i % w, j % w]:
                if CT[i] == CT[j]:
                    allow.intersection_update(x)
                else:
                    allow.discard(x)
        assert allow == set(alpha[str(i + 1)])


def recalc(doc, m):
    bits = [(i + 1 + AZ.index(y)) % 2 for i, y in enumerate(CT)]
    tags = {x: bits[i] for i, x in PUBLIC.items()}
    free = sorted(set(AZ) - set(tags))
    # 0 の群を先に選ぶ。区間ごとに逆向きの遷移で始め、全区間の最後で重み付け。
    tables = []
    for extra in combinations(free, 13 - sum(q == 0 for q in tags.values())):
        tables.append([tags.get(x, int(x not in extra)) for x in AZ])
    rows = np.array(tables, dtype=np.int8)
    pi = m[-1]
    rev = (m[:-1].T * pi) / pi[:, None]
    segments = []
    for i in U:
        if not segments or segments[-1][-1] + 1 != i:
            segments.append([])
        segments[-1].append(i)

    def calculate(allowed, detail):
        totals = []
        right = {}
        filters = {}
        for span in segments:
            prob = pi
            for i in span[::-1]:
                mask = (rows == bits[i]) & np.array([x in allowed[str(i + 1)] for x in AZ])
                factors = mask * 26.0 / mask.sum(1, keepdims=True)
                filters[i] = factors
                right[i] = prob * factors
                prob = right[i] @ rev
            totals.append(right[span[0]].sum(1))
        total = np.prod(totals, axis=0).sum()
        if detail:
            errors = []
            for j, span in enumerate(segments):
                left = np.prod([t for k, t in enumerate(totals) if k != j], axis=0)[:, None] * pi
                for i in span:
                    marginal = (left * right[i] / pi).sum(0) / total
                    want = [doc["marginal"][str(i + 1)][x] for x in AZ]
                    errors.extend(abs(marginal - want).tolist())
                    left = (left * filters[i]) @ m[:-1]
            assert max(errors) < 1e-10
            return total / len(rows), max(errors)
        return total / len(rows)

    z, largest = calculate(doc["masks"], True)
    den = calculate({str(i + 1): AZ for i in U}, False)
    assert abs(den / doc["reference"] - 1) < 1e-10
    delta = abs((z / den) / doc["ratio"] - 1)
    assert delta < 1e-10
    return {"splits": len(rows), "relative": delta, "marginals": largest}


def main():
    with gzip.open(HERE / "samples.json.gz", "rt") as f:
        bank = json.load(f)["bank"]
    for r in bank:
        synthetic(r)
    m, _ = material()
    doc = json.loads((HERE / "results.json").read_text())
    out = {"samples": len(bank)}
    for name, r in doc["actual"].items():
        verify_masks(name, r["masks"])
        out[name] = recalc(r, m)
    (HERE / "verification.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
    print(out)


if __name__ == "__main__":
    main()
