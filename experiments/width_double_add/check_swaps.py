"""H240補足　交換を合成して並びを照合し、各成立鍵と残る候補を独立検算する。"""

import gzip
import json
from collections import defaultdict
from itertools import combinations, product

from .verify import (
    AZ,
    COUNTS,
    EASY,
    FRONT,
    HELD,
    HERE,
    POS,
    PUBLIC,
    coordinates,
    enumerate_fixed,
    reencrypt,
)


def neighboring():
    # 2置換の距離は、別実装の1回交換をすべて合成して重複を取り除く。
    switches = [str.maketrans(a + b, b + a) for a, b in combinations(AZ, 2)]
    first = {AZ.translate(t) for t in switches}
    second = {s.translate(t) for s in first for t in switches} - {AZ} - first
    assert len(first) == 325 and len(second) == 50050 and not first & second
    return [[AZ], sorted(first), sorted(second)]


def verify_stage(case, known, row, y, moves, store):
    c = case["cipher"]
    assert not row.get("pending") and not row.get("unverified")
    limit = row["minimal"]
    assert len(row["stages"]) == 1 + (limit if limit is not None else (1 if known == FRONT else 2))
    wins = row.get("orders", {})
    verified = set()
    seen = []
    marks = []
    domains = defaultdict(set)
    pairs = set()
    remaining = set(AZ) - set(known.values())
    inv = str.maketrans(AZ, y)

    def norm(k):
        return tuple((v - k[0]) % 26 for v in k)

    for depth, stage in enumerate(row["stages"]):
        assert depth == stage["swaps"]
        assert sum(stage["counts"].values()) == len(moves[depth])
        assert stage["counts"].get("yes", 0) == (len(wins) if depth == limit else 0)
        for relabel in moves[depth]:
            order = relabel.translate(inv)
            COUNTS["tables"] += 1
            coords = coordinates(c, known, order, None)
            if order not in wins:
                if coords:
                    assert enumerate_fixed(c, known, None, coords) is None
                continue
            assert coords is not None and depth == limit
            verified.add(order)
            info = wins[order]
            proofs = [store[i - 1] for i in info["refs"]]
            assert proofs
            for proof in proofs:
                reencrypt(c, known, proof, y=order)
            seen.extend(proofs)
            if "keys" in info:
                codes = set()

                def add(rank, names, order=order, codes=codes):
                    codes.add(norm([(order.index(c[i]) - rank[i]) % 26 for i in range(24)]))
                    for j in range(97):
                        if str(j + 1) in row["domains"]:
                            allowed = {names[rank[j]]} if rank[j] in names else remaining
                            domains[str(j + 1)].update(allowed)
                    a, b = rank[44], rank[45]
                    for u, v in product(AZ, repeat=2):
                        if a in names and names[a] != u or b in names and names[b] != v:
                            continue
                        if (
                            a not in names
                            and u not in remaining
                            or b not in names
                            and v not in remaining
                        ):
                            continue
                        if (u == v) == (a == b):
                            pairs.add(u + v)

                fixed = enumerate_fixed(c, known, None, coords, add)
                assert len(coords[2]) <= 3 and codes == {norm(w["k"]) for w in proofs}
                assert len(codes) == info["keys"] == len(proofs)
                COUNTS["normalized"] += len(codes)
            else:
                assert len(coords[2]) > 3
                fixed = coords[0]
            assert info["fixed"] == {str(i + 1): a for i, a in fixed.items() if i not in known}
            marks.append(fixed)
    assert verified == wins.keys()
    if limit is None:
        assert not wins
        return
    assert marks
    fixed = {i: a for i, a in marks[0].items() if all(v.get(i) == a for v in marks)}
    assert row["fixed"] == {str(i + 1): a for i, a in fixed.items() if i not in known}
    if "keys" in row:
        assert row["domains"] == {j: "".join(sorted(t)) for j, t in domains.items()}
        assert row["pairs"] == sorted(pairs)
        assert row["keys"] == len(seen)
    else:
        assert all(len({w["pt"][i] for w in seen}) >= 2 for i in POS if i not in fixed)
    if known == FRONT:
        assert row["hits"] == [i + 1 for i, x in HELD.items() if fixed.get(i) == x]
        assert row["misses"] == [i + 1 for i, x in HELD.items() if i in fixed and fixed[i] != x]


def main():
    moves = neighboring()
    cases = json.loads((HERE / "results.json").read_text("utf8"))["cases"]
    records = json.loads((HERE / "swaps.json").read_text("utf8"))
    samples = json.loads(gzip.decompress((HERE / "swap_keys.json.gz").read_bytes()))
    assert cases.keys() == samples.keys() == records.keys()
    for name, case in cases.items():
        start = COUNTS["keys"]
        for view, known in (("front", FRONT), ("all", PUBLIC)):
            for label, y in EASY.items():
                verify_stage(case, known, records[name][view][label], y, moves, samples[name])
                print(name, view, label, dict(COUNTS), flush=True)
        assert COUNTS["keys"] - start == len(samples[name])
    (HERE / "swap_checks.json").write_text(json.dumps(dict(COUNTS), indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
