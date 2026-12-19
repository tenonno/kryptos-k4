"""H214　各試料の不成立を全送りの検査で、成立を鍵の復元で照合する。"""

import gzip
import json
from collections import Counter, defaultdict

from experiments.anchors_passages.run import AZ, HERE, PUBLIC, REGIONS, load_windows
from experiments.anchors_progression_range.verify import param, refute, unpack


def main():
    meta = json.loads((HERE / "results.json").read_text())
    assert meta["orientation"] == "forward" and meta["alphabet"] == AZ and meta["initial_row"] == 0
    bank = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    texts = load_windows()
    assert meta["source"] == [[b, start] for b, start, _ in texts]
    seen = Counter()
    failed = Counter()
    for t in meta["trials"]:
        ct = t["cipher"]
        info = {
            "pair_outputs": "".join(dict.fromkeys(ct[i : i + 2] for i in range(0, 96, 2))),
            "last": ct[-1],
        }
        for name, rows in t["checks"].items():
            rule = param(name, 9)
            remaining = set(range(len(texts)))
            for a, b in REGIONS:
                row = rows[f"{a}-{b}"]
                assert not row["pending"]
                groups = defaultdict(list)
                for i in sorted(remaining):
                    groups[texts[i][2][a - 1 : b]].append(i)
                remaining = set()
                yes = 0
                for s, idx in groups.items():
                    known = {k + 1: v for k, v in PUBLIC.items()} | dict(enumerate(s, a))
                    ref = row["references"].get(str(idx[0]))
                    if ref is None:
                        failed[refute(ct, 9, rule, known)] += 1
                        continue
                    seen[ref] += 1
                    yes += 1
                    shifts, q, pairs, _ = unpack(bank[ref], info, ct, 9, known, False)
                    assert (q or not rule[0]) and (pairs or not rule[1]) and shifts <= rule[2]
                    remaining.update(idx)
                assert len(remaining) == row["windows"] and yes == row["distinct"]
                if t["truth"] is not None:
                    assert row["planted"] == (t["truth"] in remaining)
    assert set(seen) == set(range(len(bank))) and set(seen.values()) == {1}
    print(len(seen), failed)


if __name__ == "__main__":
    main()
