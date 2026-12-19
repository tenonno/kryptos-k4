"""H227　35〜46の上位の語間を明示列挙し、表の補完数と再暗号化を検算する。"""

import gzip
import json
from math import isclose
from pathlib import Path

from experiments.anchors_joint_readings.verify import (
    AZ,
    PINS,
    factors,
    gaps,
    parity_key,
    unpack,
)

HERE = Path(__file__).resolve().parent


def main():
    doc = json.loads((HERE / "results.json").read_text())
    assert (
        doc["alphabet"],
        doc["first_position"],
        doc["direction"],
        doc["width"],
        doc["initial_row"],
    ) == (AZ, 1, "forward", 9, 0)
    bank = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    initial = json.loads((HERE.parent / "anchors_joint_readings/results.json").read_text())
    lang = gaps(12)
    seen = set()
    split = {}
    errors = []
    certificate = []
    for trial, prev in zip(doc["trials"], initial["trials"], strict=True):
        ct = trial["cipher"]
        assert ct == prev["cipher"]
        for name, row in trial["scores"].items():
            assert row["decided"] and len(row["leaders"]) == 10
            assert row["old"] == next(iter(prev["scores"][name]["leaders"]))
            assert all(s.startswith(row["old"]) for s in row["old_best"])
            ranks = list(row["leaders"].values())
            assert ranks == sorted(ranks, reverse=True) and min(ranks) > row["bound"] * (1 + 1e-11)
            certificate.append(row["bound"] / min(ranks))
            for text, p in row["old_best"].items():
                if p > min(ranks) * (1 + 1e-11):
                    assert isclose(p, row["leaders"][text], rel_tol=1e-12)
            for text, weight in (row["old_best"] | row["leaders"]).items():
                assert all(text[i - 34] == x for i, x in PINS.items() if 34 <= i < 46)
                known = PINS | dict(enumerate(text, 34))
                index = row["keys"][text]
                assert index is not None and index not in seen
                seen.add(index)
                sample = bank[index]
                if name == "parity":
                    parity_key(sample, ct, known)
                else:
                    shifts, q, pairs, _ = unpack(
                        sample, {}, ct, 9, {i + 1: x for i, x in known.items()}, False
                    )
                    assert (
                        q
                        and not pairs
                        and all(d % 2 and (name == "all" or min(d, 26 - d) <= 3) for d in shifts)
                    )
                p, phrase, share = lang(text)
                errors.append(abs(p * factors(ct, known, name) / weight - 1))
                if trial["origin"] == "actual":
                    split[text] = {"phrase": phrase, "share": share}
    assert seen == set(range(len(bank))) and max(errors) < 1e-10
    print(len(certificate), max(certificate), len(seen), len(split), max(errors))
    (HERE / "spacing.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
