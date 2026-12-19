"""H229　上位の得点と各指定の成立・不成立を両区切りで検算。"""

import gzip
import json
from collections import Counter
from pathlib import Path

from experiments.anchors_joint_readings.verify import AZ, PINS, factors, gaps, unpack
from experiments.anchors_progression_range.verify import param, refute
from experiments.anchors_second.verify import Audit

HERE = Path(__file__).resolve().parent


def verify(folder=HERE, corpus_model=None):
    data = json.loads((folder / "results.json").read_text())
    assert (
        data["direction"],
        data["alphabet"],
        data["width"],
        data["initial_row"],
        data["first_position"],
    ) == ("forward", AZ, 9, 0, 1)
    bank = json.loads(gzip.decompress((folder / "witnesses.json.gz").read_bytes()))
    source = json.loads((HERE.parent / "anchors_long_readings/results.json").read_text())
    score = gaps(12, model=corpus_model)
    spacing = {}
    seen = set()
    rejected = Counter()
    err = []
    confirmed = 0
    for trial, old in zip(data["trials"], source["trials"], strict=True):
        ct = trial["cipher"]
        assert ct == old["cipher"] and trial["origin"] == old["origin"]
        assert set(trial["words"]) == {
            w for row in old["scores"].values() for a in ("leaders", "old_best") for w in row[a]
        }
        reverse = Audit(
            ct,
            {
                "samples": bank,
                "first": ct[0],
                "pairs": "".join(dict.fromkeys(ct[i : i + 2] for i in range(1, 97, 2))),
            },
        )
        forward = {
            "last": ct[-1],
            "pair_outputs": "".join(dict.fromkeys(ct[i : i + 2] for i in range(0, 96, 2))),
        }
        for style, row in trial["scores"].items():
            start, k = style.split("_")
            rule = param("both_" + k, 9)
            reverse.steps = rule[2]
            keys = row["keys"]
            assert row["old"] == [s for s in trial["words"] if isinstance(keys[s], int)]
            assert set(AZ) <= set(keys)
            for s, idx in keys.items():
                known = PINS | dict(enumerate(s, 34))
                labeled = {i + 1: x for i, x in known.items()}
                if idx == "no":
                    if start == "second":
                        reverse.reject(known)
                        rejected["reverse"] += 1
                    else:
                        rejected[refute(ct, 9, rule, labeled)] += 1
                    continue
                if idx == "pending":
                    assert not row["decided"]
                    continue
                assert idx not in seen
                seen.add(idx)
                if start == "first":
                    shifts, q, pairs, _ = unpack(bank[idx], forward, ct, 9, labeled, False)
                    assert shifts <= rule[2] and q and pairs
                else:
                    reverse.check(idx, known)
            if row["decided"]:
                confirmed += 1
                if row["bound"]:
                    assert len(row["leaders"]) == 10 and min(row["leaders"].values()) > row["bound"]
            values = list(row["leaders"].values())
            assert values == sorted(values, reverse=True)
            for w, v in row["leaders"].items():
                assert isinstance(keys[w], int)
                lang, phrase, share = score(w)
                p = factors(ct, PINS | dict(enumerate(w, 34)), k)
                err.append(abs(lang * p / v - 1))
                if trial["origin"] == "actual":
                    spacing[w] = {"phrase": phrase, "share": share}
    assert seen == set(range(len(bank)))
    assert max(err) < 1e-10
    summary = {
        "n": len(seen),
        "refutations": dict(rejected),
        "decided": confirmed,
        "leaders": len(err),
        "error": max(err),
        "spacing": spacing,
    }
    print(len(seen), rejected, confirmed, len(err), max(err))
    (folder / "verification.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    verify()
