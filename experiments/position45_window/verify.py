"""実物の全分割を直接列挙し、分割ごとの三つの区間の確率を掛ける。"""

import json
import os
from itertools import combinations
from pathlib import Path

for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

from k4.data import CRIB_CHARS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

ROOT = Path(__file__).resolve().parents[1]


def result(name):
    return json.loads((ROOT / f"position45_{name}/results.json").read_text("utf8"))


def bit(i):
    return (i + AZ.index(CT[i - 1])) % 2


def calculate(start):
    labels = {c: bit(i + 1) for i, c in CRIB_CHARS.items()}
    assert all(labels[c] == bit(i + 42) for i, c in enumerate(start))
    missing = [x for x in AZ if x not in labels]
    odd = {x for x, v in labels.items() if v}
    a, b, c = map(AZ.index, start)
    with np.load(ROOT / "running_key_followup/audit/train_lm.npz") as data:
        p, q, r, s = [np.exp(data["ll" + str(i)].astype(float)) / len(AZ) for i in (1, 2, 3, 4)]
    four = p[:, None, None, None] * q[:, :, None, None] * r[:, :, :, None] * s
    end = s[a, b, c, :, None] * s[b, c]
    whole = end * four.sum(axis=(0, 3)) * four.sum(axis=(0, 2, 3))[None, :]
    totals = {i: np.zeros_like(end) for i in [0, 13, 78]}
    count = 0
    for adding in combinations(missing, 13 - len(odd)):
        count += 1
        one = np.array([x in odd.union(adding) for x in AZ])
        mask = (~one, one)
        valid = mask[bit(45)][:, None] & mask[bit(46)][None, :]
        totals[0] += valid * whole
        left = end * (s[c] @ mask[bit(47)])
        right = np.tensordot(mask[bit(92)], four @ mask[bit(95)], axes=(0, 0))
        for y in [13, 78]:
            side = four @ mask[bit(y + 2)]
            edge = mask[bit(y - 1)] @ (side @ mask[bit(y + 1)])
            totals[y] += valid * left * right * edge
    assert count == 1716
    return totals


def main():
    real = result("window")
    totals = calculate(real["prefix"])
    joint = result("joint")["real"]
    earlier = result("context")["estimates"]
    pairs = [x + y for x in AZ for y in AZ]
    for key, rec in real["modes"].items():
        allowed = set(joint[key]["pairs"])
        assert len(allowed) == rec["possible"]
        estimates = [
            (rec["local"], totals[78 if key == "latin" else 13].ravel()),
            (rec["blind"], totals[0].ravel()),
        ]
        for k, row in rec["context"].items():
            estimates.append((row, np.array(earlier[k]["AA_to_ZZ"])))
        for saved, values in estimates:
            pt = values * np.array([s in allowed for s in pairs])
            if "retained" in saved:
                assert np.isclose(pt.sum(), saved["retained"])
            pt /= pt.sum()
            error = max(abs(pt - np.array(saved["AA_to_ZZ"])))
            assert error < 1e-12
            assert saved["top_10"] == [pairs[k] for k in np.argsort(-pt, kind="stable")[:10]]
            print(key, saved["top_10"][:3], error)
        assert len(rec["samples"]) == 256
        assert all(t["truth"] in allowed for t in rec["samples"])
        for name, row in rec["test"].items():
            actual = rec["samples"]
            assert row["top1"] == sum(t[name][0] == 1 for t in actual)
            assert row["top10"] == sum(t[name][0] <= 10 for t in actual)
            assert abs(row["mean_log"] - sum(t[name][1] for t in actual) / 256) < 1e-12


if __name__ == "__main__":
    main()
