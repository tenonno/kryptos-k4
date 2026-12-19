"""H216　前提の縮小を使わずに文字指定ごとの矛盾と全97字の暗号化を照合。"""

import gzip
import json
from collections import Counter
from itertools import pairwise
from pathlib import Path

from experiments.anchors_shared_columns.check_linear import (
    column_exclusion,
    common_inputs,
    reason,
)
from experiments.anchors_shared_columns.verify import STATS, check
from experiments.anchors_shared_words.verify import (
    bounded,
    deny,
    second_proof,
    translate,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT

HERE = Path(__file__).resolve().parent
MASKS = {f"{j:09b}" for j in range(256)}


def mapping(w):
    front, pair = w.split("/")
    fixed = PUBLIC | dict(enumerate(front, 36 if len(front) == 3 else 34))
    if pair:
        fixed[44], fixed[45] = pair
        fixed[92], fixed[93] = pair
    return fixed


def verify(c, sub, saved, words, small):
    for key, info in sub["records"].items():
        assert not info["pending"], (c, key, small, info["pending"])
        known = mapping(key)
        refs = common_inputs(c, known, [])
        assert set(info["ok"]).issubset(MASKS)
        if column_exclusion(c, refs, small):
            assert not info["ok"]
            STATS["column"] += 256
            continue
        for mask in sorted(MASKS):
            if mask in info["ok"]:
                m = saved["samples"][info["ok"][mask]]
                text = check(c, m, saved, small, mask=mask)
                assert all(text[i] == z for i, z in known.items())
            else:
                names = reason(c, refs, mask, small, hold=True)
                if not names:
                    STATS["linear"] += 1
                elif deny(c, names, mask, small):
                    STATS["finite"] += 1
                elif bounded(c, names, mask, small):
                    STATS["split"] += 1
                else:
                    second_proof(c, known, mask, small)
    for text in words + ["URP"]:
        for pair in ("", "IN", "HA", "RA"):
            form = text + "/" + pair
            key, trans = translate(form)
            passed = sub["records"][key]["ok"]
            for mask, idx in passed.items():
                t = check(c, saved["samples"][idx], saved, small, mask=mask, rename=trans)
                assert all(t[i] == z for i, z in mapping(form).items())
            detail = sub["summary"][text][pair or "any"]
            assert detail["masks"] == len(passed)
            assert detail["single"] == ("000000000" in passed)
            assert detail["cut6"] == ("000000111" in passed)
            assert detail["alternating"] == ("010101010" in passed)
            assert detail["one_cut"] == sorted(
                m for m in passed if sum(i != j for i, j in pairwise(m)) == 1
            )


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    saved = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    assert data["cases"]["real"]["cipher"] == CT
    assert data["words"] == sorted(x + "OURPLANS" for x in "DEGY")
    for name, case in data["cases"].items():
        c = case["cipher"]
        keys = saved["cases"][name]
        if name.endswith("_shuffle"):
            assert Counter(c) == Counter(data["cases"][name[:-8]]["cipher"])
        if name in saved["truth"]:
            true = saved["truth"][name]
            check(c, true, keys, True)
            pattern = true["pt"][34:43] + "/" + true["pt"][44:46]
            for scope in ("small", "all"):
                assert true["mask"] in case[scope]["records"][translate(pattern)[0]]["ok"]
        for scope in ("small", "all"):
            print(name, scope, dict(STATS), flush=True)
            verify(c, case[scope], keys, data["words"], scope == "small")
    print(dict(STATS))


if __name__ == "__main__":
    main()
