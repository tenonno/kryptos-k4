"""H205の保存例と整数得点、およびH162の別実装による閾値判定。"""

import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments.anchors_shared_columns.run import PROTECTED
from experiments.anchors_two_orders.verify import verify
from experiments.position36_calibration.run import sources
from experiments.position36_global.run import (
    OTHER,
    coefficients,
    np,
    prepare,
    query,
    score,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
H = [i for i in range(len(CT)) if i not in PUBLIC]


def numbers(pt):
    return np.array([AZ.index(x) for x in pt])


def shape(text):
    pool = iter(OTHER)
    forms = {x: x for x in PUBLIC.values()}
    for x in text:
        if x not in forms:
            forms[x] = next(pool)
    return "".join(forms[x] for x in text)


def reverse(ct, m):
    alph = {j: m["alphabet"][int(x)] for j, x in enumerate(m["mask"])}
    rows = [
        [alph[j][(i - AZ.index(m["b"][j]) - r * AZ.index(m["d"][j])) % 26] for i in range(26)]
        for r in range(11)
        for j in range(9)
    ]
    return "".join(row[AZ.index(c)] for c, row in zip(ct, rows))


def same(x, y):
    return len(set(x)) == len(set(y)) == len(set(zip(x, y)))


def samples(ct, keys):
    result = {k: [] for k in ("19", "23", "NT")}
    pairs = list(zip(ct[::2], ct[1::2]))
    for i, m in enumerate(keys):
        plain = reverse(ct, m)
        if same(pairs, list(zip(plain[::2], plain[1::2]))):
            result[m["rule"]].append((i, shape(plain)))
    return result


def check_reach(weights, hidden, goal, actual, tmp, exe):
    # H162は73項固定。70項時は公開文字を文脈のない独立項として3個足す。
    extra = 73 - len(hidden)
    dummy = min(PUBLIC)
    padded = [dummy] * extra + hidden
    np.asarray(padded, dtype="u1").tofile(tmp / "hidden.bin")
    delta = extra * int(weights[0][AZ.index(PUBLIC[dummy])])
    # 置換対象外の番号はそのまま、残る13個だけをH162の自由番号にする。
    mapping = [26 + OTHER.index(x) if x in OTHER else AZ.index(x) for x in AZ]
    np.asarray([mapping + [(-AZ.index(x)) % 26 for x in m["pt"]] for m in actual], dtype="u1").tofile(
        tmp / "keys.bin"
    )
    (response,) = query(tmp, exe, [[0] * len(CT)], goal + delta, limit=20)
    assert response[0] == len(actual) and response[5] == 0
    print("unreached", goal, len(hidden), response, flush=True)


def main():
    doc = json.loads((HERE / "results.json").read_text("utf8"))
    old = json.loads((HERE.parent / "anchors_two_orders/results.json").read_text("utf8"))
    cases = doc["trials"]
    assert cases["actual"]["cipher"] == CT
    real = old["cases"]["real"]
    keys = real["affine"]["samples"] + real["swap"]["samples"]
    assert len(keys) == 181
    for m in keys:
        verify(m, real)
    weights = coefficients()
    profiles = {}
    for order in (4, 2):
        w = (
            weights
            if order == 4
            else weights[:2] + [np.broadcast_to(weights[1], b.shape) for b in weights[2:]]
        )
        with TemporaryDirectory() as root:
            tmp = Path(root)
            exe = prepare(tmp, w)
            for cut in (0, 3):
                pos = H[cut:]
                label = f"{order}_{len(pos)}"
                ref = doc["reference"][label]
                profiles[label] = (w, pos)
                for edition, parts in sources().items():
                    chars = "".join(parts)
                    data = np.array([numbers(chars[k : k + 97]) for k in range(len(chars) - 96)])
                    scores = score(data, pos, w)
                    assert int(scores.min()) == ref[edition]["minimum"] == ref["target"]
                    assert int(scores.argmin()) + 1 == ref[edition]["start"]
                check_reach(w, pos, ref["target"], keys, tmp, exe)
    total = 0
    for name, case in cases.items():
        ct = case["cipher"]
        assert all(ct[i] == CT[i] for i in set(PUBLIC) | PROTECTED)
        if name.endswith(("_shuffle", "_filtered")):
            assert Counter(cases[name.rsplit("_", 1)[0]]["cipher"]) == Counter(ct)
        source = samples(ct, keys)
        if name.endswith("_filtered"):
            assert any(source.values())
        for rule, record in case["conditions"].items():
            eligible = dict(source[rule])
            assert len(eligible) == record["count"]
            groups = record["classes"]
            assert sorted(i for g in groups for i in g) == sorted(eligible)
            assert len(groups) == len(set(eligible.values()))
            assert all(len({eligible[i] for i in g}) == 1 for g in groups)
            if not eligible:
                continue
            for label, (w, pos) in profiles.items():
                result = record["ranking"][label]
                sample = result["sample"]
                ix = result["index"]
                verify(sample, case)
                total += 1
                for field in ("mask", "d", "b", "rule"):
                    assert sample[field] == keys[ix][field]
                actual = sample["pt"]
                assert shape(actual) == eligible[ix]
                assert int(score(numbers(actual), pos, w)[0]) == sum(result["parts"]) == result["best"]
                assert result["best"] == max(result["scores"])
                target = doc["reference"][label]["target"]
                assert result["passed"] == sum(
                    len(g) for g, v in zip(groups, result["scores"], strict=True) if v >= target
                )
                if name in doc["truth"] and doc["truth"][name]["planted"]["rule"] == rule:
                    truth = doc["truth"][name]
                    planted = truth["planted"]
                    verify(planted, case)
                    true = int(score(numbers(planted["pt"]), pos, w)[0])
                    assert result["best"] >= true == truth["scores"][label] >= target
                    assert any(
                        truth["index"] in g and v >= true
                        for g, v in zip(groups, result["scores"], strict=True)
                    )
                elif name == "actual":
                    assert result["passed"] == 0
    print("verified", len(keys), "original keys,", total, "maximizers")


if __name__ == "__main__":
    main()
