"""H278　実物の全設定を別の列計算で検算し、H277との矛盾を4位置で確認する。"""

import gzip
import json
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from math import isclose, perm, prod

from experiments.panel39_rotation.panel import HERE, calculate
from experiments.parity_neighbor.verify import encode as check_neighbor
from k4.data import CRIB_CHARS as P
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KA
from k4.data import STD_ALPHABET as AZ
from k4.k123 import K1_KEY, K2_KEY
from k4.sculpture_layout import CIPHER_PANEL_ROWS

N = len(CT)
START = sum(map(len, CIPHER_PANEL_ROWS)) - N
COORD = [(j, i) for j, line in enumerate(CIPHER_PANEL_ROWS) for i in range(len(line))][START:]
assert "".join(CIPHER_PANEL_ROWS[j][i] for j, i in COORD) == CT
assert len({len(CIPHER_PANEL_ROWS[j]) for j, _ in COORD}) == 1
ORIGIN = COORD[0][0]
HIDE = {23, 24, 32, 33, 39, 65, 66}
left, right = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
front = {i: x for i, x in left.items() if i not in HIDE}
back = {i: x for i, x in right.items() if i not in HIDE}
MASKS = {"front": front, "back": back, "reduced": front | back, "all": P}
T = 38


def cells(mode):
    key, abc, d = mode.split(".")
    letters = AZ if abc == "AZ" else KA
    labels = {"K1": K1_KEY, "K2": K2_KEY}
    table = []
    slot = []
    orders = [letters]
    for _ in range(max(r for r, c in COORD) - ORIGIN):
        prev = orders[-1]
        orders.append(prev[int(d) :] + prev[: int(d)])
    for j, k in COORD:
        if key in labels:
            a = labels[key]
            table.append(a.index(a[k % len(a)]))
        else:
            table.append(k % int(key[1:]))
        slot.append(orders[j - ORIGIN])
    return table, slot


def check(key, code, given):
    tbl, alphabet = cells(key["mode"])
    plain = key["pt"]
    assert len(plain) == N and all(plain[i] == x for i, x in given.items())
    if given == P:
        assert check_cribs(plain) == (24, 24)
    assert all("".join(sorted(x)) == AZ for x in key["inverse"].values())
    out = "".join(alphabet[i][key["inverse"][str(t)].index(plain[i])] for i, t in enumerate(tbl))
    assert out == code


def independent(mode, given, code):
    tbl, ab = cells(mode)
    ids = list(given)
    fixed = [(tbl[i], ab[i].index(code[i]), given[i]) for i in ids]
    for (a, u, x), (b, v, y) in combinations(fixed, 2):
        if a == b and (u == v) != (x == y):
            return None, 0
    count = Counter((a, x) for a, v, x in fixed)
    total = prod(perm(26, n) for n in Counter(t for t, x in count).values())
    possible = "".join(
        w for w in AZ if all((w == x) == (ab[T].index(code[T]) == v) for a, v, x in fixed if tbl[T] == a)
    )
    assert possible
    return possible, Fraction(26 ** len(ids), total)


def enumerate_actual(data, result):
    tested = 0
    for name, g in MASKS.items():
        votes = defaultdict(Fraction)
        scores = Fraction()
        singles = Counter()
        count = 0
        for mode, info in data["settings"].items():
            allowed, v = independent(mode, g, CT)
            assert allowed == info[name]
            tested += 1
            if allowed is None:
                continue
            count += 1
            scores += v
            if len(allowed) == 1:
                singles[allowed] += 1
            for x in allowed:
                votes[x] += v / len(allowed)
        saved = result["real"][name]
        assert count == saved["n"] and dict(singles) == saved["locks"]
        assert isclose(saved["R"], float(scores / 1716), rel_tol=1e-12)
        for x in AZ:
            ratio = votes[x] / scores
            assert abs(saved["dist"][x] - float(ratio)) < 1e-12
            if name == "front":
                assert ratio == Fraction(1, 26)
    return tested


def masked():
    # H277の全根拠を入れ替えても、学習位置と39しか使わない計算は変わらない。
    probes = [CT]
    for where in (HIDE, set(range(N)) - (set(front) | {T})):
        probes.append(
            "".join(AZ[(AZ.index(c) + 11) % 26] if i in where else c for i, c in enumerate(CT))
        )
    real, a, b = calculate(probes)
    assert all(real[tag] == a[tag] for tag in ("front", "back", "reduced", "test"))
    assert real["front"] == b["front"]
    return True


def normalized(j):
    return (AZ.index(CT[j - 1]) + 13 * j) % 26


def joint(data, result):
    # 15、35の出力が同じなら二つの送りが等しい。すると30と64も同字になる。
    assert CT[14] == CT[34] and CT[29] == CT[63]
    assert normalized(15) == normalized(35) and normalized(30) == normalized(64)
    assert normalized(16) == normalized(65) and normalized(36) == normalized(31)
    assert P[29] != P[63]
    assert P[27] == AZ[17] and T + 1 == 39
    modes = [m for m, v in data["settings"].items() if v["all"] == P[27]]
    assert len(modes) == 6 and set(modes) == set(result["R_modes"])
    for mode in modes:
        tbl, ab = cells(mode)

        def slot(i, tbl=tbl, ab=ab):
            j = i - 1
            return tbl[j], ab[j].index(CT[j])

        assert slot(28) == slot(39) and slot(15) == slot(35)
        outcome = result["R_modes"][mode]
        assert not outcome["shift"]["compatible"]
        if outcome["table"]["compatible"]:
            joint_key = data["joint"][mode + "-table"]
            assert joint_key["panel"]["mode"] == mode
            assert joint_key["panel"]["pt"] == joint_key["neighbor"]["pt"]
            assert joint_key["neighbor"]["mode"] == "R.norm.table"
            check(joint_key["panel"], CT, P)
            check_neighbor(joint_key["neighbor"], CT, P)
        else:
            assert any(
                slot(i) == slot(j) and normalized(i) % 2 != normalized(j) % 2
                for i, j in combinations(range(1, N + 1), 2)
            )
    return modes


def main():
    with gzip.open(HERE / "trials.json.gz", "rt") as stream:
        data = json.load(stream)
    result = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    assert len(data["settings"]) == 1716
    checked = enumerate_actual(data, result)
    assert masked()
    modes = joint(data, result)
    for m, key in data["witnesses"].items():
        check(key, CT, P)
        assert key["pt"][T] in data["settings"][m]["all"]
    n = 0
    for train in data["training"].values():
        for tag, key in train.items():
            check(key, CT, MASKS[tag])
            n += 1
    codes = {r["id"]: r["code"] for r in data["trials"] if r["kind"] == "original"}
    assert codes["actual"] == CT
    for name, s in data["seeds"].items():
        check(s["key"], codes[name], P)
    assert len(data["trials"]) == 471
    for trial in data["trials"]:
        src = codes[trial["id"]]
        c = trial["code"]
        assert sorted(src) == sorted(c)
        if trial["kind"] == "matched":
            assert all(c[i] == src[i] for i in HIDE | {T})
            assert all((ord(a) - ord(b)) % 2 == 0 for a, b in zip(src, c, strict=True))
        for m, w in trial["fixed"].items():
            assert independent(m, front, c)[0] == w
        assert all(isclose(x, 1 / 26, abs_tol=1e-13) for x in trial["scores"]["front"]["dist"].values())
    res = {
        "setting_tests": checked,
        "inputs": len(data["trials"]),
        "masked": True,
        "same_15_35": modes,
        "full_97": len(data["witnesses"]),
        "partial_97": n,
        "plants": len(data["seeds"]),
        "dual": len(data["joint"]),
    }
    print(res)
    (HERE / "verification.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
