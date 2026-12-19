"""H192　中間文字から鍵を組み直した全設定の検算。保存例には正方向だけを使う。"""

import json
import subprocess
import tempfile
from collections import Counter
from itertools import product
from math import prod
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KRY
from k4.data import STD_ALPHABET as ABC

HERE = Path(__file__).resolve().parent
RESULT = json.loads((HERE / "results.json").read_text("utf8"))
SAVED = json.loads((HERE / "examples.json").read_text("utf8"))
LEFT = {i: x for i, x in PUBLIC.items() if i < max(CRIBS)}
RIGHT = {i: x for i, x in PUBLIC.items() if i >= max(CRIBS)}
QUERY = (36, 40, 42, 44, 46, 78)
MODES = RESULT["modes"]
assert MODES == [
    f"{a}({m})->{b}({n})"
    for a, b in [("STD", "KRY"), ("KRY", "STD")]
    for m, n in product(("Vig", "Beau"), repeat=2)
]


def config(idx):
    a, b = (ABC, KRY) if idx < 4 else (KRY, ABC)
    return (a, b), (-1 if idx & 2 else 1, -1 if idx & 1 else 1)


def verify_record(ct, record, pins, parity=True):
    idx = MODES.index(record["layers"])
    alpha, signs = config(idx)
    assert record["direction"] == "forward" and record["first_positions"] == [1, 1]
    assert list(alpha) == record["alphabets"]
    pt = record["plaintext"]
    assert len(pt) == len(CT) and all(pt[i] == x for i, x in pins.items())
    if parity:
        groups = [{x for j, x in enumerate(pt) if (j + 1 + ABC.index(ct[j])) % 2 == b} for b in (0, 1)]
        assert not groups[0] & groups[1] and max(map(len, groups)) <= 13
    encrypted = pt
    for a, k, sign in zip(alpha, record["shifts"], signs, strict=True):
        assert set(k) <= set(range(26))
        tables = [dict(zip(a, (a[(t + sign * i) % 26] for i in range(26)))) for t in k]
        encrypted = "".join(tables[j % len(k)][x] for j, x in enumerate(encrypted))
    assert encrypted == ct
    p, q = map(len, record["shifts"])
    return f"{p}_{q}_{idx}"


def direct_focus(actual):
    # 2・26の設定では短い鍵の全676通りを試し、残る長い鍵を直接決める。
    # 9・16と10・13は最初の鍵文字だけ26通り試し、それ以外を順番に求める。
    written = actual["primary"]["focus"]
    tests = 0
    for name, rec in written.items():
        p, q, k = map(int, name.split("_"))
        if min(p, q) == 2 and k != 7:
            continue
        (a, b), (s, t) = config(k)
        total = 0
        supports = {j: set() for j in QUERY}
        for guess in product(range(26), repeat=2 if min(p, q) == 2 else 1):
            u, v = [None] * p, [None] * q
            if q == 2:
                v[:] = guess
            else:
                u[: len(guess)] = guess
            conflict = False
            while True:
                prev = u.count(None) + v.count(None)
                for i, x in PUBLIC.items():
                    r, l = i % p, i % q
                    if u[r] is not None:
                        mid = a[(s * a.index(x) + u[r]) % 26]
                        want = (b.index(CT[i]) - t * b.index(mid)) % 26
                        if v[l] is not None and v[l] != want:
                            conflict = True
                            break
                        v[l] = want
                    elif v[l] is not None:
                        mid = b[t * (b.index(CT[i]) - v[l]) % 26]
                        u[r] = (a.index(mid) - s * a.index(x)) % 26
                if conflict or u.count(None) + v.count(None) == prev:
                    break
            if conflict:
                continue
            assert all(u[i % p] is not None and v[i % q] is not None for i in PUBLIC)
            ways = 26 ** (u.count(None) + v.count(None))
            total += ways

            def letter(j, u=u, v=v, p=p, q=q, a=a, b=b, s=s, t=t):
                i = j - 1
                if u[i % p] is None or v[i % q] is None:
                    return None
                mid = b[t * (b.index(CT[i]) - v[i % q]) % 26]
                return a[s * (a.index(mid) - u[i % p]) % 26]

            for j in QUERY:
                supports[j].update(letter(j) or ABC)
            if (p, q, k) == (2, 26, 7):
                assert letter(2) == "N"
            elif (p, q, k) == (26, 2, 7):
                assert letter(44) == "I"
            elif (p, q, k) == (10, 13, 0):
                assert letter(36) == "K"
            seen = [set() for _ in range(2)]
            for j in range(1, 98):
                x = letter(j)
                if x:
                    seen[(j + ABC.index(CT[j - 1])) % 2].add(x)
            assert seen[0] & seen[1] or max(map(len, seen)) > 13
        assert total == rec["before"]
        if total:
            tests += 1
            assert rec["after"] == 0 and rec["complete"]
            assert {str(j): "".join(sorted(v)) for j, v in supports.items()} == rec["domains"]
    print("注目設定の直接検算", tests, flush=True)


def recover(ct, p, q, idx, encoded):
    (a, b), (s, t) = config(idx)
    first = [ABC.index(c) for c in encoded[:p]]
    last = [ABC.index(c) for c in encoded[p:]]
    mid = "".join(b[(b.index(c) - last[i % q]) * t % 26] for i, c in enumerate(ct))
    plain = "".join(a[(a.index(c) - first[i % p]) * s % 26] for i, c in enumerate(mid))
    record = {
        "plaintext": plain,
        "shifts": [first, last],
        "alphabets": [a, b],
        "layers": MODES[idx],
        "direction": "forward",
        "first_positions": [1, 1],
    }
    assert verify_record(ct, record, PUBLIC) == f"{p}_{q}_{idx}"
    return record


def confirm(solver, name, case, holdout):
    bound = 19 if holdout else 38
    pins = RIGHT if holdout else PUBLIC
    query = [i + 1 for i in LEFT] if holdout else QUERY
    ct = case["cipher"]
    save = name == "actual" and not holdout
    inputs = [
        ABC,
        KRY,
        ct,
        "".join(pins.get(i, "-") for i in range(len(ct))),
        bound,
        int(save),
        *(j - 1 for j in query),
    ]
    output = subprocess.run(
        [str(solver)], input=" ".join(map(str, inputs)), capture_output=True, text=True, check=True
    )
    totals = {i: Counter() for i in range(4, 20 if holdout else 53)}
    allowed = {}
    shortest = []
    for line in output.stdout.splitlines():
        setting, widths, count, *proof = line.split()
        p, q, idx = map(int, setting.split("_"))
        old = prod(int(x) for x in widths.split(","))
        new = int(count)
        sums = totals[p + q]
        sums.update({"public": 1, "before": old, "after": new, "found": int(new > 0)})
        if new:
            masks = proof[: len(query)]
            pos = {
                str(j): "".join(x for z, x in enumerate(ABC) if int(m) & (1 << z))
                for j, m in zip(query, masks, strict=True)
            }
            allowed[setting] = (old, new, pos)
            if len(proof) > len(query):
                assert save and p + q == 36
                shortest.extend(recover(ct, p, q, idx, code) for code in proof[len(query) :])
    if save:
        assert len(shortest) == 20 and len({str(x["shifts"]) for x in shortest}) == 20
        columns = {
            i + 1: "".join(sorted(set(ch)))
            for i, ch in enumerate(zip(*(e["plaintext"] for e in shortest)))
        }
        fixed = {i: x for i, x in columns.items() if i - 1 not in PUBLIC and len(x) == 1}
        out = {"all_positions": columns, "fixed_unknown": fixed, "examples": shortest}
        (HERE / "shortest.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf8")
        print("最短20例の合計", len({e["plaintext"] for e in shortest}), "異なる平文", fixed, flush=True)
    checked = 0
    for label in ["holdout"] if holdout else ["primary", "extension", "outside"]:
        obs = case[label]
        summary = Counter()
        for key, log in obs["by_sum"].items():
            n = int(key)
            counts = totals.pop(n)
            for c in ("public", "before", "after", "found"):
                assert counts[c] == log.get(c, 0), (name, label, key, c, counts[c], log.get(c, 0))
            assert log["settings"] == 8 * sum(2 <= n - i <= 26 for i in range(2, 27))
            assert not log.get("pending")
            if label != "outside":
                assert counts["before"] == log.get("complete_before", 0) and counts["public"] == log.get(
                    "complete", 0
                )
            summary.update(log)
        assert summary == Counter(obs["total"])
        for item in obs.get("survivors_or_pending", []):
            key = item["setting"]
            assert item["complete"]
            assert allowed.pop(key) == (item["before"], item["after"], item["domains"])
            examples = SAVED[name][label][key]
            for j in query:
                assert (
                    "".join(sorted({k["plaintext"][j - 1] for k in examples})) == item["domains"][str(j)]
                )
        if holdout:
            rows = obs["survivors_or_pending"]
            length = lambda row: sum(map(int, row["setting"].split("_")[:2]))
            least = min(map(length, rows), default=None)
            assert least == obs["shortest_or_pending"]
            forecast = {}
            for j in query:
                chars = set("".join(r["domains"][str(j)] for r in rows if length(r) == least))
                if len(chars) == 1:
                    forecast[str(j)] = chars.pop()
            assert forecast == obs["held_predictions"]
            assert sum(LEFT[int(j) - 1] == x for j, x in forecast.items()) == obs["hits"]
        for ref, records in SAVED[name][label].items():
            for e in records:
                assert verify_record(ct, e, pins, not ref.endswith("_before")) == ref.removesuffix(
                    "_before"
                )
                checked += 1
    assert not totals and not allowed
    return checked


def main():
    actual = RESULT["samples"]["actual"]
    assert actual["cipher"] == CT
    assert sum(actual[k]["total"]["public"] for k in ("primary", "extension", "outside")) == 2190
    direct_focus(actual)
    checked = 0
    with tempfile.TemporaryDirectory(prefix="k4_h192_check_") as tmp:
        exe = Path(tmp) / "independent.exe"
        subprocess.run(
            ["rustc", "-C", "codegen-units=1", "-O", str(HERE / "independent.rs"), "-o", str(exe)],
            check=True,
        )
        for name, case in RESULT["samples"].items():
            if name.startswith("shuffle_"):
                original = RESULT["samples"][name[8:]]["cipher"]
                assert sorted(original) == sorted(case["cipher"])
                assert all(original[i] == case["cipher"][i] for i in PUBLIC)
            if case["plant"]:
                setting = verify_record(case["cipher"], case["plant"], PUBLIC)
                assert any(r["setting"] == setting for r in case["primary"]["survivors_or_pending"])
                checked += 1
            checked += confirm(exe, name, case, False)
            checked += confirm(exe, name, case, True)
            print(name, "全設定の再検査と再暗号化済み", checked, flush=True)


if __name__ == "__main__":
    main()
