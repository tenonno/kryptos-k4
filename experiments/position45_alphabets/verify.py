"""独立な番号差で鍵を組み直し、元の刻字表で全97字の再暗号化を行う。"""

import json
import tempfile
from math import factorial
from pathlib import Path

from experiments.position45_tableau import verify as base
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ
from k4.k123 import (
    K1_KEY,
    K2_KEY,
    build_k123_payload,
    decrypt_k1,
    decrypt_k2,
    decrypt_k3_steps,
)

np = base.np
HERE = Path(__file__).resolve().parent
FRONT, HELD = [dict(enumerate(word, start)) for start, word in sorted(CRIBS.items())]
N, M = len(CT), len(AZ)
SITES = (13, 36, 42, 44, 45, 46, 78, 93, 94)


def tables():
    expected = {"STD": ("reference", AZ), "KRYPTOS": ("reference", KP)}
    words = [("k1", K1_KEY), ("k2", K2_KEY)]
    payload = build_k123_payload()
    for part in ("k1", "k2", "k3"):
        txt = "".join(x if x in AZ else " " for x in payload[part]["readable_plaintext"])
        tokens = [w for w in txt.split() if len(w) >= 6]
        for step in (1, -1):
            selected = set()
            for word in tokens[::step]:
                if word not in selected:
                    selected.add(word)
                    words.append((part, word))
                    if len(selected) == 3:
                        break
    for part, word in words:
        alphabet = "".join(sorted(AZ, key=(word + AZ).index))
        if alphabet not in {x for _, x in expected.values()}:
            expected[word] = (part, alphabet)
    return {w: {"source": k, "output": alpha} for w, (k, alpha) in expected.items()}


def encrypt(record, ct, out):
    alpha, key = record["input"], record["key"]
    assert record["output"] == out and record["first_phase"] == 1
    assert record["operation"] == "add" and record["direction"] == "forward"
    assert key[0] == 0 and sorted(alpha) == list(AZ) and all(0 <= k < M for k in key)
    plain = record["plaintext"]
    assert check_cribs(plain) == (len(PUBLIC),) * 2
    for j, k in enumerate(key):
        trans = str.maketrans(alpha, out[k:] + out[:k])
        assert plain[j :: len(key)].translate(trans) == ct[j :: len(key)]


def screen(numbers, p):
    if not base.feasible_front(numbers, FRONT, p):
        return None
    calls = {}
    for i in HELD:
        # 前半に出ていない文字の間には区別がなく、1字でも成立すれば一意でない。
        if base.feasible_front(numbers, FRONT | {i: base.FREE[0]}, p):
            continue
        letters = [x for x in set(FRONT.values()) if base.feasible_front(numbers, FRONT | {i: x}, p)]
        assert letters
        if len(letters) == 1:
            calls[str(i + 1)] = letters[0]
    return {"calls": calls, "hits": sum(HELD[int(i) - 1] == c for i, c in calls.items())}


def direct(ct, out, p, row):
    """手計算用の差の式を、1始まりの位置どうしで確認する。"""

    def d(i, j):
        return (out.index(ct[i - 1]) - out.index(ct[j - 1])) % M

    def check(site, source, diff, needed):
        symbol = PUBLIC[source - 1]
        allowed = row["domains"][str(site)]
        assert (symbol in allowed) == (allowed == symbol) == (diff == needed % M)

    if p == 13:
        check(36, 27, d(36, 23), d(71, 32) - d(67, 28) - d(66, 27))
        check(42, 26, d(42, 29), d(73, 34) - d(70, 31) - d(65, 26))
        assert row["equality"]["first"] == 0
    if p == 16:
        check(13, 73, d(13, 29), d(73, 25))
        for i in (45, 93):
            check(i, 22, d(i, 29), d(73, 25) - d(70, 22))
            check(i, 66, d(i, 29), d(66, 34))
        assert row["equality"]["all"] == row["keys"]


def check_one(ct, output, row, keys, labels, save, tmp, exe, weights, target):
    codes = [output.index(x) for x in ct]
    shifts = keys[:, np.arange(N) % keys.shape[1]]
    rank = (np.array(codes, dtype=np.int16) - shifts) % M
    tagged = np.take_along_axis(labels, rank, axis=1)
    domain = {}
    for i in range(N):
        counts = np.bincount(tagged[:, i], minlength=M + 1)
        if i in PUBLIC:
            assert counts[AZ.index(PUBLIC[i])] == len(keys)
            continue
        domain[str(i + 1)] = "".join(
            c for j, c in enumerate(AZ) if counts[j] or counts[M] and c in base.FREE
        )
    assert row["keys"] == len(keys) and row["completions"] == len(keys) * factorial(len(base.FREE))
    assert row["domains"] == (domain if save else {str(i): domain[str(i)] for i in SITES})
    assert row["forced"] == {i: x for i, x in domain.items() if len(x) == 1}
    first = rank[:, 44] == rank[:, 92]
    second = rank[:, 45] == rank[:, 93]
    triple = second & (rank[:, 45] == rank[:, 77])
    seq = np.array(base.SITES) - 1
    pairs = base.pair_sets(tagged[:, seq], rank[:, seq])["both"]
    assert row["equality"] == {
        "first": first.sum(),
        "second": second.sum(),
        "second_three": triple.sum(),
        "both": (first & second).sum(),
        "all": (first & triple).sum(),
        "pairs": pairs if save else len(pairs),
    }
    decision = row["english"]
    hit = decision["hit"]
    assert 0 <= decision["paths"] <= decision["passed"] <= decision["tested"] <= len(keys)
    assert decision["decided"] == (bool(hit) or decision["tested"] == len(keys))
    if save:
        direct(ct, output, keys.shape[1], row)
        encrypt(row["example"], ct, output)
        assert np.any(np.all(keys == row["example"]["key"], axis=1))
    if hit:
        ex = hit["sample"]
        assert decision["tested"] == hit["index"] + 1
        assert np.any(np.all(keys == ex["key"], axis=1))
        encrypt(ex, ct, output)
        assert base.plain_score(ex["plaintext"], weights) == hit["value"] >= target
    elif decision["decided"]:
        # 同じ上界判定器を、並び順を含めて独立に組み直した鍵で再実行。
        slots = labels.copy()
        slots[slots == M] = np.tile(np.arange(M, M + len(base.FREE)), len(keys))
        np.hstack((slots, shifts)).astype(np.uint8).tofile(tmp / "keys.bin")
        (result,) = base.query(tmp, exe, [codes], target, limit=35)
        assert result == [decision[k] for k in ("tested", "passed", "max_bound", "nodes", "paths")] + [0]


def aggregates(data, save):
    all_rows = [(w, p, row) for w, g in data["results"].items() for p, row in g["fits"].items()]
    assert set(data["summary"]) == {p for _, p, _ in all_rows} | ({"all"} if all_rows else set())
    for group, g in data["summary"].items():
        rows = [(w, r) for w, p, r in all_rows if group in ("all", p)]
        assert len(rows) == g["cases"] and len({w for w, _ in rows}) == g["tables"]
        assert g["keys"] == sum(r["keys"] for _, r in rows)
        assert g["completions"] == g["keys"] * factorial(len(base.FREE))
        assert g["english_keys"] == sum(r["english"]["tested"] for _, r in rows)
        assert g["hit_cases"] == sum(bool(r["english"]["hit"]) for _, r in rows)
        assert g["untested"] == sum(not r["english"]["decided"] for _, r in rows)
        if not save:
            continue
        for i in g["union"]:
            for k, op in (("union", any), ("intersection", all)):
                assert g[k][i] == "".join(x for x in AZ if op(x in r["domains"][i] for _, r in rows))
        assert g["forced"] == {i: v for i, v in g["union"].items() if len(v) == 1}
        sets = [set(r["equality"]["pairs"]) for _, r in rows]
        for k, op in (("union_pairs", any), ("intersection_pairs", all)):
            assert g[k] == [x + y for x in AZ for y in AZ if op(x + y in h for h in sets)]
        for k in g["equality"]:
            assert g["equality"][k] == sum(r["equality"][k] for _, r in rows)


def main(tmp):
    data = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    weights = base.language()
    exe = base.prepare(tmp, weights)
    whole = decrypt_k1() + decrypt_k2() + decrypt_k3_steps()["plaintext"]
    windows = [
        "".join(PUBLIC.get(i, x) for i, x in enumerate(whole[j : j + N]))
        for j in range(len(whole) - N + 1)
    ]
    scores = [base.plain_score(text, weights) for text in windows]
    assert min(scores) == data["target"] == 36_111_500
    assert scores.index(min(scores)) + 1 == data["boundary_start"]
    assert data["tables"] == tables()
    samples = data["samples"]
    assert samples["real"]["cipher"] == CT and len(samples) == 8
    for name in ("real", "positive8", "positive13", "positive16"):
        original, shuffle = samples[name], samples["shuffle_" + name]
        ct, other = original["cipher"], shuffle["cipher"]
        assert all(ct[i] == other[i] for i in PUBLIC) and sorted(ct) == sorted(other)
        if name != "real":
            planted = original["planted"]
            assert planted["plaintext"] == windows[data["boundary_start"] - 1]
            encrypt(planted, ct, data["tables"][original["table"]]["output"])
            seeded = original["results"][original["table"]]["fits"][str(len(planted["key"]))]
            assert seeded["english"]["hit"] or not seeded["english"]["decided"]
        for record in (original, shuffle):
            assert set(record["results"]) == set(data["tables"])
        for w, table in data["tables"].items():
            out = table["output"]
            values = [out.index(x) for x in ct]
            a, b = [r["results"][w] for r in (original, shuffle)]
            assert a["front"] == b["front"] and a["failures"] == b["failures"]
            assert set(a["fits"]) == set(b["fits"])
            assert set(a["fits"]).isdisjoint(a["failures"])
            assert set(a["fits"]) | set(a["failures"]) == set(map(str, range(1, 17)))
            for p in range(1, 17):
                assert screen(values, p) == a["front"].get(str(p))
                solutions = list(base.solve(values, p))
                assert bool(solutions) == (str(p) in a["fits"])
                if not solutions:
                    continue
                assert len(solutions) == len({k for k, _ in solutions})
                keys = np.array([k for k, _ in solutions], dtype=np.int16)
                labels = np.full((len(keys), M), M, dtype=np.int16)
                for j, (_, table_map) in enumerate(solutions):
                    for x, slot in table_map.items():
                        labels[j, slot] = AZ.index(x)
                check_one(
                    ct,
                    out,
                    a["fits"][str(p)],
                    keys,
                    labels,
                    name == "real",
                    tmp,
                    exe,
                    weights,
                    data["target"],
                )
                check_one(
                    other, out, b["fits"][str(p)], keys, labels, False, tmp, exe, weights, data["target"]
                )
        aggregates(original, name == "real")
        aggregates(shuffle, False)
        print(name, "とその並べ替えの鍵・候補・再暗号化・得点判定・集計が一致", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="k4_h176_verify_") as directory:
        main(Path(directory))
