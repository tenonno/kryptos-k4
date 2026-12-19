"""H182　反復対と表の同一性から必須の位置対を再構成し、全保存鍵と突き合わせる。"""

import json
from collections import Counter
from itertools import combinations
from pathlib import Path

from experiments.position45_passages.verify import verify as encrypt_both
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
N = len(CT)
ALL = set(combinations([i for i in range(N) if i not in PUBLIC], 2))
FOUR = (44, 45, 92, 93)


def groups(pairs, size):
    """辺で結ばれる点を集め、各連結成分の最小の点を返す。"""
    links = [set() for _ in range(size)]
    for i, j in pairs:
        links[i].add(j)
        links[j].add(i)
    result = [None] * size
    for i in range(size):
        if result[i] is not None:
            continue
        todo = [i]
        while todo:
            j = todo.pop()
            if result[j] is None:
                result[j] = i
                todo.extend(links[j])
    return result


def implied(ct, mode):
    """公開語・二字組から出発。鍵を生成せず必ず同じになる位置だけを結ぶ。"""
    edges = {(a, b) for a, b in combinations(PUBLIC, 2) if PUBLIC[a] == PUBLIC[b]}
    for a, b in combinations(range(0, N - 1, 2), 2):
        if ct[a : a + 2] == ct[b : b + 2]:
            edges.update([(a, b), (a + 1, b + 1)])
    while True:
        ids = groups(edges, N)
        credited = {ids[i]: x for i, x in PUBLIC.items()}
        assert all(credited[ids[i]] == x for i, x in PUBLIC.items())
        if mode == "latin":
            # 同じ平文字と同じ刻字は同じ行を要求する。
            phases = [
                (a % 16, b % 16)
                for a, b in combinations(range(N), 2)
                if ids[a] == ids[b] and ct[a] == ct[b]
            ]
            rows = groups(phases, 16)
            edges.update(
                (a, b)
                for a, b in combinations(range(N), 2)
                if rows[a % 16] == rows[b % 16] and ct[a] == ct[b]
            )
        else:
            # 送りごとに同じ逆引き番号が指す位置をまとめる。列内の必須対だけを残す。
            shifts = (1, 3, 23, 25) if mode == "small" else range(1, 26, 2)
            for col in range(9):
                positions = list(range(col, N, 9))
                pairs = list(combinations(positions, 2))
                possibilities = []
                for step in shifts:
                    val = {i: (AZ.index(ct[i]) - k * step) % 26 for k, i in enumerate(positions)}
                    if any(ids[i] == ids[j] and val[i] != val[j] for i, j in pairs):
                        continue
                    if any(
                        ids[i] in credited
                        and ids[j] in credited
                        and credited[ids[i]] != credited[ids[j]]
                        and val[i] == val[j]
                        for i, j in pairs
                    ):
                        continue
                    possibilities.append({(i, j) for i, j in pairs if val[i] == val[j]})
                assert possibilities
                edges.update(set.intersection(*possibilities))
        if groups(edges, N) == ids:
            return {(i, j) for i, j in ALL if ids[i] == ids[j]}


def read_pairs(row, field):
    cells = {(a - 1, b - 1) for a, b in row[field]}
    assert cells <= ALL and len(cells) == len(row[field])
    return cells


def check_modes(case, witnesses, total):
    ct = case["cipher"]
    assert len(ct) == N and set(case["details"]) == set(witnesses)
    forced = {m: implied(ct, m) for m in witnesses}
    compared = set().union(*forced.values())
    for mode, saved in witnesses.items():
        row = case["details"][mode]
        assert len(saved) == row["witnesses"] and len(saved) > 0
        assert not row["pending"] and not row["unresolved"]
        for example in saved:
            encrypt_both(ct, mode, example)
            if mode == "latin":
                assert set(example["odd"]) <= set(AZ)
            else:
                assert len(example["tables"]) == 9 and set(example["zero_group"]) <= set(AZ)
        texts = [x["plaintext"] for x in saved]
        if case["answer"] and (mode == case["origin"] or case["origin"] == "small" and mode == "nine"):
            assert any(pt[44:46] == pt[92:94] == case["answer"] for pt in texts)
        # 位置ごとに全例での文字列を作る。列が違えば、少なくとも1例で不一致。
        vectors = list(zip(*texts, strict=True))
        same = {(a, b) for a, b in ALL if vectors[a] == vectors[b]}
        assert same == read_pairs(row, "always") == forced[mode], (
            case["origin"],
            mode,
            same ^ forced[mode],
        )
        can = {(a, b) for a, b in compared - same if any(pt[a] == pt[b] for pt in texts)}
        assert can == read_pairs(row, "optional")
        never = compared - same - can
        assert never == read_pairs(row, "impossible")
        if never:
            # 同列の異なる逆引き番号は一対一の基本表で同じ平文字に戻らない。
            assert ct == CT and mode == "small" and never == {(1, 19)}
            assert ct[1] == ct[19] and (19 - 1) // 9 == 2
            assert [d for d in range(1, 26, 2) if 2 * d % 26 == 0] == [13]
        if ct == CT and mode == "nine":
            assert any(pt[1] == pt[19] for pt in texts)
            assert all((e["steps"][1] % 26 == 13) == (pt[1] == pt[19]) for e, pt in zip(saved, texts))
        total.update(
            {
                "conditions": 1,
                "saved": len(saved),
                "always": len(same),
                "different": len(ALL - same),
                "optional": len(can),
                "impossible": len(never),
            }
        )
        if ct == CT:
            print(mode, len(same), len(ALL - same), len(can), len(never), len(saved))


def main():
    results, library = [
        json.loads((HERE / (f + ".json")).read_text("utf8")) for f in ("results", "examples")
    ]
    earlier = json.loads((HERE.parent / "position45_joint/results.json").read_text("utf8"))
    checks = [c for c in earlier["controls"] if c["origin"] != "actual_shuffle"]
    assert len(results) == len(library) == 13 and len(ALL) == 2628
    actual = results[0]
    assert actual["origin"] == "actual" and actual["cipher"] == CT and actual["answer"] is None
    assert set(actual["details"]) == {"small", "nine", "latin"}
    for idx, (case, check) in enumerate(zip(results[1:], checks, strict=True), 1):
        ct = case["cipher"]
        assert ct == check["source"] and case["answer"] == check["target"]
        assert case["origin"] == check["origin"]
        assert all(not r["pending"] for r in check["results"].values())
        assert set(case["details"]) == {m for m, r in check["results"].items() if r["count"]}
        if case["origin"] == "control":
            base = results[idx - 1]
            assert base["answer"] and case["answer"] is None
            assert sorted(ct) == sorted(base["cipher"])
            assert all(ct[i] == base["cipher"][i] for i in [*PUBLIC, *FOUR])
        else:
            assert case["answer"] and case["origin"] in case["details"]
    total = Counter()
    for case, witnesses in zip(results, library, strict=True):
        check_modes(case, witnesses, total)
    # 報告の例は保存時の順で、各方式の先頭を1とする。
    for mode, index, letters in [
        ("small", 1, "IQDDZD"),
        ("small", 5, "OHDDDD"),
        ("nine", 1, "OZUUJU"),
        ("nine", 5, "BBAAAA"),
        ("latin", 1, "PPQJJJ"),
        ("latin", 7, "ZZCCCC"),
    ]:
        pt = library[0][mode][index - 1]["plaintext"]
        assert "".join(pt[i - 1] for i in (2, 20, 13, 46, 78, 94)) == letters
    print("検算済み", dict(total))


if __name__ == "__main__":
    main()
