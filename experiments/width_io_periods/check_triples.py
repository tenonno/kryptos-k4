"""H253　名称の同時置換を全列挙し、別実装で36・42・46字目の検査を照合。"""

import gzip
import json
from itertools import combinations, product
from pathlib import Path

from experiments.width_linked_digraph.verify import STARTS, STATS, infer, reencrypt
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
UNUSED = set(AZ) - set(PUBLIC.values())
POINTS = (36, 42, 46)
PROJECTIONS = list(combinations(range(3), 2))


def read(name):
    raw = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(raw) if name.endswith(".gz") else raw)


def orbit(n):
    first = {}
    result = {}
    for letters in product(AZ, repeat=n):
        code = tuple(x if x not in UNUSED else letters.index(x) for x in letters)
        word = "".join(letters)
        representative = first.setdefault(code, word)
        # 代表指定を実際の3文字にする26字全単射の存在を個別に確認。
        moves = {x: x for x in AZ if x not in UNUSED}
        for x, y in zip(representative, word, strict=True):
            assert moves.setdefault(x, y) == y
        moves.update(
            zip(sorted(set(AZ) - moves.keys()), sorted(set(AZ) - set(moves.values())), strict=True)
        )
        assert len(moves) == len(set(moves.values())) == 26
        assert word == representative.translate(str.maketrans(moves))
        result[word] = representative
    return result


def check_table(refs, triples, pairs, row):
    words = [s for s, v in triples.items() if refs[v]]
    assert len(words) == row["allowed"]
    singles = [{s[j] for s in words} for j in range(3)]
    assert ["".join(sorted(x)) for x in singles] == row["singles"]
    assert len(singles[0]) * len(singles[1]) * len(singles[2]) == row["cartesian"]
    jointly = {s for s in triples if all(x in singles[j] for j, x in enumerate(s))}
    for i, j in PROJECTIONS:
        key = f"{POINTS[i]}_{POINTS[j]}"
        valid_pairs = {s[i] + s[j] for s in words}
        assert len(valid_pairs) == row["pairs"][key]
        bad = {a + b for a in singles[i] for b in singles[j]} - valid_pairs
        assert {s for s, t in pairs.items() if t in row["forbidden_pairs"][key]} == bad
        jointly = {s for s in jointly if s[i] + s[j] not in bad}
    missing = jointly - set(words)
    assert len(missing) == row["three_only"]
    assert {s for s, t in triples.items() if t in row["forbidden_triples"]} == missing
    STATS["full_triples"] += len(triples)


def main():
    source = read("results.json")["cases"]
    results = read("triples.json")
    saved = read("proofs.json.gz")
    proofs = read("triple_keys.json.gz")
    tests = read("triple_tests.json.gz")
    assert tuple(results["target"]) == POINTS and set(results["other"]) == UNUSED
    assert source.keys() == saved.keys() == tests.keys() == proofs.keys() == results["cases"].keys()
    assert len(source) == 8 and source["actual"]["cipher"] == CT
    pairs = orbit(2)
    triples = orbit(3)
    assert len(set(triples.values())) == results["classes"]
    for name, case in source.items():
        c = case["cipher"]
        seen = set()
        for p, style in [(20, "second"), (24, "both")]:
            refs = tests[name][str(p)]
            assert set(refs) == set(triples.values())
            if any(refs.values()):
                assert p in case["tests"]["all"][style]["claims"]["--"]["allowed"]
            for word, idx in refs.items():
                known = PUBLIC | {j - 1: a for j, a in zip(POINTS, word, strict=True)}
                if idx == 0:
                    assert infer(c, p, "latin_q", style, known) is None
                    STATS["reject"] += 1
                else:
                    assert idx not in seen
                    seen.add(idx)
                    w = proofs[name][idx - 1]
                    assert "key" in w and w["odd"] is not None and STARTS[style] <= set(w["starts"])
                    reencrypt(saved[name], w, c, p, PUBLIC)
                    assert all(w["pt"][i] == a for i, a in known.items())
                    if name == "actual":
                        assert w["pt"][37:39] == "IO" and w["pt"][45] == w["pt"][77]
            key = saved[name]["secret"]
            if key and p == 24 and name == "both24":
                assert refs[triples["".join(key["pt"][j - 1] for j in POINTS)]]
            check_table(refs, triples, pairs, results["cases"][name][str(p)])
        assert seen == set(range(1, len(proofs[name]) + 1))
    print(dict(STATS))
    (HERE / "triple_verification.json").write_text(
        json.dumps(STATS, sort_keys=True, indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
