"""出典の本文、表の性質、保存した全例の二経路の再暗号化を確認。"""

import json
from itertools import product
from pathlib import Path

from experiments.position36_parity.verify import compatible, parameters
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "running_key_followup/clue_blind"


def inputs(lengths):
    out = set()
    for ident, size in lengths.items():
        raw = (SOURCE / f"corpus_cache/pg{ident}.txt").read_text(encoding="utf8")
        first = raw.index("***", raw.index("*** START OF") + 3) + 3
        stop = raw.rindex("*** END OF")
        body = "".join(x.upper() for x in raw[first:stop] if x.isascii() and x.isalpha())
        assert len(body) == size
        i = body.find("NST", 4)
        while i != -1 and i + 7 <= size:
            for edge in range(4):
                if i >= edge + 4 and i + edge + 7 <= size:
                    out.add((ident, i, body[i - edge - 4 : i + 7 + edge]))
            i = body.find("NST", i + 1)
    return out


def verify(code, mode, example):
    pt = example["plaintext"]
    assert check_cribs(pt) == (24, 24) and len(pt) == len(code)
    assert example["direction"] == "forward"
    if mode == "latin":
        rows = example["rows"]
        assert len(rows) == 26 and example["alphabet"] == AZ and example["first"] == 1
        assert all(sorted(row) == list(AZ) for row in rows)
        assert all(len(set(col)) == 26 for col in zip(*rows))
        phase = example["key"]
        assert len(phase) == 16 and all(1 <= j <= 26 for j in phase)
        table = [dict(zip(AZ, rows[k - 1])) for k in phase]
        result = "".join(table[i % 16][x] for i, x in enumerate(pt))
        odd = set(example["odd"])
        other = example["words"]
    else:
        odd = set(example["zero_group"])
        assert example["columns"] == example["output"] == AZ
        assert example["first_column"] == example["digraph_start"] == 1
        assert example["first_row_shift"] == 0 and len(example["steps"]) == 9
        result = [""] * len(pt)
        for j, (d, t) in enumerate(zip(example["steps"], example["tables"], strict=True)):
            assert sorted(t) == list(AZ) and d % 2
            assert mode == "nine" or d % 26 in (1, 3, 23, 25)
            assert all((AZ.index(y) + j) % 2 == int(x not in odd) for x, y in zip(AZ, t))
            row = t
            for i in range(j, len(pt), 9):
                result[i] = row[AZ.index(pt[i])]
                row = "".join(AZ[(AZ.index(x) + d) % 26] for x in row)
        result = "".join(result)
        other = example["encrypt_in_lexical_order"]
    assert result == code and len(odd) == 13
    assert all(((i + AZ.index(y)) % 2 == 1) == (x in odd) for i, (x, y) in enumerate(zip(pt, code), 1))
    substitution = {}
    for n in (1, 2):
        output = other[str(n)]
        words = ["".join(s) for s in product(AZ, repeat=n)]
        mapped = [output[i : i + n] for i in range(0, len(output), n)]
        assert sorted(mapped) == words
        substitution.update(zip(words, mapped))
    assert "".join(substitution[pt[i : i + 2]] for i in range(0, len(pt), 2)) == code


def main():
    records = json.loads((HERE / "results.json").read_text("utf8"))
    keys = json.loads((HERE / "examples.json").read_text("utf8"))
    windows = inputs(records["lengths"])
    assert sum(len(w) == 11 for _, _, w in windows) == records["count"]
    words = {s for _, _, s in windows}
    basic = [s for s in words if len(s) == 11]
    assert len(basic) == records["unique"]
    n = 0
    for i, case in enumerate(records["trials"]):
        ct = case["ct"]
        if case["origin"] in ("actual_shuffle", "control"):
            base = CT if case["origin"] == "actual_shuffle" else records["trials"][i - 1]["ct"]
            assert sorted(ct) == sorted(base)
            assert all(
                x == y for j, (x, y) in enumerate(zip(ct, base), 1) if j not in [38, 39, 40, 41, 47, 48]
            )
        if case["answer"]:
            assert case["answer"] in case[case["origin"]]["11"]["words"]
        expected = set()
        for mode in ("small", "nine", "latin"):
            for length, row in case[mode].items():
                assert not row["pending"]
                e = (int(length) - 11) // 2
                assert row["pairs"] == sorted({w[7 + e : 9 + e] for w in row["words"]})
                expected.update((mode, w) for w in row["words"])
        for entry in keys.get(str(i), []):
            mode, word = entry["mode"], entry["word"]
            expected.remove((mode, word))
            e = (len(word) - 11) // 2
            assert word in words and entry["example"]["plaintext"][37 - e : 48 + e] == word
            verify(ct, mode, entry["example"])
            n += 1
        assert not expected
    assert records["trials"][0]["ct"] == CT
    # 9列の上限は LANST と偶奇。周期16では必要な行の同一性も追う。
    for size in (11, 13, 15, 17):
        e = (size - 11) // 2
        nine, latin = set(), set()
        for word in words:
            if len(word) != size:
                continue
            pins = PUBLIC | dict(enumerate(word, 37 - e)) | dict(enumerate(word[7 + e : 9 + e], 92))
            classes = [{x for j, x in pins.items() if (j + AZ.index(CT[j])) % 2 == b} for b in (0, 1)]
            if classes[0] & classes[1] or max(map(len, classes)) > 13:
                continue
            if word[2 + e : 7 + e] == "LANST":
                nine.add(word)
            if compatible(parameters("p16+first"), pins):
                latin.add(word)
        assert not nine
        assert sorted(latin) == records["trials"][0]["latin"][str(size)]["words"]
    print("照合済み", n, "例、実物4種類の長さで上限と一致")


if __name__ == "__main__":
    main()
