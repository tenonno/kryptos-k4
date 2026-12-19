"""除外は疎な消去、成立側は正方向からの暗号化と未登場文字の改名で検算する。"""

import gzip
import json
from collections import Counter
from itertools import product
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FRONT, HELD = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
FREE = [x for x in AZ if x not in PUBLIC.values()]
TARGETS = (36, 40, 41, 42, 43, 44, 45, 46, 78)
WORDS = {n: ["".join(x) for x in product(AZ, repeat=n)] for n in (1, 2)}


def extra(label):
    if label in ("equal", "unequal"):
        return {}, label == "equal"
    if label in ("LAN", "LANST"):
        return dict(enumerate(label, 39)), None
    if label == "INtwice":
        return {44: "I", 45: "N", 92: "I", 93: "N"}, None
    specified = dict(enumerate("LANSTIN", 39)) | {92: "I", 93: "N"}
    if label == "LANSTIN":
        return specified, None
    stem, x, relation = label.split("_")
    assert stem == "LANSTIN" and x in "OI" and relation in ("same", "different")
    return specified | {35: x}, relation == "same"


class Space:
    """変数を消去した後の式を標準形にする。最大の変数番号から順に消す。"""

    def __init__(self, modulus):
        self.m = modulus
        self.pivot = {}

    def reduce(self, data):
        terms = {k: v % self.m for k, v in data.items() if v % self.m}
        result = {}
        while terms:
            k = max(terms)
            v = terms.pop(k)
            if k in self.pivot:
                for j, x in self.pivot[k].items():
                    c = (terms.get(j, 0) - v * x) % self.m
                    if c:
                        terms[j] = c
                    else:
                        terms.pop(j, None)
            else:
                result[k] = v
        return result

    def add(self, lhs, rhs):
        terms = dict(lhs)
        for j, v in rhs.items():
            terms[j] = terms.get(j, 0) - v
        row = self.reduce(terms)
        if row:
            k = max(row)
            inv = pow(row.pop(k), -1, self.m)
            self.pivot[k] = {j: x * inv % self.m for j, x in row.items()}


def check_linear(ct, mode, fixed, eq):
    paired = mode in ("pair", "both")
    colored = mode in ("parity", "both")
    forms = [{44 + AZ.index(c): 1, i % 9: -1, 9 + i % 9: -(i // 9)} for i, c in enumerate(ct)]
    systems = [Space(2), Space(13)]
    for space in systems:
        for i, x in fixed.items():
            space.add(forms[i], {18 + AZ.index(x): 1})
        if paired:
            first = {}
            for i in range(0, len(ct) - 1, 2):
                j = first.setdefault(ct[i : i + 2], i)
                if j != i:
                    space.add(forms[i], forms[j])
                    space.add(forms[i + 1], forms[j + 1])
        if eq:
            space.add(forms[45], forms[77])

    def normal(v):
        return tuple(tuple(sorted(space.reduce(v).items())) for space in systems)

    xforms = [normal({18 + i: 1}) for i in range(26)]
    yforms = [normal({44 + i: 1}) for i in range(26)]
    if len(set(xforms)) != 26 or len(set(yforms)) != 26:
        return "alphabet_collision", None
    tags = [normal(z) for z in forms]
    if eq is False and tags[45] == tags[77]:
        return "forced_equal", None
    if colored:
        labels = {}
        for i, t in enumerate(tags):
            b = (i + 1 + ord(ct[i]) - ord("A")) & 1
            if labels.setdefault(t, b) != b:
                return "parity_clash", None
        if max(Counter(labels[t] for t in xforms if t in labels).values(), default=0) > 13:
            return "parity_size", None
    if paired:
        direct = {}
        for i in range(0, len(tags), 2):
            identity = tuple(tags[i : i + 2])
            if direct.setdefault(identity, ct[i : i + 2]) != ct[i : i + 2]:
                return "pair_collision", None
    letters = dict(zip(xforms, AZ))
    return None, {i + 1: letters[t] for i, t in enumerate(tags) if t in letters}


def reencrypt(ct, record, fixed, relation=None, rename=None):
    map_name = str.maketrans(rename, rename[::-1]) if rename else {}
    pt = record["plaintext"].translate(map_name)
    inp, out = record["plain_table"].translate(map_name), record["cipher_table"]
    init, step = record["initial"], record["step"]
    assert len(pt) == len(ct) == 97 and sorted(inp) == sorted(out) == list(AZ)
    assert len(init) == len(step) == 9 and all(0 <= x < 26 for x in init + step)
    assert all(pt[i] == x for i, x in fixed.items())
    if len(fixed) >= len(PUBLIC):
        assert check_cribs(pt) == (24, 24)
    if relation is not None:
        assert (pt[45] == pt[77]) == relation
    # 刻字側の文字列を毎回回転する。主計算の番号を引く復号式を使わない。
    for j, delta in enumerate(step):
        row = out[init[j] :] + out[: init[j]]
        for i in range(j, len(ct), 9):
            assert row[inp.index(pt[i])] == ct[i]
            row = row[delta:] + row[:delta]
    if record["mode"] in ("both", "parity"):
        odd = set(record["odd"].translate(map_name))
        assert len(odd) == 13 and odd <= set(AZ)
        for i, x in enumerate(pt, 1):
            assert (x in odd) == bool((i + AZ.index(ct[i - 1])) % 2)
    if record["mode"] in ("pair", "both"):
        pairs = {}
        for n, seq in WORDS.items():
            raw = record["words"][str(n)]
            blocks = [raw[j : j + n] for j in range(0, len(raw), n)]
            assert sorted(blocks) == seq
            pairs.update((x.translate(map_name), y) for x, y in zip(seq, blocks))
        assert "".join(pairs[pt[i : i + 2]] for i in range(0, len(pt), 2)) == ct


def check_case(ct, mode, record, bank, linked):
    for stage in ("front", "full"):
        fixed = FRONT if stage == "front" else PUBLIC
        row = record[stage]
        err, forced = check_linear(ct, mode, fixed, None)
        assert err is None and not row["pending"] and row["proof"]
        for ident in row["proof"]:
            assert 1 <= ident <= len(bank) and ident not in linked
            linked.add(ident)
            item = bank[ident - 1]
            assert item["mode"] == mode
            reencrypt(ct, item, fixed)
        if stage == "front":
            calls = {str(i): x for i, x in forced.items() if i - 1 in HELD}
            assert calls == row["forced"] and row["hits"] == sum(
                HELD[int(i) - 1] == x for i, x in calls.items()
            )
            for i in HELD:
                seen = {bank[ident - 1]["plaintext"][i] for ident in row["proof"]}
                assert len(seen) > 1 or seen == {calls[str(i + 1)]}
    assert row["public"] in row["proof"]
    assert set(row["tests"]) == set(map(str, TARGETS))
    for pos, answers in row["tests"].items():
        assert set(answers) == set(PUBLIC.values()) | {FREE[0]}
        allowed = []
        for x in AZ:
            canonical = FREE[0] if x in FREE else x
            response = answers[canonical]
            given = PUBLIC | {int(pos) - 1: x}
            if isinstance(response, int):
                assert response in row["proof"]
                reencrypt(
                    ct, bank[response - 1], given, rename=None if x == canonical else canonical + x
                )
                allowed.append(x)
            elif x == canonical:
                assert check_linear(ct, mode, given, None)[0] == response
        assert row["domains"][pos] == "".join(allowed)
    assert row["forced"] == {i: letters for i, letters in row["domains"].items() if len(letters) == 1}
    assert set(row["checks"]) == {
        "equal",
        "unequal",
        "LAN",
        "LANST",
        "INtwice",
        "LANSTIN",
        *(f"LANSTIN_{x}_{y}" for x in "OI" for y in ("same", "different")),
    }
    for label, response in row["checks"].items():
        pins, eq = extra(label)
        if isinstance(response, int):
            assert response in row["proof"]
            reencrypt(ct, bank[response - 1], PUBLIC | pins, eq)
        else:
            assert check_linear(ct, mode, PUBLIC | pins, eq)[0] == response


def main():
    d = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    examples = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    with gzip.open(HERE / "witnesses.json.gz", "rt", encoding="utf-8") as stream:
        data = json.load(stream)
    for k, expected in [
        ("direction", "forward"),
        ("first_column", 1),
        ("initial_row", 0),
        ("digraph_start", 1),
    ]:
        assert data[k] == examples[k] == d[k] == expected
    assert d["seed"] == 19043 and d["limit"] == 256 and d["samples"]["real"]["cipher"] == CT
    assert len(d["samples"]) == 6 and set(d["representatives"]) == set(PUBLIC.values()) | {FREE[0]}
    bank, linked = data["records"], set()
    assert all(1 <= w["trial"] <= d["limit"] for w in bank)
    for name, case in d["samples"].items():
        ct = case["cipher"]
        if name.startswith("shuffle_"):
            original = d["samples"][name[8:]]["cipher"]
            assert sorted(ct) == sorted(original) and all(ct[i] == original[i] for i in PUBLIC)
        if name.startswith("positive"):
            q = "LANSTIN_O_same" if name[-1] == "O" else "LANSTIN_I_different"
            pins, eq = extra(q)
            reencrypt(ct, case["planted"], PUBLIC | pins | {77: "N" if eq else "A"}, eq)
            assert case["planted"]["mode"] == "both"
            for r in case["results"].values():
                assert isinstance(r["full"]["checks"][q], int)
                assert all(
                    case["planted"]["plaintext"][i - 1] in r["full"]["domains"][str(i)] for i in TARGETS
                )
        assert set(case["results"]) == {"plain", "parity", "pair", "both"}
        for mode, records in case["results"].items():
            check_case(ct, mode, records, bank, linked)
    assert len(bank) == len(linked)
    requests = d["samples"]["real"]["results"]["both"]["full"]["checks"]
    assert examples["checks"] == {k: bank[i - 1] for k, i in requests.items() if isinstance(i, int)}
    print("検算済み", len(bank), "例と合成2例、全6試料×4条件の単字・同時指定・保留検査")


if __name__ == "__main__":
    main()
