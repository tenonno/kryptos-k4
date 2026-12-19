"""H218の検算。位相のグラフ、平文字番号の差、各97位置の順方向変換を調べる。"""

import gzip
import itertools
import json
from collections import defaultdict
from math import factorial
from pathlib import Path

from experiments.anchors_latin_range.verify import (
    FRONT,
    HELD,
    MODES,
    WORDS,
    inference,
    reencrypt,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs
from k4.sculpture_layout import CIPHER_PANEL_ROWS

HERE = Path(__file__).resolve().parent
N = len(CT)
WIDTHS = [len(row) for row in CIPHER_PANEL_ROWS]
PANEL = [col for n in WIDTHS for col in range(n)][-N:]
MOVES = ("first", "second", "panel_pairs", "panel7", "W")
LITERAL = json.loads((HERE.parent / "anchors_contact_language/literal.json").read_text(encoding="utf-8"))


def extra(name):
    if name.startswith("window_"):
        _, i, end = name.split("_")
        return {j: LITERAL[int(i)]["35_46"][j - 34] for j in range(34, int(end))}
    if name == "base":
        return {}
    if name == "O_LANST":
        return {35: "O"} | extra("LANST")
    if name[:2].isdigit():
        return {int(name[:2]) - 1: name[-1]}
    j = 39 if name.startswith("L") else 36 if name.startswith("U") else 35
    return dict(enumerate(name, j))


def partition(ct, label):
    if label in ("W", "panel7"):
        slots = []
        pos = 0
        for i, c in enumerate(ct):
            j = pos if label == "W" else PANEL[i] % 7
            slots.append(j)
            pos = 0 if c == "W" else pos + 1
        return slots, []
    starts = (
        [0]
        + [
            i
            for i in range(1, N)
            if label == "panel_pairs" and PANEL[i] == 0 or label == "second" and i == 1
        ]
        + [N]
    )
    blocks = [
        list(range(j, min(j + 2, b))) for a, b in itertools.pairwise(starts) for j in range(a, b, 2)
    ]
    return [], blocks


def other(ct, label, specified):
    slots, blocks = partition(ct, label)
    groups = defaultdict(list)
    if slots:
        for i, k in enumerate(slots):
            groups[k, ct[i]].append(i)
    else:
        for parts in blocks:
            word = "".join(ct[i] for i in parts)
            for k, i in enumerate(parts):
                groups[word, k].append(i)
    fixed = {}
    colors = {}
    for positions in groups.values():
        bits = {(i + 1 + AZ.index(ct[i])) % 2 for i in positions}
        letters = {specified[i] for i in positions if i in specified}
        if len(bits) != 1 or len(letters) > 1:
            return None
        if letters:
            (c,) = letters
            (val,) = bits
            if colors.setdefault(c, val) != val:
                return None
            fixed.update(dict.fromkeys(positions, c))
    if any(list(colors.values()).count(i) > 13 for i in (0, 1)):
        return None
    used = {}
    if slots:
        for i, x in fixed.items():
            if used.setdefault((slots[i], x), ct[i]) != ct[i]:
                return None
    else:
        for parts in blocks:
            if all(i in fixed for i in parts):
                w = "".join(fixed[i] for i in parts)
                v = "".join(ct[i] for i in parts)
                if used.setdefault(w, v) != v:
                    return None
    return {i + 1: x for i, x in fixed.items()}, None


def check_other(ct, label, ex):
    slots, blocks = partition(ct, label)
    text = ex["plaintext"]
    assert ex["direction"] == "forward" and ex["first"] == 1 and ex["alphabet"] == AZ
    assert len(set(ex["odd"])) == 13
    assert all(
        (x in ex["odd"]) == bool((i + AZ.index(c)) % 2)
        for i, (x, c) in enumerate(zip(text, ct, strict=True), 1)
    )
    if slots:
        assert all(sorted(r) == list(AZ) for r in ex["rows"])
        assert ex["key"] == list(range(1, len(ex["rows"]) + 1))
        encoded = "".join(ex["rows"][s][AZ.index(x)] for s, x in zip(slots, text, strict=True))
    else:
        mapping = {}
        for n, names in WORDS.items():
            v = ex["words"][str(n)]
            packed = [v[j : j + n] for j in range(0, len(v), n)]
            assert sorted(packed) == names
            mapping.update(zip(names, packed))
        encoded = "".join(mapping["".join(text[i] for i in block)] for block in blocks)
    assert encoded == ct


def additive(ct, p, added):
    """同じ位相での平文番号差だけを連結し、各成分の基点を全探索する。"""
    assigned = PUBLIC | added
    code = list(map(AZ.index, ct))
    edges = {x: [] for x in sorted(set(assigned.values()))}
    by_phase = [[i for i in assigned if i % p == j] for j in range(p)]
    for group in by_phase:
        assert group
        a = group[0]
        for b in group[1:]:
            edges[assigned[a]].append((assigned[b], (code[b] - code[a]) % 26))
            edges[assigned[b]].append((assigned[a], (code[a] - code[b]) % 26))
    comps = []
    anchor = by_phase[0][0]
    rest = set(edges)
    while rest:
        first = assigned[anchor] if not comps else min(rest)
        offsets = {first: 0}
        todo = [first]
        while todo:
            v = todo.pop()
            for x, change in edges[v]:
                delta = (offsets[v] + change) % 26
                if x not in offsets:
                    offsets[x] = delta
                    todo.append(x)
                elif offsets[x] != delta:
                    return 0, {}
        if len(set(offsets.values())) < len(offsets):
            return 0, {}
        rest.difference_update(offsets)
        comps.append(offsets)
    total, forced = 0, {}
    options = [
        [
            {x: (offset + c) % 26 for x, offset in comp.items()}
            for c in (range(26) if j else (code[anchor],))
        ]
        for j, comp in enumerate(comps)
    ]

    def visit(table, pos):
        nonlocal total, forced
        if pos < len(options):
            taken = set(table.values())
            for vals in options[pos]:
                if taken.isdisjoint(vals.values()):
                    visit(table | vals, pos + 1)
            return
        shifts = [code[i] - table[assigned[i]] for i, *_ in by_phase]
        back = {r: x for x, r in table.items()}
        check = list(forced) if total else [i for i in range(N) if i not in assigned]
        for i in check:
            x = back.get((code[i] - shifts[i % p]) % 26)
            if not total and x:
                forced[i] = x
            elif total and x != forced[i]:
                del forced[i]
        total += 1

    visit({}, 0)
    return total, {str(i + 1): x for i, x in forced.items()}


def main():
    report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    data = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    records = data["records"]
    subset = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    assert all(records[int(n) - 1] == row for n, row in subset["records"].items())
    assert data["first_pair"] == data["first_phase"] == 1 and data["direction"] == "forward"
    assert data["alphabet"] == AZ and report["samples"]["real"]["cipher"] == CT
    checked, total = set(), 0
    for name, sample in report["samples"].items():
        ct = sample["cipher"]
        if "planted" in sample:
            p = int(name[-2:])
            q = "IURPLANST" if p == 16 else "OURPLANST"
            assert sample["full"][f"both{p}"][q]["proof"]
            reencrypt(records[sample["planted"] - 1], ct, p, PUBLIC | extra(q))
            checked.add(sample["planted"])
        if name.startswith("shuffle_"):
            original = report["samples"][name[8:]]["cipher"]
            assert sorted(ct) == sorted(original)
            assert all((AZ.index(a) - AZ.index(b)) % 2 == 0 for a, b in zip(ct, original))
            assert all(ct[i] == original[i] for i in PUBLIC | extra("OURPLANST"))
        for stage, given in (("front", FRONT), ("full", PUBLIC)):
            for label, conditions in sample[stage].items():
                mode = next((m for m in MODES if label.startswith(m)), None)
                if mode:
                    p = int(label[len(mode) :])
                else:
                    assert label in MOVES
                if "conflict" in conditions:
                    assert mode and inference(ct, mode, p, given) is None
                    continue
                for q, row in conditions.items():
                    total += 1
                    assert "pending" not in row
                    fixed = given | extra(q)
                    inferred = inference(ct, mode, p, fixed) if mode else other(ct, label, fixed)
                    assert (inferred is None) == ("conflict" in row), (name, stage, label, q)
                    if not inferred:
                        continue
                    predicted, cells = inferred
                    tests = set(HELD) if stage == "front" else set(range(N)) - fixed.keys()
                    forced = {str(i + 1): predicted[i + 1] for i in tests if i + 1 in predicted}
                    assert forced == row["forced"]
                    if stage == "front":
                        assert row["hits"] == sum(HELD[int(i) - 1] == x for i, x in forced.items())
                    texts = []
                    for n in row["proof"]:
                        rec = records[n - 1]
                        pt = rec["plaintext"]
                        texts.append(pt)
                        assert all(pt[i] == x for i, x in fixed.items())
                        assert all(pt[i - 1] == x for i, x in predicted.items())
                        if stage != "front":
                            assert check_cribs(pt) == (24, 24)
                        if mode:
                            assert mode not in ("both", "pair") or rec["mode"] in ("both", "pair")
                            assert mode not in ("both", "parity") or rec["mode"] in ("both", "parity")
                            reencrypt(rec, ct, p, fixed)
                        else:
                            check_other(ct, label, rec)
                        checked.add(n)
                    assert texts
                    assert all(i + 1 in predicted or len({pt[i] for pt in texts}) > 1 for i in tests)
                    if "same" in row:
                        for (a, b), eq in zip(((2, 20), (50, 58)), row["same"]):
                            assert eq == all(t[a - 1] == t[b - 1] for t in texts)
                            assert not eq or cells[a - 1] == cells[b - 1] or predicted[a] == predicted[b]
        for key, rows in sample["additive"].items():
            p = int(key)
            if "conflict" in rows:
                assert additive(ct, p, {})[0] == 0
                continue
            for q, row in rows.items():
                count, forced = additive(ct, p, extra(q))
                assert count == row["keys"] and forced == row.get("forced", {})
                if count:
                    rec = records[row["proof"] - 1]
                    table, shifts = rec["table"], rec["shifts"]
                    fixed = PUBLIC | extra(q)
                    assert row["tables"] == count * factorial(26 - len(set(fixed.values())))
                    assert len(shifts) == p and shifts[0] == 0 and sorted(table) == list(AZ)
                    assert all(rec["plaintext"][i] == x for i, x in fixed.items())
                    code = [str.maketrans(table, AZ[s:] + AZ[:s]) for s in shifts]
                    assert (
                        "".join(x.translate(code[i % p]) for i, x in enumerate(rec["plaintext"])) == ct
                    )
                    checked.add(row["proof"])
        print(name, "照合済み", len(checked), flush=True)
    # 参照されない保存例がないことも確かめる。
    print("全判定", total, "参照例", len(checked), "保存例", len(records))
    assert len(checked) == len(records)


if __name__ == "__main__":
    main()
