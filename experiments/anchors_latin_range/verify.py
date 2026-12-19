"""独立な行の連結成分、各26行の順置換と二字組表、結果集計の照合。"""

import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FRONT, HELD = [dict(enumerate(s, a)) for a, s in sorted(CRIBS.items())]
POSITIONS = (36, 42, 43, 44, 46, 78)
CHECKS = ("36O", "36I", "42N", "43S", "44T", "46N", "78N", "same", "different")
MODES = {"both", "pair", "parity", "plain"}
WORDS = {n: ["".join(x) for x in product(AZ, repeat=n)] for n in (1, 2)}


def inference(ct, mode, period, fixed, same=False):
    """同じ行が必要な位相に辺を張り、逆引きのセルごとに検証する。"""
    paired = mode in ("pair", "both")
    colored = mode in ("parity", "both")
    phase = [i % period for i in range(len(ct))]
    clusters = defaultdict(set)
    for i, x in fixed.items():
        clusters[x, ct[i]].add(phase[i])
    if paired:
        for j in range(0, len(ct) - 1, 2):
            for k in (0, 1):
                clusters[ct[j : j + 2], k].add(phase[j + k])
    if same:
        assert ct[45] == ct[77]
        clusters["extra"] = {phase[45], phase[77]}
    graph = {i: {i} for i in range(period)}
    for group in clusters.values():
        for r in group:
            graph[r].update(group)
    rows = {}
    for root in graph:
        if root not in rows:
            stack = [root]
            while stack:
                i = stack.pop()
                rows[i] = root
                stack.extend(graph[i].difference(rows))
    cells = [(rows[q], y) for q, y in zip(phase, ct)]
    inv, direct = {}, {}
    for i, x in fixed.items():
        r, c = cells[i]
        if inv.setdefault((r, c), x) != x or direct.setdefault((r, x), c) != c:
            return None
    if colored:
        labels, cell_bits, capacity = {}, {}, defaultdict(set)
        for i, cell in enumerate(cells):
            value = (i + 1 + ord(ct[i]) - ord("A")) & 1
            if cell_bits.setdefault(cell, value) != value:
                return None
            capacity[cell[0], value].add(cell[1])
            if cell in inv and labels.setdefault(inv[cell], value) != value:
                return None
        if max(map(len, capacity.values())) > 13 or any(
            list(labels.values()).count(i) > 13 for i in (0, 1)
        ):
            return None
    if paired:
        assigned = [inv.get(c, c) for c in cells]
        table = {}
        for i in range(0, len(ct), 2):
            word = tuple(assigned[i : i + 2])
            if table.setdefault(word, ct[i : i + 2]) != ct[i : i + 2]:
                return None
    return {i + 1: inv[c] for i, c in enumerate(cells) if c in inv}, cells


def reencrypt(w, ct, p, fixed):
    key, rows, plain = w["key"], w["rows"], w["plaintext"]
    assert len(key) == p and all(1 <= i <= len(AZ) for i in key)
    assert len(plain) == len(ct) == 97
    assert len(rows) == len(AZ) and all(sorted(r) == list(AZ) for r in rows)
    assert all(sorted(col) == list(AZ) for col in zip(*rows))
    assert all(plain[i] == x for i, x in fixed.items())
    if fixed == PUBLIC:
        assert check_cribs(plain) == (24, 24)
    for j, idx in enumerate(key):
        assert plain[j::p].translate(str.maketrans(AZ, rows[idx - 1])) == ct[j::p]
    assert w["mode"] in MODES
    if w["mode"] in ("parity", "both"):
        odd = set(w["odd"])
        assert len(odd) == 13 and odd <= set(AZ)
        assert all((x in odd) == bool((i + 1 + AZ.index(ct[i])) % 2) for i, x in enumerate(plain))
    if w["mode"] in ("pair", "both"):
        mapping = {}
        for n, domain in WORDS.items():
            raw = w["words"][str(n)]
            seq = [raw[k : k + n] for k in range(0, len(raw), n)]
            assert sorted(seq) == domain
            mapping.update(zip(domain, seq))
        assert "".join(mapping[plain[i : i + 2]] for i in range(0, len(plain), 2)) == ct


def possible(q, text):
    if q == "same":
        return text[45] == text[77]
    if q == "different":
        return text[45] != text[77]
    return text[int(q[:-1]) - 1] == q[-1]


def ruled_out(q, ct, mode, p, implied, cells):
    if q == "different":
        return cells[45] == cells[77] or 46 in implied and 78 in implied and implied[46] == implied[78]
    if q == "same":
        if ct[45] == ct[77]:
            return inference(ct, mode, p, PUBLIC, True) is None
        return all(inference(ct, mode, p, PUBLIC | {45: x, 77: x}) is None for x in AZ)
    return inference(ct, mode, p, PUBLIC | {int(q[:-1]) - 1: q[-1]}) is None


def validate(row, name, mode, ct, stage, p, bank, linked):
    fixed = FRONT if stage == "front" else PUBLIC
    check = inference(ct, mode, p, fixed)
    assert (check is None) == ("conflict" in row), (name, mode, p, stage)
    if check is None:
        return
    implied, cells = check
    targets = [i + 1 for i in HELD] if stage == "front" else POSITIONS
    must = {str(i): implied[i] for i in targets if i in implied}
    assert row["forced"] == must
    texts = []
    for serial in row["proof"]:
        assert 1 <= serial <= len(bank)
        w = bank[serial - 1]
        assert mode == "plain" or w["mode"] == "both" or w["mode"] == mode
        context = name, stage, p
        if serial not in linked:
            reencrypt(w, ct, p, fixed)
            linked[serial] = context
        assert linked[serial] == context
        texts.append(w["plaintext"])
    for i in targets:
        seen = {x[i - 1] for x in texts}
        if i in implied:
            assert seen <= {implied[i]}
        elif i not in row.get("pending", []):
            assert len(seen) >= 2
    if "pending" not in row:
        assert texts
    if stage == "front":
        assert row["hits"] == sum(HELD[int(i) - 1] == x for i, x in must.items())
        return
    assert set(row["checks"]) == set(CHECKS)
    for q, status in row["checks"].items():
        assert (status == "yes") == any(possible(q, text) for text in texts)
        if status == "?":
            assert "pending" in row
        elif status != "yes":
            assert ruled_out(q, ct, mode, p, implied, cells), (name, mode, p, q, status)


def main():
    d = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    with gzip.open(HERE / "witnesses.json.gz", "rt", encoding="utf-8") as f:
        pack = json.load(f)
    assert pack["direction"] == "forward" and pack["first_phase"] == 1 and pack["alphabet"] == AZ
    assert d["seed"] == 18536 and d["sites"] == list(POSITIONS)
    assert d["samples"]["real"]["cipher"] == CT and len(d["samples"]) == 6
    bank, linked, pending = pack["records"], {}, []
    assert all(1 <= w["trial"] <= d["limit"] == 128 for w in bank)
    for name, sample in d["samples"].items():
        ct = sample["cipher"]
        if name.startswith("shuffle_"):
            original = d["samples"][name[8:]]["cipher"]
            assert sorted(ct) == sorted(original) and all(ct[i] == original[i] for i in PUBLIC)
        if name.startswith("positive"):
            p, w = int(name[8:]), sample["planted"]
            reencrypt(w, ct, p, PUBLIC)
            assert w["mode"] == "both" and w["plaintext"][77] == "N"
            assert w["plaintext"][35] == ("I" if p == 16 else "O")
            assert possible("same" if p == 16 else "different", w["plaintext"])
            for mode in MODES:
                planted = sample["periods"][mode][str(p)]["full"]
                for q in CHECKS:
                    if possible(q, w["plaintext"]):
                        assert planted["checks"][q] == "yes"
        assert set(sample["periods"]) == MODES
        for mode, periods in sample["periods"].items():
            assert set(periods) == set(map(str, range(1, 97)))
            summary = sample["summary"][mode]
            unresolved = []
            for s, record in periods.items():
                for stage in ("front", "full"):
                    validate(record[stage], name, mode, ct, stage, int(s), bank, linked)
                    if "pending" in record[stage]:
                        unresolved.append([int(s), stage])
            assert unresolved == summary["pending"]
            pending.extend((name, mode, u) for u in unresolved)
            for bound in (16, 48, 96):
                results = [
                    r["full"] for k, r in periods.items() if int(k) <= bound and r["full"].get("proof")
                ]
                sums = summary["limits"][str(bound)]
                assert sums["feasible"] == len(results)
                for q in CHECKS:
                    assert sums["possible"][q] == sum(r["checks"][q] == "yes" for r in results)
                for j in POSITIONS:
                    assert sums["unique"][str(j)] == sum(str(j) in r["forced"] for r in results)
    assert len(linked) == len(bank)
    selected = json.loads((HERE / "examples.json").read_text(encoding="utf-8"))
    for k in ("alphabet", "direction", "first_phase"):
        assert selected[k] == pack[k] == d[k]
    for p in (16, 24, 38, 49):
        ids = d["samples"]["real"]["periods"]["both"][str(p)]["full"]["proof"]
        assert selected["periods"][str(p)] == {str(i): bank[i - 1] for i in ids}
    print("全試料・全4条件・96周期の検算完了。再暗号化", len(bank), "例と合成2例、未判定", len(pending))


if __name__ == "__main__":
    main()
