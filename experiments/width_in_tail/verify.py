"""H254　別の連結判定、全分割のビット集合、原文照合と97字往復で検算。"""

import gzip
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate, combinations, product
from pathlib import Path

for var in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from experiments.anchors_replication.restore import GROUPS, ITEMS, clean_to_alpha, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from experiments.width_linked_digraph.verify import infer, reencrypt
from experiments.width_markov.verify import synthetic
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
TAIL = [i for i in range(len(CT)) if 75 <= i + 1 <= 79 or 91 <= i + 1 <= 97]
POSITIONS = {2: [92, 93], 12: TAIL, 18: TAIL + list(range(41, 47))}
XY = PUBLIC[67] + PUBLIC[25]
STATS = Counter()


def load(name):
    buf = (HERE / name).read_bytes()
    return json.loads(gzip.decompress(buf) if name.endswith(".gz") else buf)


def mark(s):
    # 表の列を一緒に改名できる場合に限り、同じ印を返す。
    return tuple(x if x in PUBLIC.values() else s.index(x) for x in s)


def conditions(mode):
    values = infer(CT, 16, "latin_q", mode, PUBLIC)
    assert values[44] == values[92] and values[45] == values[77] == values[93]
    assert values[46] == values[78]
    known = {i: values[i] for i in range(41, 44) if isinstance(values[i], str)}
    assert sorted(known) == ([41, 42, 43] if mode == "first" else [41, 43])
    return PUBLIC | known


def tables(mode, c, secret, known, proof):
    if secret:
        synthetic(secret)
        assert secret["cipher"] == c and secret["style"] == mode + "16"
        assert all(
            (secret["alphabet"].index(x) + i + 1 + AZ.index(y)) % 2 == 0
            for i, (x, y) in enumerate(zip(secret["plain"], c, strict=True))
        )
        STATS["secrets"] += 1
    out = {}
    for s, reason in proof["checks"].items():
        assert mark(s) not in out
        out[mark(s)] = reason
        slots = POSITIONS[len(s)]
        given = dict(zip(slots, s, strict=True))
        assert all(known.get(i, x) == x for i, x in given.items())
        if reason == "ok":
            w = proof["examples"][s]
            assert check_cribs(w["pt"]) == (24, 24)
            assert int(mode == "second") in w["starts"]
            reencrypt(proof, w, c, 16, known | given)
            STATS["witnesses"] += 1
        else:
            assert reason not in ("budget", "pending")
            assert infer(c, 16, "latin_q", mode, known | given) is None
            STATS["contradictions"] += 1
    assert set(proof["examples"]) == {
        s for s, v in proof["checks"].items() if v == "ok"
    }
    return out


def memberships(c):
    sides = [(i + AZ.index(x)) % 2 for i, x in enumerate(c, 1)]
    known = {x: sides[i] for i, x in PUBLIC.items()}
    unused = sorted(set(AZ) - known.keys())
    labels = [0] * 26
    for k, extra in enumerate(combinations(unused, 13 - sum(known.values()))):
        for j, x in enumerate(AZ):
            labels[j] |= known.get(x, int(x in extra)) << k
    all_bits = (1 << (k + 1)) - 1
    selectors = [[v if side else all_bits ^ v for v in labels] for side in sides]

    def count(text):
        matched = all_bits
        for i, x in zip(POSITIONS[len(text)], text, strict=True):
            matched &= selectors[i][AZ.index(x)]
        return matched.bit_count()

    return selectors, count


def corpus(group, planted):
    # 92〜95の出現数は後ろからの番号で数える。
    four = np.zeros(26**4, dtype=np.int64)
    mid = Counter()
    tails = []
    places = []
    books = set()
    for rec in ITEMS:
        book = rec["pg_id"]
        if rec["split"] != group:
            continue
        books.add(book)
        raw = path(rec).read_bytes().decode("utf8", errors="replace")
        text = clean_to_alpha(raw)
        assert sha256(text.encode()).hexdigest() == rec["alpha_sha256"]
        body = unicodedata.normalize("NFKD", strip_gutenberg_boilerplate(raw)).upper()
        parts = re.findall("[A-Z]+", body.replace("'", "").replace("’", ""))
        assert "".join(parts) == text
        stops = set(accumulate(map(len, parts)))
        for key in list(planted):
            if key[1] != book:
                continue
            _, _, pos = key
            secret = planted.pop(key)
            src = text[pos - 1 : pos + 96]
            fixed = conditions(secret["style"][:-2]) | {
                44: src[92],
                45: src[93],
                46: src[78],
            }
            assert (
                "".join(fixed.get(i, x) for i, x in enumerate(src)) == secret["plain"]
            )
        a = np.frombuffer(text.encode(), np.uint8) - ord(AZ[0])
        n = len(text) - 96
        codes = np.zeros(n, dtype=np.int32)
        for j in (94, 93, 92, 91):
            codes = 26 * codes + a[j : j + n]
        four += np.bincount(codes, minlength=26**4)
        pat = "(?=" + PUBLIC[25] + "." + PUBLIC[24] + "...)"
        mid.update(
            text[m.start() : m.start() + 6]
            for m in re.finditer(pat, text)
            if 41 <= m.start() < 41 + n
        )
        hits = np.nonzero(a[16:] == a[:-16])[0]
        starts = hits[(hits >= 77) & (hits < 77 + n)] - 77
        tails.append(np.array([a[j + starts] for j in TAIL]))
        meta = np.zeros((len(starts), 5), dtype=np.int32)
        meta[:, 0] = book
        meta[:, 1] = starts + 1
        for ix, j in enumerate((97, 92, 94), 2):
            meta[:, ix] = np.fromiter(
                (k in stops for k in (starts + j).tolist()), dtype=np.int32
            )
        places.append(meta)
    count = four.reshape((26,) * 4).transpose()
    return {
        "four": count,
        "pair": count.sum(axis=(0, 3)),
        "center": mid,
        "tail": np.concatenate(tails, axis=1),
        "location": np.concatenate(places),
        "books": sorted(books),
    }


def check_domains(mode, c, known, trial):
    allowed = {}
    for pos in TAIL + [42]:
        letters = "".join(
            x
            for x in known.get(pos, AZ)
            if infer(c, 16, "latin_q", mode, known | {pos: x}) is not None
        )
        assert letters == trial["domains"][str(pos + 1)]
        allowed[pos] = [j for j, x in enumerate(AZ) if x in letters]
    return allowed


def screen(source, which, domains):
    live = np.arange(source.shape[1])
    for i in sorted(which, key=lambda i: len(domains[i])):
        avail = np.zeros(26, dtype=bool)
        avail[domains[i]] = True
        live = live[avail[source[TAIL.index(i), live]]]
    return live


def short(data, allowed, selectors, pairs, result):
    # 短い窓でも、同じ分割で許されるかをビットの共通部分で比較する。
    left, x, y, right = selectors[91:95]
    subset = np.ix_(*(allowed[i] for i in range(91, 95)))
    grid = np.zeros((26,) * 4, dtype=np.int64)
    grid[subset] = data["four"][subset]
    tally = Counter()
    for a, b, c, d in np.argwhere(grid).tolist():
        key = AZ[b] + AZ[c]
        if key in pairs:
            tally[key] += (
                int(grid[a, b, c, d]) * (left[a] & x[b] & y[c] & right[d]).bit_count()
            )
    assert +tally == result["short4"].get("weights", {})
    tally = Counter()
    slots = [76, 77, 78, 91, 92, 93, 94]
    all_letters = data["tail"]
    idx = screen(all_letters, slots, allowed)
    seven = all_letters[np.ix_([TAIL.index(i) for i in slots], idx)].T
    u, v, w = selectors[76:79]
    for aa, bb, cc, a, b, c, d in seven.tolist():
        key = AZ[b] + AZ[c]
        if key in pairs:
            tally[key] += (
                u[aa] & v[bb] & w[cc] & left[a] & x[b] & y[c] & right[d]
            ).bit_count()
    assert +tally == result["short7"].get("weights", {})
    STATS["short_checks"] += 2


def only_leader(v):
    if not v:
        return None
    top = v.most_common(2)
    return None if len(top) > 1 and top[0][1] == top[1][1] else top[0][0]


def review(data, allowed, pairs, count, proof, known, other, result, windows):
    values = defaultdict(Counter)
    bybook = defaultdict(Counter)
    words = Counter()
    for s, w in pairs.items():
        values["pair"][s] = int(data["pair"][AZ.index(s[0]), AZ.index(s[1])]) * w
    found = []
    possible = screen(data["tail"], TAIL, allowed)
    assert len(possible) == result["single"]
    for i in possible:
        letters = "".join(AZ[x] for x in data["tail"][:, i])
        pair = letters[7:9]
        assert letters[3] == pair[1]
        z = letters[4]
        f = count(letters)
        if not f:
            continue
        values["one"][pair] += f
        if proof[mark(letters)] != "ok":
            continue
        assert pair in pairs
        book, offset, end, left, right = data["location"][i].tolist()
        bybook[book][pair] += f
        if pair == XY:
            words["IN"] += 1
            words["IN_word"] += int(left and right)
            words["IN_end97"] += end
            words["IN_inside"] += int(not (left or right))
        values["tail"][pair] += f
        values["raw"][pair] += 1
        if end:
            values["boundary"][pair] += f
        for name, x in zip(
            ("at78", "at79", "at93"), (pair[1], z, pair[0]), strict=True
        ):
            values[name][x] += f
        additions = []
        for k in allowed[42]:
            middle = known[41] + AZ[k] + known[43] + pair + z
            n = other["center"][middle]
            if not n:
                continue
            value = count(letters + middle)
            if value and proof[mark(letters + middle)] == "ok":
                values["joined"][pair] += n * value
                additions.append([AZ[k], n, value])
        found.append([book, offset, end, letters, f, additions])
    assert found == windows
    STATS["matches"] += len(found)
    assert len(bybook) == result["books"]
    assert sum(bool(book[XY]) for book in bybook.values()) == result["books_IN"]
    for key in (
        "pair",
        "one",
        "tail",
        "raw",
        "boundary",
        "joined",
        "at78",
        "at79",
        "at93",
    ):
        row = result[key]
        if key.startswith("at"):
            assert row == values[key]
        else:
            assert row.get("weights", {}) == values[key]
            assert row["total"] == sum(values[key].values())
            if row["total"]:
                assert row["mass_IN"] == values[key][XY] / row["total"]
    eligible = 0
    wins = 0
    for b in data["books"]:
        remaining = values["tail"] - bybook[b]
        eligible += int(bool(remaining))
        wins += int(only_leader(remaining) == XY)
    return dict(words) | {"book_holdout": eligible, "IN_after_holdout": wins}


def main():
    cases = load("inputs.json")
    results = load("all.json.gz")
    actual = load("results.json")
    proof = load("keys.json.gz")
    windows = load("windows.json.gz")
    planted = {
        tuple(r["origin"]): r
        for s in cases.values()
        for c, r in s.values()
        if r is not None
    }
    assert len(planted) == len({t[1] for t in planted}) == 24
    corpora = {g: corpus(g, planted) for g in GROUPS}
    assert not planted
    for g, v in corpora.items():
        assert results["corpus"][g] == [int(v["four"].sum()), v["tail"].shape[1]]
    supplement = {}
    for mode, rows in cases.items():
        assert actual[mode] == results[mode]["actual"]
        known = conditions(mode)
        supplement[mode] = {}
        for j, (name, (c, secret)) in enumerate(rows.items()):
            if j % 10 == 0:
                print(mode, j, STATS, flush=True)
            if "_shuffle" in name:
                original = rows[name.split("_shuffle")[0]][0]
                assert sorted(c) == sorted(original)
                assert all(
                    c[i] == original[i]
                    for i in range(97)
                    if i + 1 not in (75, 76, 77, 91, 92, 95, 96, 97)
                )
                STATS["shuffle"] += 1
            trial = results[mode][name]
            diag = infer(c, 16, "latin_q", mode, known)
            if trial["reason"]:
                assert diag is None and not secret
                STATS["initially_impossible"] += 1
                continue
            assert (
                diag[44] == diag[92]
                and diag[45] == diag[77] == diag[93]
                and diag[46] == diag[78]
            )
            allowed = check_domains(mode, c, known, trial)
            stamps = tables(mode, c, secret, known, proof[mode][name])
            selectors, count = memberships(c)
            pairs = {}
            for x, y in product(allowed[92], allowed[93]):
                s = AZ[x] + AZ[y]
                if count(s) and stamps[mark(s)] == "ok":
                    pairs[s] = count(s)
            assert len(pairs) == trial["pairs"]
            supplement[mode][name] = {}
            for i, g in enumerate(GROUPS):
                group = corpora[g]
                other = corpora[GROUPS[1 - i]]
                short(group, allowed, selectors, pairs, trial[g])
                supplement[mode][name][g] = review(
                    group,
                    allowed,
                    pairs,
                    count,
                    stamps,
                    known,
                    other,
                    trial[g],
                    windows[mode][name][g],
                )
    print(STATS, flush=True)
    meta = {"counts": STATS, "auxiliary": supplement}
    (HERE / "verification.json").write_text(
        json.dumps(meta, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
