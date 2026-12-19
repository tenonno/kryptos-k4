"""H253　別実装での矛盾・予測・反例・保留の照合と、全鍵による97字の再暗号化。"""

import gzip
import json
from collections import Counter
from itertools import product
from pathlib import Path

from experiments.width_double_add.verify import reencrypt as reencrypt_add
from experiments.width_linked_digraph.verify import (
    FRONT,
    HELD,
    STARTS,
    STATS,
    infer,
    reencrypt,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
KNOWN = {"front": FRONT, "back": HELD, "blank": {}, "all": PUBLIC}
GRID = {"".join(t) for t in product("-IO", "-I", "-O", "-N")}
MASKS = {"--", "I-", "-O", "IO"}
WORDS = {
    "ANSTIN": {41: "ANSTIN"},
    "LANSTIN": {40: "LANSTIN"},
    "AY": {41: "AY"},
    "HA": {45: "HA"},
    "PERIOD": {35: "PERIOD"},
    "INALL": {75: "INALL"},
    "both_words": {35: "PERIOD", 75: "INALL"},
}
TAGS = [(36, "IO"), (38, "I"), (39, "O"), (42, "N")]
SPECS = {"16_first", "16_second", "20_second", "24_both"}
FULL = range(1, 97)


def specification(what, exact=True):
    if what in WORDS:
        result = {}
        for i, word in {38: "IO", **WORDS[what]}.items():
            for j, x in enumerate(word, i):
                assert result.setdefault(j - 1, x) == x
        return result, {}
    if what == "any":
        return {}, {}
    rules = TAGS if len(what) == 4 else TAGS[1:3]
    yes = {}
    no = {}
    for (j, letters), x in zip(rules, what, strict=True):
        if x in letters:
            yes[j - 1] = x
        elif exact and x == "-":
            no[j - 1] = letters
        else:
            assert x in "-?"
    return yes, no


def check_support(text, yes, no):
    assert all(text[i] == x for i, x in yes.items())
    assert all(text[i] not in ban for i, ban in no.items())


def shape(labels, no):
    return labels is not None and all(labels[i] not in set(ban) for i, ban in no.items())


def check_row(c, stage, p, mode, row, saved, seen):
    known = KNOWN[stage]
    base = infer(c, p, "latin_q", mode, known)
    assert (base is None) == ("reject" in row)
    if base is None:
        STATS["reject"] += 1
        return
    STATS["accept"] += 1
    cache = {(): base}

    def labels(yes):
        key = tuple(sorted(yes.items()))
        if key not in cache:
            cache[key] = infer(c, p, "latin_q", mode, known | yes)
        return cache[key]

    def check(ref, yes, no):
        assert 1 <= ref <= len(saved["examples"])
        w = saved["examples"][ref - 1]
        if ref not in seen:
            assert "key" in w and w["odd"] is not None
            reencrypt(saved, w, c, p, known)
            seen[ref] = (stage, p)
        assert seen[ref] == (stage, p) and STARTS[mode] <= set(w["starts"])
        check_support(w["pt"], yes, no)
        return w["pt"]

    for test, patterns in [("patterns", MASKS), ("grid", GRID), ("phrases", set(WORDS))]:
        if test != "patterns" and stage != "all":
            assert test not in row
            continue
        assert set(row[test]) == patterns
        for k, ref in row[test].items():
            yes, no = specification(k)
            assert ref is not None and shape(labels(yes), no) == bool(ref)
            if ref:
                check(ref, yes, no)
            STATS[test] += 1
    valid = {k for k, v in row["patterns"].items() if v}
    if stage == "all":
        assert valid == {k[1:3] for k, v in row["grid"].items() if v}
    assert set(row["claims"]) == MASKS
    for k, claim in row["claims"].items():
        yes, no = specification(k, False)
        must = labels(yes)
        assert (must is None) == ("reject" in claim)
        assert (must is not None) == any(
            all(x == "-" or x == y for x, y in zip(k, t, strict=True)) for t in valid
        )
        if must is None:
            continue
        given = known | yes
        fixed = {str(i + 1): a for i, a in enumerate(must) if isinstance(a, str) and i not in given}
        assert fixed == claim["fixed"] and claim["refs"] and "pending" not in claim
        texts = [check(ref, yes, no) for ref in claim["refs"]]
        # 未使用名の循環置換は平文・奇数組・両方式の入力名に同時適用できる。
        named = set(given.values())
        assert len(set(AZ) - named) >= 2
        for i, a in enumerate(must):
            letters = {t[i] for t in texts}
            if isinstance(a, str):
                assert letters == {a}
            else:
                assert len(letters) > 1 or letters.isdisjoint(named)
        STATS["claims"] += 1


def check_totals(stage, mode, rows, block):
    accepted = {int(p): r[mode] for p, r in rows.items() if "reject" not in r[mode]}
    for key in ("patterns", "grid", "phrases"):
        if key in block:
            for k, ps in block[key].items():
                assert ps == sorted(p for p, r in accepted.items() if r[key][k])
    for k, item in block["claims"].items():
        ok = {p: r["claims"][k] for p, r in accepted.items() if "reject" not in r["claims"][k]}
        assert item["allowed"] == sorted(ok)
        preds = {}
        hits = misses = 0
        extra = {}
        for p, rule in ok.items():
            for j, a in rule["fixed"].items():
                i = int(j) - 1
                if i in PUBLIC:
                    assert i not in KNOWN[stage]
                    preds.setdefault(str(p), {})[j] = a
                    hits += PUBLIC[i] == a
                    misses += PUBLIC[i] != a
                if j not in accepted[p]["claims"]["--"]["fixed"]:
                    extra.setdefault(str(p), {})[j] = a
        assert (preds, hits, misses) == (item["predictions"], item["hits"], item["misses"])
        if stage == "all" and k == "IO":
            assert extra == item["extra"]
        if k != "--":
            required = []
            for p in ok:
                fixed = accepted[p]["claims"]["--"]["fixed"]
                if all(fixed.get(str(i + 1)) == a for i, a in specification(k, False)[0].items()):
                    required.append(p)
            assert block[k.strip("-")] == {
                "required": sorted(required),
                "impossible": sorted(set(accepted) - set(ok)),
            }


def check_secret(name, c, saved, rows):
    w = saved["secret"]
    if not w:
        assert name == "actual" or name.startswith("mix_")
        return
    if name == "both24":
        reencrypt_add(c, PUBLIC, w)
        assert w["pt"][37:39] == "IO"
        p, mode = 24, "both"
        STATS["secret"] += 1
    else:
        reencrypt(saved, w, c, 16, PUBLIC, True)
        p, mode = 16, w["mode"]
        assert name == mode + "16"
    t = w["pt"]
    truth = "".join(t[i - 1] if t[i - 1] in choices else "-" for i, choices in TAGS)
    for stage in KNOWN:
        for style, starts in STARTS.items():
            if starts <= STARTS[mode]:
                row = rows[stage][str(p)][style]
                assert row["patterns"][truth[1:3]]
                if stage == "all":
                    assert row["grid"][truth]
                for k, v in row["claims"].items():
                    if all(t[i] == a for i, a in specification(k, False)[0].items()):
                        assert all(t[int(i) - 1] == a for i, a in v["fixed"].items())


def check_cores(c, saved, records, bank):
    visited = set()
    assert set(records) == SPECS
    for config, sides in records.items():
        p0, mode = config.split("_")
        p = int(p0)
        assert set(sides) == {"front", "back"}
        for side, tests in sides.items():
            base = KNOWN[side]
            withheld = sorted(set(PUBLIC) - set(base))
            assert set(tests) == MASKS | {"any", "I??N", "IION"}
            bits = {j: 1 << k for k, j in enumerate(withheld)}
            for query, row in tests.items():
                yes, no = specification(query)
                bad = []
                good = []
                for positions in row["minimal"]:
                    extra = {i - 1: PUBLIC[i - 1] for i in positions}
                    assert set(extra) <= set(withheld)
                    labels = infer(c, p, "latin_q", mode, base | extra | yes)
                    assert not shape(labels, no)
                    code = sum(bits[i] for i in extra)
                    assert not any((code & old) in {code, old} for old in bad)
                    bad.append(code)
                    STATS["minimal"] += 1
                for idx in row["examples"]:
                    assert idx not in visited
                    visited.add(idx)
                    w = bank[idx - 1]
                    assert w["odd"] is not None and "key" in w and STARTS[mode] <= set(w["starts"])
                    reencrypt(saved, w, c, p, base | yes)
                    check_support(w["pt"], yes, no)
                    good.append(sum(bits[j] for j in withheld if w["pt"][j] == PUBLIC[j]))
                for code in range(1 << len(bits)):
                    forbidden = any(code & m == m for m in bad)
                    covered = any(code & w == code for w in good)
                    assert covered != forbidden
                    STATS["subsets"] += 1
    assert visited == set(range(1, len(bank) + 1))


def main():
    def read(name):
        data = (HERE / name).read_bytes()
        return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)

    results = read("results.json")
    assert (
        results["seed"] == 25338
        and results["alphabet"] == AZ
        and results["direction"] == "forward"
        and results["first_phase"] == 1
    )
    cases = results["cases"]
    assert cases["actual"]["cipher"] == CT and cases["actual"]["tests"] == read("actual.json")
    keys = read("proofs.json.gz")
    tables = read("traces.json.gz")
    cores = read("cores.json")
    certificates = read("certificates.json.gz")
    assert (
        len(cases) == 8
        and cases.keys() == keys.keys() == tables.keys() == cores.keys() == certificates.keys()
    )
    for name, case in cases.items():
        c = case["cipher"]
        saved = keys[name]
        print(name, dict(STATS), flush=True)
        if name.startswith("mix_"):
            base = cases[name[4:]]["cipher"]
            assert Counter(c) == Counter(base) and c != base
            assert all(c[i] == base[i] for i in set(PUBLIC) | {35, 37, 38, 41})
            assert all((AZ.index(x) - AZ.index(y)) % 2 == 0 for x, y in zip(c, base, strict=True))
        assert case["examples"] == len(saved["examples"]) and not any(case["pending"].values())
        seen = {}
        assert set(tables[name]) == set(KNOWN)
        for stage, rows in tables[name].items():
            assert sorted(map(int, rows)) == list(FULL)
            for p, modes in rows.items():
                assert set(modes) == set(STARTS)
                for mode, row in modes.items():
                    check_row(c, stage, int(p), mode, row, saved, seen)
            for mode in STARTS:
                check_totals(stage, mode, rows, case["tests"][stage][mode])
        assert seen.keys() == set(range(1, len(saved["examples"]) + 1))
        check_secret(name, c, saved, tables[name])
        check_cores(c, saved, cores[name], certificates[name])
    print(dict(STATS))
    (HERE / "verification.json").write_text(
        json.dumps(STATS, indent=1, sort_keys=True) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
