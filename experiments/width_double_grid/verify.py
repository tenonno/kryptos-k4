"""H241　保存結果の網羅性、一意性、除外、合成の真の鍵を検査する。"""

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

from k4.data import K4_CIPHERTEXT as CT

from .audit import (
    ALL,
    AZ,
    PIN,
    QUERIES,
    TRAIN,
    WORDS,
    Audit,
    admits,
    reencrypt,
    repeat_list,
    rotate,
)

HERE = Path(__file__).resolve().parent
MODES = ("pa", "p3", "na", "n3")
ORDINARY = ("first", "second", "joint")
EXTENDED = (*ORDINARY, "repeat", "first_plus", "second_plus")
OUR = dict(enumerate("OURPLANST", 35))
FREE = [x for x in AZ if x not in PIN.values()]
SINGLES = sorted(set(PIN.values())) + [FREE[0]]


def load(file):
    raw = (HERE / file).read_bytes()
    return json.loads(gzip.decompress(raw) if file.endswith(".gz") else raw)


def template(word, names):
    aliases = {}
    return tuple(x if x in names else aliases.setdefault(x, len(aliases)) for x in word)


def verify_targets(audit, mode, pins, texts, positions, proposed, extra=None):
    names = set(pins.values())
    if extra:
        texts = [text for text in texts if text[44:46] == text[92:94]]
    seen = {template("".join(text[i] for i in positions), names) for text in texts}
    missing = {}
    expected = []
    for word in WORDS:
        pattern = template(word, names)
        if pattern in seen:
            expected.append(word)
        elif pattern not in missing:
            missing[pattern] = word
    assert expected == proposed, (mode, positions, set(expected) ^ set(proposed))
    for word in missing.values():
        supplied = pins | dict(zip(positions, word, strict=True))
        if extra:
            supplied |= dict(zip(extra, word, strict=True))
        audit.reject(mode, supplied)


def domains(audit, mode, entry, texts):
    assert len(entry["domains"]) == 73
    for i in ALL:
        if i in PIN:
            continue
        allowed = {t[i] for t in texts}
        if allowed.intersection(FREE):
            allowed.update(FREE)
        assert "".join(sorted(allowed)) == entry["domains"][str(i + 1)]
        for x in SINGLES:
            if x not in allowed:
                audit.reject(mode, PIN | {i: x})
    verify_targets(audit, mode, PIN, texts, (44, 45), entry["pair"])
    verify_targets(audit, mode, PIN, texts, (44, 45), entry["double"], (92, 93))


def features(audit, mode, entry, pins, texts):
    base = audit.propagate(mode, pins)
    assert base is not None
    root = base[0]
    lookup = defaultdict(list)
    for i, key in enumerate(zip(*texts, strict=True)):
        lookup[key].append(i)
    fixed = {}
    extra = []
    for group in lookup.values():
        visible = [i for i in group if i in pins]
        if visible:
            x = pins[visible[0]]
            fixed.update({str(i + 1): x for i in group if i not in pins})
        elif len(group) > 1 and "groups" in entry:
            extra.append([i + 1 for i in group])
        else:
            continue
        for j in group[1:]:
            if root[group[0]] != root[j]:
                audit.reject(mode, pins, ne=(group[0], j))
    assert fixed == entry["fixed"], (audit.w, mode, fixed, entry["fixed"])
    if "groups" in entry:
        assert extra == entry["groups"]
    if pins == TRAIN:
        assert entry["held"] == {i: x for i, x in fixed.items() if int(i) - 1 in PIN}
    if pins == PIN and (audit.w == 9 or mode.endswith("_joint")):
        assert entry["questions"].keys() == QUERIES.keys()
        known = set(pins.values())
        for q, letters in QUERIES.items():
            pattern = template(letters.values(), known)
            possible = any(template((text[i] for i in letters), known) == pattern for text in texts)
            assert possible == entry["questions"][q]
            if not possible:
                audit.reject(mode, PIN | letters)
    if pins == PIN and audit.w == 9:
        domains(audit, mode, entry, texts)


def main_test(audit, results, keys, pins, counts):
    for key in keys:
        counts["grids"] += 1
        counts["digraphs"] += reencrypt(audit.c, key, audit.w, pins)
    names = EXTENDED if audit.w == 9 else ORDINARY
    assert set(results) == {p + "_" + v for p in MODES for v in names}
    for mode, entry in results.items():
        counts["settings"] += 1
        texts = [k["pt"] for k in keys if admits(k, mode)]
        if "conflict" in entry:
            assert not texts
            audit.reject(mode, pins)
            counts["excluded"] += 1
        else:
            assert texts
            features(audit, mode, entry, pins, texts)


def conflicts(audit, tag, rec, keys, counts):
    stage, w, mode = tag.split("_")
    pins = TRAIN if stage == "front" else PIN
    assert int(w) == audit.w
    left, right = repeat_list(audit.c)
    edges = left + [pair for pair in right if pair not in left]
    assert rec["edges"] == [[a + 1, b + 1] for a, b in edges]
    free = mode + "_free"
    covers = []
    for key in keys:
        counts["extra_grids"] += 1
        counts["extra_digraphs"] += reencrypt(audit.c, key, audit.w, pins)
        assert admits(key, free)
        covers.append(frozenset((a, b) for a, b in edges if key["pt"][a] == key["pt"][b]))
    cores = []
    for row in rec["minimal"]:
        core = frozenset((a - 1, b - 1) for a, b in row["edges"])
        assert sum(1 << edges.index(e) for e in core) == row["mask"]
        audit.reject(free, pins, edges=core)
        assert not any(core <= cover for cover in covers)
        assert all(any(core - {e} <= cover for cover in covers) for e in core)
        cores.append(core)
    # 極小矛盾をどれも含まない最大の集合は、すべて保存例のどれかで実現する。
    possible = {frozenset(edges)}
    for core in cores:
        after = set()
        for allowed in possible:
            if core <= allowed:
                after.update(allowed - {k} for k in core)
            else:
                after.add(allowed)
        possible = after
    assert all(any(need <= cover for cover in covers) for need in possible)
    counts["conflict_checks"] += 1


def nine_more(audit, mode, rec, keys, counts):
    for key in keys:
        counts["extra_grids"] += 1
        counts["extra_digraphs"] += reencrypt(audit.c, key, 9, PIN)
        assert admits(key, mode)
    assert rec["equal"] == any(k["pt"][34] == k["pt"][44] for k in keys)
    if not rec["equal"]:
        audit.reject(mode, PIN, edges=((34, 44),))
    if mode.endswith("_joint"):
        texts = [k["pt"] for k in keys if k["pt"][35:44] == "OURPLANST"]
        verify_targets(audit, mode, PIN | OUR, texts, (44, 45), rec["pairs"])


def check_overview(summary, details):
    expected = {q + "_" + k for q in MODES for k in EXTENDED}
    for stage, tests in summary.items():
        for mode, row in tests.items():
            selected = {
                int(w): table[mode] for w, table in details[stage].items() if "fixed" in table[mode]
            }
            assert list(selected) == row["widths"]
            forced = defaultdict(list)
            for w, rec in selected.items():
                for i, x in rec["fixed"].items():
                    forced[i + x].append(w)
            assert dict(forced) == row["forced"]
            if "questions" in row:
                assert row["questions"] == {
                    q: [w for w, item in selected.items() if item["questions"][q]] for q in QUERIES
                }
        for w, group in details[stage].items():
            for mode in MODES:
                if all("fixed" in group[mode + "_" + s] for s in ("first", "second")) and (
                    "conflict" in group[mode + "_joint"]
                ):
                    expected.add(f"{stage}_{w}_{mode}")
    return expected


def planted(record, details):
    sample = record["truth"]
    code = record["cipher"]
    w = sample["width"]
    key = sample["used"]
    rotate(code, key["pt"], sample["tables"], [AZ.index(d) for d in key["d"]], sample["odd"])
    assert reencrypt(code, key, w, PIN) == 2 and admits(key, "p3_joint")
    assert repeat_list(code) == repeat_list(CT)
    for group in details.values():
        for entry in group[str(w)].values():
            assert all(key["pt"][int(i) - 1] == x for i, x in entry["fixed"].items())
            for indices in entry.get("groups", []):
                assert len({key["pt"][i - 1] for i in indices}) == 1
            if "domains" in entry:
                assert all(key["pt"][int(i) - 1] in allowed for i, allowed in entry["domains"].items())
                assert key["pt"][44:46] in entry["double"]


def main():
    overview = load("results.json")
    assert overview["alphabet"] == AZ and overview["direction"] == "forward"
    assert (overview["row"], overview["first_column"]) == (0, 1)
    details = load("details.json.gz")
    examples = load("examples.json.gz")
    assert details["real"]["full"]["9"] == load("nine.json")
    extra = load("extras.json")
    keys = load("additional.json.gz")
    pin_sites = set(PIN)
    for group in repeat_list(CT):
        for a, b in group:
            pin_sites.update((a, b))
    all_counts = {}
    assert overview["cases"]["real"]["cipher"] == CT
    for label, sample in overview["cases"].items():
        code = sample["cipher"]
        stats = Counter()
        shots = examples[label]
        info = details[label]
        if sample["truth"]:
            planted(sample, info)
            stats["planted"] += 1
        elif label.startswith("shuffle_"):
            other = overview["cases"][label.removeprefix("shuffle_")]["cipher"]
            assert sorted(code) == sorted(other)
            assert all(code[i] == other[i] for i in pin_sites)
            assert all((AZ.index(x) - AZ.index(y)) % 2 == 0 for x, y in zip(code, other, strict=True))
        assert check_overview(sample["summary"], info) == extra[label].keys() == keys[label].keys()
        for w in range(1, 49):
            value = str(w)
            audit = Audit(code, w)
            for stage, pins in [("front", TRAIN), ("full", PIN)]:
                main_test(audit, info[stage][value], shots[stage][value], pins, stats)
            for mode, rec in extra[label].items():
                if "minimal" in rec:
                    if mode.split("_")[1] == value:
                        conflicts(audit, mode, rec, keys[label][mode], stats)
                elif w == 9:
                    nine_more(audit, mode, rec, keys[label][mode], stats)
            stats.update(audit.calls)
        assert sample["examples"] == stats["grids"]
        all_counts[label] = dict(stats)
        print(label, all_counts[label], flush=True)
    total = sum((Counter(data) for data in all_counts.values()), Counter())
    (HERE / "verification.json").write_text(
        json.dumps({"counts": all_counts, "total": dict(total)}, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
