"""H257 必須の統合を起点に、名の付け替えを除いた全分割を検査する。"""

import base64
import gzip
import json
from collections import Counter, defaultdict

from experiments.width_row_mergers.input import (
    AZ,
    FRONT,
    HELD,
    HERE,
    SEED,
    STYLES,
    P,
    U,
    foundation,
    legal_rows,
    samples,
)
from experiments.width_row_mergers.kernel import (
    BYTE_TO_AZ,
    CAP,
    STATUS,
    Checker,
    compiled,
    partitions,
    pins,
)

CENTRAL = tuple(range(40, 46))
TESTS = {
    **{
        str(i) + x: {i - 1: x}
        for i, x in (
            (41, "A"),
            (42, "N"),
            (43, "S"),
            (44, "T"),
            (45, "I"),
            (46, "N"),
            (45, "H"),
            (46, "A"),
        )
    },
    **{x: dict(enumerate(x, 44)) for x in ("IN", "HA")},
    **{x: dict(enumerate(x, 40)) for x in ("ANSTIN", "ANSTHA")},
}
TITLES = ("base", *TESTS)


def coded(key):
    return key.translate(BYTE_TO_AZ).decode()


def fixed(code, key, known, candidates):
    w = len(key)
    names = {(key[i % w], code[i]): x for i, x in known.items()}
    return {i: names[key[i % w], code[i]] for i in candidates if (key[i % w], code[i]) in names}


def common_anchors(code, keys, known, positions):
    common = None
    for key in keys:
        if common is None:
            common = fixed(code, key, known, positions)
        else:
            w = len(key)
            names = {(key[i % w], code[i]): x for i, x in known.items()}
            common = {i: x for i, x in common.items() if names.get((key[i % w], code[i])) == x}
        if not common:
            break
    return common or {}


def single_merger(code, base, key, known):
    changed = []
    for label in sorted(set(key)):
        components = sorted({base[i] for i, x in enumerate(key) if x == label})
        if len(components) > 1:
            changed = [[j + 1 for j, x in enumerate(base) if x == c] for c in components]
    direct = fixed(code, key, known, U)
    prior = fixed(code, base, known, U)
    return {"merged": changed, "new": {i + 1: y for i, y in direct.items() if i not in prior}}


class Study:
    def __init__(self, engine, style, kind, code, ref, known):
        self.known = known
        self.style = style
        self.actual = kind == "actual"
        self.front = known is FRONT
        self.base = foundation(code, style, known)
        self.n = 1 + max(self.base)
        self.code = code
        self.bins = legal_rows(code, self.base, known)
        self.checker = Checker(engine, code, style)
        self.ref = ref
        self.kind = kind
        self.states = {}
        self.effort = Counter()
        self.max_tries = 0
        self.examples = {}
        self.single = {}
        self.ledger = bytearray()
        self.presets = {"base": pins(known)}
        if not self.front:
            self.presets.update({name: pins(known | word) for name, word in TESTS.items()})

    def check(self, key, preset):
        status, tries = self.checker.check(key, preset)
        self.effort[STATUS[status]] += 1
        self.max_tries = max(self.max_tries, tries)
        return status

    def remember(self, tag, key):
        self.examples[tag] = self.checker.evidence(key)

    def scan(self):
        groups = defaultdict(list)
        samples_seen = set()
        for k, pure, key in partitions(self.base, self.bins):
            groups[k, "all"].append(key)
            if pure:
                groups[k, "pure"].append(key)
            results = []
            for name, preset in self.presets.items():
                status = self.check(key, preset)
                results.append(status)
                if status == 0:
                    descriptor = (k, pure, name)
                    if descriptor not in samples_seen and (self.actual or name == "base"):
                        samples_seen.add(descriptor)
                        self.remember(f"{k}-{int(pure)}-{name}", key)
                    if self.actual and k == self.n - 1 and name == "base" and not self.front:
                        self.remember(f"merged-{coded(key)}", key)
            self.ledger.extend(results)
            self.states[key] = bytes(results)
            if self.actual and k == self.n - 1 and not self.front:
                self.single[coded(key)] = single_merger(self.code, self.base, key, self.known) | {
                    "pure": pure,
                    "status": dict(zip(self.presets, results, strict=True)),
                }
        return groups

    def collect(self, keys):
        return {
            name: dict(Counter(STATUS[self.states[key][i]] for key in keys))
            for i, name in enumerate(self.presets)
        }

    def domains(self, keys, ident):
        # 各行数のどこかに一つでも解があれば十分。非公開名は同時に改名できる。
        available = {}
        uncertain = {}
        public = sorted(set(P.values()))
        free = [x for x in AZ if x not in public]
        templates = {t: i for i, t in enumerate(TITLES)}
        for i in CENTRAL:
            passed = set()
            unknown = set()
            for x in [*public, free[0]]:
                query = str(i + 1) + x
                special = templates.get(query)
                target = pins(P | {i: x})
                doubt = False
                for key in keys:
                    if special is None:
                        status = self.check(key, target)
                    else:
                        status = self.states[key][special]
                    if status == 0:
                        passed.update(free if x == free[0] else [x])
                        if self.actual:
                            tag = f"{ident}-{query}"
                            if special is not None:
                                assert self.check(key, target) == 0
                            self.remember(tag, key)
                        doubt = False
                        break
                    doubt |= status in (8, 9)
                if doubt:
                    unknown.update(free if x == free[0] else [x])
            available[i + 1] = "".join(sorted(passed))
            if unknown:
                uncertain[i + 1] = "".join(sorted(unknown))
        return {"domains": available, "unknown": uncertain}

    def forced(self, keys, ident):
        # 代表例が全て同じ値でも、ほかの値を明示的に許して再探索する。
        open_keys = [key for key in keys if self.states[key][0] in (0, 8, 9)]
        accepted = [key for key in keys if self.states[key][0] == 0]
        positions = list(HELD) if self.front else U
        mandatory = common_anchors(self.code, open_keys, self.known, positions)
        other = {}
        unclear = []
        assert accepted
        base = self.presets["base"]
        key = accepted[0]
        assert self.check(key, base) == 0
        plain = self.checker.evidence(key)["plain"]
        for i in positions:
            letter = plain[i]
            if i in mandatory or letter not in self.known.values():
                continue
            avoid = bytearray(base)
            avoid[i] = 128 + AZ.index(letter)
            encoded = bytes(avoid)
            uncertain = False
            for key in open_keys:
                status = self.check(key, encoded)
                if status == 0:
                    if self.actual:
                        self.remember(f"{ident}-not-{i + 1}{letter}", key)
                    break
                if status in (8, 9):
                    uncertain = True
            else:
                if uncertain:
                    unclear.append(i + 1)
                else:
                    other[i] = letter
        result = {
            "direct": {i + 1: y for i, y in mandatory.items()},
            "extra": {i + 1: y for i, y in other.items()},
            "unknown": unclear,
        }
        if self.front:
            predictions = mandatory | other
            result.update(
                hit=sum(y == HELD[i] for i, y in predictions.items()),
                miss=sum(y != HELD[i] for i, y in predictions.items()),
            )
        else:
            result["shared"] = {
                i + 1: [
                    j + 1
                    for j, c in enumerate(self.code)
                    if j != i
                    and c == self.code[i]
                    and all(key[i % len(key)] == key[j % len(key)] for key in open_keys)
                ]
                for i in CENTRAL
            }
        return result

    def run(self):
        groups = self.scan()
        report = {
            "style": self.style,
            "kind": self.kind,
            "ref": self.ref,
            "code": self.code,
            "components": coded(bytes(self.base)),
            "n": self.n,
            "legal_rows": len(self.bins),
            "partitions": len(self.states),
        }
        for family in ("all", "pure"):
            levels = sorted(k for k, label in groups if label == family)
            good = [k for k in levels if any(self.states[x][0] == 0 for x in groups[k, family])]
            maybe = [k for k in levels if any(self.states[x][0] in (8, 9) for x in groups[k, family])]
            low = min(good, default=None)
            entries = {}
            for k in levels:
                keys = groups[k, family]
                row = {"candidates": len(keys), "verdicts": self.collect(keys)}
                ident = f"{family}-{k}"
                if k in good and (k == low or (not self.front and k >= self.n - 1)):
                    row["forced"] = self.forced(keys, ident)
                    if self.actual and k == low:
                        for key in keys:
                            if self.states[key][0] == 0:
                                assert self.check(key, self.presets["base"]) == 0
                                self.remember(f"minimum-{coded(key)}", key)
                if not self.front and k in good:
                    row.update(self.domains(keys, ident))
                entries[k] = row
            report[family] = {"min": low, "possible": good, "undecided": maybe, "levels": entries}
        report.update({"steps": dict(self.effort), "max_tries": self.max_tries})
        if self.single:
            report["single"] = self.single
        return report, {"status": base64.b64encode(self.ledger).decode(), "examples": self.examples}


def main():
    cases = []
    records = []
    with compiled() as engine:
        for idx, (style, kind, code, ref) in enumerate(samples()):
            row = {}
            saved = {}
            for stage, pins_here in [("front", FRONT), ("public", P)]:
                study = Study(engine, style, kind, code, ref, pins_here)
                row[stage], saved[stage] = study.run()
            cases.append(row)
            records.append(saved)
            summary = row["public"]
            if idx % 5 == 0 or kind == "actual" or summary["max_tries"] == CAP:
                print(
                    idx,
                    style,
                    kind,
                    "front",
                    row["front"]["all"]["min"],
                    "full",
                    summary["all"]["min"],
                    "partitions",
                    summary["partitions"],
                    "max",
                    summary["max_tries"],
                    flush=True,
                )
    results = {
        "seed": SEED,
        "cap": CAP,
        "alphabet": AZ,
        "direction": "forward, first phase 1",
        "styles": {k: [v[0], [s + 1 for s in v[1]]] for k, v in STYLES.items()},
        "statuses": STATUS,
        "queries": TITLES,
        "cases": cases,
    }
    raw = json.dumps(results, separators=(",", ":")).encode()
    (HERE / "details.json.gz").write_bytes(gzip.compress(raw, mtime=0))
    encoded = json.dumps(records, separators=(",", ":")).encode()
    (HERE / "examples.json.gz").write_bytes(gzip.compress(encoded, mtime=0))


if __name__ == "__main__":
    main()
