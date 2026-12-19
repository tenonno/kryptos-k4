"""H223　元の向きで2方式の全97字、別の消去と元の本で全候補を検算。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path

from experiments.anchors_progression_range.verify import refute
from experiments.anchors_replication.verify import reconstruct
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
FIRST, SECOND = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
SPARE = sorted(set(AZ) - set(PUBLIC.values()))
REGIONS = [(35, 43), (35, 44), (35, 45), (35, 46), (35, 63), (1, 97)]
STATS = Counter()


def shape(text):
    diff = []
    for x in text:
        if x in SPARE and x not in diff:
            diff.append(x)
    diff.extend(x for x in SPARE if x not in diff)
    a, b = "".join(SPARE), "".join(diff)
    return text.translate(str.maketrans(b, a)), str.maketrans(a, b)


class Audit:
    def __init__(self, c, keys):
        self.keys = keys
        self.c = c
        self.used = set()
        self.cache = {}
        self.steps = None

    def reject(self, known, ne=None):
        # 此処だけ97から逆向きに添字を取り直す。位置差と刻字差から送りを直接列挙。
        label = {97 - i: z for i, z in known.items()}
        rule = True, True, self.steps
        ne = tuple(98 - i for i in ne) if ne else None
        reason = refute(self.c[::-1], 9, rule, label, ne=ne)
        STATS[reason] += 1

    def tables(self, m, full):
        odd = set(m["odd"])
        assert len(odd) == 13 and odd <= set(AZ)
        src = iter(m["B"])
        rows = []
        for j in range(9):
            names = AZ if full else sorted(set(m["pt"][j::9]))
            row = {x: AZ.index(next(src)) for x in names}
            for x in AZ:
                if x not in row:
                    row[x] = next(
                        v
                        for v in range(26)
                        if v not in row.values() and (j + 1 + v) % 2 == (x in odd)
                    )
            assert len(set(row.values())) == 26
            assert all((y + j + 1) % 2 == (x in odd) for x, y in row.items())
            rows.append(row)
        assert next(src, None) is None
        return rows

    def check(self, k, known, trans=None, front=False, full=False):
        if full:
            m = self.keys["secret"]
        else:
            self.used.add(k)
            m = self.keys["samples"][k]
        steps = list(map(AZ.index, m["d"]))
        assert len(steps) == 9 and set(steps) <= self.steps
        if k not in self.cache:
            self.cache[k] = self.tables(m, full)
        rename = trans or {}
        rows = [{x.translate(rename): v for x, v in r.items()} for r in self.cache[k]]
        t = m["pt"].translate(rename)
        assert len(t) == 97 and all(t[i] == z for i, z in known.items())
        if not front:
            assert check_cribs(t) == (24, 24)
        coded = "".join(
            AZ[(rows[i % 9][x] + (i // 9) * steps[i % 9]) % 26] for i, x in enumerate(t)
        )
        assert coded == self.c
        plain = list(dict.fromkeys(t[i : i + 2] for i in range(1, 97, 2)))
        s = self.keys["pairs"]
        enc = dict(zip(plain, [s[i : i + 2] for i in range(0, len(s), 2)], strict=True))
        assert len(set(enc.values())) == len(enc)
        first = {t[0]: self.keys["first"]}
        assert (
            first[t[0]] + "".join(enc[t[i : i + 2]] for i in range(1, 97, 2)) == self.c
        )
        STATS["renamed" if trans else "secret" if full else "original"] += 1
        return t

    def equality(self, record, known):
        if record is None:
            self.reject(known)
            return
        texts = [self.check(k, known, front=known == FIRST) for k in record["examples"]]
        links = []
        fixed = {}
        for i, j in combinations(range(97), 2):
            if i in known and j in known:
                continue
            if all(s[i] == s[j] for s in texts):
                pair = [i + 1, j + 1]
                self.reject(known, pair)
                links.append(pair)
                if i in known:
                    fixed[str(j + 1)] = known[i]
                if j in known:
                    fixed[str(i + 1)] = known[j]
        assert links == record["equal"] and fixed == record["forced"]
        if known == FIRST:
            held = {
                str(i + 1): fixed[str(i + 1)] for i in SECOND if str(i + 1) in fixed
            }
            assert (
                held == record["held"]
                and sum(SECOND[int(i) - 1] == x for i, x in held.items())
                == record["hits"]
            )

    def domains(self, row):
        for i in set(range(97)) - set(PUBLIC):
            rec = row["sites"][str(i + 1)]
            names = []
            for x in AZ:
                key, trans = shape(x)
                index = rec["keys"].get(key)
                if index is not None:
                    self.check(index, PUBLIC | {i: x}, trans)
                    names.append(x)
                elif x == key:
                    self.reject(PUBLIC | {i: x})
            assert "".join(names) == rec["letters"]
        assert {
            i: t["letters"] for i, t in row["sites"].items() if len(t["letters"]) == 1
        } == row["main"]["forced"]
        for label, rec in row["paired"].items():
            prefix = "" if label == "any" else label
            denied = set()
            words = []
            idx = list(range(39 - len(prefix), 39)) + [42, 43]
            for a, b in product(AZ, repeat=2):
                raw = prefix + a + b
                key, trans = shape(raw)
                if key in rec["keys"]:
                    self.check(
                        rec["keys"][key],
                        PUBLIC | dict(zip(idx, raw, strict=True)),
                        trans,
                    )
                    words.append(a + b)
                elif key not in denied:
                    self.reject(PUBLIC | dict(zip(idx, key, strict=True)))
                    denied.add(key)
            assert words == rec["accepted"]
        for word, options in row["extra"].items():
            for label, idx in options.items():
                known = PUBLIC.copy()
                for j in (45, 93):
                    if label in ("both", str(j)):
                        known.update(enumerate(word, j - 1))
                if idx is None:
                    self.reject(known)
                else:
                    self.check(idx, known)

    def windows(self, record, truth, texts, source):
        indices = set(range(len(texts)))
        for a, b in REGIONS:
            data = record[f"{a}-{b}"]
            groups = defaultdict(list)
            for i in sorted(indices):
                groups[texts[i][a - 1 : b]].append(i)
            indices = set()
            for part, ids in groups.items():
                known = PUBLIC | dict(enumerate(part, a - 1))
                key = data["keys"].get(str(ids[0]))
                if key is None:
                    self.reject(known)
                else:
                    self.check(key, known)
                    indices.update(ids)
            assert len(indices) == data["n"]
            assert data["matched"] == (truth in indices if truth is not None else None)
            for label, detail in data["groups"].items():
                t = [texts[i] for i in indices if source[i][0] == label]
                assert len(t) == detail["n"]
                assert Counter(s[36:39] for s in t) == detail["triples"]
                for name, start, word in (
                    ("urp", 36, "URP"),
                    ("p", 38, "P"),
                    ("s", 42, "S"),
                    ("t", 43, "T"),
                    ("st", 42, "ST"),
                ):
                    expected = (
                        sum(s.startswith(word, start) for s in t)
                        if start + len(word) <= b
                        else None
                    )
                    assert detail[name] == expected


def main():
    meta = json.loads(
        (HERE.parent / "anchors_replication" / "results.json").read_text(
            encoding="utf8"
        )
    )
    texts = reconstruct(meta)
    assert len(texts) == 1142
    trials = json.loads((HERE / "results.json").read_text(encoding="utf8"))["trials"]
    keys = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))[
        "trials"
    ]
    assert len(trials) == 16 and trials[0]["cipher"] == CT
    base = None
    for k, (info, saved) in enumerate(zip(trials, keys, strict=True)):
        print(k, dict(STATS), flush=True)
        c = info["cipher"]
        if k < len(meta["trials"]):
            s = meta["trials"][k]
            assert all(s[j] == info[j] for j in ("cipher", "truth", "origin"))
        if info["origin"].endswith("shuffle"):
            assert Counter(c) == Counter(base)
            for i, x in enumerate(c):
                if i in PUBLIC or i in (35, 39, 40, 41):
                    assert x == base[i]
                assert (AZ.index(x) - AZ.index(base[i])) % 2 == 0
        else:
            base = c
        trial = Audit(c, saved)
        for label, row in info["conditions"].items():
            assert not row["pending"]
            trial.steps = {1, 3, 23, 25} if label == "small" else set(range(1, 26, 2))
            trial.equality(row["front"], FIRST)
            trial.equality(row["main"], PUBLIC)
            if row["main"]:
                trial.domains(row)
                trial.windows(row["windows"], info["truth"], texts, meta["positions"])
            if k == 0:
                left = set(row["sites"]["43"]["letters"])
                right = set(row["sites"]["44"]["letters"])
                for key, exclude in (("any", ""), ("P", "P"), ("URP", "UP")):
                    assert set(row["paired"][key]["accepted"]) == {
                        x + y for x in left for y in right - set(exclude) if x != y
                    }
            if info["origin"] == "joint_" + label:
                t = trial.check(None, PUBLIC, full=True)
                assert (
                    t[34:44] == texts[info["truth"]][34:44]
                    and row["windows"]["35-44"]["matched"]
                )
                assert all(t[i - 1] == t[j - 1] for i, j in row["main"]["equal"])
                assert all(
                    t[int(i) - 1] in detail["letters"]
                    for i, detail in row["sites"].items()
                )
        assert trial.used == set(range(len(saved["samples"])))
        STATS["samples"] += len(trial.used)
    print(dict(STATS))
    (HERE / "verification.json").write_text(
        json.dumps(dict(STATS), indent=1, sort_keys=True) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
