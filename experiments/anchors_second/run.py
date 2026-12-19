"""H223　2字目からの二字組と9列の進行表。対をそろえるため逆方向で構成する。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations, product
from pathlib import Path
from random import Random

from experiments.anchors_progression_range.columns import NUM, Grid, Mode
from experiments.anchors_replication.run import GROUPS, MATCH, REGIONS, windows
from experiments.anchors_shared_columns.run import FIRST, SECOND
from experiments.anchors_shared_columns.verify import class_of
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 22314
PAIRS = range(1, 97, 2)
POSITIONS = range(97)
FREE = sorted(set(POSITIONS) - set(PUBLIC))
SPARE = "".join(sorted(set(AZ) - set(PUBLIC.values())))
LABELS = sorted(set(PUBLIC.values()) | {SPARE[0]})
SCOPES = {"small": Mode(True, True, 3), "all": Mode(True, True, 13)}


def plant(texts, mode, rng):
    # 35〜44の実例と14〜15・34〜35の反復を埋める。他の偶然の反復はないものを使う。
    for _ in range(50000):
        idx = rng.randrange(len(texts))
        original = texts[idx][-1]
        fixed = (
            PUBLIC
            | dict(enumerate(original[34:44], 34))
            | {13: PUBLIC[33], 14: original[34]}
        )
        pt = "".join(fixed.get(i, rng.choice(AZ)) for i in POSITIONS)
        if len({pt[i : i + 2] for i in PAIRS}) != 47:
            continue
        q = {x: (i + 1 + NUM[CT[i]]) % 2 for i, x in PUBLIC.items()}
        extra = [v for v in (0, 1) for _ in range(13 - list(q.values()).count(v))]
        rng.shuffle(extra)
        q.update({x: extra.pop() for x in SPARE})
        cols = []
        for j in range(9):
            pools = [list(range((j + 1 + b) % 2, 26, 2)) for b in (0, 1)]
            for group in pools:
                rng.shuffle(group)
            cols.append({x: pools[q[x]].pop() for x in AZ})
        d = [rng.choice(mode.steps(9)) for _ in range(9)]
        if mode.limit == 13 and all(min(a, 26 - a) <= 3 for a in d):
            continue

        def enc(i, pt=pt, d=d, cols=cols):
            return (cols[i % 9][pt[i]] + (i // 9) * d[i % 9]) % 26

        for i in (13, 14):
            delta = (enc(i + 20) - enc(i)) % 26
            assert not delta % 2
            cols[i % 9] = {x: (y + delta) % 26 for x, y in cols[i % 9].items()}
        c = "".join(AZ[enc(i)] for i in POSITIONS)
        assert c[13:15] == c[33:35]
        if len({c[i : i + 2] for i in PAIRS}) == 47:
            return (
                c,
                idx,
                {
                    "pt": pt,
                    "d": "".join(AZ[z] for z in d),
                    "odd": "".join(x for x in AZ if q[x]),
                    "B": "".join(AZ[table[x]] for table in cols for x in AZ),
                },
            )
    raise RuntimeError(mode)


def data(meta, texts):
    rows = [(s["origin"], s["cipher"], s["truth"], None) for s in meta["trials"]]
    assert rows[0][1] == CT
    rng = Random(SEED)
    for k, m in SCOPES.items():
        c, idx, key = plant(texts, m, rng)
        rows.append(("joint_" + k, c, idx, key))
        out = list(c)
        for q in (0, 1):
            slots = [i for i in FREE if i not in MATCH and NUM[c[i]] % 2 == q]
            for i, j in zip(slots, rng.sample(slots, len(slots)), strict=True):
                out[i] = c[j]
        rows.append(("joint_shuffle", "".join(out), idx, None))
    return rows


def pack(c, w):
    # 元の向きに戻し、使用済みマスを各列で平文字順に保存する。
    t = w["pt"][::-1]
    d = [-NUM[w["d"][(96 - j) % 9]] % 26 for j in range(9)]
    table = [{} for _ in range(9)]
    for i, x in enumerate(t):
        j = i % 9
        y = AZ[(NUM[c[i]] - i // 9 * d[j]) % 26]
        assert table[j].setdefault(x, y) == y
    return {
        "pt": t,
        "d": "".join(AZ[v] for v in d),
        "odd": w["odd"],
        "B": "".join(r[x] for r in table for x in sorted(r)),
    }


def invert(given):
    return {96 - i: x for i, x in given.items()}


class Trial:
    def __init__(self, c, mode, samples, seed):
        self.grid = Grid(c[::-1], 9)
        self.c = c
        self.mode = mode
        self.samples = samples
        self.rng = Random(seed)
        self.pending = []

    def query(self, given, ne=None):
        answer = self.grid.solve(
            self.mode,
            invert(given),
            self.rng,
            [],
            ne=tuple(96 - i for i in ne) if ne else None,
        )
        if answer is None:
            self.pending.append([given, ne])
        if not answer:
            return None
        index = len(self.samples)
        self.samples.append(pack(self.c, answer))
        return index

    def equality(self, known):
        sample = self.query(known)
        if sample is None:
            return None
        ids = [sample]
        for _ in range(5):
            ids.append(self.query(known))
        assert None not in ids

        def common(i, j):
            return all(
                self.samples[k]["pt"][i] == self.samples[k]["pt"][j] for k in ids
            )

        free = sorted(set(POSITIONS) - set(known))
        links = []
        for i, j in combinations(POSITIONS, 2):
            if i in known and j in known:
                continue
            if not common(i, j):
                continue
            alt = self.query(known, (i, j))
            if alt is not None:
                ids.append(alt)
            else:
                links.append((i + 1, j + 1))
        forced = {i + 1: x for i in free for j, x in known.items() if common(i, j)}
        result = {"examples": ids, "equal": links, "forced": forced}
        if known == FIRST:
            result["held"] = {i: x for i, x in forced.items() if i - 1 in SECOND}
            result["hits"] = sum(x == SECOND[i - 1] for i, x in result["held"].items())
        return result

    def sites(self):
        result = {}
        for i in FREE:
            refs = {}
            for x in LABELS:
                index = self.query(PUBLIC | {i: x})
                if index is not None:
                    refs[x] = index
            chars = "".join(z for z in AZ if (SPARE[0] if z in SPARE else z) in refs)
            result[i + 1] = {"letters": chars, "keys": refs}
        return result

    def pairs(self, prefix):
        start = 42 if not prefix else 38 if prefix == "P" else 36
        accepted = []
        keys = {}
        done = set()
        for a, b in product(AZ, repeat=2):
            key, _ = class_of(prefix + a + b)
            if key not in done:
                done.add(key)
                given = (
                    PUBLIC
                    | dict(enumerate(key[:-2], start))
                    | dict(enumerate(key[-2:], 42))
                )
                idx = self.query(given)
                if idx is not None:
                    keys[key] = idx
            if key in keys:
                accepted.append(a + b)
        return {"keys": keys, "accepted": accepted}

    def extras(self):
        out = {}
        for label in ("IN", "HA", "RA"):
            link = {}
            for name, pos in (("45", [44]), ("93", [92]), ("both", [44, 92])):
                given = PUBLIC.copy()
                for i in pos:
                    given.update(enumerate(label, i))
                link[name] = self.query(given)
            out[label] = link
        return out

    def passages(self, texts, truth, partitions):
        remaining = set(range(len(texts)))
        result = {}
        for a, b in REGIONS:
            accepted = {}
            passed = set()
            for s, indices in partitions[a, b].items():
                if remaining.isdisjoint(indices):
                    continue
                idx = self.query(PUBLIC | dict(enumerate(s, a - 1)))
                if idx is not None:
                    accepted[indices[0]] = idx
                    passed.update(indices)
            remaining = passed
            groups = {}
            for name in GROUPS:
                ids = sorted(i for i in passed if texts[i][0] == name)
                words = [texts[i][-1] for i in ids]
                groups[name] = {
                    "n": len(ids),
                    "triples": Counter(t[36:39] for t in words),
                    "urp": sum(t[36:39] == "URP" for t in words),
                    "p": sum(t[38] == "P" for t in words),
                    "s": sum(t[42] == "S" for t in words),
                    "t": sum(t[43] == "T" for t in words) if b >= 44 else None,
                    "st": sum(t[42:44] == "ST" for t in words) if b >= 44 else None,
                }
            result[f"{a}-{b}"] = {
                "n": len(passed),
                "keys": accepted,
                "groups": groups,
                "matched": truth in passed if truth is not None else None,
            }
        return result

    def run(self, texts, truth, partitions):
        front = self.equality(FIRST)
        main = self.equality(PUBLIC)
        obj = {"front": front, "main": main}
        if main is not None:
            sites = self.sites()
            assert {
                i: x["letters"] for i, x in sites.items() if len(x["letters"]) == 1
            } == main["forced"]
            obj.update(
                sites=sites,
                paired={
                    prefix or "any": self.pairs(prefix) for prefix in ("", "P", "URP")
                },
                extra=self.extras(),
                windows=self.passages(texts, truth, partitions),
            )
        obj.update(pending=self.pending, solver=Counter(self.grid.sat))
        return obj


def main():
    meta = json.loads(
        (HERE.parent / "anchors_replication" / "results.json").read_text(
            encoding="utf8"
        )
    )
    books, texts = windows()
    assert len(books) == 48 and len(texts) == len(meta["positions"]) == 1142
    assert [list(t[:4]) for t in texts] == meta["positions"]
    partitions = {}
    for a, b in REGIONS:
        part = defaultdict(list)
        for i, t in enumerate(texts):
            part[t[-1][a - 1 : b]].append(i)
        partitions[a, b] = part
    output = {"seed": SEED, "trials": []}
    keys = {
        "direction": "左から右、初期行0。各列の使用欄を平文字順に連結した B、送り d は A=0。1字目は first、2字目からの平文対の初出順に pairs。合成の秘密鍵ではBに全欄を保存。",
        "trials": [],
    }
    for k, (origin, c, truth, planted) in enumerate(data(meta, texts)):
        print(k, origin, flush=True)
        samples = []
        blocks = {
            "samples": samples,
            "pairs": "".join(dict.fromkeys(c[i : i + 2] for i in PAIRS)),
            "first": c[0],
            "secret": planted,
        }
        row = {"origin": origin, "cipher": c, "truth": truth, "conditions": {}}
        for name, mode in SCOPES.items():
            case = Trial(c, mode, samples, SEED + k).run(texts, truth, partitions)
            row["conditions"][name] = case
            print(
                name,
                len(samples),
                case["solver"],
                len(case["pending"]),
                case["main"] and case["main"]["forced"],
                [len(w["accepted"]) for w in case.get("paired", {}).values()],
                [w["n"] for w in case.get("windows", {}).values()],
                flush=True,
            )
        output["trials"].append(row)
        keys["trials"].append(blocks)
    (HERE / "results.json").write_text(
        json.dumps(output, indent=1) + "\n", encoding="utf8"
    )
    (HERE / "examples.json.gz").write_bytes(
        gzip.compress(
            json.dumps(keys, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )


if __name__ == "__main__":
    main()
