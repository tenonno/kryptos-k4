"""H234　周期表での必須の等号と、二つの区切りの両立を全長で検査する。"""

import gzip
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC

from .model import (
    AZ,
    CT,
    FAMILIES,
    FRONT,
    HELD,
    MAX_TRIES,
    PERIODS,
    POS,
    QUESTIONS,
    SEED,
    STARTS,
    N,
    Problem,
    matched,
    unify,
    valid,
)

HERE = Path(__file__).resolve().parent
TESTS = sorted(QUESTIONS, key=lambda k: -len(QUESTIONS[k]))


def make_ct(rng, p, start):
    # 指定対と公開文字だけを固定し、後は秘密の文字順と偶奇別の加算鍵で生成する。
    phase = list(range(p))
    roots = list(POS)
    for offset in STARTS[start]:
        for i, j in QUESTIONS[f"repeat{offset + 1}"]:
            unify(phase, i % p, j % p)
            unify(roots, i, j)
    if start == "second":
        unify(roots, 45, 59)
        unify(roots, 6, 46)
    fixed = {roots[i]: x for i, x in PUBLIC.items()}
    for _ in range(20000):
        letters = fixed.copy()
        text = "".join(letters.setdefault(t, rng.choice(AZ)) for t in roots)
        alphabet = rng.sample(AZ, len(AZ))
        shifts = {r: rng.randrange(r % 2, len(AZ), 2) for r in sorted(set(phase))}
        key = [shifts[r] for r in phase]
        rows = ["".join(AZ[(alphabet.index(x) + d) % 26] for x in AZ) for d in range(26)]
        c = "".join(rows[key[i % p]][AZ.index(x)] for i, x in enumerate(text))
        if all(valid(c, text, s) == (s in STARTS[start]) for s in (0, 1)):
            return c, {
                "pt": text,
                "key": "".join(AZ[k] for k in key),
                "rows": rows,
                "odd": "".join(alphabet[::2]),
                "mode": start,
            }
    raise ValueError(start)


def inputs():
    rng = Random(SEED)
    data = {"actual": (CT, None)}
    for p, start in ((16, "first"), (16, "second"), (34, "both")):
        data[f"{start}{p}"] = make_ct(rng, p, start)
    protect = (
        set(PUBLIC) | {6, 59} | {i for s in (1, 2) for link in QUESTIONS[f"repeat{s}"] for i in link}
    )
    for name, (c, _) in list(data.items()):
        out = list(c)
        for b in (0, 1):
            where = [i for i in POS if i not in protect and AZ.index(c[i]) % 2 == b]
            for i, j in zip(where, rng.sample(where, len(where)), strict=True):
                out[i] = c[j]
        data["mix_" + name] = "".join(out), None
    return data


def equalities(tokens):
    pool = defaultdict(list)
    for i, t in enumerate(tokens):
        pool[t].append(i)
    return {pair for group in pool.values() for pair in combinations(group, 2)}


def groups(tokens, known):
    table = defaultdict(list)
    for i, t in enumerate(tokens):
        if i not in known:
            table[t].append(i + 1)
    return [s for s in table.values() if len(s) > 1]


class Session:
    def __init__(self, c, p, front, bank):
        self.c, self.p, self.front, self.bank = c, p, front, bank
        self.fixed = FRONT if front else PUBLIC
        self.local = []

    def inspect(self, family, start):
        latin, q = FAMILIES[family]
        model = Problem(self.c, self.p, latin, q, start, self.fixed)
        base = model.prepare()
        if isinstance(base, str):
            return {"reject": base}
        proof = []
        texts = []
        upper = None
        lower = equalities(base.roots)
        seed = f"{SEED}/{self.c}/{self.p}/{int(self.front)}/{family}/{start}"

        def include(idx):
            nonlocal upper
            proof.append(idx)
            text = self.bank[idx - 1]["pt"]
            texts.append(text)
            if upper is None:
                upper = equalities(text)
            elif upper != lower:
                upper = {pair for pair in upper if text[pair[0]] == text[pair[1]]}

        # 既に保存した鍵で、今回も必要な条件が全て成立すれば存在証明に使える。
        for idx in self.local:
            example = self.bank[idx - 1]
            if latin and "key" not in example or q and example["odd"] is None:
                continue
            if all(s in example["starts"] for s in STARTS[start]):
                include(idx)

        def obtain(spec, request, predicate):
            sample = spec.sample(seed + "/" + request, predicate)
            if sample is None:
                return False
            sample["starts"] = [s for s in (0, 1) if valid(self.c, sample["pt"], s)]
            assert all(s in sample["starts"] for s in STARTS[start])
            self.bank.append(sample)
            idx = len(self.bank)
            include(idx)
            self.local.append(idx)
            return True

        if not proof or start == "none":
            obtain(base, "initial", lambda _: True)
        checks = {}
        if not self.front and start == "none":
            for name in TESTS:
                links = QUESTIONS[name]
                if matched(base.roots, links):
                    checks[name] = "!"
                elif any(matched(t, links) for t in texts):
                    checks[name] = "+"
                else:
                    proposal = model.prepare(links)
                    if isinstance(proposal, str):
                        checks[name] = "-"
                    elif obtain(proposal, name, lambda t, links=links: matched(t, links)):
                        checks[name] = "+"
                    else:
                        checks[name] = "?"
        if upper is not None:
            for k in range(16):
                assert lower <= upper
                remaining = upper - lower
                if not remaining:
                    break
                if not obtain(
                    base, f"separate{k}", lambda t, test=remaining: any(t[i] != t[j] for i, j in test)
                ):
                    break
        fixed = {i: base.fixed[t] for i, t in enumerate(base.roots) if t in base.fixed}
        record = {
            "proof": proof,
            "fixed": {i + 1: x for i, x in fixed.items() if i not in self.fixed},
            "groups": groups(base.roots, fixed),
        }
        if self.front:
            predicted = {i + 1: x for i, x in fixed.items() if i in HELD}
            record.update(held=predicted, hits=sum(HELD[i - 1] == x for i, x in predicted.items()))
        if checks:
            for k, v in checks.items():
                if v == "?" and any(matched(t, QUESTIONS[k]) for t in texts):
                    checks[k] = "+"
            record["queries"] = "".join(checks[k] for k in QUESTIONS)
        if not proof or lower != upper or "?" in checks.values():
            record["pending"] = [(i + 1, j + 1) for i, j in sorted((upper or set()) - lower)]
        return record


def study(c, bank):
    trials = {key: {s: {} for s in STARTS} for key in FAMILIES}
    for p in PERIODS:
        for stage in ("front", "full"):
            job = Session(c, p, stage == "front", bank)
            for family in FAMILIES:
                for start in STARTS:
                    rec = job.inspect(family, start)
                    trials[family][start].setdefault(p, {})[stage] = rec
    return trials


def summary(trials):
    out = {}
    for family, variants in trials.items():
        result = out[family] = {}
        for name, by_period in variants.items():
            fitted = {p: r["full"] for p, r in by_period.items() if r["full"].get("proof")}
            front = {p: r["front"] for p, r in by_period.items() if r["front"].get("proof")}
            result[name] = {
                "periods": sorted(fitted),
                "front_count": len(front),
                "forecasts": sum(len(v["held"]) for v in front.values()),
                "hits": sum(v["hits"] for v in front.values()),
                "held": {p: v["held"] for p, v in front.items() if v["held"]},
                "fixed": {p: v["fixed"] for p, v in fitted.items() if p <= 48},
                "pending": [
                    (p, k) for p, r in by_period.items() for k, v in r.items() if "pending" in v
                ],
            }
            if name == "none":
                result[name]["queries"] = {
                    k: {
                        flag: [p for p, r in fitted.items() if r["queries"][j] == mark]
                        for mark, flag in (("!", "must"), ("-", "no"), ("?", "pending"))
                    }
                    for j, k in enumerate(QUESTIONS)
                }
        free, first, second, both = (
            set(result[s]["periods"]) for s in ("none", "first", "second", "both")
        )
        result["compare"] = {
            "first_only": sorted(first - second),
            "second_only": sorted(second - first),
            "separate_only": sorted((first & second) - both),
            "neither": sorted(free - first - second),
        }
    return out


def compact(path, value):
    data = json.dumps(value, separators=(",", ":")).encode()
    path.write_bytes(gzip.compress(data, compresslevel=6, mtime=0))


def main():
    meta = {
        "direction": "forward",
        "alphabet": AZ,
        "first_phase": 1,
        "limit": MAX_TRIES,
        "seed": SEED,
        "queries": {k: [[i + 1, j + 1] for i, j in v] for k, v in QUESTIONS.items()},
    }
    report = meta | {"cases": {}}
    detail = meta | {"cases": {}}
    keys = meta | {"cases": {}}
    sample = {}
    for name, (c, secret) in inputs().items():
        print(name, flush=True)
        bank = []
        rows = study(c, bank)
        stats = summary(rows)
        detail["cases"][name] = {"cipher": c, "tests": rows}
        words = ["".join(dict.fromkeys(c[i : i + 2] for i in range(s, N - 1, 2))) for s in (0, 1)]
        table = {"codes": words, "single": [c[-1], c[0]], "secret": secret}
        keys["cases"][name] = table | {"examples": bank}
        report["cases"][name] = {
            "cipher": c,
            "tests": stats,
            "examples": len(bank),
            "max_tries": max(e["trial"] for e in bank),
        }
        if name == "actual":
            sample = meta | table | {"cases": {}}
            for p in (8, 16, 20, 24, 26, 28, 30, 32, 38, 49):
                ref = {}
                for mode in STARTS:
                    row = rows["latin_q"][mode][p]["full"]
                    if row.get("proof"):
                        n = row["proof"][0]
                        ref[mode] = row | {"first_example": bank[n - 1]}
                    else:
                        ref[mode] = row
                sample["cases"][p] = ref
        for family, r in stats.items():
            print(family, {k: (len(r[k]["periods"]), len(r[k]["pending"])) for k in STARTS}, flush=True)
        print(len(bank), max(w["trial"] for w in bank), flush=True)
    compact(HERE / "details.json.gz", detail)
    compact(HERE / "witnesses.json.gz", keys)
    (HERE / "results.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf8")
    (HERE / "examples.json").write_text(json.dumps(sample, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
