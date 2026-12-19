"""H253　周期・区切りごとに IO の指定と追加予測を独立に評価する。"""

import gzip
import json
from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

from experiments.width_double_add.keys import samples as additive_samples
from experiments.width_linked_digraph.model import (
    FRONT,
    HELD,
    PERIODS,
    STARTS,
    Problem,
    valid,
)
from experiments.width_linked_digraph.run import inputs as linked_samples
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 25338
STAGES = {"blank": {}, "front": FRONT, "back": HELD, "all": PUBLIC}
MASKS = {"IO": {37: "I", 38: "O"}, "I-": {37: "I"}, "-O": {38: "O"}, "--": {}}
EXTRAS = {
    "ANSTIN": (41, "ANSTIN"),
    "LANSTIN": (40, "LANSTIN"),
    "AY": (41, "AY"),
    "HA": (45, "HA"),
    "PERIOD": (35, "PERIOD"),
    "INALL": (75, "INALL"),
}
WORDS = {name: MASKS["IO"] | dict(enumerate(text, j - 1)) for name, (j, text) in EXTRAS.items()}
WORDS["both_words"] = WORDS["PERIOD"] | WORDS["INALL"]
PATTERNS = ["".join(z) for z in product("IO-", "I-", "O-", "N-")]


def split(pattern):
    rules = {35: "IO", 37: "I", 38: "O", 41: "N"} if len(pattern) == 4 else {37: "I", 38: "O"}
    yes = {i: t for i, t in zip(rules, pattern, strict=True) if t != "-"}
    no = {i: rules[i] for i, t in zip(rules, pattern, strict=True) if t == "-"}
    return yes, no


def write(name, payload):
    data = json.dumps(payload, separators=(",", ":")).encode()
    (HERE / f"{name}.json.gz").write_bytes(gzip.compress(data, compresslevel=6, mtime=0))


def ciphertexts():
    linked = linked_samples()
    inputs = {
        "actual": (CT, None),
        "first16": linked["first16"],
        "second16": linked["second16"],
        "both24": additive_samples()["output"],
    }
    rng = Random(SEED)
    keep = set(PUBLIC) | {35, 37, 38, 41}
    for label, (c, _) in list(inputs.items()):
        chars = list(c)
        for tag in (0, 1):
            free = [i for i, z in enumerate(c) if i not in keep and AZ.index(z) % 2 == tag]
            for i, j in zip(free, rng.sample(free, len(free)), strict=True):
                chars[i] = c[j]
        inputs["mix_" + label] = ("".join(chars), None)
    return inputs


class Search:
    def __init__(self, c, period, stage, proofs):
        self.c = c
        self.p = period
        self.stage = stage
        self.known = STAGES[stage]
        self.proofs = proofs
        self.local = []
        self.states = {}
        self.serial = 0

    def state(self, mode, extra):
        name = (mode, tuple(sorted(extra.items())))
        if name not in self.states:
            self.states[name] = Problem(self.c, self.p, True, True, mode, self.known | extra).prepare()
        return self.states[name]

    def find(self, st, accept):
        mode = st.source.mode
        known = st.source.known
        for idx in self.local:
            proof = self.proofs[idx - 1]
            if not all(s in proof["starts"] for s in STARTS[mode]):
                continue
            text = proof["pt"]
            if all(text[j] == a for j, a in known.items()) and accept(text):
                return idx
        self.serial += 1
        seed = f"{SEED}/{self.c}/{self.p}/{self.stage}/{mode}/{self.serial}"
        proof = st.sample(seed, accept)
        if not proof:
            return None
        proof["starts"] = [s for s in (0, 1) if valid(self.c, proof["pt"], s)]
        assert all(s in proof["starts"] for s in STARTS[mode])
        self.proofs.append(proof)
        self.local.append(len(self.proofs))
        return self.local[-1]

    def realize(self, mode, extra, banned=None):
        st = self.state(mode, extra)
        if isinstance(st, str):
            return 0
        denied = banned or {}
        if any(st.fixed.get(st.roots[i]) in set(a) for i, a in denied.items()):
            return 0
        return self.find(st, lambda pt: all(pt[i] not in a for i, a in denied.items()))

    def predict(self, mode, extra):
        st = self.state(mode, extra)
        if isinstance(st, str):
            return {"reject": st}
        fixed = {i: st.fixed[t] for i, t in enumerate(st.roots) if t in st.fixed}
        names = set(fixed.values())
        known = st.source.known
        row = {"fixed": {i + 1: a for i, a in fixed.items() if i not in known}, "refs": []}
        # 未指定名は一括で変更可。指定済みの名前が偶然に一致した位置だけ反例を求める。
        pending = {}
        while not row["refs"] or pending:
            ref = self.find(
                st,
                lambda pt, pending=pending: not pending or any(pt[i] != a for i, a in pending.items()),
            )
            if not ref:
                row["pending"] = [j + 1 for j in pending]
                break
            pt = self.proofs[ref - 1]["pt"]
            if row["refs"]:
                pending = {i: a for i, a in pending.items() if pt[i] == a}
            else:
                pending = {i: a for i, a in enumerate(pt) if i not in fixed and a in names}
            row["refs"].append(ref)
        return row

    def measure(self, mode):
        # 四つの真偽のいずれかが成立する場合、指定なしの成立はその例からも保証される。
        if isinstance(self.state(mode, {}), str):
            return {"reject": self.state(mode, {})}
        out = {}
        if self.stage == "all":
            out["phrases"] = {k: self.realize(mode, w) for k, w in reversed(WORDS.items())}
            out["grid"] = {pat: self.realize(mode, *split(pat)) for pat in PATTERNS}
        out["patterns"] = {pat: self.realize(mode, *split(pat)) for pat in MASKS}
        out["claims"] = {k: self.predict(mode, spec) for k, spec in MASKS.items()}
        return out


def summary(stage, rows):
    held = {i + 1: a for i, a in PUBLIC.items() if i not in STAGES[stage]}
    stats = {}
    for mode in STARTS:
        ok = {p: d[mode] for p, d in rows.items() if "reject" not in d[mode]}
        claims = {}
        for label in MASKS:
            feasible = {
                p: d["claims"][label] for p, d in ok.items() if "reject" not in d["claims"][label]
            }
            transfer = {
                p: {j: a for j, a in z["fixed"].items() if j in held} for p, z in feasible.items()
            }
            info = {
                "allowed": list(feasible),
                "predictions": {p: d for p, d in transfer.items() if d},
                "hits": sum(held[j] == a for v in transfer.values() for j, a in v.items()),
                "misses": sum(held[j] != a for v in transfer.values() for j, a in v.items()),
            }
            if stage == "all" and label == "IO":
                info["extra"] = {
                    p: {j: a for j, a in row["fixed"].items() if j not in ok[p]["claims"]["--"]["fixed"]}
                    for p, row in feasible.items()
                }
                info["extra"] = {p: r for p, r in info["extra"].items() if r}
            claims[label] = info
        patterns = {k: [p for p, d in ok.items() if d["patterns"][k]] for k in MASKS}
        block = {"claims": claims, "patterns": patterns}
        for key, letters in [(37, "I"), (38, "O"), (37, "IO")]:
            matching = [s for s in MASKS if s[key - 37 : key - 37 + len(letters)] == letters]
            feasible = set().union(*(set(patterns[s]) for s in matching))
            violation = set().union(*(set(patterns[s]) for s in MASKS if s not in matching))
            block[letters] = {
                "required": sorted(feasible - violation),
                "impossible": sorted(ok.keys() - feasible),
            }
        if stage == "all":
            block["grid"] = {s: [p for p, r in ok.items() if r["grid"][s]] for s in PATTERNS}
            block["phrases"] = {s: [p for p, r in ok.items() if r["phrases"][s]] for s in WORDS}
        stats[mode] = block
    return stats


def study(c, bank):
    overview = {}
    detail = {}
    counts = Counter()
    for stage in STAGES:
        rows = {}
        for p in PERIODS:
            env = Search(c, p, stage, bank)
            row = rows[p] = {mode: env.measure(mode) for mode in STARTS}
            for d in row.values():
                if "reject" in d:
                    continue
                for key in ("patterns", "grid", "phrases"):
                    counts[key] += sum(v is None for v in d.get(key, {}).values())
                counts["claims"] += sum("pending" in t for t in d["claims"].values())
        detail[stage] = rows
        overview[stage] = summary(stage, rows)
        print(stage, len(bank), dict(counts), flush=True)
    return overview, detail, counts


def main():
    results = {"seed": SEED, "first_phase": 1, "direction": "forward", "alphabet": AZ, "cases": {}}
    traces = {}
    proofs = {}
    for name, (c, secret) in ciphertexts().items():
        print(name, flush=True)
        bank = []
        summary0, traces[name], counts = study(c, bank)
        codes = ["".join(dict.fromkeys(c[j : j + 2] for j in range(s, 96, 2))) for s in (0, 1)]
        proofs[name] = {"codes": codes, "single": c[-1] + c[0], "secret": secret, "examples": bank}
        results["cases"][name] = {
            "cipher": c,
            "pending": dict(counts),
            "examples": len(bank),
            "tests": summary0,
        }
        if name == "actual":
            (HERE / "actual.json").write_text(json.dumps(summary0, indent=1) + "\n", encoding="utf8")
    write("proofs", proofs)
    write("traces", traces)
    (HERE / "results.json").write_text(
        json.dumps(results, separators=(",", ":")) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
