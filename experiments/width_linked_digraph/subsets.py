"""各区切りの等号で生じる矛盾と、前半から66へ文字が届く最少の根拠を列挙。"""

import gzip
import json
from pathlib import Path

from k4.data import CRIB_CHARS as PUBLIC

from .model import (
    FAMILIES,
    FRONT,
    QUESTIONS,
    SEED,
    STARTS,
    Problem,
    matched,
    valid,
)
from .run import compact

HERE = Path(__file__).resolve().parent
REPEAT = QUESTIONS["repeat1"] + QUESTIONS["repeat2"]
PLANS = {"joint": REPEAT, "nine1": QUESTIONS["links1"], "nine2": QUESTIONS["links2"], "carry": REPEAT}
PROBES = [f"{i + 1}={j + 1}" for i, j in REPEAT] + ["4=24", "7=47=79", "46=60=78"]
EXTRA = QUESTIONS | {"4=24": [(3, 23)]}


class Archive:
    def __init__(self, c, bank, extra, family, p, stage, source, style="none"):
        self.c, self.bank, self.extra = c, bank, extra
        self.kept = source["proof"].copy()
        self.style = style
        self.model = Problem(c, p, *FAMILIES[family], style, FRONT if stage == "front" else PUBLIC)
        self.seed = f"{SEED}/{c}/{family}/{p}/{stage}/{style}"

    def text(self, idx):
        return (self.bank[idx - 1] if idx > 0 else self.extra[-1 - idx])["pt"]

    def get(self, state, links, not_equal=False):
        def accept(t):
            return matched(t, links) and (not not_equal or t[27] != t[65])

        for idx in self.kept:
            if accept(self.text(idx)):
                return idx
        record = state.sample(self.seed + str(links) + str(not_equal), accept)
        if not record:
            raise RuntimeError("未判定", self.seed, links)
        record["starts"] = [s for s in (0, 1) if valid(self.c, record["pt"], s)]
        self.extra.append(record)
        idx = -len(self.extra)
        self.kept.append(idx)
        return idx


def border(a, name):
    """拒否の最小集合と成立例を保存する。片方に含まれる集合を重ねて判定しない。"""
    edges = PLANS[name]
    carry = name == "carry"
    minimal = {}
    examples = {}
    processed = set()
    flags = [1 << i for i in range(len(edges))]

    def subset(code):
        return [pair for bit, pair in zip(flags, edges, strict=True) if bit & code]

    def prepare(code):
        state = a.model.prepare(subset(code))
        stop = isinstance(state, str) or (carry and state.roots[27] == state.roots[65])
        return stop, state

    def visit(code):
        if code in processed:
            return
        processed.add(code)
        if any(key & code == code for key in examples):
            return
        core = next((k for k in minimal if k & code == k), None)
        if core is None:
            stop, state = prepare(code)
            if not stop:
                idx = a.get(state, subset(code), carry)
                t = a.text(idx)
                support = sum(bit for bit, (i, j) in zip(flags, edges, strict=True) if t[i] == t[j])
                assert support & code == code
                examples[support] = idx
                return
            core = code
            for flag in flags:
                if core & flag:
                    smaller, trial = prepare(core ^ flag)
                    if smaller:
                        core ^= flag
                        state = trial
            minimal[core] = 0 if isinstance(state, str) else a.get(state, subset(core))
        for flag in flags:
            if flag & core:
                visit(code ^ flag)

    visit((1 << len(edges)) - 1)
    return {"minimal": minimal, "examples": examples}


def probe(a):
    st = a.model.prepare()
    out = {}
    for label in PROBES:
        links = EXTRA[label]
        if matched(st.roots, links):
            out[label] = "!"
        else:
            proposal = a.model.prepare(links)
            out[label] = "-" if isinstance(proposal, str) else a.get(proposal, links)
    return out


def explain(name, entry):
    out = []
    for mask, n in entry["minimal"].items():
        terms = [f"{i + 1}={j + 1}" for h, (i, j) in enumerate(PLANS[name]) if mask & (1 << h)]
        out.append({"terms": terms, "effect": "66" if n else "reject"})
    return sorted(out, key=lambda d: (len(d["terms"]), d["terms"]))


def analyze(c, tests, bank, extra):
    rows = {}
    summary = {}
    for family in ("latin_q", "free_q"):
        groups = rows[family] = {}
        report = summary[family] = {}
        for sid, stage in tests[family]["none"].items():
            p = int(sid)
            detailed = {}
            brief = {}
            for part in ("front", "full"):
                src = stage[part]
                if "reject" in src or (part == "front" and family != "latin_q"):
                    continue
                a = Archive(c, bank, extra, family, p, part, src)
                for key in ["carry"] if part == "front" else ["joint", "nine1", "nine2"]:
                    detailed[key] = border(a, key)
                    if detailed[key]["minimal"]:
                        brief[key] = explain(key, detailed[key])
            if p == 16:
                detailed["probes"] = {}
                for style in STARTS:
                    src = tests[family][style][sid]["full"]
                    if "proof" in src:
                        a = Archive(c, bank, extra, family, p, "full", src, style)
                        detailed["probes"][style] = probe(a)
                brief["probes"] = {
                    s: {k: ("+" if isinstance(v, int) else v) for k, v in g.items()}
                    for s, g in detailed["probes"].items()
                }
            if detailed:
                groups[sid] = detailed
            if brief:
                report[sid] = brief
    return rows, summary


def main():
    d = json.loads(gzip.decompress((HERE / "details.json.gz").read_bytes()))
    k = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    save = {
        "links": {key: [[i + 1, j + 1] for i, j in links] for key, links in PLANS.items()},
        "cases": {},
    }
    human = {}
    for name, entry in d["cases"].items():
        bank = k["cases"][name]["examples"]
        extra = []
        stats, brief = analyze(entry["cipher"], entry["tests"], bank, extra)
        save["cases"][name] = {"periods": stats, "extra": extra}
        aggreg = {}
        for family, styles in entry["tests"].items():
            summary = aggreg[family] = {}
            for style, periods in styles.items():
                fits = {int(p): r for p, r in periods.items() if "proof" in r["front"]}
                first = min(fits)
                summary[style] = {
                    "first": first,
                    "held": fits[first]["front"]["held"],
                    "hits": fits[first]["front"]["hits"],
                    "also_full": "proof" in fits[first]["full"],
                }
        human[name] = {"first_from_front": aggreg, "cores": brief, "new_examples": len(extra)}
        print(name, len(extra), flush=True)
    compact(HERE / "certificates.json.gz", save)
    (HERE / "subsets.json").write_text(json.dumps(human, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
