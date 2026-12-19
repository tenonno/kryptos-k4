"""H200　語の候補を決めてから全ての列割当を判定する。"""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from time import monotonic

from experiments.anchors_shared_columns.algebra import (
    AZ,
    BLOCKS,
    COL,
    CT,
    NUM,
    PHASE,
    POS,
    ROW,
    Problem,
    W,
    build,
    split,
)
from experiments.anchors_shared_columns.run import (
    ALT,
    CUT,
    LINKS,
    POOL,
    PROTECTED,
    SINGLE,
)
from experiments.anchors_shared_columns.verify import class_of
from k4.data import CRIB_CHARS as PUBLIC

HERE = Path(__file__).resolve().parent
SEED = 20035
SCOPES = {"small": "small", "all": "nine"}
STAGES = ("base", "both", "finish", "last")


def read(folder):
    return json.loads((HERE.parent / folder / "results.json").read_text(encoding="utf-8"))


def candidates():
    base = read("anchors_gap")["trials"][0]
    other = read("anchors_endings")["trials"][0]
    assert base["cipher"] == other["cipher"] == CT
    data = {}
    for k, v in SCOPES.items():
        b = base["conditions"][v]
        assert not b["limited"] and not b["pending"]
        stages = {"base": [w + "/" for w in b["accepted"]]}
        for stage in STAGES[1:]:
            sub = other["conditions"][v][stage]
            assert not sub["capped"] and not sub["pending"]
            stages[stage] = [s + "/" + t for s, t in sub["accepted"]]
            assert all(x[:12] in b["accepted"] for x in stages[stage])
        data[k] = stages
    return data


def given(word):
    a, b = word.split("/")
    return PUBLIC | dict(enumerate(a, 34)) | dict(enumerate(b, 92))


def try_mask(p, mask, small, rng):
    st = build(p, mask, small)
    if isinstance(st, str):
        return st, None
    sample = st.sample(rng, 256)
    if sample:
        return "ok", sample
    trial, _ = split(p, mask, small, rng, st, budget=160)
    if trial is False:
        return "branches", None
    if trial:
        return "ok", trial
    sample = st.sample(rng, 3000)
    if sample:
        return "ok", sample
    from .exact import complete

    result = complete(st)
    print("exact", mask, "".join(p.given.values())[24:], result[0], flush=True)
    return result


def synthetic(rng, mask, word):
    # H191の反復位置に加えてH199の語を埋め込み、合成でも真の綴りを候補に入れる。
    fixed = given(word)
    labels = {x: (i + 1 + NUM[CT[i]]) % 2 for i, x in fixed.items()}
    assert all(labels[x] == (i + 1 + NUM[CT[i]]) % 2 for i, x in fixed.items())
    for _ in range(50000):
        plain = fixed.copy()
        for i in (50, 51):
            plain[i] = plain[i + 30] = rng.choice(AZ)
        pt = "".join(plain.get(i, rng.choice(AZ)) for i in POS)
        if len({pt[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 3:
            continue
        bits = labels.copy()
        spare = [q for q in (0, 1) for _ in range(13 - list(labels.values()).count(q))]
        rng.shuffle(spare)
        bits.update({x: spare.pop() for x in AZ if x not in bits})
        tables = []
        for _ in range(len(set(mask))):
            pool = [[x for x in AZ if bits[x] == q] for q in (0, 1)]
            for g in pool:
                rng.shuffle(g)
            tables.append("".join(pool[j % 2].pop() for j in range(26)))
        d = [rng.choice([1, 3, 23, 25]) for _ in range(W)]
        b = [2 * rng.randrange(13) + PHASE[j] for j in range(W)]

        def code(i, pt=pt, tables=tables, b=b, d=d):
            j = COL[i]
            return (tables[int(mask[j])].index(pt[i]) + b[j] + ROW[i] * d[j]) % 26

        for i, k in LINKS:
            b[COL[k]] = (b[COL[k]] + code(i) - code(k)) % 26
        c = "".join(AZ[code(i)] for i in POS)
        assert all(c[i] == c[j] and pt[i] == pt[j] for i, j in LINKS)
        if len({c[i : i + 2] for i in BLOCKS}) != len(BLOCKS) - 3:
            continue
        return c, {
            "mask": mask,
            "pt": pt,
            "odd": "".join(x for x in AZ if bits[x]),
            "alphabet": tables,
            "d": "".join(AZ[k] for k in d),
            "b": "".join(AZ[k] for k in b),
            "word": word,
        }
    raise RuntimeError(mask)


def inputs(words):
    rng = Random(SEED)
    data = {"real": CT}
    truth = {}
    first = words["small"]["both"][0]
    second = next(x for x in words["small"]["both"] if x[10:12] != first[10:12])
    for name, mask, word in (("one", SINGLE, first), ("two", ALT, second)):
        data[name], truth[name] = synthetic(rng, mask, word)
    end = max(
        34 + len(w.split("/")[0])
        for stages in words.values()
        for group in stages.values()
        for w in group
    )
    spare = sorted(set(POS) - set(PUBLIC) - PROTECTED - set(range(34, end)) - set(range(92, 97)))
    for name, c in list(data.items()):
        out = list(c)
        for i, j in zip(spare, rng.sample(spare, len(spare)), strict=True):
            out[i] = c[j]
        data[name + "_shuffle"] = "".join(out)
    return data, truth, spare


def one(c, stages, small, samples):
    rng = Random(SEED)
    started = monotonic()
    records = {}
    counts = Counter()
    for stage in STAGES:
        keys = sorted({class_of(w)[0] for w in stages[stage]})
        for key in keys:
            if key in records:
                continue
            prefix = key[:12] + "/"
            masks = POOL
            if key != prefix:
                masks = sorted(set(records[prefix]["ok"]) | set(records[prefix]["pending"]))
            p = Problem(c, given(key))
            pending = []
            ok = {}
            # 送りと表を選ぶ前に決まる矛盾を全割当に適用。
            for m, mask in enumerate(masks):
                if monotonic() - started >= 600:
                    pending.extend(masks[m:])
                    break
                status, model = try_mask(p, mask, small, rng)
                if model:
                    ok[mask] = len(samples)
                    samples.append(model)
                elif status == "pending":
                    pending.append(mask)
                elif status == "parity" and m == 0 and any(p.bits[i] != p.bits[j] for i, j in p.links):
                    counts["parity"] += len(masks)
                    break
                counts[status] += 1
            records[key] = {"ok": ok, "pending": pending}
            if stage == "base" and len(records) % 10 == 0:
                print(
                    "base",
                    len(records),
                    dict(counts),
                    round(monotonic() - started, 1),
                    flush=True,
                )
        print(
            stage,
            len(keys),
            len(samples),
            sum(len(s["pending"]) for s in records.values()),
            round(monotonic() - started, 2),
            flush=True,
        )
    return {"records": records, "visits": counts}


def common(s, t):
    if s is None:
        return t.copy()
    return {i: z for i, z in s.items() if t.get(i) == z}


def aggregate(stages, records, samples, c, small, detailed):
    output = {}
    forced = {}
    for stage, words in stages.items():
        bymask = defaultdict(list)
        selected = defaultdict(set)
        pending = 0
        proved = {}
        shared = {}
        assignments = Counter()
        for w in words:
            key, trans = class_of(w)
            rec = records[key]
            pending += len(rec["pending"])
            for mask, index in rec["ok"].items():
                bymask[mask].append(w)
                groups = ["any"]
                if mask == ALT:
                    groups.append("alternating")
                if "10" not in mask and mask != SINGLE:
                    groups.append("one_cut")
                if mask == CUT:
                    groups.append("cut6")
                if mask == SINGLE:
                    groups.append("single")
                for group in groups:
                    selected[group].add(w)
                    assignments[group] += 1
                if detailed:
                    if index not in forced:
                        st = build(Problem(c, given(key)), mask, small)
                        forced[index] = {i + 1: x for i, x in st.forced.items() if i not in PUBLIC}
                    must = {k: x.translate(trans) for k, x in forced[index].items()}
                    text = samples[index]["pt"].translate(trans)
                    example = {i + 1: z for i, z in enumerate(text) if i not in PUBLIC}
                    for group in groups:
                        proved[group] = common(proved.get(group), must)
                        shared[group] = common(shared.get(group), example)
        detail = {}
        for group, sub in selected.items():
            base = sorted({s[:12] for s in sub})
            detail[group] = {
                "words": sorted(sub),
                "unique": len(base),
                "pairs": sorted({s[10:12] for s in sub}),
                "starts": Counter(x[:5] for x in base),
                "assignments": assignments[group],
                "tails": sorted({x.split("/")[1] for x in sub if x.split("/")[1]}),
                "forced": proved.get(group),
                "common_samples": shared.get(group),
            }
        output[stage] = {
            "pending": pending,
            "masks": {k: len(v) for k, v in sorted(bymask.items())},
            "IN": sorted(k for k, v in bymask.items() if any(s[10:12] == "IN" for s in v)),
            "HA": sorted(k for k, v in bymask.items() if any(s[10:12] == "HA" for s in v)),
            "groups": detail,
        }
    return output


def simple_orders(stages):
    accepted = {}
    data = read("anchors_two_orders")["cases"]["real"]
    for kind in ("affine", "swap"):
        models = data[kind]["samples"]
        obs = {}
        for stage, words in stages.items():
            matches = {}
            for w in words:
                a, b = w.split("/")
                choices = []
                for i, m in enumerate(models):
                    pt = m["pt"]
                    s = pt[34 : 34 + len(a)] + "/" + pt[92 : 92 + len(b)]
                    if class_of(s)[0] == class_of(w)[0]:
                        choices.append(i)
                if choices:
                    matches[w] = choices
            obs[stage] = matches
        accepted[kind] = obs
    return accepted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--resume",
        action="store_true",
        help="保存済みの全条件の入力を照合し、未収録の試料から再開する",
    )
    args = parser.parse_args()
    words = candidates()
    data, truth, spare = inputs(words)
    out = {
        "seed": SEED,
        "words": words,
        "shuffle_positions": [i + 1 for i in spare],
        "cases": {},
    }
    keys = {
        "direction": "先頭から右向きに9列、行は0始まり。表の順位・初期値b・送りdは A=0。二字組は平文対の初出順に pairs、末字は last。",
        "truth": truth,
        "cases": {},
    }
    out["simple_orders"] = simple_orders(words["all"])
    if args.resume:
        prior = json.loads((HERE / "results.json").read_text(encoding="utf8"))
        examples = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
        assert all(prior[k] == v for k, v in out.items() if k != "cases")
        assert examples["truth"] == truth and set(prior["cases"]) == set(examples["cases"])
        out["cases"] = prior["cases"]
        keys["cases"] = examples["cases"]
    for name, c in data.items():
        if name in out["cases"]:
            assert out["cases"][name]["cipher"] == c
            assert all(s in out["cases"][name] for s in SCOPES)
            continue
        case = {"cipher": c}
        samples = []
        for scope in SCOPES:
            print(name, scope, flush=True)
            ans = one(c, words[scope], scope == "small", samples)
            ans["summary"] = aggregate(
                words[scope],
                ans["records"],
                samples,
                c,
                scope == "small",
                name == "real",
            )
            case[scope] = ans
            for stage, s in ans["summary"].items():
                print(
                    stage,
                    len(s["masks"]),
                    {k: v["unique"] for k, v in s["groups"].items()},
                    s["pending"],
                    flush=True,
                )
        out["cases"][name] = case
        keys["cases"][name] = {
            "pairs": "".join(dict.fromkeys(c[i : i + 2] for i in BLOCKS)),
            "last": c[-1],
            "samples": samples,
        }
        save(out, keys)


def save(out, keys):
    (HERE / "results.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf8"
    )
    text = json.dumps(keys, ensure_ascii=False, separators=(",", ":")).replace('{"mask":', '\n{"mask":')
    (HERE / "examples.json.gz").write_bytes(gzip.compress((text + "\n").encode(), mtime=0))


if __name__ == "__main__":
    main()
