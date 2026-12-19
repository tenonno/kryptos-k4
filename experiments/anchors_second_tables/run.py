"""H228　2字目からの二字組と9列の1枚・2枚共有。"""

import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

from experiments.anchors_our_tables.run import test
from experiments.anchors_progression_range.columns import Grid, Mode
from experiments.anchors_shared_columns.algebra import NUM, Problem, build
from experiments.anchors_shared_columns.run import ALT, FIRST, POOL, SECOND, SINGLE
from experiments.anchors_shared_columns.verify import class_of
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 22835
POS = range(len(CT))
BLOCKS = range(1, len(CT), 2)
J = [(96 - j) % 9 for j in range(9)]
CUTS = ["0" * j + "1" * (9 - j) for j in range(1, 9)]
GROUPS = {"single": [SINGLE], "all": POOL[1:], "cut": CUTS, "alternating": [ALT]} | {
    f"cut{j}": [k] for j, k in enumerate(CUTS, 1)
}
LINKS = [(13, 33), (14, 34), (61, 17), (62, 18), (45, 77), (78, 46), (55, 83), (56, 84)]
FREE = sorted(set(POS) - set(PUBLIC) - set(range(34, 46)) - {i for l in LINKS for i in l})


def readings():
    meta = json.loads(
        (HERE.parent / "anchors_long_readings" / "results.json").read_text(encoding="utf8")
    )
    (base,) = [s for s in meta["trials"] if s["origin"] == "actual"]
    assert base["cipher"] == CT
    words = sorted({w for o in base["scores"].values() for k in ("leaders", "old_best") for w in o[k]})
    assert len(words) == 19 and all(len(w) == 12 for w in words)
    return words


def synthetic(rng, mask, word):
    for _ in range(50000):
        fixed = PUBLIC | dict(enumerate(word, 34))
        for i, j in LINKS:
            fixed[i] = fixed[j] = fixed.get(i, fixed.get(j, rng.choice(AZ)))
        t = "".join(fixed.get(i, rng.choice(AZ)) for i in POS)
        if len({t[i : i + 2] for i in BLOCKS}) != 44:
            continue
        q = {x: (i + 1 + NUM[CT[i]]) % 2 for i, x in PUBLIC.items()}
        spare = [b for b in (0, 1) for _ in range(13 - list(q.values()).count(b))]
        rng.shuffle(spare)
        q.update({x: spare.pop() for x in AZ if x not in q})
        alpha = []
        for _ in range(len(set(mask))):
            z = [[x for x in AZ if q[x] == b] for b in (0, 1)]
            for p in z:
                rng.shuffle(p)
            alpha.append("".join(z[i % 2].pop() for i in range(26)))
        d = [rng.choice((1, 3, 23, 25)) for _ in range(9)]
        b = [2 * rng.randrange(13) + (j + 1) % 2 for j in range(9)]

        def val(i, t=t, alpha=alpha, d=d, b=b):
            j = i % 9
            return (alpha[int(mask[j])].index(t[i]) + b[j] + (i // 9) * d[j]) % 26

        for i, j in LINKS:
            if i != 45:
                b[j % 9] = (b[j % 9] + val(i) - val(j)) % 26
        if val(45) != val(77):
            continue
        c = "".join(AZ[val(i)] for i in POS)
        assert all(c[i] == c[j] and t[i] == t[j] for i, j in LINKS)
        if len({c[i : i + 2] for i in BLOCKS}) == 44:
            return c, {
                "mask": mask,
                "alphabet": alpha,
                "odd": "".join(x for x in AZ if q[x]),
                "b": "".join(AZ[x] for x in b),
                "d": "".join(AZ[x] for x in d),
                "pt": t,
            }
    raise RuntimeError(word)


def cases(words):
    rng = Random(SEED)
    data = {"actual": CT}
    keys = {}
    for name, mask, word in (("one", SINGLE, "YOURPLANETRA"), ("two", ALT, "MOREPLANETHA")):
        assert word in words
        data[name], keys[name] = synthetic(rng, mask, word)
    for name, c in list(data.items()):
        out = list(c)
        for q in (0, 1):
            slots = [i for i in FREE if NUM[c[i]] % 2 == q]
            for i, j in zip(slots, rng.sample(slots, len(slots)), strict=True):
                out[i] = c[j]
        data[name + "_shuffle"] = "".join(out)
    return data, keys


def flip(mask):
    return "".join(mask[j] for j in J)


def restore(m):
    d = [NUM[m["d"][j]] for j in J]
    b = [(NUM[m["b"][j]] + ((96 - i) // 9) * d[i]) % 26 for i, j in enumerate(J)]
    return m | {
        "mask": flip(m["mask"]),
        "b": "".join(AZ[k] for k in b),
        "d": "".join(AZ[-k] for k in d),
        "pt": m["pt"][::-1],
    }


def related(v, given):
    groups = defaultdict(list)
    for i, z in enumerate(v):
        groups[z].append(i)
    return {
        (i, j)
        for members in groups.values()
        for i, j in combinations(members, 2)
        if i not in given or j not in given
    }


def summarize(links, known):
    forced = {}
    for i, j in sorted(links):
        if i in known:
            forced[j + 1] = known[i]
        if j in known:
            forced[i + 1] = known[j]
    row = {"fixed": forced, "same": [(i + 1, j + 1) for i, j in sorted(links)]}
    if known == FIRST:
        held = {i: x for i, x in forced.items() if i - 1 in SECOND}
        row.update(held=held, hits=sum(SECOND[i - 1] == x for i, x in held.items()))
    return row


def predictions(p, known, small, ids, samples, rng, groups=GROUPS):
    out = {}
    roots = {}
    states = {}
    for group, masks in groups.items():
        allowed = [m for m in masks if m in ids]
        if not allowed:
            continue
        lower = None
        upper = None
        for mask in allowed:
            if mask not in roots:
                st = build(p, flip(mask), small)
                states[mask] = st
                roots[mask] = related(st.roots[::-1], known)
            r = roots[mask]
            lower = r.copy() if lower is None else lower & r
            links = related(samples[ids[mask]]["pt"], known)
            upper = links if upper is None else upper & links
        assert lower <= upper
        extra = []
        for n in range(32):
            if upper == lower:
                break
            m = allowed[n % len(allowed)]
            st = states[m]
            s = st.sample(rng, 640)
            if s is None:
                continue
            new = upper & related(s["pt"][::-1], known)
            if new != upper:
                upper = new
                extra.append(len(samples))
                samples.append(restore(s))
        if upper != lower:
            from .challenge import separate

            for mask in allowed:
                while upper != lower:
                    witness = separate(states[mask], upper - lower)
                    if witness is None:
                        break
                    if witness is False:
                        break
                    extra.append(len(samples))
                    samples.append(restore(witness))
                    nxt = upper & related(samples[-1]["pt"], known)
                    assert lower <= nxt < upper
                    upper = nxt
                if upper == lower or witness is None:
                    break
            else:
                lower = upper
        missing = [(i + 1, j + 1) for i, j in sorted(upper - lower)]
        out[group] = dict(**summarize(lower, known), extra=extra, open=missing)
    return out


def measure(c, small, words, samples):
    rng = Random(SEED)
    records = {}
    totals = Counter()
    grid = Grid(c[::-1], 9)
    mode = Mode(True, True, 3 if small else 13)
    for label in ["front", "main", *dict.fromkeys(class_of(s)[0] for s in words)]:
        known = (
            FIRST
            if label == "front"
            else PUBLIC
            if label == "main"
            else PUBLIC | dict(enumerate(label, 34))
        )
        backward = {96 - i: z for i, z in known.items()}
        p = Problem(c[::-1], backward)
        pool = POOL
        if label not in ("front", "main"):
            pool = list(records["main"]["ok"]) + records["main"]["pending"]
            if grid.state(mode, backward, None, None) is None:
                pool = []
        ids = {}
        pending = []
        for mask in pool:
            status, m = test(p, flip(mask), small, rng)
            totals[status] += 1
            if m:
                ids[mask] = len(samples)
                samples.append(restore(m))
            elif status == "pending":
                pending.append(mask)
        row = records[label] = {
            "ok": ids,
            "pending": pending,
            "split": len(ids) - int(SINGLE in ids),
            "single": SINGLE in ids,
            "alternating": ALT in ids,
            "cuts": [i for i, m in enumerate(CUTS, 1) if m in ids],
        }
        if label in ("front", "main"):
            row["groups"] = predictions(p, known, small, ids, samples, rng)
            print(
                label,
                row["split"],
                row["single"],
                row["alternating"],
                row["cuts"],
                [(k, len(v["open"]), len(v["fixed"]), len(v["same"])) for k, v in row["groups"].items()],
                flush=True,
            )
        else:
            row["groups"] = predictions(p, known, small, ids, samples, Random(SEED), {"all": POOL[1:]})
    outside = {}
    for w in words:
        canonical, trans = class_of(w)
        info = records[canonical]["groups"].get("all")
        if info:
            outside[w] = {i: x.translate(trans) for i, x in sorted(info["fixed"].items())}
    common = (
        None
        if not outside
        else dict(sorted(set.intersection(*(set(o.items()) for o in outside.values()))))
    )
    return {"records": records, "counts": totals, "outside": outside, "common": common}


def main():
    words = readings()
    inputs, secret = cases(words)
    result = {"seed": SEED, "words": {s: class_of(s)[0] for s in words}, "cases": {}}
    saved = {
        "direction": "左から右に9列、初期行0、基準表alphabetの順位と初期値b・送りdはA=0。単字はfirst、2字目開始の対は平文対の初出順にpairs。",
        "secret": secret,
        "cases": {},
    }
    for name, c in inputs.items():
        samples = []
        saved["cases"][name] = {
            "samples": samples,
            "pairs": "".join(dict.fromkeys(c[i : i + 2] for i in BLOCKS)),
            "first": c[0],
        }
        case = result["cases"][name] = {"cipher": c}
        for label in ("small", "all"):
            print(name, label, flush=True)
            obj = case[label] = measure(c, label == "small", words, samples)
            print(obj["counts"], len(samples), flush=True)
            if name == "actual":
                print({w: obj["records"][class_of(w)[0]]["split"] for w in words}, flush=True)
    (HERE / "results.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
    (HERE / "examples.json.gz").write_bytes(
        gzip.compress(json.dumps(saved, ensure_ascii=False, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
