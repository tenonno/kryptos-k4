"""公開語を与える前に、刻字対の反復だけから位相の必要な一致を求める。"""

import json
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "position45_passages"
N, SEED, DRAWS = len(CT), 18045, 9999
PERIODS = range(1, 49)
MODES = ("all", "hide_four", "omit_pair")
TARGET = frozenset((44, 45, 92, 93))
FRONT, HELD = [dict(enumerate(word, start)) for start, word in sorted(CRIBS.items())]
UNKNOWN = [i for i in range(N) if i not in PUBLIC]
METRICS = ("added", "neither", "period_silent")


def repeats(ct, start, mode):
    """同じ刻字対それぞれの開始位置。公開平文と無関係に作る。"""
    skip = TARGET if mode == "hide_four" else ()
    omit = ct[32:34] if mode == "omit_pair" else ""
    groups = defaultdict(list)
    for i in range(start - 1, N - 1, 2):
        block = ct[i : i + 2]
        if i not in skip and i + 1 not in skip and block != omit:
            groups[block].append(i)
    return tuple(tuple(g) for g in groups.values() if len(g) > 1)


def phases(p, repeated):
    row = list(range(p))
    for group in repeated:
        for j in group[1:]:
            for step in (0, 1):
                a, b = row[(group[0] + step) % p], row[(j + step) % p]
                if a != b:
                    row = [a if r == b else r for r in row]
    return row


def partition(tags):
    classes = defaultdict(list)
    for i, tag in enumerate(tags):
        if tag is not None:
            classes[tag].append(i)
    return [g for g in classes.values() if len(g) > 1]


def groups(ct, p, repeated, mode):
    """鍵の行が同じで刻字も同じ位置に限り、同じ平文字としてまとめる。"""
    row = phases(p, repeated)
    hidden = TARGET if mode == "hide_four" else ()
    tags = [(row[i % p], c) if i not in hidden else None for i, c in enumerate(ct)]
    return partition(row), partition(tags)


def transfer(parts, given):
    out = {}
    for group in parts:
        known = {given[i] for i in group if i in given}
        if len(known) > 1:
            return None
        if known:
            (x,) = known
            out.update((i + 1, x) for i in group if i not in given)
    return out


def human(parts):
    return [[i + 1 for i in row] for row in parts]


def profile(ct, mode):
    blocks = repeats(ct, 1, mode)
    rows, coupled = groups(ct, 16, blocks, mode)
    _, plain = groups(ct, 16, (), mode)
    pair = [[j + s for j in g] for g in blocks for s in (0, 1)]
    record = {"repeated": human(blocks), "equal_phases": human(rows)}
    for name, classes in [("period", plain), ("pair", pair), ("joint", coupled)]:
        calls = transfer(classes, FRONT)
        held = {i: x for i, x in calls.items() if i - 1 in HELD}
        record[name] = {
            "groups": human(classes),
            "front": calls,
            "held": held,
            "hits": sum(x == HELD[i - 1] for i, x in held.items()),
            "both_public": transfer(classes, PUBLIC),
        }
    return record


def plans(ct):
    """公開位置の刻字は並べ替えの間も一定。位相の結合を評価する検査項目を用意。"""
    bad = [(i, j) for i, j in combinations(FRONT, 2) if (ct[i] == ct[j]) != (FRONT[i] == FRONT[j])]
    same = [(i, j) for i in FRONT for j in HELD if ct[i] == ct[j]]
    out = []
    for p in PERIODS:
        conflicts = [(i % p, j % p) for i, j in bad]
        if any(a == b for a, b in conflicts):
            continue
        direct = {j for i, j in same if i % p == j % p}
        matches = [(i % p, j % p, i, j) for i, j in same]
        if any(j not in direct for i, j in same):
            out.append((p, conflicts, direct, matches))
    return out


def evaluate(plan, blocks):
    """前半に矛盾せず後半に誤りもなく、通常の周期だけでは出ない的中を持つ条件。"""
    if not blocks:
        return ()
    pair_only = {
        j + s
        for g in blocks
        for s in (0, 1)
        if any(i + s in FRONT for i in g)
        for j in g
        if j + s in HELD
    }
    found = []
    for p, conflicts, direct, matches in plan:
        row = phases(p, blocks)
        if any(row[a] == row[b] for a, b in conflicts):
            continue
        added = set()
        for a, b, i, j in matches:
            if row[a] == row[b]:
                if FRONT[i] != HELD[j]:
                    break
                if j not in direct:
                    added.add(j)
        else:
            if added:
                found.append((p, len(added), bool(added - pair_only), not direct))
    return tuple(found)


def scan(ct, plan):
    cache, out = {}, {}
    for mode in MODES:
        good = []
        for start in (1, 2):
            blocks = repeats(ct, start, mode)
            if blocks not in cache:
                cache[blocks] = evaluate(plan, blocks)
            good.extend((p, start, n, strict, silent) for p, n, strict, silent in cache[blocks])
        out[mode] = good
    return out


def heldout_grid(ct):
    """実物では採点前の各条件の後半予測を、前半に矛盾した条件と併せて記録する。"""
    result = {}
    for mode in MODES:
        result[mode] = {}
        for start in (1, 2):
            blocks = repeats(ct, start, mode)
            calls = {}
            result[mode][start] = calls
            for p in PERIODS:
                row = phases(p, blocks)
                if any(
                    row[i % p] == row[j % p] and (x == y) != (ct[i] == ct[j])
                    for (i, x), (j, y) in combinations(FRONT.items(), 2)
                ):
                    calls[p] = None
                    continue
                _, parts = groups(ct, p, blocks, mode)
                calls[p] = {j: x for j, x in transfer(parts, FRONT).items() if j - 1 in HELD}
    return result


def applications(source):
    """集計とは別に、H178の実物の各英文窓から群に沿って移せる文字だけを示す。"""
    _, parts = groups(CT, 16, repeats(CT, 1, "all"), "all")
    words = {}
    for record in source["latin"].values():
        for word in record["words"]:
            start = 37 - (len(word) - 11) // 2
            words[word] = {"first": start + 1, "extra": transfer(parts, dict(enumerate(word, start)))}
    return words


def mix(ct, rng):
    out = list(ct)
    for pos, j in zip(UNKNOWN, rng.sample(UNKNOWN, len(UNKNOWN))):
        out[pos] = ct[j]
    return "".join(out)


def counts(events):
    rows = []
    for p, start, n, strict, silent in events:
        rows.append((p == 16 and start == 1, True, strict, silent))
    return {
        scope: {
            k: any((scope == "family" or r[0]) and r[j] for r in rows) for j, k in enumerate(METRICS, 1)
        }
        for scope in ("fixed", "family")
    }


def null(ct, plan, rng):
    states = {m: Counter() for m in MODES}
    hist = {m: Counter() for m in MODES}
    tally = {m: Counter() for m in MODES}
    for _ in range(DRAWS):
        result = scan(mix(ct, rng), plan)
        for mode, events in result.items():
            for scope, d in counts(events).items():
                for k, ok in d.items():
                    states[mode][scope + "_" + k] += int(ok)
            hist[mode][len(events)] += 1
            tally[mode].update((p, s) for p, s, *_ in events)
    return {
        m: {
            "counts": dict(states[m]),
            "histogram": dict(sorted(hist[m].items())),
            "by_start": {s: [tally[m][p, s] for p in PERIODS] for s in (1, 2)},
        }
        for m in MODES
    }


def main():
    rng = Random(SEED)
    trials = json.loads((SOURCE / "results.json").read_text(encoding="utf-8"))["trials"]
    assert trials[0]["ct"] == CT
    data = {"seed": SEED, "draws": DRAWS, "fixed": {"period": 16, "start": 1}, "cases": []}
    for trial, case in enumerate(trials):
        if case["origin"] not in ("actual", "latin"):
            continue
        ct = case["ct"]
        plan = plans(ct)
        row = {
            "source_trial": trial + 1,
            "profiles": {m: profile(ct, m) for m in MODES},
            "successes": scan(ct, plan),
        }
        data["cases"].append(row)
        if case["origin"] == "actual":
            row["heldout_grid"] = heldout_grid(ct)
            data["null"] = null(ct, plan, rng)
        else:
            negative = mix(ct, rng)
            row["negative"] = {"cipher": negative, "successes": scan(negative, plan)}
        print(trial + 1, row["successes"]["all"], flush=True)
    data["applications"] = applications(trials[0])
    for m in MODES:
        print(m, data["null"][m]["counts"])
    (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
