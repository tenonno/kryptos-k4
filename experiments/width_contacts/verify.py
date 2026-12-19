"""H246 反復の同値閉包、全合成、資料からの主集計を別の手順で検算する。"""

import gzip
import hashlib
import json
import tempfile
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from random import Random

from experiments.anchors_replication.restore import ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import clean_to_alpha
from experiments.width_contacts.corpus import compile_scan, scan
from k4.data import CRIB_CHARS as P
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
VARIANTS = {"first16": (16, [0]), "second16": (16, [1]), "both24": (24, [0, 1])}
A = sorted(P)
U = sorted(set(range(len(CT))) - set(A))
F, H = [dict(enumerate(CRIBS[i], i)) for i in sorted(CRIBS)]
ALPHA = {x: i for i, x in enumerate(AZ)}


def groups(text, side):
    by = defaultdict(list)
    for k, pair in enumerate(zip(text[side::2], text[side + 1 :: 2], strict=False)):
        by[pair].append(k * 2 + side)
    return [g for g in by.values() if len(g) >= 2]


def endpoints(twins):
    return [(a + d, b + d) for group in twins for a, b in combinations(group, 2) for d in range(2)]


def closure(n, edges):
    # 隣接行列をビット列で保持し、Warshall 法で到達性を求める。
    reach = [1 << i for i in range(n)]
    for i, j in edges:
        reach[i % n] |= 1 << (j % n)
        reach[j % n] |= 1 << (i % n)
    for k, m in enumerate(reach):
        if m != 1 << k:
            for i, x in enumerate(reach):
                if x & (1 << k):
                    reach[i] |= m
    return reach


def blocks(labels):
    by = defaultdict(list)
    for i, x in enumerate(labels):
        by[x].append(i + 1)
    return list(by.values())


def add_public(code, pins):
    return [(u, v) for u, v in combinations(pins, 2) if (code[u], pins[u]) == (code[v], pins[v])]


def resolve(code, labels, known):
    size = len(labels)
    step = labels * (1 + len(CT) // size)
    mapping = {(step[i], code[i]): x for i, x in known.items()}
    symbols = {(step[i], x) for i, x in known.items()}
    joint = {(step[i], x, code[i]) for i, x in known.items()}
    if not len(mapping) == len(symbols) == len(joint):
        return None
    return {
        i + 1: mapping[row, x]
        for i, (row, x) in enumerate(zip(step, code, strict=False))
        if i not in known and (row, x) in mapping
    }


def matches(text, labels):
    steps = labels * (1 + len(CT) // len(labels))
    pool = {(steps[i], text[i]) for i in A}
    hits = [i + 1 for i in U if (steps[i], text[i]) in pool]
    exposed = Counter(a for a, _ in pool)
    return hits, sum(exposed[steps[i]] for i in U)


def initial(text, w, twins):
    links = endpoints(twins)
    rows = closure(w, links)
    direct = sorted({v + 1 for i, j in links for u, v in ((i, j), (j, i)) if u in P and v not in P})
    base, _ = matches(text, list(range(w)))
    lower, exposure = matches(text, rows)
    r = {
        "base": len(base),
        "L": len(lower),
        "direct": len(direct),
        "repeats": sum(map(len, twins)) - len(twins),
        "exposure": exposure,
        "R": len(set(rows)),
        "largest": max(map(int.bit_count, rows)),
    }
    return r, rows, base, lower, direct


def keyed(code, style):
    w, starts = VARIANTS[style]
    twins = [v for s in starts for v in groups(code, s)]
    metrics, rows, base, lower, direct = initial(code, w, twins)
    first = resolve(code, closure(w, endpoints(twins) + add_public(code, F)), F)
    held = {i + 1: first[i + 1] for i in H if first and i + 1 in first}
    merged = closure(w, endpoints(twins) + add_public(code, P))
    fixed = resolve(code, merged, P)
    metrics.update(
        compatible=int(fixed is not None),
        plus_R=len(set(merged)) if fixed is not None else 0,
        plus=len(fixed or {}),
        front_ok=int(first is not None),
        held=len(held),
        held_right=sum(v == H[i - 1] for i, v in held.items()),
    )
    return {
        "score": metrics,
        "pairs": [[i + 1 for i in v] for v in twins],
        "components": blocks(rows),
        "components_plus": blocks(merged),
        "base": base,
        "lower": lower,
        "direct": direct,
        "fixed": fixed,
        "holdout": held,
    }


GOALS = {style: keyed(CT, style) for style in VARIANTS}


def shuffled(original, negative):
    assert Counter(original) == Counter(negative)
    assert all(original[i] == negative[i] for i in A)
    assert all(ALPHA[original[i]] % 2 == ALPHA[negative[i]] % 2 for i in U)


def reencrypt(rec):
    w, starts = VARIANTS[rec["style"]]
    order, key = rec["alphabet"], rec["key"]
    plain, goal = rec["plain"], rec["cipher"]
    assert sorted(order) == list(AZ) and len(key) == w and check_cribs(plain) == (len(P), len(P))
    assert len(goal) == len(plain) == len(CT) and 1 <= rec["trial"] <= 10000
    # 文字表の各行を回転した文字列として作る。
    rows = []
    for phase, shift in enumerate(key, 1):
        assert 0 <= shift < len(AZ) and shift % 2 == phase % 2
        rows.append(dict(zip(order, AZ[shift:] + AZ[:shift], strict=True)))
    assert "".join(rows[i % w][x] for i, x in enumerate(plain)) == goal
    for side, outputs in zip(starts, rec["digraph"], strict=True):
        letters = plain[side : side + 96]
        keys = sorted({letters[i : i + 2] for i in range(0, 96, 2)})
        image = [outputs[i : i + 2] for i in range(0, len(outputs), 2)]
        assert len(set(image)) == len(keys)
        mapping = dict(zip(keys, image, strict=True))
        encoded = "".join(mapping[letters[i : i + 2]] for i in range(0, 96, 2))
        assert encoded == goal[side : side + 96]
        assert groups(plain, side) == groups(goal, side)
    profile = keyed(goal, rec["style"])
    assert all(plain[i - 1] == v for i, v in profile["fixed"].items())
    assert all(plain[i - 1] == v for i, v in profile["holdout"].items())
    twins = [g for s in starts for g in groups(plain, s)]
    labels = closure(w, endpoints(twins))
    assert all(key[i] == key[j] for i in range(w) for j in range(w) if labels[i] == labels[j])
    assert profile["lower"] == matches(plain, labels)[0]
    scores = profile["score"]
    scores["key_known"] = len(matches(plain, key)[0])
    scores["R_known"] = len(set(key))
    if rec["regime"] == "distinct":
        assert len(set(labels)) == len(set(key))
        assert scores["key_known"] == scores["L"] == scores["plus"]
    assert rec["score"] == scores
    shuffled(goal, rec["negative"])
    assert keyed(rec["negative"], rec["style"])["score"] == rec["negative_score"]


def check_totals(rows, totals, goal):
    counts = {k: sum(a[k] for a in rows) for k in rows[0]}
    counts["n"] = len(rows)
    counts["le"] = sum(a["L"] <= goal["L"] for a in rows)
    valid = [a for a in rows if a["compatible"]]
    counts["plus_le"] = sum(a["plus"] <= goal["plus"] for a in valid)
    counts["plus_gt_L"] = sum(a["plus"] > a["L"] for a in valid)
    counts["comp_L"] = sum(a["L"] for a in valid)
    assert counts == totals


def check_encrypted():
    data = json.loads(gzip.decompress((HERE / "samples.json.gz").read_bytes()))
    results = json.loads((HERE / "results.json").read_text())
    assert results["actual"] == json.loads(json.dumps(GOALS)) and not results["failures"]
    by_book = defaultdict(list)
    old = HERE.parent / "width_markov"
    legacy = json.loads(gzip.decompress((old / "samples.json.gz").read_bytes()))["bank"]
    for x, record in zip(legacy, data["bank"][:144], strict=True):
        assert x.items() <= record.items()
    known = json.loads((old / "results.json").read_text())
    for rec in data["bank"]:
        reencrypt(rec)
        if rec["regime"] == "H243":
            old_score = known["controls"][rec["style"]]["data"][rec["index"]]
            assert (
                json.loads(json.dumps(keyed(rec["cipher"], rec["style"])["fixed"])) == old_score["fixed"]
            )
        else:
            by_book[rec["pg_id"]].append(rec)
    assert len(data["actual_shuffled"]) == 999
    for neg in data["actual_shuffled"]:
        shuffled(CT, neg)
    for style in VARIANTS:
        check = results["totals"][style]
        g = GOALS[style]["score"]
        assert known["actual"][style]["fixed"] == results["actual"][style]["fixed"]
        check_totals(
            [keyed(n, style)["score"] for n in data["actual_shuffled"]], check["actual_shuffled"], g
        )
        for regime in ["H243", "replacement", "distinct"]:
            sample = [x for x in data["bank"] if x["style"] == style and x["regime"] == regime]
            assert len(sample) == (48 if regime == "H243" else 384)
            check_totals([x["score"] for x in sample], check[regime]["positive"], g)
            check_totals([x["negative_score"] for x in sample], check[regime]["negative"], g)
    print("checked 2448 full encryptions and 3447 shuffles", flush=True)
    return by_book


TARGET_PAIRS = [groups(CT, j) for j in range(2)]
EXPECTED = [sorted(map(len, side)) for side in TARGET_PAIRS]
PUBLIC_LINKS = add_public(CT, P)
CONFLICT = [(i, j) for i, j in combinations(A, 2) if (P[i] == P[j]) != (CT[i] == CT[j])]


def natural(text, style, ties, pinned):
    w, _ = VARIANTS[style]
    summary, rows, *_ = initial(text, w, ties)
    target = GOALS[style]
    obs = target["score"]
    compatible = False
    augmented = nr = 0
    if pinned:
        merged = closure(w, endpoints(ties) + PUBLIC_LINKS)
        compatible = all(merged[i % w] != merged[j % w] for i, j in CONFLICT)
        if compatible:
            augmented = len(matches(text, merged)[0])
            nr = len(set(merged))
    low = summary["L"] <= obs["L"]
    same = sorted(map(len, target["components"])) == sorted(map(len, blocks(rows)))
    right = summary["direct"] == obs["direct"]
    same_r = compatible and nr == obs["plus_R"]
    summary.update(
        n=1,
        le=int(low),
        same_layout=int(ties == [[i - 1 for i in g] for g in target["pairs"]]),
        compatible=int(compatible),
        plus=augmented,
        plus_le=int(compatible and augmented <= obs["plus"]),
        plus_R=nr,
        R_ge=int(summary["R"] >= obs["R"]),
        exposure_le=int(summary["exposure"] <= obs["exposure"]),
        equal=int(summary["L"] == obs["L"]),
        saturated=int(summary["R"] == 2),
        comp_le=int(compatible and low),
        same_plus_R=int(same_r),
        same_plus_le=int(same_r and augmented <= obs["plus"]),
        comp_direct_sizes=int(compatible and same and right),
    )
    return summary, same


def count_window(acc, text, case, full=False, slide=False):
    gs = [groups(text, s) for s in range(2)]
    same = [sorted(map(len, x)) == goal for x, goal in zip(gs, EXPECTED, strict=True)]
    pinned = case in ("pinned", "unknown_shuffled")
    for style, (_, starts) in VARIANTS.items():
        m = all(same[j] for j in starts)
        if not full and not m:
            continue
        obs = GOALS[style]["score"]
        ties = [v for j in starts for v in gs[j]]
        row, same_sizes = natural(text, style, ties, pinned)
        if full:
            acc[case, style, "all"].update(row)
        if not m:
            continue
        buckets = ["M"]
        if row["R"] == obs["R"]:
            buckets.append("MR")
            if row["direct"] == obs["direct"]:
                buckets.append("MR_direct")
            if row["largest"] == obs["largest"]:
                buckets.append("MR_max")
            if same_sizes:
                buckets.append("MR_sizes")
        for kind in buckets:
            if full or not slide:
                acc[case, style, kind].update(row)
            if slide:
                acc["slide" if case == "pinned" else "slide_shuffled", style, kind].update(row)


def shuffled_ids(ids, state):
    mask = (1 << 64) - 1
    order = {}
    for i in range(len(ids) - 1, 0, -1):
        state = (state + 0x9E3779B97F4A7C15) & mask
        a = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & mask
        b = ((a ^ (a >> 27)) * 0x94D049BB133111EB) & mask
        j = ((b ^ (b >> 31)) * (i + 1)) >> 64
        left, right = ids[i], ids[j]
        order[left], order[right] = order.get(right, right), order.get(left, left)
    return order


PLANS = {}
for name, (_, sides) in VARIANTS.items():
    equality = closure(97, endpoints([g for j in sides for g in TARGET_PAIRS[j]]))
    PLANS[name] = [[i - 1 for i in row] for row in blocks(equality) if len(row) >= 2]


def count_copies(acc, text, state, disjoint, negative):
    extra = "_shuffled" if negative else ""
    for k, (style, (_, starts)) in enumerate(VARIANTS.items()):
        tmp = list(text)
        for block in PLANS[style]:
            seed = state ^ ((k * 128 + min(block) + 1) << 51)
            choices = [P[i] for i in block if i in P]
            character = (
                choices[0] if choices else text[shuffled_ids(block, seed).get(min(block), min(block))]
            )
            for i in block:
                tmp[i] = character
        if all(groups(tmp, j) == TARGET_PAIRS[j] for j in starts):
            row, _ = natural(tmp, style, [g for j in starts for g in TARGET_PAIRS[j]], True)
            if disjoint:
                acc["projected" + extra, style, "exact"].update(row)
            acc["projected_slide" + extra, style, "exact"].update(row)


def compare_counts(expected, totals, main_only=False):
    for case, bank in expected.items():
        if main_only and case not in ("pinned", "unknown_shuffled"):
            continue
        for style, data in bank.items():
            for bucket, goal in data.items():
                if main_only and bucket == "all":
                    continue
                key = (case, style, bucket)
                actual = totals[key]
                assert actual == Counter(goal), (key, actual, goal)


def count_excerpt(exe, text, seed):
    result = scan(exe, text, seed)
    acc = defaultdict(Counter)
    for offset in range(len(text) - 96):
        state = seed ^ (offset * 2)
        raw = text[offset : offset + 97]
        disjoint = offset % 97 == 0
        pins = [P.get(i, x) for i, x in enumerate(raw)]
        if disjoint:
            count_window(acc, raw, "raw", full=True)
            for case, part in [("front", F), ("back", H)]:
                subset = [part.get(i, x) for i, x in enumerate(raw)]
                count_window(acc, subset, case, full=True)
            mix = shuffled_ids(A, state ^ 1)
            count_window(acc, [pins[mix.get(i, i)] for i in range(97)], "pins_shuffled", full=True)
        mix = shuffled_ids(U, state)
        negative = [pins[mix.get(i, i)] for i in range(97)]
        count_window(acc, pins, "pinned", full=disjoint, slide=True)
        count_window(acc, negative, "unknown_shuffled", full=disjoint, slide=True)
        count_copies(acc, pins, state, disjoint, False)
        count_copies(acc, negative, state, disjoint, True)
    compare_counts(result, acc)


def book_check(entry, saved, exe, examples, rng):
    assert all(v == entry[k] for k, v in saved.items() if k not in ("seed", "data"))
    source = clean_to_alpha(path(entry).read_bytes().decode("utf8", errors="replace"))
    assert len(source) == saved["alpha_len"]
    assert hashlib.sha256(source.encode()).hexdigest() == saved["alpha_sha256"]
    seed = (entry["pg_id"] << 32) + 24616
    assert seed == saved["seed"]
    selected = {1 + 97 * k for k in rng.sample(range(len(source) // 97), 8)}
    assert len(examples) == 8 * 3 * 2
    assert {x["start"] for x in examples} == selected
    for rec in examples:
        src = source[rec["start"] - 1 : rec["start"] + 96]
        assert all(rec["plain"][i] == src[i] for i in U)
    # 主検査は48冊全ての非重複窓で、反復多重度一致以降を別計算する。
    acc = defaultdict(Counter)
    for offset in range(0, len(source) - 96, 97):
        pins = [P.get(i, x) for i, x in enumerate(source[offset : offset + 97])]
        count_window(acc, pins, "pinned")
        order = shuffled_ids(U, seed ^ (2 * offset))
        neg = [pins[order.get(i, i)] for i in range(97)]
        count_window(acc, neg, "unknown_shuffled")
    compare_counts(saved["data"], acc, main_only=True)
    # 全条件、1字刻み、追補の複写は各冊の先頭388字で照合。
    count_excerpt(exe, source[:388], seed)


def main():
    samples = check_encrypted()
    rng = Random(24616)
    books = json.loads(gzip.decompress((HERE / "books.json.gz").read_bytes()))
    summary = json.loads((HERE / "corpus.json").read_text())
    with tempfile.TemporaryDirectory(prefix="k4_h246_check_") as folder:
        exe = compile_scan(folder)
        for i, (entry, saved) in enumerate(zip(ITEMS, books, strict=True), 1):
            book_check(entry, saved, exe, samples[entry["pg_id"]], rng)
            if i % 8 == 0:
                print(i, "books checked", flush=True)
    for split, totals in summary["groups"].items():
        collection = [b for b in books if b["split"] == split]
        assert len(collection) == totals["books"] == 24
        assert totals["disjoint"] == sum(b["alpha_len"] // 97 for b in collection)
        assert totals["n_slide"] == sum(b["alpha_len"] - 96 for b in collection)
        for case in books[0]["data"]:
            for style in VARIANTS:
                for subset, goal in totals[case][style].items():
                    expected = [b["data"][case][style][subset] for b in collection]
                    assert goal == {k: sum(b[k] for b in expected) for k in goal}
    print("verified all primary statistics, sliding-window subsets and stored totals")


if __name__ == "__main__":
    main()
