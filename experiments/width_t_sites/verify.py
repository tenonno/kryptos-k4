"""H268　偶奇の別集計、対照の別採点、右からの厳密計数と全文の再暗号化。"""

import gzip
import json
import os
from collections import Counter, defaultdict
from functools import lru_cache
from hashlib import sha256
from math import comb
from pathlib import Path
from random import Random

for variable in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

from experiments.anchors_replication.restore import ITEMS, clean_to_alpha, path
from k4.data import CRIB_CHARS as CRIB
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as A
from k4.data import check_cribs

HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "width_blind_t"


def load(name, folder=HERE):
    data = (folder / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


TABLES = {
    g: np.array(x, dtype=np.int64) for g, x in load("tables.json.gz", PRIOR).items()
}
SITES = load("locations.json")
NULL = load("results.json")
CONTROL = load("control.json")
EXACT = load("exact.json")
TT = A.index(CRIB[24])
S = 43
FREE = [i for i in range(len(CT)) if i not in CRIB]
LIMITED = [i for i in FREE if not 40 <= i < 44]
MASTER = tuple(range(-9, -3)) + tuple(range(1, 7))
SOURCE = FREE.index(S)


def interval(i):
    first = 1 + max((j for j in CRIB if j < i), default=-1)
    stop = min((j for j in CRIB if j > i), default=len(CT))
    return range(first, stop)


def visible(t, k):
    ids = interval(t)
    start = max(ids.start, t - 3)
    hidden = tuple(range(start, start + 4))
    shown = [j for j in ids if t - 3 - k <= j <= t + k and j not in hidden]
    return hidden, shown


@lru_cache(None)
def sum_over_other_axes(g, rel):
    # 二値12軸と平文26文字の軸に展開し、未観測の軸だけを合計する。
    v = TABLES[g].reshape((2,) * 12 + (26,))
    skip = tuple(i for i, offset in enumerate(reversed(MASTER)) if offset not in rel)
    return v.sum(axis=skip).reshape((-1, 26))


def lookup(rows, t, use):
    tag = np.zeros(len(rows), dtype=np.int32)
    for i in reversed(use):
        tag = 2 * tag + ((rows[:, i] & 1) == i % 2)
    return tag, tuple(i - t for i in use)


def convert(texts):
    return np.frombuffer("".join(texts).encode(), dtype=np.uint8).reshape(
        -1, len(CT)
    ) - ord(A[0])


class Guard:
    def __init__(self, visible_slots, hidden_slots):
        self.visible_slots = visible_slots
        self.hidden_slots = hidden_slots

    def __getitem__(self, i):
        assert i in self.visible_slots and i not in self.hidden_slots
        return CT[i]


def setup(scope, k):
    from .sites import detail, distribution, sites

    lists = defaultdict(list)
    guards = 0
    for j, t in enumerate(FREE):
        hidden, use = visible(t, k)
        if len(use) == 2 * k:
            lists["full"].append(j)
            if not set(use).intersection(range(40, 44)):
                lists["strict"].append(j)
        if t == hidden[-1]:
            lists["end"].append(j)
        lists["all"].append(j)
        row = SITES[scope][j]
        assert row["position"] == t + 1 and row["shown"] == [i + 1 for i in use]
        assert row["hidden"] == [i + 1 for i in hidden]

        assert detail([sites(k)[j]], Guard(use, hidden)) == [row]
        idx, offsets = lookup(convert([CT]), t, use)
        for g in TABLES:
            expected = sum_over_other_axes(g, offsets)[idx[0]]
            assert row[g]["weights"] == expected.tolist()
            assert row[g]["T"] == int(expected[TT]) / int(expected.sum())
            for name, sel in [
                ("left", [i for i in use if i < t]),
                ("right", [i for i in use if i > t]),
            ]:
                code, local = lookup(convert([CT]), t, sel)
                v = sum_over_other_axes(g, local)[code[0]]
                assert row[name] == "".join(
                    str(int(A.index(CT[i]) % 2 == i % 2)) for i in sel
                )
                assert row[g][name]["T"] == int(v[TT]) / int(v.sum())
            for i in hidden:
                for x in A:
                    test = CT[:i] + x + CT[i + 1 :]
                    assert np.array_equal(distribution(test, t, offsets, g), expected)
                    guards += 1
    for g in TABLES:
        old = load("results.json", PRIOR)[g][scope]["weights"]
        assert SITES[scope][SOURCE][g]["weights"] == old
    return lists, guards


def stats(weights):
    whole = weights.sum(axis=1)
    highest = np.maximum(weights[:, :TT].max(1), weights[:, TT + 1 :].max(1))
    return weights[:, TT] / whole, (weights[:, TT] - highest) / whole, weights.argmax(1)


def forecast(rows, k, active, g):
    values = np.full((len(rows), len(FREE)), np.nan)
    margin = values.copy()
    best = np.full(values.shape, -1, dtype=np.int8)
    for j in active:
        t = FREE[j]
        _, use = visible(t, k)
        code, rel = lookup(rows, t, use)
        prob, gap, win = stats(sum_over_other_axes(g, rel))
        values[:, j], margin[:, j], best[:, j] = prob[code], gap[code], win[code]
    return values, margin, best


def shuffled(text, which, seed):
    before = "".join(text[i] for i in which)
    after = Random(seed).sample(before, len(before))
    letters = dict(zip(which, after, strict=True))
    out = "".join(letters.get(i, x) for i, x in enumerate(text))
    assert sorted(text) == sorted(out)
    return out


def check_lead(summary, flags, ids):
    row = np.count_nonzero(flags[:, ids], axis=1)
    assert summary["number"] == row[0]
    assert summary["positions"] == [FREE[j] + 1 for j in ids if flags[0, j]]
    assert summary["null_counts"] == dict(Counter(map(str, row[1:])))
    assert summary["null_ge"] == sum(row[1:] >= row[0])


def check_rank(out, score, ids):
    actual = score[0, SOURCE]
    original = score[0, ids]
    order = sorted(original.tolist(), reverse=True)
    assert out["rank"] == [
        order.index(actual) + 1,
        len(ids) - order[::-1].index(actual),
    ]
    assert out["higher"] == [FREE[j] + 1 for j in ids if score[0, j] > actual]
    threshold = score[1:, SOURCE]
    assert out["null_ge_target"] == sum(threshold >= actual)
    assert out["null_ge_max"] == sum(np.any(score[1:, ids] >= actual, axis=1))
    assert out["null_ge_elsewhere"] == sum(
        np.any(score[1:, list(set(ids) - {SOURCE})] >= actual, axis=1)
    )
    worst = len(ids) - (score[1:, ids] < threshold[:, None]).sum(axis=1)
    assert out["null_rank_last"] == dict(Counter(map(str, worst)))
    assert out["null_rank_as_good"] == sum(worst <= out["rank"][1])


def check_real(designs):
    for strict, ids in enumerate([FREE, LIMITED]):
        casts = [shuffled(CT, ids, 2684400000 + strict + 2 * j) for j in range(9999)]
        assert (
            NULL["sha256"][str(strict)] == sha256("".join(casts).encode()).hexdigest()
        )
        trial = convert([CT] + casts)
        for k, scope, sets in designs:
            active = sets["strict" if strict else "all"]
            check = [s for s in sets if (s == "strict") == bool(strict)]
            common = np.ones((len(trial), len(FREE)), dtype=bool)
            for g in TABLES:
                p, gap, _ = forecast(trial, k, active, g)
                common &= gap > 0
                for key in check:
                    item = NULL[scope][key][g]
                    check_lead(item["lead_T"], gap > 0, sets[key])
                    check_rank(item["T"], p, sets[key])
                    check_rank(item["margin"], gap, sets[key])
            for key in check:
                check_lead(NULL[scope][key]["both"], common, sets[key])


def generate(pt, seed):
    rng = Random(seed)
    flags = {x: int(A.index(CT[i]) % 2 == i % 2) for i, x in CRIB.items()}
    rest = [x for x in A if x not in flags]
    flags.update(dict.fromkeys(rng.sample(rest, 13 - sum(flags.values())), 1))
    order = [""] * 26
    for b in (0, 1):
        order[b::2] = rng.sample([x for x in A if flags.get(x, 0) == b], 13)
    numbered = pt.translate(str.maketrans("".join(order), A))
    shift = [2 * rng.randrange(13) + 1 - i % 2 for i in range(97)]
    for i in CRIB:
        shift[i] = (A.index(CT[i]) - A.index(numbered[i])) % 26
    assert all(v % 2 != i % 2 for i, v in enumerate(shift))
    result = "".join(
        (A[v:] + A[:v])[A.index(x)] for v, x in zip(shift, numbered, strict=True)
    )
    assert all(result[j] == CT[j] for j in CRIB)
    return result


def samples():
    archive = load("samples.json.gz")
    cases = archive["cases"]
    seen = Counter()
    selected = []
    for row in load("samples.json.gz", PRIOR)["records"]:
        if seen[row[1]] < 256:
            selected.append(row[:4])
            seen[row[1]] += 1
    assert [r[:4] for r in cases] == selected
    assert len(cases) == 12288 and len(seen) == 48
    books = {}
    for doc in ITEMS:
        text = clean_to_alpha(path(doc).read_bytes().decode("utf8", errors="replace"))
        assert sha256(text.encode()).hexdigest() == doc["alpha_sha256"]
        books[doc["pg_id"]] = text
    captures = [[], [], [], []]
    groups = []
    for g, pg, start, seed, mix in cases:
        groups.append(g)
        word = list(books[pg][start - 1 : start + 96])
        for i, letter in CRIB.items():
            word[i] = letter
        pt = "".join(word)
        assert check_cribs(pt) == (24, 24)
        c = generate(pt, seed)
        captures[0].append(pt)
        captures[1].append(c)
        captures[2].append(shuffled(c, FREE, mix))
        captures[3].append(shuffled(c, LIMITED, mix + 1))
    assert archive["hashes"] == [
        sha256("".join(v).encode()).hexdigest() for v in captures
    ]
    return np.array(groups), [convert(v) for v in captures]


def check_predictions(pt, chosen, mass, idx, recorded):
    def counts(positions, answers):
        actual = pt[:, [FREE[j] for j in positions]]
        guess = chosen[:, positions]
        know = actual == TT
        same = actual == guess
        assert answers["n"] == actual.size
        assert answers["hit"] == np.count_nonzero(same)
        assert answers["T"] == np.count_nonzero(know)
        assert answers["called_T"] == np.count_nonzero(guess == TT)
        assert answers["hit_T"] == np.count_nonzero(know & same)

    counts(idx, recorded)
    counts([SOURCE], recorded["fourth"])
    out = recorded["words"]
    for word, expected in out.items():
        eligible = [i for i in idx if FREE[i] + len(word) <= interval(FREE[i]).stop]
        pos = np.array([FREE[j] for j in eligible])
        real = np.logical_and.reduce(
            [pt[:, pos + s] == A.index(x) for s, x in enumerate(word)]
        )
        calls = chosen[:, eligible] == TT
        others = (pt[:, pos] == TT) & ~real
        assert expected["eligible_positions"] == len(eligible)
        assert expected["observed"] == np.count_nonzero(real)
        assert expected["detected"] == np.count_nonzero(calls[real])
        assert expected["other_T"] == np.count_nonzero(others)
        assert expected["other_detected"] == np.count_nonzero(calls[others])
    ranks = len(idx) - (mass[:, idx] < mass[:, SOURCE, None]).sum(1)
    true = pt[:, S] == TT
    yes, no = ranks[true], ranks[~true]
    for k, values in (("true_T", yes), ("other", no)):
        freq = Counter(values.tolist())
        assert [freq[j] for j in range(1, len(idx) + 1)] == recorded["rank44"][k]
    row = recorded["detection"]
    assert row["upper_tenth_if_T"] == sum(10 * yes <= len(idx))
    assert row["upper_tenth_other"] == sum(10 * no <= len(idx))
    left = np.searchsorted(np.sort(no), yes, side="left")
    right = np.searchsorted(np.sort(no), yes, side="right")
    auc = 1 - (left + right).mean() / (2 * len(no))
    assert abs(row["auc"] - auc) < 1e-14


def check_samples(designs):
    group, (truth, cipher, mixed, fixed) = samples()
    for k, scope, sets in designs:
        for a, text in enumerate((cipher, mixed, fixed)):
            active = sets["strict" if a == 2 else "all"]
            mass = np.full((len(group), len(FREE)), np.nan)
            chosen = np.full(mass.shape, -1)
            for g in TABLES:
                r = np.flatnonzero(group != g)
                mass[r], _, chosen[r] = forecast(text[r], k, active, g)
            for name, idx in sets.items():
                if a and ((a == 2) != (name == "strict")):
                    continue
                entry = CONTROL[scope][name]["positive" if a == 0 else "negative"]
                check_predictions(truth, chosen, mass, idx, entry)
                if name == "full":
                    verify_contexts(truth, text, k, idx, entry["contexts"])


def verify_contexts(pt, text, k, idx, expected):
    totals = {name: Counter() for name in expected}
    _, ref_use = visible(S, k)
    target = lookup(convert([CT]), S, ref_use)[0][0]
    for j in idx:
        t = FREE[j]
        _, use = visible(t, k)
        pattern = lookup(text, t, use)[0]
        following = lookup(text, t, list(range(t + 1, t + 4)))[0]
        for key, mask in (
            ("same", pattern == target),
            ("HE", following % 4 == 3),
            ("HAT", following == 1),
        ):
            totals[key]["n"] += int(mask.sum())
            for word in ("T", "THE", "THAT"):
                code = np.array([A.index(x) for x in word])
                totals[key][word] += int(
                    (pt[mask, t : t + len(word)] == code).all(1).sum()
                )
    assert totals == expected


def reverse_block(block, width, ok, exclude):
    # 右端から1文字ずつ付ける。奇数の個数を次数とし、2^30進の整数に係数を格納。
    memory = (1 << (width - 1)) - 1
    states = {0: 1}
    for start in reversed(block):
        nxt = defaultdict(int)
        t = start + width // 2 + 1
        check = start + width <= block.stop and t != exclude
        for state, v in states.items():
            for bit in (0, 1):
                code = (state << 1) + bit
                if check and not ok[code]:
                    continue
                nxt[code & memory] += v << (30 if start % 2 == bit else 0)
        states = nxt
    total = sum(states.values())
    return [(total >> (30 * j)) % (1 << 30) for j in range(len(block) + 1)]


def check_exact(designs):
    odd = sum(A.index(CT[i]) % 2 for i in FREE)
    total = comb(len(FREE), odd)
    assert EXACT["odd"] == odd and EXACT["total"] == total
    blocks = list(dict.fromkeys(interval(t) for t in FREE))
    for k, scope, sets in designs:
        _, shown = visible(S, k)
        for g in TABLES:
            rec = EXACT[scope][g]
            w = sum_over_other_axes(g, tuple(i - S for i in shown))
            p, gap, _ = stats(w)
            threshold = SITES[scope][SOURCE][g]["T"]
            ok = p < threshold
            fixed = 0
            for code in np.flatnonzero(~ok).tolist():
                m = sum(int((code >> j) & 1) == i % 2 for j, i in enumerate(shown))
                fixed += comb(len(FREE) - len(shown), odd - m)
            assert rec["fixed"] == fixed
            for suffix, info in CONTROL[scope]["possible"][g].items():
                cube = np.arange(len(p)).reshape((-1, 8, 1 << k))
                ids = cube[:, int(suffix[::-1], 2), :].ravel()
                assert info["n"] == len(ids)
                assert info["min"] == min(p[ids]) and info["max"] == max(p[ids])
                assert info["T_first"] == sum(gap[ids] > 0)
                assert info["ge_44"] == sum(~ok[ids])
                assert info["gt_44"] == sum(p[ids] > threshold)
            width = 2 * k + 4
            legal = [
                bool(ok[int((bits[:k] + bits[-k:])[::-1], 2)])
                for code in range(1 << width)
                for bits in [format(code, f"0{width}b")[::-1]]
            ]
            for exclude, key in [(S, "choice_other"), (None, "choice_all")]:
                distribution = np.array([1], dtype=object)
                for j, block in enumerate(blocks):
                    counts = reverse_block(block, width, legal, exclude)
                    if exclude == S:
                        assert counts == rec["no_other_by_block"][j]
                    distribution = np.convolve(
                        distribution, np.array(counts, dtype=object)
                    )
                assert rec[key] == total - distribution[odd]


def main():
    checks = 0
    designs = []
    for k, scope in [(3, "short"), (6, "long")]:
        groups, n = setup(scope, k)
        checks += n
        designs.append((k, scope, groups))
    check_real(designs)
    check_samples(designs)
    check_exact(designs)
    report = {
        "matches": True,
        "site_distributions": 73 * 2 * 2,
        "hidden_substitutions": checks,
        "reencrypted": 12288,
        "checked_shuffles": 2 * (12288 + 9999),
        "exact_by_reverse_order": True,
    }
    (HERE / "verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )
    print(report)


if __name__ == "__main__":
    main()
