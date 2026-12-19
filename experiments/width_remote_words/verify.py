"""H235　全合成の照合、片側補完の直接和、粒子の複製を使わない独立検算。"""

import gzip
import json
import math
import os
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import pairwise, product
from pathlib import Path
from random import Random

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import numpy as np

from experiments.anchors_pair_weight.direct import PAIRS, Direct
from experiments.anchors_replication.restore import ITEMS, clean_to_alpha, path
from experiments.anchors_words.run import read_books
from k4.data import CRIB_CHARS as PUB
from k4.data import K4_CIPHERTEXT, check_cribs
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
MASKS = {"blind": set(range(34, 46)), "edges": set(range(35, 45))}
SEED = 23514
N = len(K4_CIPHERTEXT)
B = len(AZ)
M = B * B
DRAW = 8192
REPS = 64


def check_trials():
    ex = json.loads(gzip.decompress((HERE / "examples.json.gz").read_bytes()))
    assert (
        ex["alphabet"] == AZ
        and ex["initial_state"] == "stateless"
        and ex["first_position"] == 1
    )
    trials = ex["trials"]
    assert len(trials) == 2 and len(trials[0]) == len(trials[1]) == 768
    src = defaultdict(list)
    for a, b in zip(*trials, strict=True):
        assert a["source"] == b["source"] and a["plaintext"] == b["plaintext"]
        book, start = a["source"]
        src[book].append((start - 1, a["plaintext"]))
        for phase, e in enumerate((a, b)):
            assert e["direction"] == "forward" and e["start"] == phase + 1
            pt = e["plaintext"]
            assert check_cribs(pt) == (len(PUB), len(PUB))
            enc = e["pairs"]
            key = dict(
                zip(PAIRS, [enc[i : i + 2] for i in range(0, len(enc), 2)], strict=True)
            )
            assert set(key.values()) == set(PAIRS)
            single = dict(zip(AZ, e["singleton"], strict=True))
            assert set(single.values()) == set(AZ)
            core = "".join(key[pt[i : i + 2]] for i in range(phase, N - 1, 2))
            ct = single[pt[0]] + core if phase else core + single[pt[-1]]
            assert ct == e["cipher"] and all(ct[k] == K4_CIPHERTEXT[k] for k in PUB)
    for record in ITEMS:
        source = clean_to_alpha(
            path(record).read_bytes().decode("utf8", errors="replace")
        )
        assert sha256(source.encode()).hexdigest() == record["alpha_sha256"]
        rows = src[record["pg_id"]]
        assert len(rows) == 16 and all(y[0] - x[0] >= N for x, y in pairwise(rows))
        for i, pt in rows:
            assert all(pt[j] == source[i + j] for j in range(N) if j not in PUB)
    assert len(src) == 48
    return trials


def check_masks(name, result, trials):
    skip = MASKS[name]
    slots = sorted(set(range(N)) - skip - set(PUB))
    rng = Random(SEED + (1 if name == "blind" else 2))

    def observe(ct):
        return "".join("?" if i in skip else ct[i] for i in range(N))

    def reorder(ct):
        changes = dict(zip(slots, rng.sample(slots, len(slots)), strict=True))
        s = "".join(ct[changes.get(i, i)] for i in range(N))
        assert Counter(s) == Counter(ct)
        assert all(s[i] == "?" for i in skip)
        assert all(s[i] == K4_CIPHERTEXT[i] for i in PUB)
        return s

    real = observe(K4_CIPHERTEXT)
    data = {"real": [real], "real_null": [reorder(real) for _ in range(1999)]}
    for d, rows in enumerate(trials, 1):
        data[f"start{d}"] = [observe(x["cipher"]) for x in rows]
        data[f"null{d}"] = [reorder(t) for t in data[f"start{d}"]]
    assert {
        k: sha256("".join(v).encode()).hexdigest() for k, v in data.items()
    } == result["sha256"]
    counts = Counter()
    for group, rows in data.items():
        obs = Counter()
        for ct in rows:
            repeated = 0
            for phase in range(2):
                complete = [
                    ct[i : i + 2]
                    for i in range(phase, N - 1, 2)
                    if "?" not in ct[i : i + 2]
                ]
                repeated += len(complete) - len(set(complete))
            obs[repeated] += 1
        if group == "real":
            assert obs == {result["sparse_limit"]: 1}
        else:
            assert {str(k): v for k, v in obs.items()} == result["groups"][group][
                "repeats_total"
            ]
        counts[group] += len(rows)
    return real, counts


def independent(phase, ct, counts):
    # 676通りの片側補完を直接試し、H221の多項式版で手元の照合用の値を得る。
    check = Direct(phase, PUB, counts)
    removed = [i for i in check.starts if ct[i : i + 2] == "??"]
    check.starts = tuple(i for i in check.starts if i not in removed)
    check.norm //= sum(counts) ** len(removed)
    missing = [i + k for i in check.starts for k in range(2) if ct[i + k] == "?"]

    def completed(chars):
        t = list(ct)
        for i, x in zip(missing, chars, strict=True):
            t[i] = x
        return "".join(t)

    full = sum(
        check.terms(completed(chars))[0] for chars in product(AZ, repeat=len(missing))
    )
    return float(
        full * B ** (N - ct.count("?") - len(PUB) - 1) / check.public
    ), check.public


def table(full, partial):
    # 未使用・既存の平文対の全場合について、可能な出力列を直接数える。
    m = len(full)
    lut = np.zeros((m + 1, m + 1, 2))
    if not partial:
        return lut
    assert len(partial) == 2
    for a, b in product(AZ, repeat=2):
        x = partial[0].replace("?", a)
        y = partial[1].replace("?", b)
        i = full.index(x) if x in full else m
        j = full.index(y) if y in full else m
        lut[i, j, int(x == y)] += 1 / math.perm(M - m, len({x, y} - set(full)))
    return lut


def laws(counts):
    freq = np.array(counts).reshape(B, B)
    total = freq.sum(axis=1)
    return np.vstack((freq / total[:, None], total / total.sum()))


class Proposal:
    """既出平文対を先に除き、許された対から抽出。ロシアンルーレットや複製は行わない。"""

    def __init__(self, law, i, mask):
        w = np.zeros((B + 1, M))
        for j, a in enumerate(AZ):
            if mask[0] not in ("?", a):
                continue
            for k, b in enumerate(AZ):
                if mask[1] not in ("?", b):
                    continue
                x = 1 if i in PUB else law[:, j]
                y = 1 if i + 1 in PUB else law[B if i in PUB else j, k]
                w[:, j * B + k] = x * y
        self.w = w
        self.total = w.sum(axis=1)
        self.cum = np.cumsum(w, axis=1) / self.total[:, None]
        self.cum[:, -1] = 1.0
        self.cum = (self.cum + np.arange(B + 1)[:, None]).ravel()

    def pick(self, prev, rng):
        return (
            np.searchsorted(self.cum, prev + rng.random(len(prev)), side="right")
            - prev * M
        )


def estimate(phase, ct, law, pinned, seed):
    starts = list(range(phase, N - 1, 2))
    complete = [i for i in starts if "?" not in ct[i : i + 2]]
    ids = list(dict.fromkeys(ct[i : i + 2] for i in complete))
    semi = [i for i in starts if ct[i : i + 2].count("?") == 1]
    lut = table(ids, [ct[i : i + 2] for i in semi])
    places = defaultdict(list)
    for i in complete:
        places[ct[i : i + 2]].append(i)
    fixed = {}
    masks = {i: "".join(PUB.get(i + d, "?") for d in (0, 1)) for i in starts}
    for y, idx in places.items():
        mask = "".join(
            next((PUB[i + k] for i in idx if i + k in PUB), "?") for k in (0, 1)
        )
        for i in idx:
            masks[i] = mask
        if "?" not in mask:
            fixed[y] = PAIRS.index(mask)
    plans = {i: Proposal(law, i, masks[i]) for i in starts}
    d = len(ids)
    scale = B ** (N - ct.count("?") - len(PUB) - 1) / (math.perm(M, d) * pinned)
    scale = float(scale)
    rng = np.random.default_rng(seed)
    idx = np.arange(DRAW)
    summary = []
    for _ in range(REPS):
        text = np.zeros((N, DRAW), dtype=np.int64)
        weight = np.ones(DRAW)
        done = {y: np.full(DRAW, z) for y, z in fixed.items()}
        used = np.zeros((DRAW, M), dtype=bool)
        used[:, list(fixed.values())] = True
        if phase:
            text[0] = rng.choice(B, p=law[B], size=DRAW)
        for i in starts:
            key = ct[i : i + 2]
            prev = np.full(DRAW, B) if not i or i - 1 in PUB else text[i - 1]
            q = plans[i]
            if key in done:
                zz = done[key]
                weight *= q.w[prev, zz]
            else:
                zz = q.pick(prev, rng)
                correction = q.total[prev]
                if i in complete:
                    # 当たり規則を先に固定し、衝突時には許された対が出るまで抽出する。
                    for old in done.values():
                        correction -= q.w[prev, old]
                    while (bad := np.flatnonzero(used[idx, zz])).size:
                        zz[bad] = q.pick(prev[bad], rng)
                    used[idx, zz] = True
                    done[key] = zz
                weight *= correction
            text[i], text[i + 1] = np.divmod(zz, B)
        if semi:
            mapped = []
            values = []
            for i in semi:
                z = text[i] * B + text[i + 1]
                v = np.full(DRAW, d)
                for k, token in enumerate(ids):
                    v[z == done[token]] = k
                mapped.append(v)
                values.append(z)
            weight *= lut[mapped[0], mapped[1], (values[0] == values[1]).astype(int)]
        w = weight * scale
        summary.append(
            [
                w.mean(),
                (w * (text[13] == text[33])).mean(),
                (w * (text[59] == text[77])).mean(),
                (w * (text[6] == text[78])).mean(),
            ]
        )
    samples = np.array(summary)
    result = {
        "likelihood": float(samples[:, 0].mean()),
        "se": float(samples[:, 0].std(ddof=1) / math.sqrt(REPS)),
    }
    for k, name in enumerate(("14=34", "60=78", "7=79"), 1):
        v = samples[:, k].mean() / samples[:, 0].mean()
        sd = (
            (samples[:, k] - samples[:, 0] * v).std(ddof=1)
            / samples[:, 0].mean()
            / math.sqrt(REPS)
        )
        result[name] = {"p": float(v), "se": float(sd)}
    return result


def main():
    results = json.loads((HERE / "results.json").read_text("utf8"))
    old = json.loads((HERE / "independent.json").read_text("utf8"))
    trials = check_trials()
    histogram = Counter()
    for words in list(read_books().values())[:6]:
        t = "".join(words)
        histogram.update(t[i : i + 2] for i in range(len(t) - 1))
    freq = [histogram[z] + 1 for z in PAIRS]
    law = laws(freq)
    checked = {
        "synthetic_keys": sum(map(len, trials)),
        "samples_per_batch": DRAW,
        "batches": REPS,
        "runs": {},
    }
    for j, name in enumerate(MASKS):
        report = results["runs"][name]
        ct, panel = check_masks(name, report, trials)
        result = {"panel": panel, "checks": []}
        for phase in (0, 1):
            exact, pinned = independent(phase, ct, freq)
            assert math.isclose(
                exact, old[name]["actual"][phase]["likelihood"], rel_tol=1e-12
            )
            point = estimate(phase, ct, law, pinned, SEED + 30 + 2 * j + phase)
            smc = report["precision"]["start"][phase]
            diff = abs(smc["likelihood"] - point["likelihood"])
            point["se_distance"] = diff / math.hypot(smc["se"], point["se"])
            point["independent_pairs"] = exact
            assert point["se_distance"] < 6
            for event in ("14=34", "60=78", "7=79"):
                assert (
                    abs(point[event]["p"] - smc["events"][event])
                    <= 6 * math.hypot(point[event]["se"], smc["event_se"][event])
                    + 1e-12
                )
            print(name, phase + 1, point, flush=True)
            result["checks"].append(point)
        checked["runs"][name] = result
    (HERE / "verification.json").write_text(
        json.dumps(checked, indent=1) + "\n", "utf8"
    )


if __name__ == "__main__":
    main()
