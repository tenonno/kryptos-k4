"""H187 既知語の直後を最長4字の英文モデルと偶奇分割の平均で予測する。"""

import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"
import json
import re
from collections import Counter
from hashlib import sha256
from itertools import accumulate, product
from math import comb
from pathlib import Path
from random import Random

import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.k123 import build_k123_payload

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "running_key_followup"
SEED = 18736
D, N = len(AZ), len(CT)
FIRST, SECOND = [{a + j: x for j, x in enumerate(w)} for a, w in sorted(CRIBS.items())]
TARGETS = {35: 2, 77: 4}
MODES = ("local", "shuffle", "target", "english")
AA = np.arange(D)
FLAGS = np.left_shift(1, AA)
ORDER = {ch: j for j, ch in enumerate(AZ)}
I, O, NN = (ORDER[x] for x in "ION")


def load_lm():
    root = SOURCE / "audit"
    model = root / "train_lm.npz"
    meta = json.loads((root / "protocol_frozen.json").read_text("utf8"))
    assert sha256(model.read_bytes()).hexdigest() == meta["disjoint_training_lm"]["lm_sha256"]
    with np.load(model) as data:
        tables = [np.exp(data[f"ll{n}"].astype(float)).reshape(-1, D) / D for n in range(1, 5)]
        assert all(np.allclose(t.sum(axis=1), 1) for t in tables)
    return tables


LM = load_lm()


def books():
    trained = {
        r["author"]
        for r in json.loads((SOURCE / "audit/corpus_manifest.json").read_text("utf8"))["train"]
    }
    root = SOURCE / "clue_blind"
    fixture = json.loads((root / "corpus_manifest.json").read_text("utf8"))["books"]
    for book in fixture:
        if book["author"] in trained:
            continue
        ident = book["pg_id"]
        raw = (root / f"corpus_cache/pg{ident}.txt").read_bytes()
        assert sha256(raw).hexdigest() == book["raw_sha256"]
        content = raw.decode("utf8", errors="replace")
        body = content.split("***", 2)[2].rsplit("***", 2)[0]
        words = re.findall("[A-Za-z]+", body, flags=re.ASCII)
        words = [word.upper() for word in words]
        text = "".join(words)
        assert len(text) == book["clean_alpha_len"], (ident, len(text), book["clean_alpha_len"])
        yield str(ident), text, set(accumulate(map(len, words)))


def plaques():
    payload = build_k123_payload()
    for name in ("k1", "k2", "k3"):
        raw = payload[name]
        words = re.findall("[A-Z]+", raw["readable_plaintext"])
        assert "".join(words) == raw["plaintext"]
        yield name, raw["plaintext"], set(accumulate(map(len, words)))


def bits(ct):
    return tuple((i + 1 + ORDER[c]) % 2 for i, c in enumerate(ct))


def labels(ct, public):
    b = bits(ct)
    group = np.full(D, -1, dtype=int)
    for i, x in public.items():
        assert group[ORDER[x]] in (-1, b[i])
        group[ORDER[x]] = b[i]
    return group


def splits(tags):
    return comb(int((tags == -1).sum()), 13 - int((tags == 1).sum()))


def distribution(context, path, tags):
    """先頭から経路を広げ、初出の未知文字にだけ群の残り割合を掛ける。"""
    prefix = np.array([sum(ORDER[x] * D**i for i, x in enumerate(context[::-1]))])
    scores = np.ones(1)
    remain = [np.array([13 - int((tags == q).sum())]) for q in (0, 1)]
    used = [np.zeros(1, dtype=int), np.zeros(1, dtype=int)]
    for step, b in enumerate(path):
        idx = AA[tags != 1 - b]
        flags = FLAGS[idx]
        fresh = (tags[idx] < 0) & ((used[b][:, None] & flags) == 0)
        legal = (used[1 - b][:, None] & flags) == 0
        n = remain[0] + remain[1]
        chance = np.where(fresh, (remain[b] / np.maximum(1, n))[:, None], 1.0) * legal
        table = LM[min(3, len(context) + step)]
        weight = table[prefix[:, None], idx] * scores[:, None] * chance
        if step == len(path) - 1:
            out = np.zeros(D)
            out[idx] = weight.sum(axis=0)
            assert out.sum() > 0
            return out / out.sum()
        rows, cols = np.nonzero(weight)
        scores = weight[rows, cols]
        prefix = (prefix[rows] * D + idx[cols]) % D**3
        used = [x[rows] for x in used]
        used[b] |= flags[cols]
        remain = [x[rows] for x in remain]
        remain[b] -= fresh[rows, cols]


def unconditional(context, length):
    code = sum(ORDER[x] * D**i for i, x in enumerate(context[::-1]))
    initial = LM[3][code]
    if length == 1:
        q = initial
    else:
        _a, b, c = map(ORDER.get, context)
        q = initial[:, None] * LM[3].reshape((D,) * 4)[b, c]
        if length == 2:
            q = q.sum(axis=0)
        else:
            q = q[:, :, None] * LM[3].reshape((D,) * 4)[c]
            q = q.sum(axis=(0, 1)) if length == 3 else q.ravel() @ LM[3]
    return q / q.sum()


def own_bit(q, bit, tags):
    free = int((tags < 0).sum())
    mass = q * np.where(tags < 0, (13 - int((tags == bit).sum())) / max(free, 1), tags == bit)
    return mass / mass.sum()


def cipher_pair(pt, pins, targets, seed):
    gen = Random(seed)
    ones = set(gen.sample(AZ, D // 2))
    lists = ["".join(x for x in AZ if (x in ones) == bool(q)) for q in (0, 1)]
    y = []
    for i, x in enumerate(pt, 1):
        side = int(x in ones)
        shifted = (lists[side].index(x) + gen.randrange(13)) % 13
        y.append(AZ[2 * shifted + ((side + i) % 2)])
    ct = "".join(y)
    loose = [i for i in range(len(pt)) if i not in pins and i not in targets]
    values = [ct[i] for i in loose]
    gen.shuffle(values)
    for i, c in zip(loose, values):
        y[i] = c
    return ct, "".join(y)


def four(ct, shuffled, public, pos, d):
    tags = labels(ct, public)
    b = bits(ct)[pos - d + 1 : pos + 1]
    other = bits(shuffled)[pos - d + 1 : pos + 1]
    assert b[-1] == other[-1]
    ctxt = "".join(public[i] for i in range(pos - d - 2, pos - d + 1))
    english = unconditional(ctxt, d)
    local = distribution(ctxt, b, tags)
    control = distribution(ctxt, other, tags) if b != other else local
    return tags, b, [local, control, own_bit(english, b[-1], tags), english]


def ranked(q):
    order = sorted(range(D), key=lambda j: (-q[j], j))
    return {"A_to_Z": q.tolist(), "order": "".join(AZ[j] for j in order)}


def actual():
    tags = labels(CT, PUBLIC)
    public = {x: int(tags[ORDER[x]]) for x in sorted(set(PUBLIC.values()))}
    results = {"given": public, "partitions": splits(tags)}
    assert results["partitions"] == 1716
    movable = [i for i in range(N) if i not in PUBLIC and i not in TARGETS]
    assert len(movable) == 71
    pool = Counter(ORDER[CT[i]] % 2 for i in movable)
    for pos, distance in TARGETS.items():
        _, pattern, q = four(CT, CT, PUBLIC, pos, distance)
        ctx = "".join(PUBLIC[i] for i in range(pos - distance - 2, pos - distance + 1))
        states = []
        for lead in product((0, 1), repeat=distance - 1):
            counts, prob = pool.copy(), 1.0
            for n, bit in enumerate(lead):
                needed = (bit - pos + distance - 2 - n) % 2
                prob *= counts[needed] / (len(movable) - n)
                counts[needed] -= 1
            seq = lead + (pattern[-1],)
            v = distribution(ctx, seq, tags)
            states.append({"bits": seq, "weight": prob, "local": ranked(v)})
        assert abs(sum(r["weight"] for r in states) - 1) < 1e-12
        p = sum(r["weight"] for r in states if max(r["local"]["A_to_Z"]) >= max(q[0]) - 1e-12)
        results[pos + 1] = {
            "context": ctx,
            "bits": pattern,
            "local": ranked(q[0]),
            "target": ranked(q[2]),
            "english": ranked(q[3]),
            "shuffle_upper": p,
            "shuffles": states,
        }
    return results


def holdout():
    out = {}
    for label, start in [("first_four", min(SECOND)), ("last_four", max(SECOND) - 3)]:
        known = {j: x for j, x in PUBLIC.items() if j < start}
        context = "" if start == min(SECOND) else "".join(known[i] for i in range(start - 3, start))
        tags = labels(CT, known)
        out[label] = {
            "visible": len(known),
            "context": context,
            "partitions": splits(tags),
            "predictions": {},
        }
        joint = np.array(1.0)
        for d in range(1, 5):
            path = bits(CT)[start : start + d]
            q = distribution(context, path, tags)
            joint = joint[..., None] * LM[d - 1].reshape((D,) * d)
            base = unconditional(context, d) if context else joint.reshape(-1, D).sum(axis=0)
            base = base / base.sum()
            out[label]["predictions"][start + d] = {
                "truth": SECOND[start + d - 1],
                "local": ranked(q),
                "target": ranked(own_bit(base, path[-1], tags)),
                "english": ranked(base),
            }
    return out


def one(pos, d, pt, public, code, control):
    tags, pattern, forecasts = four(code, control, public, pos, d)
    truth = ORDER[pt[pos]]
    scores = np.array(forecasts)
    correct = scores[:, truth]
    ranks = (scores >= correct[:, None] - 1e-12).sum(axis=1)
    assert np.all(correct > 0)
    if d == 2:
        distinguish = truth in (O, I)
        like_actual = distinguish and tags[O] == tags[I] == pattern[-1]
        test = scores[:, O] / (scores[:, I] + scores[:, O]) if distinguish else np.zeros(4)
        positive = truth == O
    else:
        distinguish = True
        like_actual = tags[NN] == pattern[-1]
        test = scores[:, NN]
        positive = truth == NN
    return (ranks, np.log(correct), test, positive, distinguish, like_actual)


def intervals(values):
    return (
        [float(x) for x in np.nanquantile(values, [0.025, 0.975])] if np.isfinite(values).any() else []
    )


def performance(rows, clusters, bootstrap):
    ranks, log, scores, positive, task, similar = map(np.array, zip(*rows))
    book = np.array(clusters)
    ids = sorted(set(book))
    assignments = (book[:, None] == ids).astype(int)
    b = len(ids)
    counts = assignments.sum(axis=0)
    report = {"samples": len(rows)}
    for m, name in enumerate(MODES):
        per = {}
        for j, id_ in enumerate(ids):
            keep = book == id_
            per[id_] = {
                "n": int(keep.sum()),
                "top1": int((ranks[keep, m] == 1).sum()),
                "log": float(log[keep, m].mean()),
            }
        result = {
            "top1": int((ranks[:, m] == 1).sum()),
            "top3": int((ranks[:, m] <= 3).sum()),
            "log": float(log[:, m].mean()),
            "by_source": per,
        }
        if bootstrap is not None and m:
            deltas = assignments.T @ (log[:, 0] - log[:, m])
            result["local_minus_log"] = float(deltas.sum() / len(rows))
            result["log_difference_95"] = intervals((bootstrap @ deltas) / (bootstrap @ counts))
        for key, keep in [("all", task), ("compatible", similar)]:
            high, low = positive & keep, ~positive & keep
            # 各資料の正例と各資料の負例との大小比較。資料単位の復元抽出にも使う。
            win = np.zeros((b, b))
            score = np.round(scores[:, m], 10)
            for j, id_ in enumerate(ids):
                smaller = np.sort(score[low & (book == id_)])
                left = np.searchsorted(smaller, score[high], side="left")
                right = np.searchsorted(smaller, score[high], side="right")
                win[:, j] = assignments[high].T @ ((left + right) * 0.5)
            npos, nneg = int(high.sum()), int(low.sum())
            res = {
                "positive": npos,
                "negative": nneg,
                "auc": float(win.sum() / (npos * nneg)) if npos * nneg else None,
            }
            if bootstrap is not None and npos * nneg:
                denom = (bootstrap @ assignments[high].sum(axis=0)) * (
                    bootstrap @ assignments[low].sum(axis=0)
                )
                numerator = ((bootstrap @ win) * bootstrap).sum(axis=1)
                res["auc_95"] = intervals(
                    np.divide(numerator, denom, out=np.full(len(denom), np.nan), where=denom > 0)
                )
            if task.sum() < len(task):
                res["binary_correct"] = float(
                    (score[high] > 0.5).sum()
                    + (score[low] < 0.5).sum()
                    + 0.5 * (score[keep] == 0.5).sum()
                )
            result[key] = res
        report[name] = result
    return report


def collect():
    rows = {j: [] for j in TARGETS}
    clusters, offsets = [], {}
    empirical = {j: Counter() for j in TARGETS}
    records = sha256()
    for ident, text, ends in books():
        starts = []
        for end in sorted(ends):
            s = end - 34
            if s >= 0 and s + N <= len(text) and s + 74 in ends and (not starts or s >= starts[-1] + N):
                starts.append(s)
            for pos, d in TARGETS.items():
                tail = "".join(PUBLIC[i] for i in range(pos - d - 2, pos - d + 1))
                if (
                    end >= 3
                    and end + d <= len(text)
                    and text[end - 3 : end] == tail
                    and end - 1 not in ends
                    and end - 2 not in ends
                ):
                    empirical[pos][text[end + d - 1]] += 1
        chosen = sorted(Random(SEED + int(ident)).sample(starts, min(512, len(starts))))
        offsets[ident] = chosen
        for s in chosen:
            pt = text[s : s + N]
            exposed = {i: pt[i] for i in PUBLIC}
            ct, sh = cipher_pair(pt, exposed, TARGETS, SEED * 10000 + len(clusters))
            records.update((pt + ct + sh).encode())
            clusters.append(ident)
            for j, d in TARGETS.items():
                rows[j].append(one(j, d, pt, exposed, ct, sh))
        print(ident, len(starts), len(chosen), flush=True)
    assert len(set(clusters)) == 7
    boot = np.random.default_rng(SEED).multinomial(7, [1 / 7] * 7, size=2000)
    return {
        "offsets": offsets,
        "digest": records.hexdigest(),
        "suffix_counts": {j + 1: dict(sorted(hist.items())) for j, hist in empirical.items()},
        "scores": {j + 1: performance(ops, clusters, boot) for j, ops in rows.items()},
    }


def previous():
    items, scores = {}, {}
    for name, text, ends in plaques():
        scores[name] = {}
        for d, width in ((2, len(FIRST)), (4, len(SECOND))):
            rows = []
            for stop in sorted(ends):
                if stop < width or stop + d > len(text):
                    continue
                public = {i: text[i] for i in range(stop - width, stop)}
                target = stop + d - 1
                ct, sh = cipher_pair(text, public, [target], SEED * 20000 + len(items))
                items[f"{name}_{d}_{stop}"] = sha256((text + ct + sh).encode()).hexdigest()
                rows.append(one(target, d, text, public, ct, sh))
            scores[name][d] = performance(rows, [name] * len(rows), None)
    return {"digests": items, "scores": scores}


if __name__ == "__main__":
    result = {"real": actual(), "holdout": holdout(), "k123": previous(), "test": collect()}
    (HERE / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
