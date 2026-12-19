"""H160の固定鍵を検算する。鍵番号からの展開だけH159を使用し、再探索はしない。"""

from collections import Counter, defaultdict
import hashlib
import json
from math import fsum, isclose, log
import os
from pathlib import Path
from random import Random

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from k4.data import K4_CIPHERTEXT, CRIB_CHARS, STD_ALPHABET as AZ, check_cribs
from experiments.position36_relax.run import Plan, sixteen

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT.parent / "running_key_followup"
GROUPS = "".join(sorted(set(CRIB_CHARS.values()))) + "?"
REST = "".join(c for c in AZ if c not in GROUPS)
M, G, N = len(AZ), len(GROUPS), len(K4_CIPHERTEXT)
assert (M, G, N) == (26, 14, 97)
CENTER = range(34, 63)
FOCUS = (35, *range(38, 46))
TESTS = 9999


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def same(actual, expected):
    assert isclose(actual, expected, rel_tol=0., abs_tol=1.e-9), (actual, expected)


def group(c):
    return GROUPS.index(c) if c in GROUPS else G - 1


def training_weights():
    # 選択用モデルの26×26個の遷移を、記号の組ごとにまとめ直す。
    with np.load(CORPUS / "identification/lm_bigram.npz") as data:
        pi, transition = data["pi"], data["T"]
    letters = [[j for j, c in enumerate(AZ) if group(c) == k] for k in range(G)]
    initial = [fsum(pi[i] for i in part) for part in letters]
    scores = []
    for left, ids in enumerate(letters):
        scores.append([log(fsum(pi[i] * transition[i, j] for i in ids for j in js)
                           / initial[left] * M / len(js)) for js in letters])
    scores.append([log(f * M / len(js)) for f, js in zip(initial, letters)])
    return scores


def holdout_weights():
    # 26文字の同時確率を作り、各軸を別々に射影。分母は一つ短い列の同時確率。
    lm = CORPUS / "audit/train_lm.npz"
    assert hashlib.sha256(lm.read_bytes()).hexdigest() == (
        "b6101e4a23546648817dfec8f5635e0386edaf1b76b78055c073ee0b2a2ee746")
    projection = np.zeros((M, G))
    for i, c in enumerate(AZ):
        projection[i, group(c)] = 1.
    marginal = np.array(1.)
    weights = {}
    with np.load(lm) as raw:
        joint = raw["p1"]
        assert np.allclose(np.log(joint) + log(M), raw["ll1"])
        for n in range(1, 5):
            if n > 1:
                joint = joint[..., None] * np.exp(raw[f"ll{n}"] - log(M))
            merged = joint
            for _ in range(n):
                merged = np.tensordot(merged, projection, axes=(0, 0))
            assert np.allclose(merged.sum(axis=-1), marginal, atol=1.e-12, rtol=0.)
            weights[n] = (np.log(merged) - np.log(marginal)[..., None]
                          - np.log(projection.mean(axis=0))).ravel()
            marginal = merged
    return weights


def alphabet_key(plan, period, family, key_id, fill=REST):
    assert family in ("small", "nine", "sixteen")
    if family == "sixteen":
        bank, idx = period, key_id
    else:
        bank, idx = plan.expand([key_id]), 0
    unseen = iter(fill)
    alpha = "".join(next(unseen) if k == G - 1 else GROUPS[k] for k in bank.inv[idx])
    assert sorted(alpha) == list(AZ)
    return alpha, bank.key[idx].tolist(), bank.steps[idx].tolist()


def encryption_table(key):
    # 全位置で「標準順の平文字番号 → 出力番号」の写像を作る。
    alpha, start, steps = key
    rank = [alpha.index(c) for c in AZ]
    table = np.empty((N, M), dtype=np.int16)
    for column, base in enumerate(start):
        delta = steps[column] if steps else 0
        for row, i in enumerate(range(column, N, len(start))):
            table[i] = [(r + base + row * delta) % M for r in rank]
    assert np.all(np.sort(table, axis=1) == np.arange(M))
    return table


def encrypt(table, plain):
    assert check_cribs(plain) == (24, 24)
    return "".join(AZ[table[i, AZ.index(c)]] for i, c in enumerate(plain))


def examples(plan, period):
    prior = load(ROOT.parent / "position36_relax/results.json")
    truth = load(CORPUS / "identification/dataset/truth.json")
    texts = {}
    for item in truth:
        pt = "".join(CRIB_CHARS.get(i, c) for i, c in enumerate(item["plaintext_97"]))
        assert texts.setdefault(item["pair_id"], pt) == pt
    assert len(texts) == 48
    rng = Random(prior["seed"])
    cases = [(K4_CIPHERTEXT, None, None)]
    for row in prior["positives"]:
        name, key_id = row["source"], row["key"]
        assert key_id == rng.randrange(prior["real"][name]["keys"])
        key = alphabet_key(plan, period, name, key_id, rng.sample(REST, len(REST)))
        text = texts[row["excerpt"]]
        cipher = encrypt(encryption_table(key), text)
        assert all(cipher[i] == K4_CIPHERTEXT[i] for i in CRIB_CHARS)
        cases.append((cipher, row, text))
    assert len(cases) == 145
    return cases


def score_and_rank(cipher, decrypt, target, weights, rng):
    # 位置の置換を生成し、数字にした刻字を並べ替える。復号には逆写像を引く。
    order = np.arange(len(target), dtype=np.int16)
    permutations = np.broadcast_to(order, (TESTS + 1, len(order))).copy()
    rng.permuted(permutations[1:], axis=1, out=permutations[1:])
    assert np.all(np.sort(permutations, axis=1) == order)
    numbers = np.array([AZ.index(cipher[i]) for i in target])
    moving = dict(zip(target, numbers[permutations].T))
    active = {j for t in target for j in range(t, t + 4) if j in CENTER}
    assert len(active) == (29 if len(target) == 29 else 14)
    code = np.zeros(TESTS + 1, dtype=np.int32)
    total = np.zeros(TESTS + 1)
    for n, i in enumerate(CENTER, start=1):
        observed = moving.get(i, AZ.index(cipher[i]))
        code = (code * G + decrypt[i, observed]) % (G ** 4)
        if i in active:
            total += weights[min(n, 4)][code]
    rank = 1 + int(np.count_nonzero(total[1:] - total[0] >= -1.e-10))
    return total[0], np.median(total[1:]), rank


def check_case(case, chosen, saved, target, plan, period, training, weights, rng):
    cipher, planted, truth = case
    key = alphabet_key(plan, period, chosen["family"], chosen["index"])
    forward = encryption_table(key)
    inverse = np.argsort(forward, axis=1)
    pt = "".join(AZ[inverse[i, AZ.index(c)]] for i, c in enumerate(cipher))
    assert encrypt(forward, pt) == cipher
    if planted is None:
        assert all(saved[k] == v for k, v in chosen.items())
        s = saved["sample"]
        assert (s["input"], s["starts"], s["steps"]) == key
        assert (s["first_row_shift"], s["first_column"], s["output"]) == (0, 1, AZ)
        assert (s["operation"], s["direction"], s["plaintext"]) == ("add", "forward", pt)
    train = set(range(N)) - set(CRIB_CHARS) - set(target)
    assert len(train) in (44, 64) and chosen["ties"] >= 1 and chosen["score"] >= chosen["other"]
    value = fsum(training[group(pt[i-1]) if i-1 in train else G][group(pt[i])] for i in train)
    same(value, chosen["score"])
    forecast = "".join(GROUPS[group(pt[i])] for i in target)
    assert forecast == saved["forecast"]
    projected = np.array([group(c) for c in AZ], dtype=np.int32)[inverse]
    value, median, rank = score_and_rank(cipher, projected, target, weights, rng)
    same(value, saved["value"])
    same(median, saved["median"])
    assert rank == saved["rank"] and rank / (TESTS + 1) == saved["p"]
    if planted is None:
        print("実物", len(target), "字", "得点", value, "中央値", median, "順位", rank,
              "予測", forecast, "公開24字・再暗号化97字一致")
        return None
    source = planted["source"]
    assert (source, planted["excerpt"]) == (saved["source"], saved["excerpt"])
    good_family = chosen["family"] == ("nine" if source == "small" else source)
    unique = good_family and chosen["ties"] == 1 and chosen["index"] == planted["key"]
    counts = dict(family=int(good_family), unique_key=int(unique), passed=int(rank <= 100),
                  hits=sum(c == truth[i] for i, c in zip(target, forecast)),
                  emitted=sum(c != "?" for c in forecast), total=len(target))
    assert all(saved[k] == v for k, v in counts.items())
    return counts


def main():
    report = load(ROOT / "results.json")
    selected = load(ROOT / "selected.json")
    assert report["trials"] == TESTS and report["seed"] == 16036
    training, weights = training_weights(), holdout_weights()
    plan, period = Plan(), sixteen()
    cases = examples(plan, period)
    rng = np.random.default_rng(report["seed"])
    passed = {}
    for name, target in (("center", CENTER), ("focus", FOCUS)):
        rows = report[name]
        stats = defaultdict(Counter)
        passed[name] = set()
        for case, chosen, saved in zip(cases, selected[name], [rows["real"]] + rows["controls"], strict=True):
            counts = check_case(case, chosen, saved, target, plan, period, training, weights, rng)
            if counts is not None:
                stats[saved["source"]].update(counts)
                if counts["passed"]:
                    passed[name].add((saved["source"], saved["excerpt"]))
        assert dict(stats) == rows["summary"]
        print(name, "陽性対照の通過数", len(passed[name]), "集計", dict(stats))
    both = Counter(source for source, _ in passed["center"] & passed["focus"])
    assert both == report["passed_both"]
    print("両方で通過", dict(both), "全290件の採点・順位・集計が一致")


if __name__ == "__main__":
    main()
