"""H162の縮小問題・整数上界・到達例と試料集計を独立に検算する。"""

import argparse
from hashlib import sha256
from itertools import permutations
import json
from math import factorial, perm
import os
from pathlib import Path
from random import Random
import tempfile

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from k4.data import K4_CIPHERTEXT as CT, STD_ALPHABET as AZ, CRIB_CHARS as PUBLIC, check_cribs
from . import run

HERE = Path(__file__).resolve().parent
FOLLOW = HERE.parent / "running_key_followup"
KNOWN = "".join(sorted(set(PUBLIC.values())))
UNUSED = "".join(c for c in AZ if c not in KNOWN)
M, N = len(AZ), len(CT)
HIDDEN = [i for i in range(N) if i not in PUBLIC]
SEGMENTS = []
for i in HIDDEN:
    if not SEGMENTS or i != SEGMENTS[-1][-1] + 1:
        SEGMENTS.append([])
    SEGMENTS[-1].append(i)
assert [len(x) for x in SEGMENTS] == [21, 29, 23]


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def language():
    path = FOLLOW / "audit/train_lm.npz"
    assert sha256(path.read_bytes()).hexdigest() == (
        "b6101e4a23546648817dfec8f5635e0386edaf1b76b78055c073ee0b2a2ee746")
    with np.load(path) as raw:
        weights = []
        for k in range(1, 5):
            block = raw[f"ll{k}"]
            # 元の浮動小数を項ごとに丸める。整数和が32ビットの範囲に収まることも確認。
            table = np.fromiter((round(float(x) * 10**6) for x in block.flat),
                                np.int64, count=block.size)
            assert max(abs(table)) * len(HIDDEN) < 1_800_000_000
            weights.append(table.reshape(block.shape))
    assert all(np.array_equal(x, y) for x, y in zip(weights, run.coefficients(), strict=True))
    return weights


def plain_score(text, weights):
    assert check_cribs(text) == (len(PUBLIC),) * 2
    total = 0
    for segment in SEGMENTS:
        history = ()
        for i in segment:
            history = (*history[-3:], AZ.index(text[i]))
            total += int(weights[len(history)-1][history])
    return total


def all_assignments(raw, choices, weights):
    # 固定位置は全候補で同一。出現しない文字の順列は同点のため13文字の試験だけ省略。
    k = len(choices)
    active = (list(range(k)) if k <= 7 else
              sorted({x-M for x in raw if x >= M}))
    assert k <= 7 or len(active) <= 3
    possible = np.array(list(permutations(choices, len(active))), dtype=np.int32)
    assert len(possible) == perm(k, len(active))
    decoded = np.broadcast_to(np.asarray(raw, dtype=np.int32), (len(possible), N)).copy()
    for j, slot in enumerate(active):
        decoded[:, np.asarray(raw) == M + slot] = possible[:, [j]]
    scores = np.zeros(len(decoded), dtype=np.int64)
    for part in SEGMENTS:
        idx = np.zeros(len(decoded), dtype=np.int32)
        for step, i in enumerate(part):
            idx = (idx % (M ** 3)) * M + decoded[:, i]
            scores += weights[min(step, 3)].ravel()[idx]
    return scores


def relaxed_limits(raw, choices, weights):
    """別々の出現に同じ文字を強制せず、窓単位と位置単位の緩和をそれぞれ計算する。"""
    independent, linked = 0, 0
    for part in SEGMENTS:
        window = []
        best = np.array(0, dtype=np.int64)
        for i in part:
            window = window[-3:] + [choices if raw[i] >= M else [raw[i]]]
            local = weights[len(window)-1][np.ix_(*window)]
            independent += int(local.max())
            best = best[..., None] + local
            if len(window) == 4:
                best = best.max(axis=0)
        linked += int(best.max())
    return independent, linked


def rust_tables(tmp, choices, weights):
    # 27番目の記号を持つ係数表を最後の軸から順に拡張する。
    output = []
    for src in weights:
        table = src
        for axis in reversed(range(src.ndim)):
            view = np.moveaxis(table, axis, 0)
            high = np.maximum.reduce(view[choices], axis=0)
            table = np.moveaxis(np.vstack((view, high[None])) if src.ndim > 1
                                else np.append(view, high), 0, axis)
        output.append(table.ravel())
    encoded = np.concatenate(output).astype("<i4")
    if len(choices) == len(UNUSED):
        assert encoded.tobytes() == (tmp / "upper.bin").read_bytes()
    encoded.tofile(tmp / "upper.bin")
    np.array(choices, dtype="u1").tofile(tmp / "choices.bin")


def key_bytes(raw, choices, rng):
    # キー部分を無作為に置換。位置ごとのシフトを逆算し、実物の刻字を与える。
    symbols = [i for i in range(M) if i not in choices] + list(range(M, M + len(choices)))
    rng.shuffle(symbols)
    shifts = [(AZ.index(y) - symbols.index(x)) % M for x, y in zip(raw, CT, strict=True)]
    return bytes(symbols + shifts)


def check_line(line, rows, goal, choices, weights):
    count, passed, high, nodes, paths, hit, *order = line
    winner = next((i for i, (_, scores, _, _) in enumerate(rows) if max(scores) >= goal), None)
    expected = len(rows) if winner is None else winner + 1
    assert count == expected and hit == int(winner is not None), (line, goal, winner)
    prefix = rows[:expected]
    assert high == max(x[2] for x in prefix)
    assert passed == sum(x[2] >= goal for x in prefix)
    assert paths == sum(x[3] >= goal for x in prefix)
    assert nodes >= paths and (nodes == 0) == (paths == 0)
    if not hit:
        assert not order
        return
    assert sorted(order) == list(range(len(choices)))
    raw, scores, _, _ = rows[winner]
    text = "".join(AZ[choices[order[x-M]]] if x >= M else AZ[x] for x in raw)
    assert goal <= plain_score(text, weights) <= max(scores)


def reduced(weights):
    rng = Random(16236)
    prior = load(HERE.parent / "position36_holdout/results.json")["center"]["real"]["sample"]
    totals = {"sets": 0, "permutations": 0, "queries": 0, "full_width": 0}
    with tempfile.TemporaryDirectory(prefix="k4_h162_verify_") as folder:
        tmp = Path(folder)
        exe = run.prepare(tmp, weights)
        assert list((tmp / "hidden.bin").read_bytes()) == HIDDEN
        ciphertext = [[AZ.index(c) for c in CT]]
        for k in (13, 1, 2, 3, 4, 5, 6, 7):
            for case in range(6):
                free = UNUSED if k == 13 else "".join(rng.sample(UNUSED, k))
                choices = [AZ.index(c) for c in free]
                rust_tables(tmp, choices, weights)
                active = rng.sample(free, min(k, 3 if k == 13 else k))
                # 空集合、同一項内の反復、3区間すべてにまたがる多重出現、境界と連続窓。
                if case == 0:
                    text = rng.choices(KNOWN, k=N)
                elif case == 1:
                    text = [active[-1]] * N
                elif case == 2:
                    text = [active[i % len(active)] for i in range(N)]
                elif case == 3 and k <= 7:
                    text = list(prior["plaintext"])
                else:
                    text = rng.choices(KNOWN + "".join(active) * (case - 2), k=N)
                    for block in SEGMENTS:
                        for edge in (block[:4], block[-4:]):
                            for i in edge:
                                text[i] = rng.choice(active)
                for i, c in PUBLIC.items():
                    text[i] = c
                raw = [M + free.index(c) if c in free else AZ.index(c) for c in text]
                scores = all_assignments(raw, choices, weights)
                high, linked = relaxed_limits(raw, choices, weights)
                low, top = int(scores.min()), int(scores.max())
                assert low <= top <= linked <= high
                rows = [(raw, scores, high, linked)]
                keys = key_bytes(raw, choices, rng)
                # 最大+1で必ず不成立。乱数閾値では低得点側も許す。
                for goal in (top, top + 1, rng.randint(low - 1, high + 1)):
                    (tmp / "keys.bin").write_bytes(keys)
                    line, = run.query(tmp, exe, ciphertext, goal)
                    check_line(line, rows, goal, choices, weights)
                    totals["queries"] += 1
                if case == 5:
                    # 先頭の鍵が不成立、次の鍵で到達し、最後の鍵は調べない。
                    raw2 = [AZ.index(PUBLIC.get(i, "Z")) for i in range(N)]
                    if AZ.index("Z") in choices:
                        raw2 = [AZ.index(PUBLIC.get(i, KNOWN[0])) for i in range(N)]
                    score2 = plain_score("".join(AZ[x] for x in raw2), weights)
                    second = (raw2, [score2], score2, score2)
                    key2 = key_bytes(raw2, choices, rng)
                    if score2 != top:
                        first, last = ((rows[0], keys), (second, key2))
                        if score2 < top:
                            first, last = last, first
                        (tmp / "keys.bin").write_bytes(first[1] + last[1] + keys)
                        goal = max(score2, top)
                        lines = run.query(tmp, exe, ciphertext * 2, goal)
                        for line in lines:
                            check_line(line, [first[0], last[0], rows[0]], goal, choices, weights)
                            totals["queries"] += 1
                totals["sets"] += 1
                totals["permutations"] += len(scores)
                totals["full_width"] += int(k == 13)
    print("縮小問題と上界の照合", totals, flush=True)


def key_at(plan, period, family, index, fill):
    """H159の鍵番号からの展開のみ利用。補完と暗号化は別に行う。"""
    if family == "sixteen":
        bank, row = period, index
    else:
        assert family in ("nine", "small")
        bank, row = plan.expand([index]), 0
    assert sorted(fill) == sorted(UNUSED)
    unused = iter(fill)
    alpha = "".join(KNOWN[x] if x < len(KNOWN) else next(unused) for x in bank.inv[row])
    assert sorted(alpha) == list(AZ)
    return alpha, bank.key[row].tolist(), bank.steps[row].tolist()


def encrypt(key, text):
    alpha, start, step = key
    assert len(start) in (9, 16) and len(step) == (9 if len(start) == 9 else 0)
    assert all(0 <= n < M for n in start + step)
    assert check_cribs(text) == (24, 24)
    result = [None] * N
    for j, base in enumerate(start):
        for row, position in enumerate(range(j, N, len(start))):
            offset = base + (step[j] * row if step else 0)
            result[position] = AZ[(alpha.index(text[position]) + offset) % M]
    return "".join(result)


def prepare_trials(weights, report, plan, period):
    texts = {}
    for item in load(FOLLOW / "identification/dataset/truth.json"):
        plain = "".join(PUBLIC.get(i, c) for i, c in enumerate(item["plaintext_97"]))
        assert texts.setdefault(item["pair_id"], plain) == plain
    assert len(texts) == 48
    reference = [plain_score(texts[k], weights) for k in sorted(texts)]
    assert reference == report["references"]
    assert min(reference) == report["target"] == 39_270_081
    assert report["seed"] == 16236
    cipher = {"real": CT}
    shuffled = np.tile(np.arange(len(HIDDEN), dtype=np.int16), (2, 1))
    np.random.default_rng(report["seed"]).permuted(shuffled, axis=1, out=shuffled)
    for n, indices in enumerate(shuffled, 1):
        output = list(CT)
        for target, source in zip(HIDDEN, indices):
            output[target] = CT[HIDDEN[source]]
        full = "".join(output)
        assert sorted(full) == sorted(CT)
        cipher[f"null{n}"] = full
    prior = load(HERE.parent / "position36_relax/results.json")
    rng = Random(prior["seed"])
    for item in prior["positives"]:
        family = item["source"]
        index = rng.randrange(prior["real"][family]["keys"])
        fill = rng.sample(UNUSED, len(UNUSED))
        assert item["key"] == index
        if family == "small" or item["excerpt"] != min(texts):
            continue
        key = key_at(plan, period, family, index, fill)
        name = "planted9" if family == "nine" else "planted16"
        assert name not in cipher
        cipher[name] = encrypt(key, texts[item["excerpt"]])
    assert len(cipher) == 5
    # 親計算の入力列と、別に復元した実物・秘密鍵対照・陰性対照を照合する。
    for name, code in run.inputs(plan, period).items():
        assert "".join(AZ[n] for n in code) == cipher[name]
        assert all(cipher[name][i] == CT[i] for i in PUBLIC)
    return cipher


def confirm_witness(hit, family, cipher, weights, plan, period, target):
    sample = hit["sample"]
    fill = [c for c in sample["input"] if c in UNUSED]
    key = key_at(plan, period, family, hit["index"], fill)
    assert key == (sample["input"], sample["starts"], sample["steps"])
    assert sample["operation"] == "add" and sample["direction"] == "forward"
    assert sample["first_column"] == 1 and sample["first_row_shift"] == 0
    assert sample["output"] == AZ and encrypt(key, sample["plaintext"]) == cipher
    score = plain_score(sample["plaintext"], weights)
    assert score == hit["value"] and score >= target
    # 保存された平文表を緩和して、どちらの上界も到達点以上になることを照合する。
    raw = [M + fill.index(c) if c in UNUSED else AZ.index(c) for c in sample["plaintext"]]
    loose, linked = relaxed_limits(raw, [AZ.index(c) for c in UNUSED], weights)
    assert score <= linked <= loose
    return loose


def saved(weights):
    report = load(HERE / "results.json")
    plan, period = run.Plan(), run.sixteen()
    counts = {"nine": plan.total, "sixteen": len(period)}
    assert counts == {"nine": 7_549_080, "sixteen": 26_250}
    tests = prepare_trials(weights, report, plan, period)
    assert set(report["results"]) == set(counts)
    target = report["target"]
    reached, impossible, pending = set(), [], []
    for family, count in counts.items():
        saved_family = report["results"][family]
        assert saved_family["normalized"] == count
        assert saved_family["completions"] == count * factorial(len(UNUSED))
        assert set(saved_family["trials"]) == set(tests)
        for name, row in saved_family["trials"].items():
            assert 0 <= row["paths"] <= row["passed"] <= row["tested"] <= count
            assert row["nodes"] >= row["paths"]
            assert (row["nodes"] == 0) == (row["paths"] == 0)
            assert (row["max_bound"] >= target) == (row["passed"] > 0)
            hit = row["hit"]
            assert row["decided"] == (hit is not None or row["tested"] == count)
            if hit is not None:
                assert row["paths"] > 0 and hit["index"] == row["tested"] - 1
                loose = confirm_witness(hit, family, tests[name], weights, plan, period, target)
                assert loose <= row["max_bound"]
                print("到達例", family, name, "得点", hit["value"], "公開24字・再暗号化97字一致")
                reached.add((family, name))
            elif row["decided"]:
                impossible.append((family, name))
            else:
                pending.append((family, name, count - row["tested"]))
    assert {("nine", "planted9"), ("sixteen", "planted16")} <= reached
    assert len(reached) + len(impossible) + len(pending) == 10
    print("英文48例・試料5本・方式別集計一致", "到達", len(reached),
          "未到達と判定", len(impossible), "未判定", pending, flush=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reduced-only", action="store_true")
    mode.add_argument("--saved-only", action="store_true")
    args = parser.parse_args()
    weights = language()
    if not args.saved_only:
        reduced(weights)
    if not args.reduced_only:
        saved(weights)


if __name__ == "__main__":
    main()
