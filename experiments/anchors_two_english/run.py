"""H205　H195の全補完で、彫刻の最低点に届くものがあるか判定する。"""

import json
import struct
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter

from experiments.anchors_shared_columns.run import PROTECTED
from experiments.anchors_shared_columns.verify import class_of
from experiments.anchors_two_orders.verify import verify
from experiments.position36_calibration.run import sources
from experiments.position36_completion.optimize import (
    OTHER,
    coefficients,
    np,
    score,
    windows,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED = 20536
RULES = ("19", "23", "NT")
HIDDEN = [i for i in range(len(CT)) if i not in PUBLIC]
FREE = sorted(set(HIDDEN) - PROTECTED)
PROFILES = [(order, k) for k in (0, 3) for order in (4, 2)]
LIMIT = 120
LETTERS = np.array([AZ.index(x) for x in OTHER])
assert len(OTHER) == 13 and len(FREE) == 63


def bank():
    case = json.loads((HERE.parent / "anchors_two_orders/results.json").read_text("utf8"))
    real = case["cases"]["real"]
    assert real["cipher"] == CT
    all_keys = real["affine"]["samples"] + real["swap"]["samples"]
    assert Counter(m["rule"] for m in all_keys) == dict(zip(RULES, (16, 5, 160)))
    return all_keys


def rows(ct):
    return [ct[i : i + 2] for i in range(0, 96, 2)]


def blocks(ct):
    return {"cipher": ct, "pairs": "".join(dict.fromkeys(rows(ct))), "last": ct[-1]}


def translate(m, change):
    return m | {
        "pt": m["pt"].translate(change),
        "odd": "".join(sorted(m["odd"].translate(change))),
        "alphabet": [s.translate(change) for s in m["alphabet"]],
    }


def convert(text, m, enc):
    output = []
    for i, x in enumerate(text):
        j = i % 9
        table = m["alphabet"][int(m["mask"][j])]
        offset = AZ.index(m["b"][j]) + (i // 9) * AZ.index(m["d"][j])
        if enc:
            output.append(AZ[(table.index(x) + offset) % 26])
        else:
            output.append(table[(AZ.index(x) - offset) % 26])
    return "".join(output)


def models():
    w = coefficients()
    short = w[:2] + [np.broadcast_to(w[1], b.shape) for b in w[2:]]
    return {4: w, 2: short}


def label(order, cut):
    return f"{order}_{len(HIDDEN) - cut}"


def reference(weights):
    result = {}
    for order, cut in PROFILES:
        record = {}
        for name, chunks in sources().items():
            stream = np.array([AZ.index(x) for x in "".join(chunks)])
            data = np.lib.stride_tricks.sliding_window_view(stream, len(CT))
            values = score(data, HIDDEN[cut:], weights[order])
            record[name] = {
                "count": len(data),
                "minimum": int(values.min()),
                "start": int(values.argmin() + 1),
            }
        record["target"] = min(entry["minimum"] for entry in record.values())
        result[label(order, cut)] = record
    assert result["4_73"]["target"] == 36111500
    return result


def breakdown(text, order, cut, w):
    points = []
    for span in windows(HIDDEN[cut:]):
        span = span[-order:]
        word = "".join(text[i] for i in span)
        value = int(w[len(word) - 1][tuple(AZ.index(x) for x in word)])
        points.append((value, span[0] + 1, span[-1] + 1, word))
    return points


def improve(m, rng, weights, ref):
    # 予約した平文対と刻字対は変更しない。残る対を逐次割り当て直す。
    pt = list(m["pt"])
    ct = list(convert(pt, m, True))
    locked = [i for i in range(0, 96, 2) if i not in FREE and i + 1 not in FREE]
    forward = [
        {
            x: AZ[
                (
                    m["alphabet"][int(m["mask"][i % 9])].index(x)
                    + AZ.index(m["b"][i % 9])
                    + i // 9 * AZ.index(m["d"][i % 9])
                )
                % 26
            ]
            for x in AZ
        }
        for i in range(97)
    ]
    pairs = lambda s, i: "".join(s[i : i + 2])
    seen = {pairs(pt, i) for i in locked}
    used = {pairs(ct, i) for i in locked}
    for i in range(0, 96, 2):
        if i in locked:
            continue
        if pairs(pt, i) in seen or pairs(ct, i) in used:
            j = rng.choice([k for k in (i, i + 1) if k in FREE])
            for x in rng.sample(AZ, 26):
                pt[j], ct[j] = x, forward[j][x]
                if pairs(pt, i) not in seen and pairs(ct, i) not in used:
                    break
            else:
                return None
        seen.add(pairs(pt, i))
        used.add(pairs(ct, i))
    for step in range(3):
        scores = {label(a, b): sum(x[0] for x in breakdown(pt, a, b, weights[a])) for a, b in PROFILES}
        if all(v >= ref[p]["target"] for p, v in scores.items()):
            return "".join(pt), scores, step
        if step == 2:
            break
        for j in rng.sample(FREE, len(FREE)):
            i = j // 2 * 2
            if j != 96:
                seen.remove(pairs(pt, i))
                used.remove(pairs(ct, i))
            spans = [span for span in windows(HIDDEN) if j in span]
            best = -(10**9)
            for x in AZ:
                pt[j], ct[j] = x, forward[j][x]
                if j != 96 and (pairs(pt, i) in seen or pairs(ct, i) in used):
                    continue
                v = sum(int(weights[4][len(s) - 1][tuple(AZ.index(pt[k]) for k in s)]) for s in spans)
                if v > best:
                    best, choice = v, x
            assert best > -(10**9)
            pt[j], ct[j] = choice, forward[j][choice]
            if j != 96:
                seen.add(pairs(pt, i))
                used.add(pairs(ct, i))
    return None


def controls(keys, weights, ref):
    rng = Random(SEED)
    text = "".join(sources()["carved"])
    cases = {"actual": CT}
    truth = {}
    for rule in RULES:
        pool = [i for i, m in enumerate(keys) if m["rule"] == rule]
        pair_count = 0
        for trial in range(100000):
            ix = rng.choice(pool)
            m = translate(keys[ix], str.maketrans(OTHER, "".join(rng.sample(OTHER, 13))))
            k = rng.randrange(len(text) - len(CT) + 1)
            pt = list(m["pt"])
            for i in FREE:
                pt[i] = text[i + k]
            m["pt"] = "".join(pt)
            ct = convert(m["pt"], m, True)
            if (
                not len(set(rows(ct)))
                == len(set(rows(m["pt"])))
                == len(set(zip(rows(ct), rows(m["pt"]), strict=True)))
            ):
                continue
            pair_count += 1
            verify(m, blocks(ct))
            scores = {
                label(a, b): sum(x[0] for x in breakdown(m["pt"], a, b, weights[a])) for a, b in PROFILES
            }
            if all(v >= ref[p]["target"] for p, v in scores.items()):
                cases[rule] = ct
                truth[rule] = {
                    "attempt": trial + 1,
                    "start": k + 1,
                    "index": ix,
                    "planted": m,
                    "scores": scores,
                }
                break
        else:
            truth[rule] = {
                "attempt": 100000,
                "planted": None,
                "passed_pairs": pair_count,
            }
    rng = Random(SEED + 1)
    for rule in RULES:
        pool = [i for i, m in enumerate(keys) if m["rule"] == rule]
        for trial in range(100):
            ix = rng.choice(pool)
            m = translate(keys[ix], str.maketrans(OTHER, "".join(rng.sample(OTHER, 13))))
            k = rng.randrange(len(text) - len(CT) + 1)
            base = "".join(text[k + i] if i in FREE else x for i, x in enumerate(m["pt"]))
            improved = improve(m | {"pt": base}, rng, weights, ref)
            if improved:
                m["pt"], scores, steps = improved
                ct = convert(m["pt"], m, True)
                verify(m, blocks(ct))
                changes = sum(x != y for x, y in zip(m["pt"], base, strict=True))
                cases["constructed_" + rule] = ct
                truth["constructed_" + rule] = {
                    "attempt": trial + 1,
                    "start": k + 1,
                    "index": ix,
                    "planted": m,
                    "scores": scores,
                    "passes": steps,
                    "changes": changes,
                }
                break
        else:
            truth["constructed_" + rule] = {"attempt": 100, "planted": None}
    filtered = Random(SEED + 2)
    for name, ct in list(cases.items()):
        out = list(ct)
        for i, j in zip(FREE, rng.sample(FREE, len(FREE)), strict=True):
            out[i] = ct[j]
        cases[name + "_shuffle"] = "".join(out)
        for _ in range(100):
            for i, j in zip(FREE, filtered.sample(FREE, len(FREE)), strict=True):
                out[i] = ct[j]
            trial = "".join(out)
            if any(templates(trial, keys).values()):
                cases[name + "_filtered"] = trial
                break
    return cases, truth


def templates(ct, keys):
    result = {rule: defaultdict(list) for rule in RULES}
    tokens = rows(ct)
    for i, m in enumerate(keys):
        t = convert(ct, m, False)
        pairs = rows(t)
        if len(set(tokens)) == len(set(pairs)) == len(set(zip(tokens, pairs))):
            verify(m | {"pt": t}, blocks(ct))
            result[m["rule"]][class_of(t)[0]].append(i)
    return result


def encode(text, order, cut, weights):
    # H161の項を同じ未確定文字を含むものごとにまとめる。
    factors = {}
    for span in windows(HIDDEN[cut:]):
        word = "".join(text[i] for i in span[-order:])
        variables = tuple(sorted(set(word).intersection(OTHER)))
        axes = np.ix_(*(LETTERS for _ in variables))
        index = tuple(axes[variables.index(x)] if x in variables else AZ.index(x) for x in word)
        factors[variables] = factors.get(variables, 0) + weights[len(word) - 1][index]
    base = int(factors.pop((), 0))
    impact = Counter()
    for group, table in factors.items():
        for i, x in enumerate(group):
            impact[x] += float(np.ptp(table, axis=i).mean()) / len(group)
    ranked = "".join(sorted(OTHER, key=lambda x: -impact[x] if x in impact else 1))
    chunks = [struct.pack("<ii", base, len(factors))]
    for group, table in factors.items():
        perm = sorted(group, key=ranked.index)
        block = table.transpose(tuple(group.index(x) for x in perm))
        chunks.append(np.asarray([len(group), *map(ranked.index, perm)], dtype="<i4").tobytes())
        chunks.append(block.astype("<i4").tobytes())
    return ranked, b"".join(chunks)


def maximize(exe, texts, order, cut, weights, deadline):
    answers = {}
    texts = list(texts)
    for i in range(0, len(texts), 32):
        group = texts[i : i + 32]
        names, binary = zip(*(encode(t, order, cut, weights) for t in group))
        raw = subprocess.check_output(
            [exe], input=b"".join(binary), timeout=max(0.01, deadline - perf_counter())
        )
        for text, name, row in zip(group, names, raw.splitlines(), strict=True):
            best, nodes, *code = map(int, row.split())
            assert sorted(code) == list(range(len(OTHER)))
            mapping = str.maketrans(name, "".join(OTHER[x] for x in code))
            terms = breakdown(text.translate(mapping), order, cut, weights)
            assert sum(x[0] for x in terms) == best
            answers[text] = {
                "score": best,
                "nodes": nodes,
                "assignment": OTHER.translate(mapping),
            }
    return answers


def compile_solver(tmp):
    exe = tmp / "maximize.exe"
    subprocess.run(
        [
            "rustc",
            "--edition=2021",
            "-O",
            "-C",
            "codegen-units=1",
            "-C",
            "overflow-checks=on",
            HERE / "maximize.rs",
            "-o",
            exe,
        ],
        check=True,
    )
    return exe


def witness(ct, m, answer):
    raw = convert(ct, m, False)
    canonical, inverse = class_of(raw)
    original = OTHER.translate(inverse)
    mapping = str.maketrans(original, answer["assignment"])
    key = translate(m | {"pt": raw}, mapping)
    assert key["pt"] == canonical.translate(str.maketrans(OTHER, answer["assignment"]))
    verify(key, blocks(ct))
    return key


def examine(exe, ct, keys, weights, ref):
    deadline = perf_counter() + LIMIT
    groups = templates(ct, keys)
    output = dict(**blocks(ct), conditions={})
    for rule, texts in groups.items():
        count = sum(map(len, texts.values()))
        record = {"count": count, "classes": list(texts.values()), "ranking": {}}
        output["conditions"][rule] = record
        if count == 0:
            continue
        for a, b in PROFILES:
            p = label(a, b)
            goal = ref[p]["target"]
            try:
                found = maximize(exe, texts, a, b, weights[a], deadline)
            except subprocess.TimeoutExpired:
                record["ranking"][p] = {"pending": True}
                continue
            top = max(found, key=lambda t: found[t]["score"])
            ix = texts[top][0]
            best = witness(ct, keys[ix], found[top])
            points = breakdown(best["pt"], a, b, weights[a])
            parts = [
                sum(val for val, _, end, _ in points if low <= end <= high)
                for low, high in ((1, 21), (35, 63), (75, 97))
            ]
            low = sorted(points)[:6]
            above = sum(len(texts[t]) for t in found if found[t]["score"] >= goal)
            record["ranking"][p] = {
                "best": found[top]["score"],
                "index": ix,
                "passed": above,
                "scores": [item["score"] for item in found.values()],
                "nodes": sum(item["nodes"] for item in found.values()),
                "sample": best,
                "parts": parts,
                "lowest": low,
            }
    return output


def common(keys, weights):
    # 方式内の全鍵・補完で固定した同一の項のみを比較する。
    result = {}
    for rule in RULES:
        texts = [m["pt"] for m in keys if m["rule"] == rule]
        same = "".join(
            col[0] if len(set(col)) == 1 and col[0] not in OTHER else "?"
            for col in zip(*texts, strict=True)
        )
        result[rule] = {"mask": same}
        for a, b in PROFILES:
            terms = breakdown(texts[0], a, b, weights[a])
            fixed = [t for t in terms if "?" not in same[t[1] - 1 : t[2]]]
            result[rule][label(a, b)] = {
                "fixed": fixed,
                "sum": sum(t[0] for t in fixed),
            }
    return result


def extra_pairs():
    # 公開24字と窓の63字だけで、予約済み5対を外した43対の重複を数える。
    src = "".join(sources()["carved"])
    duplicates = Counter()
    for k in range(len(src) - len(CT) + 1):
        text = "".join(PUBLIC.get(i, src[k + i]) for i in range(len(CT)))
        words = [text[i : i + 2] for i in range(0, 96, 2) if i not in PROTECTED]
        duplicates[len(words) - len(set(words))] += 1
    return duplicates


def main():
    keys = bank()
    weights = models()
    ref = reference(weights)
    cases, truth = controls(keys, weights, ref)
    data = {
        "seed": SEED,
        "direction": "先頭から9列、上から各行を左→右。A=0で初期値b、送りd。"
        "二字組の出力は初出順にpairs、97字目はlast。",
        "reference": ref,
        "common": common(keys, weights),
        "extra_pairs": extra_pairs(),
        "truth": truth,
        "trials": {},
    }
    print(
        "control generation",
        [(k, v["attempt"], v.get("passed_pairs")) for k, v in truth.items()],
        flush=True,
    )
    with TemporaryDirectory() as tmp:
        exe = compile_solver(Path(tmp))
        for name, ct in cases.items():
            t = perf_counter()
            trial = examine(exe, ct, keys, weights, ref)
            data["trials"][name] = trial
            print(
                name,
                [
                    (r["count"], [e.get("best") for e in r["ranking"].values()])
                    for r in trial["conditions"].values()
                ],
                round(perf_counter() - t, 2),
                flush=True,
            )
    (HERE / "results.json").write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
