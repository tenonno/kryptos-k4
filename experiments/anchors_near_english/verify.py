"""H204の候補集合、独立の再暗号化、境界点、最高点＋1の到達不能を検査する。"""

import json
import subprocess
from math import factorial
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

from experiments.anchors_near_order.verify import (
    AZ,
    CT,
    PUBLIC,
    check_cribs,
    check_witness,
    find_keys,
    linear,
    valid_orders,
)
from experiments.anchors_near_order.verify_extra import ordinary, repairs, swaps
from experiments.position36_global.run import prepare, query
from experiments.position36_global.verify import (
    SEGMENTS,
    UNUSED,
    key_bytes,
    language,
    load,
    plain_score,
    rust_tables,
)
from k4.k123 import decrypt_k1, decrypt_k2, decrypt_k3_steps

from .model import HERE, SOURCE, banks

M = len(AZ)
LEFT = [AZ.index(x) for x in UNUSED]


def key(ex):
    return ex["cipher_table"], tuple(ex["initial"] + ex["step"])


def verify_keys(all_keys):
    source = load(SOURCE / "examples.json")["cases"]["real"]["standard"]
    joint = load(SOURCE / "four.json")["cases"]["real"]["joint"]["examples"]
    info = linear(CT, PUBLIC)
    layers, _ = swaps()
    independent = {}
    for i, name in enumerate(("single", "double", "triple"), 1):
        independent[name] = set()
        for candidates in ordinary(layers[i], AZ, info):
            independent[name].update(find_keys(CT, candidates, info))
    independent["joint"] = set(map(key, joint))
    independent["adjacent"] = set(map(key, source["adjacent"])) - set(map(key, source["any"]))
    y = repairs(1)
    independent["kryptos"] = find_keys(CT, y[valid_orders(y, *info[-2:])], info)
    for label, members in all_keys.items():
        assert len(members) == len(independent[label])
        assert set(map(key, members)) == independent[label]
        for member in members:
            assert "".join(x for x in member["plain_table"] if x in UNUSED) == UNUSED
            assert reencrypt(member, decode(member, CT)) == CT


def decode(k, ct):
    chars = []
    for c, code in enumerate(ct):
        row, col = divmod(c, 9)
        delta = k["initial"][col] + row * k["step"][col]
        chars.append(k["plain_table"][(k["cipher_table"].index(code) - delta) % M])
    pt = "".join(chars)
    assert check_cribs(pt) == (24, 24)
    return pt


def reencrypt(ex, pt):
    x, y = ex["plain_table"], ex["cipher_table"]
    assert sorted(x) == sorted(y) == list(AZ)
    assert check_cribs(pt) == (24, 24)
    result = [None] * len(CT)
    for column, start in enumerate(ex["initial"]):
        line = y[start:] + y[:start]
        step = ex["step"][column]
        for i in range(column, len(CT), 9):
            result[i] = line[x.index(pt[i])]
            line = line[step:] + line[:step]
    return "".join(result)


def scores(pt, w):
    values = []
    for positions in SEGMENTS:
        v = 0
        for i in positions:
            ids = tuple(map(AZ.index, pt[max(i - 3, positions[0]) : i + 1]))
            v += int(w[len(ids) - 1][ids])
        values.append(v)
    return values


def references(w):
    carved = decrypt_k1() + decrypt_k2() + decrypt_k3_steps()["plaintext"]
    sections = [carved[i : i + len(CT)] for i in range(1 + len(carved) - len(CT))]
    points = [sum(scores(s, w)) for s in sections]
    books = load(HERE.parent / "running_key_followup/identification/dataset/truth.json")
    by_pair = {x["pair_id"]: x["plaintext_97"] for x in books}
    assert len(points) == 672 and len(by_pair) == 48
    start = points.index(min(points))
    plain = "".join(PUBLIC.get(i, c) for i, c in enumerate(sections[start]))
    return [min(points), min(sum(scores(s, w)) for s in by_pair.values())], start + 1, plain


def confirm(row, ix, keys, ct, focus, w):
    k = keys[ix - 1]
    ex = row["best"]
    pt = ex["plaintext"]
    assert key(ex) == key(k)
    assert all(
        x in UNUSED and y in UNUSED or x == y
        for x, y in zip(k["plain_table"], ex["plain_table"], strict=True)
    )
    assert reencrypt(ex, pt) == ct
    assert scores(pt, w) == row["parts"] and plain_score(pt, w) == sum(row["parts"]) == row["value"]
    assert "".join(pt[i - 1] for i in focus) == row["focus"]
    if "ties" in row:
        assert 1 <= row["ties"] <= factorial(13) and row["value"] <= row["bound"]
    if ct == CT:
        check_witness(ct, ex)


def higher(folder, exe, keys, ct, target, rng, duration):
    # 仮名の番号を無作為に入れ替えたH162の入力。実物の刻字を渡す表現を用いる。
    buf = bytearray()
    for k in keys:
        text = decode(k, ct)
        raw = [M + UNUSED.index(x) if x in UNUSED else AZ.index(x) for x in text]
        buf.extend(key_bytes(raw, LEFT, rng))
    (folder / "keys.bin").write_bytes(buf)
    try:
        (fields,) = query(folder, exe, [list(map(AZ.index, CT))], target, duration)
    except subprocess.TimeoutExpired:
        return False
    assert fields[0] == len(keys) and not fields[5]
    return True


def main():
    saved = load(HERE / "results.json")
    w = language()
    refs, start, text = references(w)
    assert saved["levels"] == refs == [36111500, 39270081] and start == saved["stone_start"]
    assert saved["first_row"] == 0 and saved["direction"] == "forward"
    assert saved["first_column"] == saved["first_pair"] == 1
    rng = Random(saved["seed"])
    counts = {"examples": 0, "real": 0, "planted": 0}
    extra = {}
    negative = set()
    with TemporaryDirectory(prefix="k4_204_verify_") as temp:
        folder = Path(temp)
        keys = banks(folder)
        verify_keys(keys)
        exe = prepare(folder, w)
        rust_tables(folder, LEFT, w)
        for name, group in saved["groups"].items():
            candidates = keys[name]
            assert len(candidates) == group["keys"] and group["tables"] == len(candidates) * factorial(
                13
            )
            trials = group["tests"]
            assert trials["real"]["cipher"] == CT
            shuffle = trials["shuffled"]["cipher"]
            negative.add(shuffle)
            assert sorted(shuffle) == sorted(CT)
            assert all(t["cipher"][i] == CT[i] for t in trials.values() for i in PUBLIC)
            truth = group["truth"]
            planted = truth["planted"]
            assert key(planted) == key(candidates[truth["index"] - 1]) and planted["plaintext"] == text
            assert reencrypt(planted, text) == trials["positive"]["cipher"]
            counts["planted"] += 1
            extra[name] = {}
            for label, trial in trials.items():
                assert trial["decided"]
                ct = trial["cipher"]
                rows = []
                if "entries" in trial:
                    entries = trial["entries"]
                    assert len(entries) == len(candidates)
                    for ix, item in enumerate(entries, 1):
                        assert item["index"] == ix
                        rows.append((ix, item))
                    assert trial["passes"] == [sum(r["value"] >= t for r in entries) for t in refs]
                    assert (
                        max(r["value"] for r in entries)
                        == trial["top"]
                        == entries[trial["index"] - 1]["value"]
                    )
                else:
                    for q in trial["queries"]:
                        if "hit" in q:
                            assert q["start"] + q["tested"] - 1 == q["hit"] and q["value"] >= q["level"]
                            rows.append((q["hit"], q))
                        else:
                            assert q["start"] + q["tested"] - 1 == len(candidates)
                    if "optimum" in trial:
                        assert trial["top"] == trial["optimum"]["value"]
                        rows.append((trial["index"], trial["optimum"]))
                    if trial["maximum_decided"]:
                        assert trial["passes"] == [trial["top"] >= t for t in refs]
                for ix, item in rows:
                    confirm(item, ix, candidates, ct, saved["focus"], w)
                    counts["examples"] += 1
                    counts["real"] += int(label == "real")
                if label == "real" and "entries" in trial:
                    for ix, k in enumerate(candidates):
                        level = trial["entries"][ix]["value"] + 1
                        extra[name][str(ix + 1)] = higher(folder, exe, [k], ct, level, rng, 10)
                        print(
                            name,
                            ix + 1,
                            "最高点の次の整数は未到達",
                            extra[name][str(ix + 1)],
                            flush=True,
                        )
                if label == "real" and "queries" in trial:
                    extra[name]["threshold"] = higher(folder, exe, candidates, ct, refs[0], rng, 60)
                    if trial["maximum_decided"]:
                        extra[name]["all"] = higher(
                            folder, exe, candidates, ct, trial["top"] + 1, rng, 60
                        )
                    print(name, "全鍵", extra[name], flush=True)
    assert len(negative) == 1 and (HERE / "results.json").is_file()
    checked = {"counts": counts, "levels": refs, "start": start, "higher_excluded": extra}
    (HERE / "verification.json").write_text(json.dumps(checked, indent=2) + "\n", encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
