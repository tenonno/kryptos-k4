"""H167　刻字の反復と、ラテン方格の同一の鍵で読める平文対を分けて検査する。"""

import json
from collections import Counter
from itertools import combinations, permutations, product
from pathlib import Path
from random import Random

from experiments.latin_periods.run import group
from experiments.position36_parity.run import fill_rows
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .verify import check, expand, verify_upper

HERE = Path(__file__).resolve().parent
SEED, LIMIT, N = 16745, 64, len(CT)
TRAIN, HELD = [{a + j: x for j, x in enumerate(w)} for a, w in sorted(CRIBS.items())]
LEFT, RIGHT = (44, 45), (92, 93)
COLUMNS = tuple(zip(LEFT, RIGHT))
MASKS = {
    ids: "hide_" + "_".join(str(x + 1) for x in ids)
    for n in range(1, 5)
    for ids in combinations(LEFT + RIGHT, n)
}
MASKS.update({COLUMNS[0]: "first", COLUMNS[1]: "second", LEFT + RIGHT: "both"})
FREE = "".join(x for x in AZ if x not in PUBLIC.values())
WORDS = ["".join(x) for x in product(AZ, repeat=2)]
MODES = [(p, parity) for p in (8, 16) for parity in (False, True)]


def signature(pair):
    """未登場文字の名前だけを変えた平文対を同じ代表で扱う。"""
    seen = {}
    return "".join(seen.setdefault(x, FREE[len(seen)]) if x in FREE else x for x in pair)


ORBITS = {}
for word in WORDS:
    ORBITS.setdefault(signature(word), []).append(word)


def state(ct, fixed, p, parity):
    """必要条件。公開対応を共有する位相だけを合併し、異なる行の選択を強制しない。"""
    merged = group(ct, fixed, p)
    if merged is None:
        return None
    ids, constraints = merged
    labels = {}
    if parity:
        for i, x in fixed.items():
            bit = (i + 1 + AZ.index(ct[i])) % 2
            if labels.setdefault(x, bit) != bit:
                return None
        if max(Counter(labels.values()).values(), default=0) > 13:
            return None
    groups = sorted(constraints, key=lambda g: -len(constraints[g]))
    key = [groups.index(g) for g in ids]
    presets = [{y: x for x, y in constraints[g]} for g in groups]
    cells = [{} for _ in groups]
    if parity:
        for i, y in enumerate(ct):
            bit = (i + 1 + AZ.index(y)) % 2
            if cells[key[i % p]].setdefault(y, bit) != bit:
                return None
    return key, presets, cells, labels


def witness(ct, prepared, parity, seed):
    key, presets, required, known_groups = prepared
    rng = Random(seed)
    for trial in range(1, LIMIT + 1):
        labels = known_groups.copy()
        if parity:
            free = [x for x in AZ if x not in labels]
            odd = set(rng.sample(free, 13 - sum(labels.values())))
            labels.update({x: int(x in odd) for x in free})
        rows = fill_rows(presets, required, labels, True, rng)
        if rows is None:
            continue
        plain = "".join(rows[key[i % len(key)]][y] for i, y in enumerate(ct))
        return {
            "alphabet": AZ,
            "direction": "forward",
            "first_phase": 1,
            "rows": ["".join(sorted(AZ, key=row.get)) for row in rows],
            "key": [k + 1 for k in key],
            "plaintext": plain,
            "trial": trial,
            "odd": "".join(x for x in AZ if labels.get(x)) if parity else None,
        }
    return None


def direct(ct, p, parity):
    partial = state(ct, TRAIN, p, parity)
    if partial is None:
        return {"consistent": False, "predictions": {}, "held": 0, "hits": 0}
    key, rows = partial[:2]
    predictions = {
        i + 1: rows[key[i % p]][y] for i, y in enumerate(ct) if i not in TRAIN and y in rows[key[i % p]]
    }
    held = [j for j in predictions if j - 1 in HELD]
    return {
        "consistent": True,
        "predictions": predictions,
        "held": len(held),
        "hits": sum(HELD[j - 1] == predictions[j] for j in held),
    }


def domain(ct, p, parity, positions, save):
    allowed, failed, records, attempts = [], [], {}, 0
    if state(ct, PUBLIC, p, parity) is not None:
        for rep, orbit in ORBITS.items():
            fixed = PUBLIC | dict(zip(positions, rep))
            prepared = state(ct, fixed, p, parity)
            if prepared is None:
                continue
            record = witness(ct, prepared, parity, f"{SEED}:{ct}:{p}:{parity}:{positions}:{rep}")
            if record is None:
                failed.extend(orbit)
                continue
            attempts = max(attempts, record["trial"])
            for pair in orbit:
                instance = expand(record, rep, pair)
                check(ct, instance, p, parity)
                assert all(instance["plaintext"][i] == x for i, x in zip(positions, pair))
            allowed.extend(orbit)
            if save:
                records[rep] = record
    # 反対向きには、全676通りを文字の同値類でまとめずに独立検査する。
    verify_upper(ct, p, parity, positions, set(allowed) | set(failed))
    options = ["".join(sorted({word[d] for word in allowed})) for d in (0, 1)]
    missing = ["".join(w) for w in product(*options) if "".join(w) not in allowed]
    out = {
        "count": len(allowed),
        "letters": options,
        "exclusions_from_product": missing,
        "pending": sorted(failed),
        "max_attempts": attempts,
    }
    if save:
        out["pairs"] = sorted(allowed)
    return out, records, set(allowed)


def masked(ct, p, parity, subset, save):
    """刻字を伏せた後、同位相に見えている刻字だけで全パターンを構成する。"""
    hidden = set(subset)
    sides = [j for j, pair in enumerate(COLUMNS) if hidden.intersection(pair)]
    visible = [None if i in hidden else x for i, x in enumerate(ct)]
    choices = {}
    for j in sides:
        a, b = COLUMNS[j]
        assert a % p == b % p
        copies = [x for i, x in enumerate(visible) if x is not None and i % p == a % p]
        fixed = [visible[i] for i in (a, b) if i not in hidden]
        choices[j] = list(dict.fromkeys(fixed + copies))
        if len(choices[j]) < 2:
            return {"status": "pending"}, None
    alternatives = {}
    for pattern in product((0, 1), repeat=len(sides)):
        row = visible.copy()
        for d, j in enumerate(sides):
            a, b = COLUMNS[j]
            if b in hidden:
                row[a], row[b] = choices[j][0], choices[j][pattern[d]]
            else:
                row[a] = choices[j][pattern[d]]
        assert all(x == row[i] for i, x in enumerate(visible) if x is not None)
        alternatives["".join("=" if x == 0 else "!" for x in pattern)] = "".join(row)
    base = next(iter(alternatives.values()))
    partial = state(base, PUBLIC, p, parity)
    if partial is None:
        return {"status": "conflict"}, None
    record = witness(base, partial, parity, f"{SEED}:hidden:{base}:{p}:{parity}")
    if record is None:
        return {"status": "pending"}, None
    patterns = {}
    for flag, trial_ct in alternatives.items():
        plain = list(record["plaintext"])
        for i in hidden:
            row = record["rows"][record["key"][i % p] - 1]
            plain[i] = AZ[row.index(trial_ct[i])]
        check(trial_ct, record | {"plaintext": "".join(plain)}, p, parity)
        assert all(
            (plain[COLUMNS[j][0]] == plain[COLUMNS[j][1]]) == (v == "=") for j, v in zip(sides, flag)
        )
        patterns[flag] = {
            "cipher": "".join(trial_ct[i] for i in sorted(hidden)),
            "plain": "".join(plain[i] for i in sorted(hidden)),
        }
    return {"status": "all", "positions": [i + 1 for i in sorted(hidden)], "patterns": patterns}, (
        record if save else None
    )


def multiset(ct, p, parity, save):
    ids = sorted(LEFT + RIGHT)
    passed, failed, records = {}, [], {}
    candidates = sorted(set(permutations(ct[i] for i in ids)))
    for order in candidates:
        text = list(ct)
        for i, x in zip(ids, order):
            text[i] = x
        text = "".join(text)
        prepared = state(text, PUBLIC, p, parity)
        if prepared is None:
            continue
        key = witness(text, prepared, parity, f"{SEED}:multiset:{text}:{p}:{parity}")
        if key is None:
            failed.append("".join(order))
            continue
        check(text, key, p, parity)
        passed["".join(order)] = "".join(key["plaintext"][i] for i in ids)
        if save:
            records["".join(order)] = key
    return {"total": len(candidates), "allowed": passed, "pending": failed}, records


def evaluate(ct, save=False, planted=None):
    result, witnesses = {}, {}
    same = [ct[a] == ct[b] for a, b in COLUMNS]
    for p, parity in MODES:
        name = f"p{p}" + ("_parity" if parity else "")
        stage = {"early": direct(ct, p, parity), "same": same}
        bank = {}
        stage["left"], bank["left"], left = domain(ct, p, parity, LEFT, save)
        if all(same):
            # 両組が同位相かつ同じ刻字のため、証明例も両方に共通。
            stage["right"], right = stage["left"], left
            bank["right"] = "left"
            verify_upper(ct, p, parity, RIGHT, left | set(stage["right"]["pending"]))
        else:
            stage["right"], bank["right"], right = domain(ct, p, parity, RIGHT, save)
        assert bool(left) == bool(right)
        stage["joint_equal"] = len(left) if all(same) else 0
        stage["visible_matches"] = [
            [i + 1 for i, x in enumerate(ct) if i % p == a % p and x == ct[a]] for a in LEFT
        ]
        if planted and p == planted["period"] and (not parity or planted["parity"]):
            text = planted["key"]["plaintext"]
            for positions, valid in ((LEFT, left), (RIGHT, right)):
                assert "".join(text[i] for i in positions) in valid
            assert all(text[i - 1] == x for i, x in stage["early"]["predictions"].items())
        for subset, label in MASKS.items():
            mask_test, bank[label] = masked(ct, p, parity, subset, save)
            stage[label] = mask_test if save else {"status": mask_test["status"]}
        stage["multiset"], bank["multiset"] = multiset(ct, p, parity, save)
        assert not any(stage[k]["pending"] for k in ("left", "right", "multiset")), (name, ct)
        assert not any(stage[k]["status"] == "pending" for k in MASKS.values())
        result[name], witnesses[name] = stage, bank
    return result, witnesses


def synthetic(p, parity, pattern, rng):
    alphabet = "".join(rng.sample(AZ, len(AZ)))
    # 26行を全て生成し、秘密の周期鍵で行を選ぶ。
    row_ids = [rng.randrange((j + 1) % 2, 26, 2) if parity else rng.randrange(26) for j in range(p)]
    rows = ["".join(AZ[(alphabet.index(x) + j) % 26] for x in AZ) for j in range(26)]
    odd = "".join(alphabet[1::2]) if parity else None
    plain = [PUBLIC.get(i, rng.choice(AZ)) for i in range(N)]
    for same, (a, b) in zip(pattern, COLUMNS):
        plain[b] = plain[a] if same else rng.choice(AZ.replace(plain[a], ""))
    ct = "".join(rows[row_ids[i % p]][x] for i, x in enumerate(map(AZ.index, plain)))
    record = {
        "alphabet": AZ,
        "direction": "forward",
        "first_phase": 1,
        "plaintext": "".join(plain),
        "key": [r + 1 for r in row_ids],
        "odd": odd,
        "rows": rows,
    }
    check(ct, record, p, parity)
    return {
        "kind": "positive",
        "cipher": ct,
        "key": record,
        "parity": parity,
        "period": p,
        "pattern": pattern,
    }


def controls():
    rng = Random(SEED)
    samples = [
        synthetic(p, parity, pattern, rng)
        for p, parity in MODES
        for pattern in product((False, True), repeat=2)
    ]
    for mode in ("whole", "hidden"):
        ids = [i for i in range(N) if mode == "whole" or i not in PUBLIC]
        for _ in range(8):
            ct = list(CT)
            for i, source in zip(ids, rng.sample(ids, len(ids))):
                ct[i] = CT[source]
            assert sorted(ct) == sorted(CT)
            samples.append({"kind": mode, "cipher": "".join(ct)})
    return samples


def write(path, data):
    (HERE / path).write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    real, bank = evaluate(CT, save=True)
    for name, row in real.items():
        print(
            name,
            row["left"]["count"],
            row["left"]["letters"],
            row["left"]["exclusions_from_product"],
            row["visible_matches"],
            len(bank[name]["left"]),
            flush=True,
        )
    write("results.json", {"seed": SEED, "limit": LIMIT, "real": real})
    write("examples.json", bank)
    samples = controls()
    for i, item in enumerate(samples):
        item["results"], _ = evaluate(
            item["cipher"], planted=item if item["kind"] == "positive" else None
        )
        if (i + 1) % 4 == 0:
            print("対照", i + 1, "/", len(samples), flush=True)
    write("controls.json", samples)


if __name__ == "__main__":
    main()
