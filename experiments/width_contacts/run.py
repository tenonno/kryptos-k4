"""H246 実物、鍵を隠した合成、刻字の度数を保つ対照で行の統合を比較する。"""

import gzip
import json
from collections import Counter, defaultdict
from random import Random

from experiments.anchors_replication.restore import ITEMS
from experiments.width_contacts.corpus import (
    BACK,
    FRONT,
    HERE,
    SEED,
    STYLES,
    U,
    read_book,
    save_gz,
)
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

LEGACY = HERE.parent / "width_markov"
N = len(CT)
TRIALS = 10000


def repeats(text, style):
    groups = []
    for side in STYLES[style][1]:
        pairs = defaultdict(list)
        for i in range(side, N - 1, 2):
            pairs[text[i : i + 2]].append(i)
        groups.extend(tuple(x) for x in pairs.values() if len(x) > 1)
    return groups


def graph(w, pairs, code=None, known=None):
    ids = list(range(w))

    def tie(x, y):
        a, b = sorted((ids[x % w], ids[y % w]))
        if a != b:
            ids[:] = [a if j == b else j for j in ids]

    for first, *others in pairs:
        for i in others:
            tie(first, i)
            tie(first + 1, i + 1)
    if known:
        by = {}
        for i, x in known.items():
            tie(i, by.setdefault((x, code[i]), i))
    return ids


def read_from_row(text, ids, known):
    n = len(ids)
    look = {}
    back = {}
    for i, x in known.items():
        row = ids[i % n]
        if look.setdefault((row, text[i]), x) != x or back.setdefault((row, x), text[i]) != text[i]:
            return None
    return {
        i + 1: look[ids[i % n], x]
        for i, x in enumerate(text)
        if i not in known and (ids[i % n], x) in look
    }


def contact(text, ids):
    width = len(ids)
    names = defaultdict(set)
    for i in PUBLIC:
        names[ids[i % width]].add(text[i])
    return [i + 1 for i in U if text[i] in names[ids[i % width]]], sum(
        len(names[ids[i % width]]) for i in U
    )


def components(ids):
    return [[i + 1 for i, j in enumerate(ids) if j == a] for a in sorted(set(ids))]


def predict(code, style, detail=False):
    w, _ = STYLES[style]
    pairs = repeats(code, style)
    row = graph(w, pairs)
    base, _ = contact(code, list(range(w)))
    lower, exposure = contact(code, row)
    direct = set()
    for group in pairs:
        for side in (0, 1):
            ends = {i + side for i in group}
            if ends.intersection(PUBLIC):
                direct.update(ends.difference(PUBLIC))
    assert direct.issubset(i - 1 for i in lower)
    first = graph(w, pairs, code, FRONT)
    first_map = read_from_row(code, first, FRONT)
    held = {i + 1: first_map[i + 1] for i in BACK if first_map and i + 1 in first_map}
    plus = graph(w, pairs, code, PUBLIC)
    found = read_from_row(code, plus, PUBLIC)
    if found is not None:
        assert set(lower).issubset(found)
    result = {
        "base": len(base),
        "L": len(lower),
        "direct": len(direct),
        "R": len(set(row)),
        "largest": max(Counter(row).values()),
        "repeats": sum(len(g) - 1 for g in pairs),
        "exposure": exposure,
        "compatible": int(found is not None),
        "plus_R": len(set(plus)) if found is not None else 0,
        "plus": len(found or {}),
        "front_ok": int(first_map is not None),
        "held": len(held),
        "held_right": sum(BACK[i - 1] == y for i, y in held.items()),
    }
    if detail:
        assert found is not None
        return {
            "score": result,
            "pairs": [[i + 1 for i in group] for group in pairs],
            "components": components(row),
            "components_plus": components(plus),
            "direct": sorted(i + 1 for i in direct),
            "base": base,
            "lower": lower,
            "fixed": found,
            "holdout": held,
        }
    return result


def scramble(text, rng):
    copy = list(text)
    for parity in (0, 1):
        subset = [i for i in U if AZ.index(text[i]) % 2 == parity]
        for i, j in zip(subset, rng.sample(subset, len(subset)), strict=True):
            copy[i] = text[j]
    return "".join(copy)


def digraph_maps(plain, code, style):
    # 平文対を辞書順に並べ、対応する刻字対を連結して保存。未出側は残り同士を辞書順に対応。
    answer = []
    for start in STYLES[style][1]:
        table = {}
        for i in range(start, N - 1, 2):
            assert table.setdefault(plain[i : i + 2], code[i : i + 2]) == code[i : i + 2]
        if len(table) != len(set(table.values())):
            return None
        answer.append("".join(table[k] for k in sorted(table)))
    return answer


def generate(plain, style, regime, rng):
    w, _ = STYLES[style]
    groups = graph(w, repeats(plain, style))
    roots = sorted(set(groups))
    for trial in range(1, TRIALS + 1):
        rank = "".join(rng.sample(AZ, 26))
        if regime == "replacement":
            pool = {j: 2 * rng.randrange(13) + (j + 1) % 2 for j in roots}
        else:
            shifts = [rng.sample(range(x, 26, 2), 13) for x in [0, 1]]
            pool = {j: shifts[(j + 1) % 2].pop() for j in roots}
        key = [pool[j] for j in groups]
        code = "".join(AZ[(rank.index(x) + key[i % w]) % 26] for i, x in enumerate(plain))
        tables = digraph_maps(plain, code, style)
        if tables is not None:
            return {
                "plain": plain,
                "cipher": code,
                "alphabet": rank,
                "key": key,
                "trial": trial,
                "digraph": tables,
            }
    return None


def examples():
    bank = json.loads(gzip.decompress((LEGACY / "samples.json.gz").read_bytes()))["bank"]
    for record in bank:
        record["regime"] = "H243"
        record["digraph"] = digraph_maps(record["plain"], record["cipher"], record["style"])
    selector, maker = Random(SEED), Random(SEED + 1)
    failures = []
    for entry in ITEMS:
        text = read_book(entry)
        for start in sorted(selector.sample(range(0, len(text) - N + 1, N), 8)):
            plain = "".join(PUBLIC.get(i, x) for i, x in enumerate(text[start : start + N]))
            for style in STYLES:
                for regime in ["replacement", "distinct"]:
                    source = {
                        "pg_id": entry["pg_id"],
                        "start": start + 1,
                        "style": style,
                        "regime": regime,
                    }
                    positive = generate(plain, style, regime, maker)
                    if positive:
                        bank.append({**source, **positive})
                    else:
                        failures.append(source)
    return bank, failures


def totals(rows, goal):
    counts = Counter()
    for row in rows:
        counts.update(row)
        counts["n"] += 1
        counts["le"] += int(row["L"] <= goal["L"])
        counts["plus_le"] += int(row["compatible"] and row["plus"] <= goal["plus"])
        counts["plus_gt_L"] += int(row["compatible"] and row["plus"] > row["L"])
        counts["comp_L"] += row["compatible"] * row["L"]
    return dict(counts)


def main():
    bank, failed = examples()
    rng = Random(SEED + 2)
    actual = {style: predict(CT, style, True) for style in STYLES}
    shadows = [scramble(CT, rng) for _ in range(999)]
    controls = {}
    legacy = json.loads((LEGACY / "results.json").read_text(encoding="utf8"))
    for style in STYLES:
        assert {str(i): y for i, y in actual[style]["fixed"].items()} == legacy["actual"][style]["fixed"]
        goal = actual[style]["score"]
        data = {"actual_shuffled": totals([predict(text, style) for text in shadows], goal)}
        for regime in ["H243", "replacement", "distinct"]:
            good, bad = [], []
            for record in bank:
                if record["style"] != style or record["regime"] != regime:
                    continue
                plain, code = record["plain"], record["cipher"]
                assert check_cribs(plain) == (len(PUBLIC), len(PUBLIC))
                outcome = predict(code, style, True)
                fixed = outcome["fixed"]
                assert all(plain[i - 1] == y for i, y in fixed.items())
                if regime == "H243":
                    old = legacy["controls"][style]["data"][record["index"]]
                    assert {str(i): y for i, y in fixed.items()} == old["fixed"]
                hidden = outcome["score"]
                assert hidden["held"] == hidden["held_right"]
                # 鍵を開いて、同じ行を使い回した効果だけを分ける。
                from_plain = contact(plain, graph(len(record["key"]), repeats(plain, style)))[0]
                assert from_plain == outcome["lower"]
                hidden["key_known"] = len(contact(plain, record["key"])[0])
                hidden["R_known"] = len(set(record["key"]))
                assert hidden["L"] <= hidden["plus"] <= hidden["key_known"]
                if regime == "distinct":
                    assert hidden["L"] == hidden["key_known"]
                record["negative"] = scramble(code, rng)
                record["score"] = hidden
                record["negative_score"] = predict(record["negative"], style)
                good.append(hidden)
                bad.append(record["negative_score"])
            data[regime] = {"positive": totals(good, goal), "negative": totals(bad, goal)}
        controls[style] = data
    save_gz("samples.json.gz", {"bank": bank, "actual_shuffled": shadows})
    results = {
        "direction": "forward, phase 1 first, row shift = key[phase-1] with 0=A",
        "digraph": "outputs for observed input pairs sorted by plaintext, unused pairs completed lexically",
        "starts": {s: [x + 1 for x in v[1]] for s, v in STYLES.items()},
        "seeds": {"select": SEED, "key": SEED + 1, "shuffle": SEED + 2},
        "failures": failed,
        "actual": actual,
        "totals": controls,
    }
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf8")
    print(len(bank), "accepted", len(failed), "failed", "max attempts", max(r["trial"] for r in bank))


if __name__ == "__main__":
    main()
