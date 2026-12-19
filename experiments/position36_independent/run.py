"""H156. 36字目を隠したまま、各列の度数から鍵方式を比較する。"""
from collections import Counter
from functools import lru_cache
from itertools import combinations
import json
from math import perm
from pathlib import Path
import os

for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[var] = "1"
import numpy as np

from k4.data import K4_CIPHERTEXT as CT, CRIB_CHARS as KNOWN, STD_ALPHABET as AZ, check_cribs
from k4.k123 import decrypt_k1, decrypt_k3_steps

HERE = Path(__file__).resolve().parent
N, M, TARGET = len(CT), len(AZ), 36 - 1
HIDDEN = set(KNOWN) | {TARGET} | set(range(39 - 1, 46))
KEEP = np.array([i for i in range(N) if i not in HIDDEN])
assert len(KEEP) == 64
DATA = (HERE.parent / "sculpture_text_rk/streams/k123_pt_intended.alpha").read_text().strip()
K3 = decrypt_k3_steps()["plaintext"]
assert DATA.startswith(decrypt_k1()) and DATA.endswith(K3)
TRAIN = DATA[:-len(K3)]
WEIGHTS = tuple(TRAIN.count(letter) + 1 for letter in AZ)
SMALL = np.arange(-3, 4) % M
MODELS = ("progress9", "period16", "small9", "period8")
SEED = 15636
SHUFFLES = 999


@lru_cache(None)
def injective_sum(counts):
    """最後の記号を自由に割り当てた総和から、先行記号と重なる場合を除く。"""
    if not counts:
        return 1
    rest, k = counts[:-1], counts[-1]
    total = injective_sum(rest) * sum(w ** k for w in WEIGHTS)
    for j, f in enumerate(rest):
        merged = rest[:j] + (f + k,) + rest[j + 1:]
        total -= injective_sum(tuple(sorted(merged)))
    return total


def subset_sum(counts):
    """独立検算。平文字ごとに、まだ埋まっていない記号への割り当てを追加する。"""
    dp = [1] + [0] * (2 ** len(counts) - 1)
    for w in WEIGHTS:
        for mask in range(len(dp) - 1, -1, -1):
            for j, f in enumerate(counts):
                bit = 1 << j
                if not mask & bit:
                    dp[mask | bit] += dp[mask] * w ** f
    return dp[-1]


@lru_cache(None)
def ratio(counts):
    num = injective_sum(counts)
    assert num == subset_sum(counts) and num > 0
    return (num * M ** sum(counts)) / (perm(M, len(counts)) * sum(WEIGHTS) ** sum(counts))


@lru_cache(None)
def lookup(n):
    """整列済みの列について、隣接文字の境界をビット列で表す。"""
    table = np.empty(2 ** (n - 1))
    for mask in range(len(table)):
        cuts = [0] + [i for i in range(1, n) if mask & (1 << (i - 1))] + [n]
        table[mask] = ratio(tuple(sorted(b - a for a, b in zip(cuts, cuts[1:]))))
    return table, 1 << np.arange(n - 1, dtype=np.int16)


def column_likelihood(values):
    table, factors = lookup(values.shape[-1])
    ordered = np.sort(values, axis=-1)
    mask = (ordered[..., 1:] != ordered[..., :-1]).astype(np.int16) @ factors
    return table[mask]


def score(samples):
    """渡されるのは実物・対照ともに公開位置と対象位置を除いた64字だけ。"""
    assert samples.shape[1] == len(KEEP)
    out = {name: np.zeros(len(samples)) for name in MODELS}
    slopes = []
    for width in (9, 16, 8):
        for j in range(width):
            ids = np.flatnonzero(KEEP % width == j)
            col = samples[:, ids]
            if width == 9:
                offsets = np.outer(np.arange(M, dtype=np.int16), KEEP[ids] // width).astype(np.int16)
                vals = column_likelihood((col[:, None, :] - offsets) % M)
                slopes.append(vals)
                out["progress9"] += np.log(vals.mean(axis=1))
                out["small9"] += np.log(vals[:, SMALL].mean(axis=1))
            else:
                out[f"period{width}"] += np.log(column_likelihood(col))
    return out, slopes


def rank(values):
    actual, null = values[0], values[1:]
    low = float(1 + np.count_nonzero(null <= actual + 1e-12)) / len(values)
    high = float(1 + np.count_nonzero(null >= actual - 1e-12)) / len(values)
    return {"score": float(actual), "median": float(np.median(null)),
            "p_upper": high, "p_lower": low, "p_two": min(1., 2 * min(low, high))}


def diagnostic(slopes, public):
    """計算済みの列別尤度が、公開語に適合する送りを支持するかを検査。"""
    by_col = []
    for j, likelihoods in enumerate(slopes):
        ids = [i for i in KNOWN if i % 9 == j]
        good = [d for d in range(M)
                if all((KNOWN[a] == KNOWN[b]) ==
                       ((public[b] - public[a] - ((b - a) // 9) * d) % M == 0)
                       for a, b in combinations(ids, 2))]
        expected = [d for d in range(M) if
                    len(set((KNOWN[i], (public[i] - (i // 9) * d) % M) for i in ids)) ==
                    len(set(KNOWN[i] for i in ids)) ==
                    len(set((public[i] - (i // 9) * d) % M for i in ids))]
        assert expected == good
        all_scores = np.log(likelihoods.mean(axis=1))
        restricted = np.log(likelihoods[:, good].mean(axis=1)) if good else None
        best = np.flatnonzero(likelihoods[0] == likelihoods[0].max()).tolist()
        by_col.append((all_scores, restricted, good, best))
    output = {"columns": {j + 1: {"free_log": float(a[0]),
                                   "valid_log": None if b is None else float(b[0]),
                                   "valid_steps": good, "best_steps": best}
                           for j, (a, b, good, best) in enumerate(by_col)}}
    other = [v for j, v in enumerate(by_col) if j != TARGET % 9]
    output["max_ratio"] = rank(np.maximum.reduce([z.max(axis=1) for z in slopes]))
    for label, picked in [("all9", by_col), ("without_target", other)]:
        output[label] = (None if any(b is None for _, b, *_ in picked)
                         else rank(sum(b - a for a, b, *_ in picked)))
    return output


def evaluate(observed, rng, public):
    x = np.array([AZ.index(c) for c in observed], dtype=np.int16)
    samples = np.tile(x, (SHUFFLES + 1, 1))
    rng.permuted(samples[1:], axis=1, out=samples[1:])
    assert np.all(np.sort(samples, axis=1) == np.sort(x))
    values, slopes = score(samples)
    stats = {name: rank(v) for name, v in values.items()}
    for left, right in (("progress9", "period16"), ("small9", "period16"),
                        ("progress9", "period8")):
        stats[f"{left}-{right}"] = rank(values[left] - values[right])
    d = stats["progress9-period16"]
    winner = "progress9" if d["score"] > 0 else "period16" if d["score"] < 0 else None
    stats["higher"] = winner
    stats["supported"] = (winner if winner and d["p_two"] <= .01
                          and stats[winner]["p_upper"] <= .01 else None)
    stats["post_check"] = diagnostic(slopes, public)
    return stats


def extract(cipher):
    return "".join(cipher[i] for i in KEEP)


def public_numbers(cipher):
    return {i: AZ.index(cipher[i]) for i in KNOWN}


def plant(model, start, rng):
    width = {"progress9": 9, "small9": 9, "period16": 16, "period8": 8}[model]
    plain = list(K3[start:start + N])
    for i, c in KNOWN.items():
        plain[i] = c
    plain[TARGET] = KNOWN[(27 if width == 9 else 68) - 1]
    alphabet = "".join(rng.permutation(list(AZ)))
    bases = rng.integers(M, size=width).tolist()
    steps = (rng.integers(M, size=width).tolist() if model == "progress9"
             else rng.integers(-3, 4, size=width).tolist() if model == "small9" else [0] * width)
    cipher = "".join(AZ[(alphabet.index(c) + bases[i % width] +
                         steps[i % width] * (i // width)) % M] for i, c in enumerate(plain))
    return {"model": model, "start_k3_1based": start + 1, "plain": "".join(plain),
            "cipher": cipher, "plain_alphabet": alphabet, "output_alphabet": AZ,
            "order": "forward from position 1, first row 0", "bases": bases, "steps": steps}


def verify_plant(item):
    # 各行が終わるごとに出力表を先頭から送り、97字の順方向を確かめる。
    assert check_cribs(item["plain"]) == (len(KNOWN), len(KNOWN))
    az, alpha = item["output_alphabet"], item["plain_alphabet"]
    assert sorted(alpha) == list(AZ) and az == AZ
    tables = [az[b:] + az[:b] for b in item["bases"]]
    result = []
    for s in range(0, N, len(tables)):
        for j, c in enumerate(item["plain"][s:s + len(tables)]):
            result.append(tables[j][alpha.index(c)])
            d = item["steps"][j]
            tables[j] = tables[j][d:] + tables[j][:d]
    assert "".join(result) == item["cipher"]


def local_check(cipher, stats):
    """実物を列ごとに素朴に再集計。最後に、別枠で公開対応による送りを確認。"""
    columns = {}
    for width in (9, 16, 8):
        primary, small = 0., 0.
        for j in range(width):
            positions = [i for i in range(N) if i % width == j and i not in HIDDEN]
            entries = []
            for d in range(M if width == 9 else 1):
                counts = Counter((AZ.index(cipher[i]) - d * (i // width)) % M for i in positions)
                shape = tuple(sorted(counts.values()))
                entries.append({"step": d, "pairs": sum(u * (u - 1) // 2 for u in shape),
                                "counts": list(shape), "ratio": ratio(shape)})
            primary += np.log(sum(row["ratio"] for row in entries) / len(entries))
            if width == 9:
                small += np.log(sum(entries[d]["ratio"] for d in range(-3, 4)) / 7)
            if j == TARGET % width:
                columns[str(width)] = {"positions": [i + 1 for i in positions], "entries": entries}
        model = "progress9" if width == 9 else f"period{width}"
        assert abs(primary - stats[model]["score"]) < 1e-10
        if width == 9:
            assert abs(small - stats["small9"]["score"]) < 1e-10
    a, b = [i for i in KNOWN if i % 9 == TARGET % 9]
    assert KNOWN[a] == KNOWN[b]
    delta = (AZ.index(cipher[b]) - AZ.index(cipher[a])) % M
    step = (delta * pow((b - a) // 9, -1, M)) % M
    assert (AZ.index(cipher[a]) + step * ((TARGET - a) // 9)) % M == AZ.index(cipher[TARGET])
    z = columns["9"]["entries"]
    columns["9"].update({"public_step": step, "prediction": KNOWN[a],
                         "higher_steps": sum(r["ratio"] > z[step]["ratio"] for r in z),
                         "tied_steps": sum(r["ratio"] == z[step]["ratio"] for r in z)})
    for width in (8, 16):
        predicted = {KNOWN[i] for i in KNOWN if i % width == TARGET % width
                     and cipher[i] == cipher[TARGET]}
        assert len(predicted) == 1
        columns[str(width)]["prediction"] = predicted.pop()
    return columns


def third_column_example(stats):
    columns = stats["post_check"]["columns"]
    assert columns[3]["best_steps"] == [1] and 1 in columns[3]["valid_steps"]
    steps = [1 if j == 3 else min(columns[j]["valid_steps"]) for j in range(1, 10)]
    tables = []
    for j, d in enumerate(steps):
        mapping = {c: AZ[(AZ.index(CT[i]) - (i // 9) * d) % M]
                   for i, c in KNOWN.items() if i % 9 == j}
        free = iter(sorted(set(AZ) - set(mapping.values())))
        tables.append("".join(mapping[c] if c in mapping else next(free) for c in AZ))
    plain = "".join(AZ[tables[i % 9].index(AZ[(AZ.index(c) - steps[i % 9] * (i // 9)) % M])]
                    for i, c in enumerate(CT))
    assert check_cribs(plain) == (len(KNOWN), len(KNOWN))
    # 行が変わるたびに各換字表の記号を物理的に置き換える。
    rows = tables.copy()
    encrypted = []
    for i, letter in enumerate(plain):
        j = i % len(rows)
        encrypted.append(rows[j][AZ.index(letter)])
        d = steps[j]
        rows[j] = rows[j].translate(str.maketrans(AZ, AZ[d:] + AZ[:d]))
    assert "".join(encrypted) == CT
    groups = {}
    for i in range(2, N, 9):
        groups.setdefault(plain[i], []).append(i + 1)
    return {"purpose": "compatibility witness only", "direction": "forward, index 1 in row 0",
            "plain_alphabet": AZ, "output_alphabet": AZ, "steps": steps, "tables": tables,
            "plain": plain, "cipher": CT, "third_column_equal_positions": list(groups.values())}


def main():
    rng = np.random.default_rng(SEED)
    stats = evaluate(extract(CT), rng, public_numbers(CT))
    cols = local_check(CT, stats)
    out = {"seed": SEED, "shuffles_each": SHUFFLES, "weights": dict(zip(AZ, WEIGHTS)),
           "included": (KEEP + 1).tolist(), "observed": stats, "target_column": cols, "power": {},
           "post_check_example": third_column_example(stats)}
    print(stats["progress9-period16"], stats["post_check"]["max_ratio"], flush=True)
    starts = rng.choice(len(K3) - N + 1, 64, replace=False)
    controls = []
    for model in MODELS:
        cases = []
        for start in starts:
            item = plant(model, int(start), rng)
            verify_plant(item)
            case = evaluate(extract(item["cipher"]), rng, public_numbers(item["cipher"]))
            item["higher"], item["supported"] = case["higher"], case["supported"]
            item["difference"] = case["progress9-period16"]
            item["post_check"] = {k: case["post_check"][k] for k in ("all9", "without_target", "max_ratio")}
            cases.append(case)
            controls.append(item)
        side = "progress9" if model in ("progress9", "small9") else "period16"
        out["power"][model] = {
            "n": len(cases), "correct_sign": sum(c["higher"] == side for c in cases),
            "supported_correct": sum(c["supported"] == side for c in cases),
            "supported_wrong": sum(c["supported"] not in (side, None) for c in cases),
            "own_upper_1_percent": sum(c[model]["p_upper"] <= .01 for c in cases)}
        for label in ("all9", "without_target", "max_ratio"):
            evaluated = [c["post_check"][label] for c in cases if c["post_check"][label]]
            out["power"][model][label] = {"valid": len(evaluated),
                                          "upper_1_percent": sum(x["p_upper"] <= .01 for x in evaluated)}
        print(model, out["power"][model], flush=True)
    (HERE / "results.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    (HERE / "positives.json").write_text("[\n" + ",\n".join(map(json.dumps, controls))
                                         + "\n]\n", encoding="utf-8")


if __name__ == "__main__":
    main()
