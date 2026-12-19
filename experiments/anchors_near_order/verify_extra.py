"""H194　追加検査を番号表側から列挙し、独立の消去順・再暗号化でも確かめる。"""

import json
from itertools import permutations

from .verify import (
    AZ,
    HERE,
    KP,
    PUBLIC,
    M,
    check_witness,
    distances,
    find_keys,
    layer_counts,
    linear,
    np,
    valid_orders,
)


def swaps():
    # kより小さい字のどれかとkの番号を交換する。Rustでは文字列の場所を交換した。
    layers = [np.arange(M, dtype=np.uint8)[None, :]] + [np.empty((0, M), dtype=np.uint8)] * 3
    prefixes = []
    for k in range(M):
        prefixes.append(len(layers[3]))
        for d in (3, 2, 1):
            prior = layers[d - 1]
            add = np.tile(prior, (k, 1))
            for i in range(k):
                group = add[i * len(prior) : (i + 1) * len(prior)]
                group[:, k] = prior[:, i]
                group[:, i] = k
            layers[d] = np.concatenate((layers[d], add))
    assert list(map(len, layers)) == layer_counts("any", 3)
    return layers, prefixes


def repairs(inverse):
    evens, odds = ([], [])
    v = np.asarray(list(map(KP.index, AZ)), dtype=np.int16)
    for i, value in enumerate(v):
        if (i + value) % 2 != inverse:
            (odds if i % 2 else evens).append(i)
    seq = np.asarray(list(permutations(odds)))
    out = np.tile(v, (len(seq), 1))
    out[:, evens] = v[seq]
    out[np.arange(len(seq))[:, None], seq] = v[evens]
    assert np.all((out + np.arange(M)) % 2 == inverse)
    return out


def ordinary(src, label, info):
    index = list(map(label.index, AZ))
    for i in range(0, len(src), 50000):
        y = src[i : i + 50000, index].astype(np.int16)
        yield y[valid_orders(y, *info[-2:])]


def fourth(triples, prefixes, label, info):
    # 4個目の交換の差分が法13の1式を満たす組だけを実体化する。
    index = list(map(label.index, AZ))
    f = max(info[-1], key=np.count_nonzero)[list(map(AZ.index, label))]
    for k, lim in enumerate(prefixes):
        for start in range(0, lim, 20000):
            z = triples[start : min(lim, start + 20000)].astype(np.int16)
            assert np.all(z[:, k:] == np.arange(k, M))
            diff = (k - z[:, :k]) * (f[:k] - f[k])
            i, j = np.nonzero(((z @ f)[:, None] + diff) % 13 == 0)
            options = z[i]
            rows = np.arange(len(i))
            options[:, k] = z[i, j]
            options[rows, j] = k
            y = options[:, index]
            yield y[valid_orders(y, *info[-2:])]


def solve(ct, groups, info, row):
    count = 0
    out = set()
    for candidates in groups:
        if len(candidates):
            count += len(candidates)
            out.update(find_keys(ct, candidates, info))
    assert count == row["linear"] and len(out) == row["keys"]
    if "tables" in row:
        assert len({order for order, _ in out}) == row["tables"]
    return out


def flags(ct, order, key):
    a, d = key[:9], key[9:]
    ids = [(order.index(x) - a[i % 9] - d[i % 9] * (i // 9)) % 26 for i, x in enumerate(ct)]
    by_name = {x: ids[i] for i, x in PUBLIC.items()}
    match = lambda start, text: ids[start - 1 : start - 1 + len(text)] == list(map(by_name.get, text))
    lan = match(40, "LAN")
    both = match(45, "IN") and match(93, "IN")
    common = lan and both and match(78, "N")
    return {
        "36O": match(36, "O"),
        "36I": match(36, "I"),
        "LAN": lan,
        "IN": both,
        "78N": match(78, "N"),
        "same": ids[45] == ids[77],
        "not41A": not match(41, "A"),
        "joint": lan and both,
        "joint36O78N": common and match(36, "O"),
        "joint36I78N": common and match(36, "I"),
    }


def decode(ex):
    return ex["cipher_table"], tuple(ex["initial"] + ex["step"])


def main():
    original, sensitivity, four = [
        json.loads((HERE / (s + ".json")).read_text(encoding="utf-8"))
        for s in ("results", "sensitivity", "four")
    ]
    for docs in (sensitivity, four):
        assert docs["direction"] == "forward" and docs["first_row"] == 0
        assert docs["first_column"] == docs["first_pair"] == 1
        assert docs["cases"].keys() == original["cases"].keys()
    layers, prefixes = swaps()
    repair = [repairs(0), repairs(1)]
    total = 0
    for name, original_case in original["cases"].items():
        ct = original_case["cipher"]
        info = linear(ct, PUBLIC)
        res = sensitivity["cases"][name]
        for ex in res["examples"].values():
            check_witness(ct, ex)
            total += 1
        assert len(res["standard"]) == len(layers)
        for d, (src, row) in enumerate(zip(layers, res["standard"])):
            assert d == row["distance"] and len(src) == row["tested"] and row["done"]
            keys = solve(ct, ordinary(src, AZ, info), info, row)
            status = {k: flags(ct, *k) for k in keys}
            assert row["counts"] == {q: sum(ok[q] for ok in status.values()) for q in row["counts"]}
            assert set(row["examples"]) == {q for q, n in row["counts"].items() if n}
            for q, tag in row["examples"].items():
                assert status[decode(res["examples"][tag])][q]
            if name == "real":
                other = original_case["tests"]["kryptos"]["any"]["layers"][d]
                assert not solve(ct, ordinary(src, KP, info), info, other)
        assert len(res["kryptos"]) == 2
        for src, row in zip(repair, res["kryptos"]):
            assert len(src) == row["tested"] and row["done"]
            keys = solve(ct, ordinary(src, AZ, info), info, row)
            if keys:
                best = decode(res["examples"][row["example"]])
                assert best in keys and distances(KP, best[0]) == {
                    "adjacent": row["adjacent"],
                    "any": row["distance"],
                }
                assert min(distances(KP, order)["adjacent"] for order, _ in keys) == row["adjacent"]
        print(name, "任意交換3回までと偶奇をそろえた上界に一致", flush=True)
        for mode, base in (("joint", AZ), ("kryptos", KP)):
            row = four["cases"][name][mode]
            assert row["done"] and row["tested"] == layer_counts("any", 4)[4]
            for ex in row["examples"]:
                total += 1
                check_witness(ct, ex)
                assert distances(base, ex["cipher_table"])["any"] == 4
                assert mode == "kryptos" or flags(ct, *decode(ex))["joint"]
            assert row["keys"] == len(row["examples"])
            if name == "real":
                fixed = PUBLIC.copy()
                if mode == "joint":
                    for i, text in [(39, "LAN"), (44, "IN"), (92, "IN")]:
                        fixed.update(enumerate(text, i))
                second = linear(ct, fixed)
                keys = solve(ct, fourth(layers[3], prefixes, base, second), second, row)
                assert keys == set(map(decode, row["examples"]))
                print(name, mode, "交換4回の全解に一致", flush=True)
    print("追加の再暗号化", total, "例")


if __name__ == "__main__":
    main()
