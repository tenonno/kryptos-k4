"""H194の検算。平文字の番号も変数にし、順列の距離を独立に計算する。"""

import json
import os
from itertools import combinations, product
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
import numpy as np

from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
TRAIN, HELD = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
M, SIZE = len(AZ), len(CT)
CTAGS = [i for i in range(SIZE) if i not in PUBLIC]
FREE = set(AZ).difference(PUBLIC.values())


def matrices(ct, fixed, modulus):
    """各公開文字の番号を18個の鍵とともに解き、刻字番号を右辺として残す。"""
    letters = sorted(set(fixed.values()))
    n = 18 + len(letters)
    rows = [[1] + [0] * (n + M - 1)]
    for i, x in fixed.items():
        e = [0] * (n + M)
        r, j = divmod(i, 9)
        e[18 + letters.index(x)] = e[j] = e[n + AZ.index(ct[i])] = 1
        e[9 + j] = r
        rows.append(e)
    for a, b in combinations(range(0, SIZE - 1, 2), 2):
        if ct[a : a + 2] != ct[b : b + 2]:
            continue
        for i, j in ((a, b), (a + 1, b + 1)):
            e = [0] * (n + M)
            e[i % 9] += 1
            e[j % 9] -= 1
            e[9 + i % 9] += i // 9
            e[9 + j % 9] -= j // 9
            rows.append(e)
    z = np.asarray(rows, dtype=np.int16)
    pivots, free = [], []
    for col in reversed(range(n)):
        a = len(pivots)
        opts = np.flatnonzero(z[a:, col] % modulus)
        if not len(opts):
            free.append(col)
            continue
        j = a + opts[0]
        z[[j, a]] = z[[a, j]]
        v = z[a] * pow(int(z[a, col]), -1, modulus) % modulus
        z = (z - z[:, col : col + 1] * v) % modulus
        z[a] = v
        pivots.append(col)
    dep = np.zeros((n, M), dtype=np.int16)
    dep[pivots] = z[: len(pivots), n:]
    basis = np.eye(n, dtype=np.int16)[free]
    basis[:, pivots] = -z[: len(pivots), free].T % modulus
    return dep, basis, z[len(pivots) :, n:]


def linear(ct, fixed):
    a, b, c = matrices(ct, fixed, 2)
    d, e, f = matrices(ct, fixed, 13)
    return (13 * a + 14 * d) % M, b, e, c, f


def moves(base):
    y = np.array([base.index(c) for c in AZ], dtype=np.int16)
    orders = [y]
    for i, j in combinations(range(M), 2):
        new = y.copy()
        new[[i, j]] = new[[j, i]]
        orders.append(new)
    return np.asarray(orders)


def alphabet(ranks):
    return "".join(AZ[i] for i in ranks.argsort())


def valid_orders(y, c, f):
    return np.all(y @ c.T % 2 == 0, axis=1) & np.all(y @ f.T % 13 == 0, axis=1)


def check_front(ct, base, saved):
    proj, b, e, c, f = linear(ct, TRAIN)
    orders = moves(base)
    labels = sorted(set(TRAIN.values()))
    signature = {}
    for i in HELD:
        r, j = divmod(i, 9)
        possible = []
        for k, x in enumerate(labels):
            if all(
                not np.any((t[:, j] + r * t[:, j + 9] + t[:, 18 + k]) % mod)
                for t, mod in ((b, 2), (e, 13))
            ):
                possible.append((18 + k, x))
        signature[i] = possible
    hits, count, predictions = 0, 0, {}
    for y in orders[valid_orders(orders, c, f)]:
        vec = proj @ y % M
        inconsistent = any(
            vec[i] == vec[j] and np.array_equal(b[:, i], b[:, j]) and np.array_equal(e[:, i], e[:, j])
            for i, j in combinations(range(18, len(vec)), 2)
        )
        if inconsistent:
            continue
        count += 1
        calls = {}
        for i, opts in signature.items():
            plain = (y[AZ.index(ct[i])] - vec[i % 9] - i // 9 * vec[i % 9 + 9]) % M
            for j, x in opts:
                if vec[j] == plain:
                    calls[str(i + 1)] = x
                    hits += int(HELD[i] == x)
        if calls:
            predictions[alphabet(y)] = calls
    assert saved["checked"] == len(orders) and len(orders) - count == saved["incompatible"]
    assert saved["hits"] == hits and predictions == {r["order"]: r["calls"] for r in saved["direct"]}


def distances(base, order):
    v = [base.index(x) for x in order]
    inversions = sum(x > y for x, y in combinations(v, 2))
    cycles = 0
    seen = set()
    for i in range(M):
        if i not in seen:
            cycles += 1
        while i not in seen:
            seen.add(i)
            i = v[i]
    return {"any": M - cycles, "adjacent": inversions}


def layer_counts(kind, top):
    prior = [1] + [0] * top
    for size in range(2, M + 1):
        now = prior.copy()
        for cost in range(1, top + 1):
            if kind == "any":
                now[cost] += (size - 1) * prior[cost - 1]
            else:
                now[cost] += sum(prior[max(0, cost - size + 1) : cost])
        prior = now
    return prior


def adjacent_layers(top):
    """転倒数ごとに並べた位置番号を一段ずつ作り、最後の要素を挿入する。"""
    rows = [np.arange(M, dtype=np.uint8)[None, :]] + [np.empty((0, M), dtype=np.uint8)] * top
    for k in range(1, M):
        new = [rows[0]]
        for d in range(1, top + 1):
            prior = [rows[d]]
            for i in range(1, min(k, d) + 1):
                positions = list(range(M))
                positions.insert(k - i, positions.pop(k))
                prior.append(np.take(rows[d - i], positions, axis=1))
            new.append(np.concatenate(prior, axis=0))
        rows = new
    return rows


def find_keys(ct, y, info):
    """右辺から復元した鍵と全ての同次解を合わせ、公開文字の単射性から順に検査。"""
    projection, b, e, _, _ = info
    two = [np.asarray(row, dtype=np.int16) @ b for row in product(range(2), repeat=len(b))]
    prime = [np.asarray(row, dtype=np.int16) @ e for row in product(range(13), repeat=len(e))]
    offsets = np.array([(13 * a + 14 * v) % M for a in two for v in prime])
    codes = np.array(list(map(AZ.index, ct)))
    odd = (np.arange(1, SIZE + 1) + codes) % 2 == 1
    needed = len({ct[i : i + 2] for i in range(0, SIZE - 1, 2)})
    found = set()
    for first in range(0, len(y), 1000):
        values = y[first : first + 1000]
        a = (values @ projection.T) % M
        ranks = (a[:, None, 18:] + offsets[None, :, 18:]) % M
        i, j = np.nonzero(np.all(np.diff(np.sort(ranks, axis=-1), axis=-1) > 0, axis=-1))
        keys = (a[i, :18] + offsets[j, :18]) % M
        raw = values[i[:, None], codes[None, :]]
        for pos in range(SIZE):
            raw[:, pos] -= keys[:, pos % 9] + (pos // 9) * keys[:, 9 + pos % 9]
        raw %= M
        masks = np.left_shift(np.uint32(1), raw.astype(np.uint32))
        pos = np.bitwise_or.reduce(masks[:, odd], axis=1)
        neg = np.bitwise_or.reduce(masks[:, ~odd], axis=1)
        for k in np.flatnonzero((pos & neg) == 0):
            if max(int(pos[k]).bit_count(), int(neg[k]).bit_count()) > 13:
                continue
            pairs = set(zip(raw[k, :-1:2], raw[k, 1::2]))
            if len(pairs) == needed:
                found.add((alphabet(values[i[k]]), tuple(keys[k].tolist())))
    return found


def check_witness(ct, record):
    pt, x, y = record["plaintext"], record["plain_table"], record["cipher_table"]
    a, d, odd = record["initial"], record["step"], set(record["odd"])
    assert len(pt) == len(ct) == 97 and sorted(x) == sorted(y) == list(AZ)
    assert len(a) == len(d) == 9 and all(0 <= i < M for i in a + d)
    assert check_cribs(pt) == (24, 24)
    for j in range(9):
        row = y[a[j] :] + y[: a[j]]
        for k in range(j, SIZE, 9):
            assert row[x.index(pt[k])] == ct[k]
            row = row[d[j] :] + row[: d[j]]
    assert len(odd) == 13 and odd <= set(AZ)
    assert all((v in odd) == bool((i + AZ.index(c)) % 2) for i, (v, c) in enumerate(zip(pt, ct), 1))
    table = {}
    for n in (1, 2):
        domain = ["".join(word) for word in product(AZ, repeat=n)]
        seq = record["words"][str(n)]
        values = [seq[i : i + n] for i in range(0, len(seq), n)]
        assert sorted(values) == domain
        table.update(zip(domain, values))
    assert "".join(table[pt[i : i + 2]] for i in range(0, len(pt), 2)) == ct


def check_summary(result, records):
    texts = [r["plaintext"] for r in records]
    assert result["tables"] == len({r["cipher_table"] for r in records})
    choices = {}
    for i in CTAGS:
        values = {s[i] for s in texts}
        choices[str(i + 1)] = "".join(x for x in AZ if x in values or x in FREE and values & FREE)
    assert choices == result["domains"] and result["forced"] == {
        i: x for i, x in choices.items() if len(x) == 1
    }
    assert result["counts"] == {
        "36O": sum(t[35] == "O" for t in texts),
        "36I": sum(t[35] == "I" for t in texts),
        "LAN": sum(t[39:42] == "LAN" for t in texts),
        "IN": sum(t[44:46] + t[92:94] == "ININ" for t in texts),
        "78N": sum(t[77] == "N" for t in texts),
        "same": sum(t[45] == t[77] for t in texts),
    }


def main():
    result, examples = [
        json.loads((HERE / f"{name}.json").read_text(encoding="utf-8"))
        for name in ("results", "examples")
    ]
    assert result["bases"] == {"standard": AZ, "kryptos": KP}
    assert examples["direction"] == "forward" and examples["first_row"] == 0
    assert examples["first_column"] == examples["first_pair"] == 1
    assert len(result["cases"]) == 6 and result["cases"]["real"]["cipher"] == CT
    levels = adjacent_layers(7)
    assert list(map(len, levels)) == layer_counts("adjacent", 7)
    total = 0
    for name, entry in result["cases"].items():
        ct = entry["cipher"]
        bank = examples["cases"][name]
        if name.startswith("shuffle_"):
            source = result["cases"][name[8:]]["cipher"]
            assert sorted(ct) == sorted(source)
            assert all(ct[j] == source[j] for j in PUBLIC)
            assert all(ct[i : i + 2] == source[i : i + 2] for i in (32, 42, 44, 92, 50, 80))
        if "planted" in bank:
            check_witness(ct, bank["planted"])
            ds = distances(AZ, bank["planted"]["cipher_table"])
            assert all(entry["tests"]["standard"][m]["minimum"] <= n for m, n in ds.items())
        info = linear(ct, PUBLIC)
        _, b, e, c, f = info
        for label, base in result["bases"].items():
            group = entry["tests"][label]
            check_front(ct, base, group["front"])
            for kind in ("any", "adjacent"):
                data = group[kind]
                assert data["offset_counts"] == [2 ** len(b), 13 ** len(e)]
                layers = data["layers"]
                sizes = layer_counts(kind, len(layers) - 1)
                entries = bank[label][kind]
                total += len(entries)
                assert len(entries) == sum(level["keys"] for level in layers)
                verified = set()
                for rec in entries:
                    check_witness(ct, rec)
                    assert (
                        rec["initial"][0] == 0
                        and distances(base, rec["cipher_table"])[kind] == data["minimum"]
                    )
                    verified.add((rec["cipher_table"], tuple(rec["initial"] + rec["step"])))
                assert len(verified) == len(entries)
                if entries:
                    check_summary(data, entries)
                for n, (level, count) in enumerate(zip(layers, sizes)):
                    assert level["distance"] == n and 0 <= level["linear"] <= level["tested"]
                    if not level["done"]:
                        assert n == len(layers) - 1 and level["tested"] < count
                        continue
                    assert level["tested"] == count
                    # 実物の標準順は、最短までのすべての層で全解を独立に再計算する。
                    if kind == "any" and n <= 1:
                        orders = moves(base)[:1] if n == 0 else moves(base)[1:]
                    elif kind == "adjacent" and n <= 7 and (entries or name == "real"):
                        src = levels[n]
                        select = np.array(list(map(base.index, AZ)))
                        valid = []
                        for i in range(0, len(src), 50000):
                            y = src[i : i + 50000].argsort(axis=1)[:, select].astype(np.int16)
                            valid.append(y[valid_orders(y, c, f)])
                        orders = np.concatenate(valid)
                    else:
                        continue
                    candidates = orders[valid_orders(orders, c, f)]
                    assert len(candidates) == level["linear"]
                    actual = find_keys(ct, candidates, info)
                    assert actual == (verified if n == len(layers) - 1 else set())
        print(name, "保留、距離、解の検算が一致", flush=True)
    print("再暗号化", total, "例と合成2例")


if __name__ == "__main__":
    main()
