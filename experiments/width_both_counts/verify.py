"""H266 抽選をPythonで再現し、別の表の作り方と英語の逆向き抽出でも分布を点検。"""

import json
import math
import os
from collections import Counter, defaultdict
from itertools import product

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

from experiments.width_both_counts.run import HERE, load, material, sources
from experiments.width_parity_pairs.model import FULL, Joint, Sample
from experiments.width_repeat_count.verify import result_null
from k4.data import CRIB_CHARS as P
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ
from k4.data import check_cribs

N = len(CT)
M = N // 2
W = M + 1
A = len(AZ)
H = A // 2
S = H * H
IND = 1 << 19
SEED = 266860
ALL = ["".join(v) for v in product(AZ, repeat=2)]
MASK = 2**64 - 1


def sign(text):
    return "".join(str((i + AZ.index(x)) % 2) for i, x in enumerate(text, 1))


def distinct(text):
    return [
        len(set(zip(text[s : s + 2 * M : 2], text[s + 1 : s + 2 * M + 1 : 2], strict=True)))
        for s in (0, 1)
    ]


def reencrypt(plain, odd, s, table, single):
    # 97字を平文から直接暗号化。区切りに応じて余りの単字を両端のどちらかに追加。
    assert check_cribs(plain) == (24, 24) and len(odd) == len(set(odd)) == H
    assert sorted(single.values()) == list(AZ) and sorted(table.values()) == ALL
    assert all(
        tuple(int(x in odd) for x in k) == tuple((s + i + AZ.index(y)) % 2 for i, y in enumerate(v, 1))
        for k, v in table.items()
    )
    assert all(int(x in odd) == (1 + AZ.index(y)) % 2 for x, y in single.items())
    core = "".join(table[plain[i : i + 2]] for i in range(s, N - 1, 2))
    return single[plain[0]] + core if s else core + single[plain[-1]]


def random_index(seed):
    def take(bound):
        nonlocal seed
        while True:
            seed = (seed + 0x9E3779B97F4A7C15) & MASK
            z = seed
            for shift, factor in [(30, 0xBF58476D1CE4E5B9), (27, 0x94D049BB133111EB)]:
                z = ((z >> shift) ^ z) * factor & MASK
            x, rem = divmod((z ^ (z >> 31)) * bound, MASK + 1)
            if rem >= (MASK + 1) % bound:
                return x

    return take


def fill(mapping, inputs, odd, s):
    # 未使用箇所は同じ群内の辞書順。暗号文は参照しない。
    free = defaultdict(list)
    used = set(mapping.values())
    for t in reversed(inputs):
        if t not in used:
            free[tuple((AZ.index(x) + i + s) % 2 for i, x in enumerate(t, 1))].append(t)
    for x in inputs:
        if x not in mapping:
            mapping[x] = free[tuple(int(t in odd) for t in x)].pop()
    assert not any(free.values())


def example(item, tag):
    plain, odd = item["plain"], item["odd"]
    assert "".join(str(int(x in odd)) for x in plain) == tag
    for s, state in enumerate(item["key_states"]):
        # 平文と偶奇群・初期状態だけから鍵を取り直す。
        stream = random_index(state)
        table = {}
        alphabet = {i: AZ[(1 + s + i) % 2 :: 2] for i in range(2)}
        for j in range(s, N - 1, 2):
            k = plain[j : j + 2]
            if k in table:
                continue
            letters = alphabet[int(k[0] in odd)], alphabet[1 - int(k[1] in odd)]
            while True:
                a, b = divmod(stream(S), H)
                y = letters[0][a] + letters[1][b]
                if y not in table.values():
                    table[k] = y
                    break
        extra = plain[0] if s else plain[-1]
        single = {extra: AZ[int(extra not in odd) :: 2][stream(H)]}
        fill(table, ALL, odd, s)
        fill(single, AZ, odd, 0)
        cipher = reencrypt(plain, odd, s, table, single)
        assert cipher == item["cipher"][s] and sign(cipher) == tag
        assert distinct(plain)[s] == distinct(cipher)[s]


def controls(records, secrets):
    for k in secrets:
        f = dict(zip(ALL, (k["key"][i : i + 2] for i in range(0, len(k["key"]), 2)), strict=True))
        g = dict(zip(AZ, k["single"], strict=True))
        assert reencrypt(k["plain"], k["odd"], k["start"], f, g) == k["cipher"]
    for r in records:
        c = r["code"]
        ref = CT if r["kind"] in ("actual", "negative") else secrets[r["index"]]["cipher"]
        if r["kind"] in ("actual", "synthetic"):
            assert c == ref
        assert sign(c) == sign(ref) and Counter(c) == Counter(ref)
        assert all(c[i] == ref[i] for i in P)


def check_row(row, tag, old):
    n = row["n"]
    mat = np.array(row["matrices"], dtype=np.int64)
    assert mat.shape == (7, W, W) and mat.min() >= 0
    assert all(mat[j].sum() == n for j in [0, 1, 2, 4])
    assert (mat[3] <= np.minimum(mat[5], mat[6])).all()
    assert (mat[4] >= mat[5] + mat[6] - mat[3]).all()
    if row["matched"]:
        assert old["joint"] == row["matrices"][4]
        assert row["plain_seed"] == old["seed"]
    peak = 0.0
    for s in (0, 1):
        assert (mat[s] >= mat[5 + s]).all()
        assert np.array_equal(mat[s].sum(1 - s), mat[4].sum(1 - s))
        for d, v in row["letters"][s].items():
            assert all(sum(freq) == mat[s][divmod(int(d), W)] for freq in v)
        base = mat[2].sum(1 - s)
        prob = np.array([v / S**M for v in old["null"][s]["ways"]])
        usable = prob * n >= 100
        z = abs(base[usable] - prob[usable] * n) / np.sqrt(n * prob[usable] * (1 - prob[usable]))
        peak = max(peak, float(z.max()))
    for item in row["examples"]:
        example(item, tag)
    assert peak < 7
    return peak


def check_aggregation(reports, data, records, truth, bank):
    for r, e in zip(records, data, strict=True):
        x, y = distinct(r["code"])
        group = bank["groups"][sign(r["code"])]
        a, b, c = [m[x][y] for m in group["matrices"][:3]]
        assert e["D"] == [x, y] and e["base"] == c
        assert [v["n"] for v in e["sides"]] == [a, b]
        assert e["theta"]["count"] == (b / (a + b) if a * b else None)
        for s in range(2):
            if e["sides"][s]["n"]:
                hist = group["letters"][s][str(x * W + y)]
                leaders = "".join(AZ[np.argmax(v)] for v in hist)
                assert leaders == e["sides"][s]["leaders"]
    for kind in ("synthetic", "mixed"):
        for s in range(2):
            got = reports["controls"][kind][s]["count"]
            cases = [e for e in data if e["kind"] == kind and truth[e["index"]]["start"] == s]
            wins = sum(
                min(t["n"] for t in e["sides"]) > 0 and e["sides"][s]["n"] > e["sides"][1 - s]["n"]
                for e in cases
            )
            assert wins == got["correct"]
    actual = reports["actual"]
    mat = sum(np.array(v["matrices"]) for v in [bank["groups"][sign(CT)], *bank["additional"]])
    x, y = distinct(CT)
    a, b, c, h, j, k, l = mat[:, x, y]
    u, v = mat[4, x, :].sum(), mat[4, :, y].sum()
    assert (a, b, c, h) == (
        actual["sides"][0]["hits"],
        actual["sides"][1]["hits"],
        actual["base"],
        actual["both"],
    )
    stats = actual["ratios"]
    common = actual["common_marginals"]["ratios"]
    assert math.isclose(common["D1"], mat[1, x, :].sum() / u)
    assert math.isclose(common["D2"], v / mat[0, :, y].sum())
    assert math.isclose(common["D1"] * common["D2_given_D1"], b / a)
    assert math.isclose(common["D2"] * common["D1_given_D2"], b / a)
    assert math.isclose(common["D1"] * common["D2"] * common["dependence"], b / a)
    assert math.isclose(stats["double"], b / a) and math.isclose(
        stats["rest"] * stats["double"], stats["full"]
    )
    assert math.isclose(stats["double"], stats["aligned_lr"] * stats["opposite_increment"])
    # 指示変数4個の積和行列から比の分散を独立に計算。
    gram = np.array([[a, h, a, k], [h, b, l, b], [a, l, u, j], [k, b, j, v]])
    for key, coeff in {
        "double": [-1 / a, 1 / b, 0, 0],
        "aligned_lr": [0, 0, -1 / u, 1 / v],
        "opposite_increment": [-1 / a, 1 / b, 1 / u, -1 / v],
    }.items():
        assert math.isclose(stats["se_" + key] / stats[key], math.sqrt(coeff @ gram @ coeff))
    return mat


def occupancy(text):
    out = []
    for s in (0, 1):
        pairs = A * text[:, s : s + 2 * M : 2] + text[:, s + 1 : s + 1 + 2 * M : 2]
        out.append(1 + np.count_nonzero(np.diff(np.sort(pairs, axis=1), axis=1), axis=1))
    return tuple(out)


def encrypt(plain, s, rng, bits):
    # 同じ偶奇群ごとに平文対を辞書順に並べ、169対を一様に並べ替えた先頭から割り当てる。
    out = np.empty_like(plain)
    for left, right in product(range(2), repeat=2):
        fixed = np.arange(s, N - 1, 2)
        pos = fixed[(bits[fixed] == left) & (bits[fixed + 1] == right)]
        if not len(pos):
            continue
        text = A * plain[:, pos] + plain[:, pos + 1]
        order = np.argsort(text, axis=1)
        rows = np.arange(len(plain))[:, None]
        ordered = text[rows, order]
        rank = np.zeros_like(ordered)
        rank[:, 1:] = np.cumsum(ordered[:, 1:] != ordered[:, :-1], axis=1)
        pool = rng.permuted(np.broadcast_to(np.arange(S), (len(plain), S)), axis=1)
        codes = pool[rows, rank]
        out[rows, pos[order]] = 2 * (codes // H) + left
        out[rows, pos[order] + 1] = 2 * (codes % H) + right
    extra = 0 if s else N - 1
    out[:, extra] = bits[extra] + 2 * rng.integers(H, size=len(plain))
    assert np.all(out % 2 == bits)
    return out


def max_deviation(first, second):
    n, m = first.sum(), second.sum()
    total = first + second
    mask = total * min(n, m) > 100 * (n + m)
    if not mask.any():
        return 0.0
    prob = total[mask] / (n + m)
    z = abs(first[mask] / n - second[mask] / m) / np.sqrt(prob * (1 - prob) * (1 / n + 1 / m))
    return float(z.max())


def cross_sample(reference, actual):
    # H256の消去順と全置換抽選を組み合わせ、Rustの後向き連鎖と重複時再抽選から独立に点検。
    model, _ = material()
    engine = Joint(CT, model)
    spec = (FULL, [], Counter(), P, [P.get(i, AZ) for i in FULL])
    sample = Sample(engine, spec, True, targets=range(1, N + 1))
    prob = engine.compute(FULL, spec[-1])["per_part"]
    rng = np.random.default_rng(SEED)
    selected = rng.choice(len(prob), size=IND, p=prob / prob.sum())
    ids, sizes = np.unique(selected, return_counts=True)
    bits = np.array([AZ.index(t) % 2 for t in CT])
    observed = distinct(CT)
    tab = np.zeros((3, W, W), np.int64)
    letters = np.zeros((2, 4, A), np.int64)
    for j in range(0, len(ids), 128):
        part = ids[j : j + 128]
        idx = np.repeat(np.arange(len(part)), sizes[j : j + 128])
        weights, cache = sample.messages(part)
        assert np.allclose(weights, prob[part], rtol=1e-10, atol=0)
        for u in range(0, len(idx), 4096):
            w, p = sample.draw(part, idx[u : u + 4096], cache, rng)
            p = p.astype(np.int32)
            assert np.max(abs(w - 1)) < 1e-10
            assert all(np.all(p[:, i] == AZ.index(x)) for i, x in P.items())
            counts = occupancy(p)
            for s in (0, 1):
                c = encrypt(p, s, rng, bits)
                d = occupancy(c)
                assert (d[s] == counts[s]).all()
                np.add.at(tab[s], d, 1)
                ok = (d[0] == observed[0]) & (d[1] == observed[1])
                for i in range(4):
                    letters[s, i] += np.bincount(p[ok, i + 40], minlength=A)
            uniform = bits + 2 * rng.integers(H, size=p.shape)
            np.add.at(tab[2], occupancy(uniform), 1)
    engine.domain.cache_clear()
    result = []
    for s, table in enumerate(tab):
        assert table.sum() == IND
        other = reference[s]
        x, y = observed
        a, b = int(table[x, y]), int(other[x, y])
        compare = {
            "hits": a,
            "p": a / IND,
            "z_actual": float(
                abs(a / IND - b / other.sum())
                / math.sqrt(
                    (a + b)
                    / (IND + other.sum())
                    * (1 - (a + b) / (IND + other.sum()))
                    * (1 / IND + 1 / other.sum())
                )
            ),
            "max_z": max(max_deviation(table.sum(ax), other.sum(ax)) for ax in (0, 1)),
            "max_joint_z": max_deviation(table, other),
        }
        if s < 2:
            assert np.all(letters[s].sum(1) == a)
            ref = actual["sides"][s]
            hist = np.array(
                [
                    [round(b * v["double"]["distribution"][t]) for t in AZ]
                    for v in ref["positions"].values()
                ]
            )
            compare["letter_max_z"] = max(
                max_deviation(h, g) for h, g in zip(letters[s], hist, strict=True)
            )
        assert all(v < 7 for k, v in compare.items() if "z" in k)
        result.append(compare)
    return {"seed": SEED, "n": IND, "comparison": result}


def main():
    bank = load(HERE / "samples.json.gz")
    original = load("samples.json.gz")
    report = load(HERE / "results.json")
    compared = load(HERE / "comparisons.json.gz")
    records, secrets = sources()
    assert len(records) == len(compared) == 196 and len(secrets) == 48
    controls(records, secrets)
    highest = 0.0
    matched = 0
    replay = 0
    for tag, entry in [*bank["groups"].items(), *((sign(CT), e) for e in bank["additional"])]:
        code = next(r["code"] for r in records if sign(r["code"]) == tag)
        old = original["groups"][tag]
        assert [result_null(code, s) for s in range(2)] == old["null"]
        highest = max(highest, check_row(entry, tag, old))
        matched += int(entry["matched"])
        replay += 2 * len(entry["examples"])
    reference = check_aggregation(report, compared, records, secrets, bank)
    result = {
        "compared_cases": len(records),
        "replayed_h256": len(secrets),
        "replayed_h266": replay,
        "matched_h264": matched,
        "max_uniform_marginal_z": highest,
        "independent": cross_sample(reference, report["actual"]),
    }
    (HERE / "verification.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf8")
    print(result)


if __name__ == "__main__":
    main()
