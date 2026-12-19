"""区間の先頭から語をつなぎ、位置指定の有無ごとの合計を独立に照合する。"""

import json
from itertools import combinations
from pathlib import Path

from experiments.anchors_words.run import data, np, samples
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent


def groups():
    must = {x for i, x in PUBLIC.items() if (i + 1 + AZ.index(CT[i])) % 2}
    extra = sorted(set(AZ) - set(PUBLIC.values()))
    return np.array(
        [[int(x in must or x in add) for x in AZ] for add in combinations(extra, 13 - len(must))],
        dtype=np.int32,
    )


def tables(part, counts, hidden):
    out = {}
    total = counts.total()
    for length in range(1, 13):
        words = [w for w in counts if len(w) == length]
        z = np.frombuffer("".join(words).encode("ascii"), dtype=np.uint8).reshape(-1, length) - 65
        freq = np.array([counts[w] / total for w in words])
        width = 1 if hidden else 1 << length
        labels = (
            np.zeros((len(part), len(z)), dtype=np.int32)
            if hidden
            else part[:, z] @ (1 << np.arange(length, dtype=np.int32))
        )
        labels += width * np.arange(len(part), dtype=np.int32)[:, None]

        def hist(codes, weight, nb=width):
            return np.bincount(
                codes.ravel(),
                weights=np.broadcast_to(weight, codes.shape).ravel(),
                minlength=nb * len(part),
            ).reshape(-1, nb)

        out[length] = hist(labels, freq)
        for x in "ION":
            for j in range(min(length, 4 if x == "N" else 2)):
                use = z[:, j] == AZ.index(x)
                out[length, j, x] = hist(labels[:, use], freq[use])
        if hidden:
            for j in range(min(4, length)):
                key = part[:, z[:, j]] + 2 * np.arange(len(part))[:, None]
                out[length, j, "?"] = hist(key, freq, 2)
    return out


def prob(lookup, ct, begin, end, target=-1, ch=None, hidden=False):
    width = len(lookup[1])
    dp = np.zeros((end - begin + 1, width))
    dp[0, :] = 1.0
    for left in range(begin, end):
        ix = 0
        for right in range(left, min(end, left + 12)):
            if not hidden:
                ix += ((right + 1 + AZ.index(ct[right])) % 2) << (right - left)
            length = right + 1 - left
            if left <= target <= right and (ch or hidden):
                token = ch or "?"
                index = ix if ch else (target + 1 + AZ.index(ct[target])) % 2
                weight = lookup[length, target - left, token][:, index]
            else:
                weight = lookup[length][:, ix]
            dp[right + 1 - begin] += dp[left - begin] * weight
    return dp[-1]


def main():
    counts, hold = data()
    codes, labels = samples(hold)
    rec = json.loads((HERE / "results.json").read_text("utf8"))
    assert rec["labels"] == labels
    parts = groups()
    assert len(parts) == 1716
    err = 0.0
    for hidden, ids in [(False, [0, 1, 999, 1000, 1001, 2022, 2023]), (True, [-1])]:
        sums = np.zeros((len(ids), 5))
        for offset in range(0, len(parts), 128):
            lut = tables(parts[offset : offset + 128], counts, hidden)
            for j, t in enumerate(ids):
                piece = codes[max(t, 0)]
                a = prob(lut, piece, 0, 21, hidden=hidden)
                b, i, o = [prob(lut, piece, 34, 63, 35, v, hidden) for v in [None, "I", "O"]]
                c, n = [prob(lut, piece, 74, 97, 77, v, hidden) for v in [None, "N"]]
                sums[j] += np.sum([a * b * c, a * i * c, a * o * c, a * b * n, a * i * n], axis=1)
        sums[:, 1:] /= sums[:, :1]
        sums[:, 0] /= len(parts)
        ref = np.asarray(rec["ordered_rows"])[ids]
        err = max(err, float(np.abs(sums / ref - 1).max()))
        assert np.allclose(sums, ref, atol=0.0, rtol=1.0e-11), (sums, ref)
    assert err < 1.0e-11
    raw = np.asarray(rec["ordered_rows"])[1000:-1]
    for name, stats, value in [
        ("I_vs_O", raw[:, 1] / (raw[:, 1] + raw[:, 2]), [s[0] == "I" for s in labels]),
        ("N", raw[:, 3], [s[1] == "N" for s in labels]),
    ]:
        yes = np.array(value)
        for j, k in enumerate(("auc", "shuffled_auc")):
            sorted_no = np.sort(stats[j::2][~yes])
            tot = sum(
                np.searchsorted(sorted_no, x, side=which)
                for x in stats[j::2][yes]
                for which in ["left", "right"]
            )
            assert abs(tot / (2 * yes.sum() * (~yes).sum()) - rec[name][k]) < 1e-12
    print("8条件と合成のAUCを確認、最大相対誤差", err)


if __name__ == "__main__":
    main()
