"""H268　H263の合成の先頭256件ずつを再利用した著者群間の評価。"""

from collections import Counter
from hashlib import sha256

from .run import shuffle_cipher
from .sites import (
    ALL,
    AZ,
    BASE,
    COL,
    GROUPS,
    HERE,
    OFFSETS,
    PER_BOOK,
    PUBLIC,
    SEED,
    SIZES,
    TARGET,
    TI,
    cohorts,
    encode,
    load,
    np,
    reduced,
    save,
    scores,
    sites,
)


def samples():
    from experiments.anchors_replication.restore import ITEMS
    from experiments.width_blind_t.common import LONG, encrypt, read

    rows = load(BASE / "samples.json.gz")["records"]
    seen = Counter()
    metadata = []
    plain, encrypted, random_all, random_other = [], [], [], []
    for item in ITEMS:
        pg = item["pg_id"]
        assert pg not in seen
        text = read(item)
        for g, book, first, key, _, shown, *_rest in rows:
            if book != pg:
                continue
            source = text[first - 1 : first + 96]
            pt = "".join(PUBLIC.get(j, x) for j, x in enumerate(source))
            c = encrypt(pt, key)
            assert shown == "".join(c[j] for j in LONG)
            seed = SEED * 100000 + 40000 + 2 * len(metadata)
            metadata.append([g, book, first, key, seed])
            plain.append(pt)
            encrypted.append(c)
            random_all.append(shuffle_cipher(c, seed, False))
            random_other.append(shuffle_cipher(c, seed + 1, True))
            seen[pg] += 1
            if seen[pg] == PER_BOOK:
                break
    assert len(seen) == 48 and min(seen.values()) == max(seen.values()) == PER_BOOK
    values = [plain, encrypted, random_all, random_other]
    hashes = [sha256("".join(v).encode()).hexdigest() for v in values]
    save("samples.json.gz", {"hashes": hashes, "cases": metadata})
    labels = np.array([row[0] for row in metadata])
    return labels, [encode(v) for v in values]


def predict(cipher, points, labels, strict):
    dims = (cipher.shape[0], len(points))
    weight = np.zeros(dims)
    winner = np.zeros(dims, dtype=np.int8)
    for g in GROUPS:
        test = labels != g
        weight[test], _, winner[test] = scores(cipher[test], points, g, strict)
    return weight, winner


def hits(truth, guess):
    return {
        "n": int(truth.size),
        "hit": int((truth == guess).sum()),
        "T": int((truth == TI).sum()),
        "called_T": int((guess == TI).sum()),
        "hit_T": int(((truth == TI) & (guess == TI)).sum()),
    }


def word_hits(plain, idx, winner):
    # 連続する英字を集計する。空白、句読点にかかわらず、公開位置にまたがる例は使わない。
    ret = {}
    for word in ("THAT", "THE"):
        eligible = [j for j in idx if all(ALL[j] + d in ALL for d in range(len(word)))]
        starts = np.array([ALL[j] for j in eligible])
        flags = plain[:, starts] == TI
        b = flags.copy()
        for k, letter in enumerate(word):
            b &= plain[:, starts + k] == AZ.index(letter)
        calls = winner[:, eligible] == TI
        ret[word] = {
            "eligible_positions": len(starts),
            "observed": int(b.sum()),
            "detected": int((b & calls).sum()),
            "other_T": int((flags & ~b).sum()),
            "other_detected": int((flags & ~b & calls).sum()),
        }
    return ret


def rank_at_44(plain, weights, idx):
    rank = (weights[:, idx] >= weights[:, COL, None]).sum(1)
    masks = plain[:, TARGET] == TI
    return {
        k: np.bincount(rank[sel], minlength=len(idx) + 1)[1:].tolist()
        for k, sel in (("true_T", masks), ("other", ~masks))
    }


def matched(plain, cipher, idx, target, k):
    # 見える偶奇で分類した後に、対象の平文字を集計する。
    pos = np.array([ALL[j] for j in idx])
    code = np.zeros((len(plain), len(pos)), dtype=np.int32)
    for b, delta in enumerate(OFFSETS[6 - k : 6 + k]):
        p = pos + delta
        code += ((cipher[:, p] + p + 1) % 2) << b
    same = int((target["left"] + target["right"])[::-1], 2)
    masks = {
        "same": code == same,
        "HE": ((code >> k) & 3) == 3,
        "HAT": ((code >> k) & 7) == 1,
    }
    results = {}
    for marker, mask in masks.items():
        v = results[marker] = {"n": int(mask.sum())}
        for word in ("T", "THE", "THAT"):
            ok = mask.copy()
            for d, x in enumerate(word):
                ok &= plain[:, pos + d] == AZ.index(x)
            v[word] = int(ok.sum())
    return results


def summarize(plain, scores, idx):
    weights, best = scores
    pos = [ALL[j] for j in idx]
    out = hits(plain[:, pos], best[:, idx])
    out["fourth"] = hits(plain[:, TARGET], best[:, COL])
    out["words"] = word_hits(plain, idx, best)
    out["rank44"] = rank_at_44(plain, weights, idx)
    return out


def rank_summary(hist):
    yes, no = [np.array(hist[k]) for k in ("true_T", "other")]
    decile = len(yes) // 10
    # 真にTの標本を1件、それ以外の標本を1件選んだとき、Tが上位に来る割合。同順位は半分。
    higher = (yes * (no.sum() - no.cumsum())).sum() + (yes * no).sum() / 2
    return {
        "upper_tenth_if_T": int(yes[:decile].sum()),
        "upper_tenth_other": int(no[:decile].sum()),
        "auc": float(higher / (yes.sum() * no.sum())),
    }


def possible(k, target):
    out = {}
    for g in GROUPS:
        values = reduced(g, OFFSETS[6 - k : 6 + k])
        prob = values[:, TI] / values.sum(1)
        top = values[:, TI] > np.delete(values, TI, axis=1).max(1)
        out[g] = {}
        for suffix in range(8):
            select = ((np.arange(len(values)) >> k) & 7) == suffix
            r = prob[select]
            out[g][format(suffix, "03b")[::-1]] = {
                "n": len(r),
                "min": float(r.min()),
                "max": float(r.max()),
                "T_first": int(top[select].sum()),
                "ge_44": int((r >= target[g]["T"]).sum()),
                "gt_44": int((r > target[g]["T"]).sum()),
            }
    return out


def main():
    labels, (plain, positive, negative, strict) = samples()
    locations = load(HERE / "locations.json")
    result = {}
    for scope, k in SIZES.items():
        points = sites(k)
        all_sets = cohorts(points)
        block = result[scope] = {"possible": possible(k, locations[scope][COL])}
        pos = predict(positive, points, labels, False)
        neg = predict(negative, points, labels, False)
        limited = predict(strict, points, labels, True)
        for name, idx in all_sets.items():
            around = limited if name == "strict" else neg
            item = block[name] = {}
            for role, pair in (("positive", pos), ("negative", around)):
                profile = item[role] = summarize(plain, pair, idx)
                profile["detection"] = rank_summary(profile["rank44"])
                if name == "full":
                    ct = positive if role == "positive" else negative
                    profile["contexts"] = matched(
                        plain, ct, idx, locations[scope][COL], k
                    )
                print(
                    scope,
                    name,
                    role,
                    profile["hit"],
                    profile["hit_T"],
                    profile["detection"],
                    flush=True,
                )
    save("control.json", result)


if __name__ == "__main__":
    main()
