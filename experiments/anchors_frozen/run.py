"""H210　前半の固定と41字目の扱いを変え、同じ範囲得点の順位を比較する。"""

import json
from random import Random

from experiments.anchors_influence.run import corpus

from .contact import (
    AZ,
    CELLS,
    CODE,
    EARLY,
    EXTRA,
    FRONT,
    FULL,
    HERE,
    MOVE,
    ORIGIN,
    PRE,
    PUBLIC,
    REL,
    SEED,
    SIZE,
    UNSEEN,
    classify,
    columns,
    held_permutations,
    np,
    observed,
    real_shuffle,
    stats,
    synthetic_shuffle,
)

REPS, BLOCK = 999_999, 10_000
MODES = {"small9": (9, (1, 3, 23, 25)), "all9": (9, range(1, 26, 2)), "fixed16": (16, [0])}


def count(rows, ref, truth=None):
    masks, valid, pair, held, _d = classify(rows)
    known41 = masks["front"][:, EARLY.index(40)]
    only41 = known41 & (masks["front"].sum(axis=1) == 1)
    # 後半の平文字を開く前に、実物と同じ二つの等号がある場合も集計する。
    two = pair[:, UNSEEN.index(39)] & pair[:, UNSEEN.index(41)]
    base = {
        "total": len(rows),
        "valid": int(valid.sum()),
        "direct41": int(known41.sum()),
        "direct41_valid": int((known41 & valid).sum()),
        "only41": int(only41.sum()),
        "held_predictions": int(held.sum()),
        "held_misses": int(held.sum()),
        "held_correct": 0,
        "held_relations": int(pair.sum()),
        "two": int(two.sum()),
        "returned36": int((valid & masks["full"][:, FULL.index(35)]).sum()),
    }
    on = valid & known41 & two & masks["full"][:, FULL.index(35)]
    base["all_four"] = int(on.sum())
    base["only_four"] = int((on & (masks["full"].sum(axis=1) == 4)).sum())
    trio = known41 & two
    precise = trio & (masks["labels_hidden"].sum(axis=1) == 3)
    base.update(
        trio=int(trio.sum()),
        trio_valid=int((trio & valid).sum()),
        precise_trio=int(precise.sum()),
        precise_valid=int((precise & valid).sum()),
        precise_with36=int((precise & on).sum()),
    )
    if truth is not None:
        f = np.asarray([AZ.index(CELLS[i][1]) for i in EARLY])
        assert np.all((truth[:, EARLY] == f) == masks["front"])
        assert np.all((truth[:, UNSEEN] == truth[:, list(REL.values())]) == pair)
        assert np.all(
            (truth[:, EXTRA] == AZ.index(FRONT[ORIGIN]))
            == masks["full"][:, [FULL.index(i) for i in EXTRA]]
        )
        assert valid.all()
    test = {}
    for name, mask in masks.items():
        h, _s, values = stats(mask)
        target = ref["levels"][name]
        eligible = np.ones(len(rows), dtype=bool) if name in PRE else valid
        low = eligible & (values <= target["score"] + 1e-15)
        if name == "full":
            base.update(trio_low=int((trio & low).sum()), precise_low=int((precise & low).sum()))
        same = eligible & (h == target["h"])
        test[name] = {
            "eligible": int(eligible.sum()),
            "as_low": int(low.sum()),
            "equal_h": int(same.sum()),
            "same_low": int((low & same).sum()),
            "at_least_h": int((eligible & (h >= target["h"])).sum()),
            "at_least2": int((eligible & (h >= 2)).sum()),
            "only41_low": int((low & only41).sum()),
            "only41_equal": int((same & only41).sum()),
            "only41_same_low": int((same & low & only41).sum()),
            "given41_low": int((low & known41).sum()),
        }
    base["levels"] = test
    return base


def add(old, new):
    if old is None:
        return new
    return {k: add(old[k], v) if isinstance(v, dict) else old[k] + v for k, v in new.items()}


def shuffled(ref):
    rng = np.random.default_rng(SEED)
    out = {}
    for name, ids in MOVE.items():
        if name == "held":
            rows = held_permutations()
            out[name] = count(rows, ref)
        else:
            total = None
            for start in range(0, REPS, BLOCK):
                rows = real_shuffle(min(BLOCK, REPS - start), ids, rng)
                total = add(total, count(rows, ref))
            out[name] = total
        print(name, out[name]["valid"], out[name]["levels"]["full"], flush=True)
    return out


def positive(pt, cols, rng):
    """前半の刻字13字だけを固定。後半の刻字は定めず、合成した鍵から作る。"""
    w = len(cols)
    colors = {x: (i + 1 + int(CODE[i])) % 2 for i, x in FRONT.items()}
    free = [x for x in AZ if x not in colors]
    odd = set(rng.sample(free, 13 - sum(colors.values())))
    colors.update({x: int(x in odd) for x in free})
    d, tables = [], []
    for j, opts in enumerate(cols):
        step, known = rng.choice(opts)
        mapping = known.copy()
        for bit in (0, 1):
            need = [x for x in AZ if colors[x] == bit and x not in known]
            available = [i for i in range(26) if (i + j + 1) % 2 == bit and i not in known.values()]
            rng.shuffle(available)
            mapping.update(zip(need, available, strict=True))
        tables.append([mapping[x] for x in AZ])
        d.append(step)
    code = [(tables[i % w][AZ.index(x)] + (i // w) * d[i % w]) % 26 for i, x in enumerate(pt)]
    for j, tab in enumerate(tables):
        # 文字列を回転させて全97字を独立に暗号化する。
        shown = AZ
        assert sorted(tab) == list(range(26))
        for i in range(j, SIZE, w):
            assert shown[tab[AZ.index(pt[i])]] == AZ[code[i]]
            shown = shown[d[j] :] + shown[: d[j]]
    assert all(colors[x] == (i + 1 + y) % 2 for i, (x, y) in enumerate(zip(pt, code)))
    assert all(CODE[i] == code[i] for i in FRONT)
    return code, {
        "plaintext": pt,
        "cipher": "".join(AZ[y] for y in code),
        "step": d,
        "maps": ["".join(AZ[x] for x in tab) for tab in tables],
        "direction": "forward",
        "first_column": 1,
        "first_row": 0,
    }


def controls(ref):
    rng, shuffler = Random(SEED), np.random.default_rng(SEED + 1)
    texts = ["".join(PUBLIC.get(i, x) for i, x in enumerate(text)) for _, _, text in corpus()]
    assert len(texts) == 7168
    truth = np.asarray([list(map(AZ.index, p)) for p in texts])
    controls = {}
    for name, (w, steps) in MODES.items():
        cols = columns(w, steps)
        codes = []
        for text in texts:
            row, example = positive(text, cols, rng)
            if not codes:
                controls[name] = {"example": example}
            codes.append(row)
        code = np.asarray(codes, dtype=np.int16)
        out = controls[name]
        out["source"] = count(code, ref, truth if w == 9 else None)
        for tag, ids in MOVE.items():
            out[tag] = count(synthetic_shuffle(code, ids, shuffler), ref)
        print(name, [out[k]["levels"]["full"]["as_low"] for k in ("source", *MOVE)], flush=True)
    return controls


def main():
    ref = observed()
    results = {"seed": SEED, "actual": ref, "reorders": shuffled(ref), "controls": controls(ref)}
    (HERE / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
