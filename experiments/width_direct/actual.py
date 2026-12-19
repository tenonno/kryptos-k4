"""H252 実物の単字・位置対および41〜46の同時指定を列挙する。"""

import json
from collections import Counter, defaultdict
from itertools import combinations, product
from random import Random

from experiments.width_direct.model import (
    AZ,
    CENTER,
    CT,
    FRONT,
    HELD,
    HERE,
    SEED,
    START,
    P,
    Q,
    Restrictions,
    U,
    certificate,
    initialize,
    local_test,
    save,
    tables,
)

ADJACENT = [(i, i + 1) for i in U if i + 1 in U]


def target_roots(model, positions):
    return tuple(sorted({model.names[i] for i in positions if model.names[i] >= Q}))


def direct_pair(model, i, j, strong):
    rows = model.rows(i, j)
    banned = [x + y for x in model.letters(i) for y in model.letters(j) if y not in rows[AZ.index(x)]]
    one, two = strong[str(i + 1)], strong[str(j + 1)]
    assert set(one) <= set(model.letters(i)) and set(two) <= set(model.letters(j))
    lost = [a + b for a, b in banned if a in one and b in two]
    return {
        "joint": sum(map(len, rows)),
        "removed_from_single_product": banned,
        "strong_product": len(one) * len(two),
        "removed_from_strong_product": lost,
    }


def center(model, stronger):
    # 43,44 は両区切りで固定される。残りの4位置を両端の対ごとに指定。
    assert all(len(model.letters(i)) == 1 for i in CENTER[2:4])
    test = local_test(model.names, model.edges, CENTER)
    letters = [model.letters(i) for i in CENTER]
    middle = "".join(letters[2:4])
    right_end = Counter()
    left_end = Counter()
    exclusions = Counter()
    n_strong = 0
    first_rows = dict(zip(AZ, model.rows(*CENTER[:2]), strict=True))
    last_rows = dict(zip(AZ, model.rows(*CENTER[-2:]), strict=True))
    saved = {
        word: test(tuple(map(AZ.index, word)))
        for word in ("ANSTIN", "ANSTHA", "ANSTAN", "ATSTSH", "AASTIN")
    }
    for x, y in product(*letters[:2]):
        xy = AZ.index(x), AZ.index(y)
        for u, v in product(*letters[-2:]):
            word = x + y + middle + u + v
            uv = AZ.index(u), AZ.index(v)
            candidates = xy + tuple(map(AZ.index, middle)) + uv
            ok = test(candidates)
            if not ok:
                if y not in first_rows[x]:
                    exclusions["left"] += 1
                elif v not in last_rows[u]:
                    exclusions["right"] += 1
                elif xy == uv:
                    exclusions["same"] += 1
                elif y + middle[0] == middle[1] + u:
                    exclusions["inner"] += 1
                else:
                    raise ValueError(word)
                continue
            left_end[x + y] += 1
            right_end[u + v] += 1
            if all(c in stronger[str(i + 1)] for i, c in zip(CENTER, word, strict=True)):
                n_strong += 1
    return {
        "total": left_end.total(),
        "strong_single_product_pass": n_strong,
        "left": dict(left_end),
        "right": dict(right_end),
        "excluded_in_order": dict(exclusions),
        "checks": saved,
    }


def run_mode(mode, rng):
    legacy = json.loads((HERE.parent / "width_domains/domains.json").read_text())
    strong = legacy[{"first": "first16", "second": "second16", "both": "both24"}[mode]]["permitted"]
    model = Restrictions(*initialize(CT, mode, P))
    pairs = list(combinations(U, 2)) if mode == "both" else ADJACENT
    queries = [(i,) for i in U] + pairs + [CENTER]
    groups = sorted({target_roots(model, q) for q in queries})
    proofs = []
    for core in groups:
        plain = certificate(core, model, rng)
        if plain is None:
            raise RuntimeError((mode, core))
        proofs.append(
            {"core": [x - Q + 1 for x in core], "plain": plain, "keys": tables(plain, CT, mode)}
        )
    by_label = defaultdict(list)
    for i in U:
        by_label[model.names[i]].append(i + 1)
    different = [[by_label[x], by_label[y]] for x, y in sorted(model.different)]
    permitted = {i + 1: model.letters(i) for i in U}
    assert all(set(strong[str(i)]) <= set(text) for i, text in permitted.items())
    data = {
        "certificates": len(proofs),
        "letters": permitted,
        "total_single": sum(map(len, permitted.values())),
        "fixed": {i: t for i, t in permitted.items() if len(t) == 1},
        "removed": {
            i: "".join(c for c in AZ if c not in t) for i, t in permitted.items() if 1 < len(t) < Q
        },
        "equal": [v for k, v in by_label.items() if len(v) > 1 and k >= Q],
        "unequal": different,
        "adjacent": {i + 1: direct_pair(model, i, j, strong) for i, j in ADJACENT},
    }
    allowed = {f"{i + 1},{j + 1}": model.rows(i, j) for i, j in pairs}
    if mode == "both":
        data["center"] = center(model, strong)
    print(mode, len(proofs), data["total_single"], data.get("center", {}).get("total"), flush=True)
    return data, proofs, allowed


def main():
    rng = Random(SEED)
    result, examples, masks = {}, {}, {}
    for mode in START:
        result[mode], examples[mode], masks[mode] = run_mode(mode, rng)
        front = Restrictions(*initialize(CT, mode, FRONT))
        tests = [(i,) for i in HELD] + [(j, j + 1) for j in HELD if j + 1 in HELD]
        cases = sorted({target_roots(front, t) for t in tests})
        proofs = []
        for core in cases:
            text = certificate(core, front, rng)
            assert text is not None
            proofs.append(
                {"core": [x - Q + 1 for x in core], "plain": text, "keys": tables(text, CT, mode, FRONT)}
            )
        examples[mode + "_front"] = proofs
        result[mode]["holdout"] = {
            "single": {i + 1: front.letters(i) for i in HELD},
            "pairs": {j + 1: front.rows(j, j + 1) for j in HELD if j + 1 in HELD},
        }
    center_proofs = {}
    for word, allowed in result["both"]["center"]["checks"].items():
        pins = P | dict(zip(CENTER, word, strict=True))
        state = initialize(CT, "both", pins)
        assert (state is not None) == allowed
        if state is not None:
            text = certificate((), Restrictions(*state), rng)
            assert text is not None
            center_proofs[word] = {"plain": text, "keys": tables(text, CT, "both")}
    result["both"]["center"]["examples"] = center_proofs
    save("domains.json", result)
    save("examples.json.gz", {"direction": "forward", "alphabet": AZ, "cipher": CT, "proofs": examples})
    save("pairs.json.gz", masks)


if __name__ == "__main__":
    main()
