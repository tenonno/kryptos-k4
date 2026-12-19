"""H278　39の予測、隠した公開語、対照試験、H277との両立性。"""

from random import Random
from statistics import median

from experiments.panel39_rotation.joint import common
from experiments.panel39_rotation.panel import (
    AZ,
    BLOCKS,
    CT,
    DROP,
    FOCUS,
    MODES,
    PUBLIC,
    SEED,
    A,
    B,
    N,
    T,
    calculate,
    column,
    complete,
    forced,
    lookup,
    spec,
    store_json,
)

KINDS = ("shuffle", "matched")
TARGET = A[B]
FIXED = ("P10.AZ.1", "K1.AZ.1")


def sample(mode, together, rng):
    phase, ab, d = spec(mode)
    letters = [PUBLIC[i] if i in PUBLIC else rng.choice(AZ) for i in range(N)]
    if together:
        letters[T] = letters[B]
    inv = {str(p): "".join(rng.sample(AZ, 26)) for p in sorted(set(phase))}
    from experiments.panel39_rotation.panel import ROW

    code = "".join(
        ab[(inv[str(p)].index(x) + d * ROW[i]) % 26]
        for i, (x, p) in enumerate(zip(letters, phase, strict=True))
    )
    return code, {"mode": mode, "pt": "".join(letters), "inverse": inv}


def shuffle(code, kind, rng):
    text = list(code)
    if kind == "shuffle":
        rng.shuffle(text)
    else:
        for b in range(2):
            ids = [i for i, x in enumerate(code) if i not in DROP | {T} and AZ.index(x) % 2 == b]
            for i, j in zip(ids, rng.sample(ids, len(ids)), strict=True):
                text[i] = code[j]
    return "".join(text)


def inputs():
    rng = Random(SEED)
    rows = []

    def make(name, c, n):
        rows.append({"id": name, "kind": "original", "code": c})
        for kind in KINDS:
            for _ in range(n):
                rows.append({"id": name, "kind": kind, "code": shuffle(c, kind, rng)})

    make("actual", CT, 199)
    seeds = {}
    for mode in FIXED:
        for repeat in (True, False):
            for j in range(6):
                label = f"{mode}-{int(repeat)}-{j}"
                code, key = sample(mode, repeat, rng)
                make(label, code, 1)
                seeds[label] = {"repeat": repeat, "key": key}
    return rows, seeds


def direct(code, known, mode=FOCUS):
    state = lookup(code, mode, known)
    if state is None:
        return None
    return column(state, T)


def benchmark():
    rows, seeds = inputs()
    out = calculate([r["code"] for r in rows])
    for row, est in zip(rows, out, strict=True):
        row["scores"] = est
        row["fixed"] = {m: direct(row["code"], A, m) for m in FIXED}
        # 前半が全て同一物理行。26の送りが等重みで、理論上は厳密に一様。
        assert all(abs(v - 1 / 26) < 1.0e-12 for v in est["front"]["dist"].values())
        assert len(est["front"]["dist"]) == 26
    return rows, seeds


def summary(rows, seeds):
    z = rows[0]["scores"]
    obj = {"real": z}
    for kind in KINDS:
        sh = [r for r in rows if r["kind"] == kind and r["id"] == "actual"]
        vals = [r["scores"]["front"]["dist"][TARGET] for r in sh]
        assert len(vals) == 199
        reference = z["front"]["dist"][TARGET]
        item = {
            "n": len(sh),
            "ties": sum(abs(x - reference) < 1e-12 for x in vals),
            "rank": 1 + sum(x >= reference - 1e-12 for x in vals),
            "focus_hits": sum(r["fixed"][FOCUS] == TARGET for r in sh),
            "full_R_counts": [r["scores"]["all"]["locks"].get(TARGET, 0) for r in sh],
        }
        item["full_R_median"] = median(item["full_R_counts"])
        item["full_R_ge"] = sum(k >= z["all"]["locks"].get(TARGET, 0) for k in item["full_R_counts"])
        for together in (True, False):
            chosen = {name for name, p in seeds.items() if p["repeat"] == together}
            src = [r for r in rows if r["kind"] == "original" and r["id"] in chosen]
            dst = [r for r in rows if r["kind"] == kind and r["id"] in chosen]

            def support(r):
                return r["scores"]["front"]["dist"][TARGET]

            def hit(r):
                return r["fixed"][seeds[r["id"]]["key"]["mode"]] == TARGET

            assert len(src) == len(dst) == 12
            item["repeat" if together else "free"] = {
                "wins": sum(support(s) > support(u) + 1e-12 for s, u in zip(src, dst, strict=True)),
                "ties": sum(abs(support(s) - support(u)) < 1e-12 for s, u in zip(src, dst, strict=True)),
                "known_setting_hits": sum(map(hit, src)),
                "shuffled_hits": sum(map(hit, dst)),
            }
        obj[kind] = item
    dist = z["front"]["dist"]
    obj["follow"] = (
        dist[TARGET] > max(p for k, p in dist.items() if k != TARGET) + 1e-12
        and min(z["test"].values()) > 1
        and all(obj[k]["rank"] <= 10 and obj[k]["repeat"]["wins"] >= 10 for k in KINDS)
    )
    return obj


def main():
    rows, seeds = benchmark()
    stat = summary(rows, seeds)
    archive = {
        "seeds": seeds,
        "trials": rows,
        "settings": {},
        "witnesses": {},
        "joint": {},
        "training": {},
    }
    details = {}
    r_modes = {}
    for mode in MODES:
        rec = {k: direct(CT, p, mode) for k, p in BLOCKS.items()}
        archive["settings"][mode] = rec
        if rec["all"]:
            archive["witnesses"][mode] = complete(CT, mode, PUBLIC)
        if rec["all"] == TARGET:
            both = {}
            for kind in ("shift", "table"):
                proof, key = common(mode, kind)
                both[kind] = proof
                if key:
                    archive["joint"][f"{mode}-{kind}"] = key
            r_modes[mode] = both
        if rec["all"] == TARGET or mode in (*FIXED, "P10.AZ.25", "P10.KA.1"):
            item = {}
            archive["training"][mode] = {}
            for name, given in BLOCKS.items():
                state = lookup(CT, mode, given)
                if state:
                    item[name] = {"39": rec[name], "forced": forced(state, given)}
                    archive["training"][mode][name] = complete(CT, mode, given)
                else:
                    item[name] = None
            details[mode] = item
    stat["R_modes"] = r_modes
    stat["examples"] = details
    stat["surviving_steps"] = {
        m: [j for j in range(26) if archive["settings"][m + "." + str(j)]["all"]]
        for m in ("P10.AZ", "P20.AZ", "K1.AZ", "P10.KA")
    }
    store_json("results.json", stat)
    store_json("trials.json.gz", archive)
    for group in ("shuffle", "matched"):
        print(group, {k: v for k, v in stat[group].items() if not isinstance(v, list)})
    print(stat["surviving_steps"])
    print("設定", len(r_modes), "同一平文", len(archive["joint"]), "続行", stat["follow"])


if __name__ == "__main__":
    main()
