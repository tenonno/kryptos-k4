"""H190　9列の二つの共通表を自由にしたときの単字・複数位置の可否。"""

import gzip
import json
from pathlib import Path
from random import Random

from experiments.position36_parity.run import encode_words
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .solver import LEFT, LIMIT, MODES, RIGHT, SEED, WIDTH, group, model, solve

HERE = Path(__file__).resolve().parent
TRAIN, HELD = [dict(enumerate(s, i)) for i, s in sorted(CRIBS.items())]
TARGETS = (35, *range(39, 46), 77)
FREE = "".join(x for x in AZ if x not in PUBLIC.values())
REPS = sorted(set(PUBLIC.values()) | {FREE[0]})
LAN = dict(enumerate("LAN", 39))
LANST = dict(enumerate("LANST", 39))
REPEAT = dict(zip((44, 45, 92, 93), "ININ"))
SPECIAL = {
    "equal": ({}, "same"),
    "unequal": ({}, "different"),
    "LAN": (LAN, None),
    "LANST": (LANST, None),
    "INtwice": (REPEAT, None),
    "LANSTIN": (LANST | REPEAT, None),
}
for letter in "OI":
    for same in ("same", "different"):
        SPECIAL[f"LANSTIN_{letter}_{same}"] = (LANST | REPEAT | {35: letter}, same)


def plant(rng, symbol):
    for _ in range(20000):
        seq = [rng.choice(AZ) for _ in CT]
        fixed = PUBLIC | LANST | REPEAT | {35: symbol, RIGHT: "N" if symbol == "O" else "A"}
        for i, x in fixed.items():
            seq[i] = x
        text = "".join(seq)
        inp = "".join(rng.sample(AZ, len(AZ)))
        order = list(AZ)
        for bit in range(2):
            order[bit::2] = rng.sample(AZ[bit::2], 13)
        out = "".join(order)
        a = [rng.randrange((j + 1) % 2, 26, 2) for j in range(WIDTH)]
        d = [rng.randrange(1, 26, 2) for _ in range(WIDTH)]
        # 同じ平文対 ST、IN の両文字の鍵をそろえる。
        a[6] = (a[5] + 3 * d[5] - 4 * d[6]) % 26
        a[7] = (a[6] + 3 * d[6] - 4 * d[7]) % 26
        a[2] = (a[8] + 4 * d[8] - 10 * d[2]) % 26
        if symbol == "O":
            a[0] = (a[5] + 8 * d[5] - 5 * d[0]) % 26
        a[3] = (a[0] + 5 * d[0] - 10 * d[3]) % 26
        ct = "".join(
            out[(inp.index(x) + a[i % WIDTH] + (i // WIDTH) * d[i % WIDTH]) % 26]
            for i, x in enumerate(text)
        )
        dg = encode_words(group(ct), text)
        if dg is not None:
            return ct, {
                "plaintext": text,
                "plain_table": inp,
                "cipher_table": out,
                "initial": a,
                "step": d,
                "mode": "both",
                "odd": inp[1::2],
                "words": dg,
            }
    raise RuntimeError("正解入りの試料を作れなかった")


def inputs():
    rng = Random(SEED)
    cases = {"real": (CT, None), "positiveO": plant(rng, "O"), "positiveI": plant(rng, "I")}
    hidden = [i for i in range(len(CT)) if i not in PUBLIC]
    for name, (ct, _) in list(cases.items()):
        chars = list(ct)
        for i, j in zip(hidden, rng.sample(hidden, len(hidden))):
            chars[i] = ct[j]
        cases["shuffle_" + name] = "".join(chars), None
    return cases


def early(ct, mode, bank):
    err, m = model(ct, mode, TRAIN)
    if err:
        return {"conflict": err}
    ids = []
    for i in (None, *HELD):
        seen = {bank[j - 1]["plaintext"][i] for j in ids} if i is not None else set()
        if i is not None and (i in m["forced"] or len(seen) >= 2):
            continue
        record = solve(m, f"front{i}", lambda text, i=i, seen=seen: i is None or text[i] not in seen)
        if record:
            bank.append(record)
            ids.append(len(bank))
    direct = {i + 1: m["forced"][i] for i in HELD if i in m["forced"]}
    pending = [
        i + 1
        for i in HELD
        if i not in m["forced"] and len({bank[j - 1]["plaintext"][i] for j in ids}) < 2
    ]
    return {
        "proof": ids,
        "forced": direct,
        "hits": sum(x == HELD[i - 1] for i, x in direct.items()),
        "pending": pending,
    }


def matches(text, fixed, relation):
    if relation and (text[LEFT] == text[RIGHT]) != (relation == "same"):
        return False
    return all(text[i] == x for i, x in fixed.items())


def full(ct, mode, bank):
    err, base = model(ct, mode, PUBLIC)
    if err:
        return {"conflict": err}
    ids = []

    def query(label, extra, relation=None):
        for ident in ids:
            if matches(bank[ident - 1]["plaintext"], extra, relation):
                return ident
        if extra or relation:
            conflict, spec = model(ct, mode, PUBLIC | extra, relation)
            if conflict:
                return conflict
        else:
            spec = base
        witness = solve(spec, label)
        if witness is None:
            return "?"
        assert matches(witness["plaintext"], extra, relation)
        bank.append(witness)
        ids.append(len(bank))
        return len(bank)

    first = query("public", {})
    checks = {label: query(label, fixed, eq) for label, (fixed, eq) in SPECIAL.items()}
    tests = {i + 1: {x: query(f"{i + 1}{x}", {i: x}) for x in REPS} for i in TARGETS}
    domains, pending = {}, []
    for pos, results in tests.items():
        valid = []
        for x, status in results.items():
            if status == "?":
                other = next((j for j in ids if bank[j - 1]["plaintext"][pos - 1] == x), None)
                if other is not None:
                    results[x] = status = other
                else:
                    pending.append(f"{pos}{x}")
            if isinstance(status, int):
                valid.extend(FREE if x == FREE[0] else x)
        domains[pos] = "".join(sorted(valid))
    for label, (extra, relation) in SPECIAL.items():
        if checks[label] == "?":
            checks[label] = next(
                (j for j in ids if matches(bank[j - 1]["plaintext"], extra, relation)), "?"
            )
            if checks[label] == "?":
                pending.append(label)
    if not ids:
        pending.append("public")
    return {
        "proof": ids,
        "public": ids[0] if ids else first,
        "tests": tests,
        "domains": domains,
        "forced": {i: d for i, d in domains.items() if len(d) == 1 and not pending},
        "checks": checks,
        "pending": pending,
    }


def main():
    bank = []
    data = {
        "seed": SEED,
        "limit": LIMIT,
        "direction": "forward",
        "first_column": 1,
        "initial_row": 0,
        "digraph_start": 1,
        "representatives": REPS,
        "samples": {},
    }
    for name, (ct, truth) in inputs().items():
        results = {}
        for mode in MODES:
            front = early(ct, mode, bank)
            complete = full(ct, mode, bank)
            results[mode] = {"front": front, "full": complete}
            print(
                name,
                mode,
                front.get("conflict", front.get("pending")),
                complete.get("conflict", complete.get("pending")),
                len(bank),
                flush=True,
            )
        case = {"cipher": ct, "results": results}
        if truth:
            case["planted"] = truth
        data["samples"][name] = case
    out = {k: data[k] for k in ("direction", "first_column", "initial_row", "digraph_start")}
    (HERE / "witnesses.json.gz").write_bytes(
        gzip.compress(
            json.dumps(out | {"records": bank}, separators=(",", ":")).encode(), compresslevel=6, mtime=0
        )
    )
    central = data["samples"]["real"]["results"]["both"]["full"]
    examples = {k: bank[v - 1] for k, v in central.get("checks", {}).items() if isinstance(v, int)}
    (HERE / "examples.json").write_text(
        json.dumps(out | {"checks": examples}, indent=2) + "\n", encoding="utf-8"
    )
    (HERE / "results.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print("成立例", len(bank), "最多試行", max(r["trial"] for r in bank))


if __name__ == "__main__":
    main()
