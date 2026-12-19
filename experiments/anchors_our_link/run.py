"""OURPLANSを分割し、9列を仮定しない場合の一意な平文と位相を調べる。"""

import gzip
import json
import os
from collections import defaultdict
from math import factorial
from pathlib import Path
from random import Random

for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

from experiments.anchors_latin_range.latin import MODES, Model
from experiments.anchors_latin_range.run import render
from experiments.parity_period16.run import KNOWN, enumerate_keys, numbers, phases
from experiments.position36_parity import run as parity
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SEED, N = 21837, len(CT)
FRONT, HELD = [dict(enumerate(text, i)) for i, text in sorted(CRIBS.items())]
CASES = {
    "OURPLANST": (35, "OURPLANST"),
    "IURPLANST": (35, "IURPLANST"),
    "OURPLANS": (35, "OURPLANS"),
    "URPLANST": (36, "URPLANST"),
    "O_LANST": (35, "O...LANST"),
    "LANST": (39, "LANST"),
    "OURP": (35, "OURP"),
    "IURP": (35, "IURP"),
    "URP": (36, "URP"),
    "36O": (35, "O"),
    "36I": (35, "I"),
    "37U": (36, "U"),
    "38R": (37, "R"),
    "39P": (38, "P"),
    "42N": (41, "N"),
    "base": (35, ""),
}
PINS = {name: {i: x for i, x in enumerate(s, j) if x != "."} for name, (j, s) in CASES.items()}
LITERAL = json.loads((HERE.parent / "anchors_contact_language/literal.json").read_text(encoding="utf-8"))
SELECT = json.loads((HERE.parent / "anchors_passages/results.json").read_text(encoding="utf-8"))
WINDOWS = SELECT["trials"][0]["checks"]["both_all"]["35-43"]["references"]
assert len(WINDOWS) == 4
for index in WINDOWS:
    window = LITERAL[int(index)]["35_46"]
    assert window[1:9] == CASES["OURPLANS"][1]
    for end in range(43, 47):
        PINS[f"window_{index}_{end}"] = dict(enumerate(window[: end - 34], 34))
EARLY = ("OURPLANST", "URPLANST", "LANST", "URP", "36O", "base")
OTHERS = ("first", "second", "panel_pairs", "panel7", "W")
CHECK = ((1, 19), (49, 57))
REUSE = {"both": {"both"}, "pair": {"both", "pair"}, "parity": {"both", "parity"}, "plain": set(MODES)}


def planted(rng, period):
    word = "IURPLANST" if period == 16 else "OURPLANST"
    for _ in range(5000):
        pt = [PUBLIC.get(i, rng.choice(AZ)) for i in range(N)]
        pt[35:44] = word
        pt[92:94] = pt[44:46]
        pt[80:82] = pt[50:52]
        alpha = "".join(rng.sample(AZ, 26))
        key = [rng.randrange(j % 2, 26, 2) for j in range(period)]
        for i, j in [(32, 42), (44, 92), (50, 80)]:
            for d in (0, 1):
                key[(j + d) % period] = key[(i + d) % period]
        rows = ["".join(AZ[(alpha.index(x) + a) % 26] for x in AZ) for a in range(26)]
        ct = "".join(rows[key[i % period]][AZ.index(x)] for i, x in enumerate(pt))
        groups = defaultdict(list)
        for j in range(0, N, 2):
            groups[ct[j : j + 2]].append(j)
        words = parity.encode_words(groups, "".join(pt))
        if words:
            return ct, {
                "plaintext": "".join(pt),
                "key": [j + 1 for j in key],
                "rows": rows,
                "odd": alpha[::2],
                "words": words,
                "mode": "both",
            }
    raise RuntimeError("合成できなかった")


def inputs():
    rng = Random(SEED)
    data = {"real": (CT, None)}
    for p in (16, 24):
        data[f"positive{p}"] = planted(rng, p)
    for name, (ct, _) in list(data.items()):
        code = list(ct)
        for bit in (0, 1):
            ids = [
                i
                for i in range(N)
                if i not in PUBLIC and i not in PINS["OURPLANST"] and AZ.index(ct[i]) % 2 == bit
            ]
            for i, j in zip(ids, rng.sample(ids, len(ids))):
                code[i] = ct[j]
        data[f"shuffle_{name}"] = ("".join(code), None)
    return data


def certify(ct, mode, p, early, name, pool, records, model):
    fixed = (FRONT if early else PUBLIC) | PINS[name]
    if p:
        state = model.prepare(fixed)
    else:
        state = parity.prepare(model, fixed)
    if isinstance(state, str):
        return {"conflict": state}
    forced = state.forced if p else state[-1]
    checks = {}
    if p == 24 and not early:
        for i, j in CHECK:
            same = (
                (ct[i] == ct[j] and state.phase[i % p] == state.phase[j % p])
                or i in forced
                and forced[i] == forced.get(j)
            )
            checks[(i, j)] = same
    proofs = []
    needs = {i for i in (HELD if early else range(N)) if i not in forced}
    diffs = {pair for pair, common in checks.items() if not common}

    def add(n):
        text = records[n - 1]["plaintext"]
        if not all(text[i] == x for i, x in fixed.items()):
            return
        prior = len(needs) + len(diffs)
        if proofs:
            old = records[proofs[0] - 1]["plaintext"]
            needs.difference_update([i for i in needs if text[i] != old[i]])
        diffs.difference_update([(i, j) for i, j in diffs if text[i] != text[j]])
        if not proofs or prior > len(needs) + len(diffs):
            proofs.append(n)

    for n in pool:
        if p and records[n - 1]["mode"] not in REUSE[mode]:
            continue
        add(n)
        if proofs and not needs and not diffs:
            break
    for k in range(9):
        if proofs and not needs and not diffs:
            break
        seed = f"{SEED}/{ct}/{mode}/{p}/{int(early)}/{name}/{k}"
        if p:

            def accept(pt):
                if not proofs:
                    return True
                first = records[proofs[0] - 1]["plaintext"]
                return any(pt[i] != first[i] for i in needs) or any(pt[i] != pt[j] for i, j in diffs)

            result = model.sample(state, seed, accept)
        else:
            result = parity.sample(model, state, seed)
        if result:
            records.append(result)
            add(len(records))
            if len(records) in proofs:
                pool.append(len(records))
            else:
                records.pop()
    calls = {i + 1: x for i, x in sorted(forced.items()) if (i in HELD if early else i not in fixed)}
    out = {"forced": calls, "proof": proofs}
    if early:
        out["hits"] = sum(HELD[i - 1] == x for i, x in calls.items())
    if checks:
        out["same"] = [checks[x] for x in CHECK]
    if not proofs or needs or diffs:
        out["pending"] = [sorted(i + 1 for i in needs), sorted(diffs)]
    return out


def periodic(ct, records, early):
    out = {}
    for p in range(1, 49):
        pool = []
        for mode in MODES if not early and p in (16, 24) else ["both"]:
            model = Model(ct, p, mode)
            key = f"{mode}{p}"
            known = FRONT if early else PUBLIC
            base = model.prepare(known)
            if isinstance(base, str):
                out[key] = {"conflict": base}
                continue
            out[key] = {
                a: certify(ct, mode, p, early, a, pool, records, model)
                for a in (EARLY if early else PINS)
            }
    for mode in OTHERS:
        pool = []
        model = parity.setup(ct, mode)
        out[mode] = {
            a: certify(ct, mode, 0, early, a, pool, records, model) for a in (EARLY if early else PINS)
        }
    return out


def additive(ct, p, records):
    code = numbers(ct)
    if phases(code, p) is None:
        return {"conflict": "shifts"}
    (keys, public), _ = enumerate_keys(code, p)
    ids = np.arange(len(keys))
    ranks = (code - keys[:, np.arange(N) % p]) % 26
    lookup = np.array([AZ.index(x) for x in KNOWN] + [26], dtype=np.int16)
    tests = {}
    for case, added in PINS.items():
        good = np.ones(len(keys), dtype=bool)
        table = lookup[public]
        used = sorted(KNOWN)
        for i, x in added.items():
            mapped = table[ids, ranks[:, i]]
            good &= mapped == (AZ.index(x) if x in used else 26)
            used.append(x)
            table[ids, ranks[:, i]] = AZ.index(x)
        if not np.any(good):
            tests[case] = {"keys": 0}
            continue
        accepted = np.flatnonzero(good)
        values = table[accepted[:, None], ranks[accepted]]
        declared = PUBLIC | added
        forced = {
            i + 1: AZ[v]
            for i, v in enumerate(values[0])
            if i not in declared and v != 26 and np.all(values[:, i] == v)
        }
        k = accepted[0]
        free = iter(x for x in AZ if x not in used)
        row = "".join(AZ[x] if x != 26 else next(free) for x in table[k])
        pt = "".join(row[x] for x in ranks[k])
        records.append({"plaintext": pt, "table": row, "shifts": keys[k].tolist()})
        tests[case] = {
            "keys": len(accepted),
            "forced": forced,
            "proof": len(records),
            "tables": len(accepted) * factorial(26 - len(set(used))),
        }
    return tests


def main():
    pack = {"direction": "forward", "first_phase": 1, "first_pair": 1, "alphabet": AZ, "seed": SEED}
    records = []
    samples = {}
    for name, (ct, truth) in inputs().items():
        row = {"cipher": ct}
        if truth:
            records.append(truth)
            row["planted"] = len(records)
        row["front"] = periodic(ct, records, True)
        row["full"] = periodic(ct, records, False)
        row["additive"] = {p: additive(ct, p, records) for p in (13, 16)}
        samples[name] = row
        count = sum(
            "pending" in v
            for stage in ("front", "full")
            for t in row[stage].values()
            if "conflict" not in t
            for v in t.values()
        )
        print(name, len(records), "未判定", count, flush=True)
    data = json.dumps(pack | {"records": records}, separators=(",", ":")).encode()
    (HERE / "witnesses.json.gz").write_bytes(gzip.compress(data, compresslevel=6, mtime=0))
    report = pack | {"samples": samples}
    (HERE / "results.json").write_text(render(report) + "\n", encoding="utf-8")
    chosen = {
        "both16": ["URP"],
        "both24": ["OURPLANST", "IURPLANST", "URP", "window_57_45"],
        "pair24": ["window_57_46"],
        "both38": ["URP", "window_57_45"],
    }
    ids = {
        n
        for label, tests in chosen.items()
        for q in tests
        for n in samples["real"]["full"][label][q]["proof"]
    }
    examples = pack | {"records": {n: records[n - 1] for n in sorted(ids)}}
    (HERE / "examples.json").write_text(json.dumps(examples, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
