"""H185　位相数の上限を延ばし、実行可能な鍵と直接の矛盾を併記する。"""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from random import Random

from experiments.position36_parity.run import encode_words
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

from .latin import LEFT, LIMIT, MODES, RIGHT, Model

HERE = Path(__file__).resolve().parent
SEED, PERIODS = 18536, range(1, 97)
FRONT, HELD = [dict(enumerate(text, first)) for first, text in sorted(CRIBS.items())]
SITES = (35, 41, 42, 43, 45, 77)
REQUESTS = ("36O", "36I", "42N", "43S", "44T", "46N", "78N", "same", "different")
REUSE = {"both": {"both"}, "pair": {"both", "pair"}, "parity": {"both", "parity"}, "plain": set(MODES)}


def planted(rng, period):
    for _ in range(10000):
        plain = [PUBLIC.get(i, rng.choice(AZ)) for i in range(len(CT))]
        plain[35] = "I" if period == 16 else "O"
        plain[LEFT] = "N" if period == 16 else "K"
        plain[RIGHT] = "N"
        plain[42:44] = plain[32:34]
        plain[92:94] = plain[44:46]
        text = "".join(plain)
        alpha = rng.sample(AZ, len(AZ))
        key = [rng.randrange(j % 2, len(AZ), 2) for j in range(period)]
        for i, j in ((32, 42), (33, 43), (44, 92), (45, 93)):
            key[j % period] = key[i % period]
        rows = ["".join(AZ[(alpha.index(c) + s) % len(AZ)] for c in AZ) for s in range(len(AZ))]
        ct = "".join(rows[key[i % period]][AZ.index(x)] for i, x in enumerate(text))
        groups = defaultdict(list)
        for i in range(0, len(ct), 2):
            groups[ct[i : i + 2]].append(i)
        words = encode_words(groups, text)
        if words:
            return ct, {
                "plaintext": text,
                "key": [k + 1 for k in key],
                "rows": rows,
                "words": words,
                "odd": "".join(alpha[::2]),
                "mode": "both",
            }
    raise RuntimeError("合成に失敗")


def inputs():
    rng = Random(SEED)
    cases = {"real": (CT, None)}
    for p in (16, 34):
        cases[f"positive{p}"] = planted(rng, p)
    unknown = [i for i in range(len(CT)) if i not in PUBLIC]
    for name, (ct, _) in list(cases.items()):
        letters = list(ct)
        for i, j in zip(unknown, rng.sample(unknown, len(unknown))):
            letters[i] = ct[j]
        cases["shuffle_" + name] = "".join(letters), None
    return cases


def meets(text, q):
    if q in ("same", "different"):
        return (text[LEFT] == text[RIGHT]) == (q == "same")
    return text[int(q[:-1]) - 1] == q[-1]


def certify(ct, p, mode, early, bank, pool):
    """前半だけの検査と公開24字での検査の間では成立例を共有しない。"""
    model = Model(ct, p, mode)
    fixed = FRONT if early else PUBLIC
    sites = HELD if early else SITES
    state = model.prepare(fixed)
    if isinstance(state, str):
        return {"conflict": state}
    proof = [n for n in pool if bank[n - 1]["mode"] in REUSE[mode]]
    seed = f"{SEED}/{ct}/{p}/{mode}/{int(early)}"

    def satisfies(test):
        return any(test(bank[n - 1]["plaintext"]) for n in proof)

    def obtain(instruction, spec, test):
        sample = model.sample(spec, seed + "/" + instruction, test)
        if sample is not None:
            bank.append(sample)
            pool.append(len(bank))
            proof.append(len(bank))
            return True
        return False

    if not proof:
        obtain("base", state, lambda _: True)
    checks = {}
    if not early:
        for q in REQUESTS:

            def test(text, q=q):
                return meets(text, q)

            if satisfies(test):
                checks[q] = "yes"
                continue
            if q == "different":
                if ct[LEFT] == ct[RIGHT] and state.phase[LEFT % p] == state.phase[RIGHT % p]:
                    checks[q] = "same_cell"
                elif (
                    LEFT in state.forced
                    and RIGHT in state.forced
                    and state.forced[LEFT] == state.forced[RIGHT]
                ):
                    checks[q] = "same_forced"
                else:
                    checks[q] = "yes" if obtain(q, state, test) else "?"
                continue
            errors, unknown = set(), False
            for j, proposal in enumerate(model.request(fixed, q)):
                if isinstance(proposal, str):
                    errors.add(proposal)
                    continue
                if obtain(f"{q}-{j}", proposal, test):
                    checks[q] = "yes"
                    break
                unknown = True
            if q not in checks:
                checks[q] = "?" if unknown else "+".join(sorted(errors))
    single = {i + 1: state.forced[i] for i in sites if i in state.forced}
    for i in sites:
        if i + 1 in single:
            continue
        used = {bank[n - 1]["plaintext"][i] for n in proof}
        if len(used) < 2:
            obtain(f"other-{i + 1}", state, lambda text, i=i, used=used: text[i] not in used)
    for q, result in checks.items():
        if satisfies(lambda s, q=q: meets(s, q)):
            assert result in ("yes", "?")
            checks[q] = "yes"
    missing = [
        i + 1
        for i in sites
        if i + 1 not in single and len({bank[n - 1]["plaintext"][i] for n in proof}) < 2
    ]
    report = {"proof": proof, "forced": single}
    if not proof or missing or "?" in checks.values():
        report["pending"] = missing
    if early:
        report["hits"] = sum(HELD[i - 1] == ch for i, ch in single.items())
    else:
        report["checks"] = checks
    return report


def inspect(ct, bank):
    results = {mode: {} for mode in MODES}
    for p in PERIODS:
        for early in (True, False):
            pool = []
            for mode in MODES:
                out = certify(ct, p, mode, early, bank, pool)
                results[mode].setdefault(p, {})["front" if early else "full"] = out
    return results


def overview(records):
    summary = {}
    for mode, periods in records.items():
        fits = {p: r["full"] for p, r in periods.items() if "proof" in r["full"] and r["full"]["proof"]}
        pending = [
            (p, label) for p, row in periods.items() for label, x in row.items() if "pending" in x
        ]
        stats = {}
        for upper in (16, 48, 96):
            rows = [r for p, r in fits.items() if p <= upper]
            stats[upper] = {
                "feasible": len(rows),
                "possible": {q: sum(r["checks"][q] == "yes" for r in rows) for q in REQUESTS},
                "unique": {i + 1: sum(i + 1 in r["forced"] for r in rows) for i in SITES},
            }
        summary[mode] = {"pending": pending, "limits": stats}
    return summary


def render(obj, depth=0):
    line = json.dumps(obj, separators=(",", ":"))
    if len(line) < 430 or not isinstance(obj, dict):
        return line
    lead = "  " * depth
    lines = [lead + "  " + json.dumps(str(k)) + ": " + render(v, depth + 1) for k, v in obj.items()]
    return "{\n" + ",\n".join(lines) + "\n" + lead + "}"


def save(data, bank):
    meta = {"direction": "forward", "first_phase": 1, "alphabet": AZ}
    data.update(meta)
    pack = meta | {"records": bank}
    (HERE / "witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(pack, separators=(",", ":")).encode(), compresslevel=6, mtime=0)
    )
    example_set = {
        str(p): {n: bank[n - 1] for n in r["full"]["proof"]}
        for p, r in data["samples"]["real"]["periods"]["both"].items()
        if int(p) in (16, 24, 38, 49)
    }
    (HERE / "examples.json").write_text(
        json.dumps(meta | {"periods": example_set}, indent=2) + "\n", encoding="utf-8"
    )
    (HERE / "results.json").write_text(render(data) + "\n", encoding="utf-8")


def main():
    data = {"seed": SEED, "limit": LIMIT, "sites": [i + 1 for i in SITES], "samples": {}}
    bank = []
    for name, (ct, planted_record) in inputs().items():
        start = len(bank)
        records = inspect(ct, bank)
        summary = overview(records)
        sample = {"cipher": ct, "summary": summary, "periods": records}
        if planted_record:
            sample["planted"] = planted_record
        data["samples"][name] = sample
        print(
            name,
            len(bank) - start,
            {m: (r["limits"][96]["feasible"], len(r["pending"])) for m, r in summary.items()},
            flush=True,
        )
    save(data, bank)
    print("鍵", len(bank), "最多試行", max(r["trial"] for r in bank))


if __name__ == "__main__":
    main()
