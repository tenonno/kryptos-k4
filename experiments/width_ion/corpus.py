"""原文の空欄を隠した評価と、公開語を移植しない48冊の綴りの頻度。"""

import gzip
import json
from collections import Counter, defaultdict
from hashlib import sha256
from random import Random

from experiments.anchors_breaks.run import Model, read_books
from experiments.anchors_replication.restore import ITEMS, clean_to_alpha, path

from .common import (
    AZ,
    BLANKS,
    CT,
    GRID,
    HERE,
    KNOWN,
    SEED,
    I,
    artificial,
    encode,
    mask,
    np,
)
from .language import joint


def census(singles):
    groups = defaultdict(lambda: defaultdict(Counter))
    rng = Random(SEED + 100)
    cases = []
    rare = []

    def legal(area):
        allowed = mask(CT, KNOWN, BLANKS[area]) > 0
        valid = allowed.copy()
        for j, i in enumerate(BLANKS[area]):
            valid &= np.isin(GRID[j], [I[x] for x in singles[i]])
        return allowed, valid

    io_q, io_ok = legal("io")
    last_q, last_ok = legal("last")

    # 残り4空欄は同一窓の中で共有する分割に合うか確認する。
    def fit(s):
        bits = {}
        for j, x in KNOWN.items():
            bits[x] = (j + 1 + I[CT[j]]) % 2
        for j, x in enumerate(s, 34):
            b = (j + 1 + I[CT[j]]) % 2
            if bits.setdefault(x, b) != b:
                return False
        return max(Counter(bits.values()).values()) <= 13

    for rec in ITEMS:
        pg = rec["pg_id"]
        body = clean_to_alpha(path(rec).read_bytes().decode("utf8", errors="replace"))
        assert sha256(body.encode()).hexdigest() == rec["alpha_sha256"]
        raw = np.frombuffer(body.encode(), np.uint8).astype(np.int32) - 65
        length = len(body) - len(CT) + 1
        io = np.flatnonzero(
            (raw[37 : 37 + length] == I[KNOWN[37]])
            & (raw[38 : 38 + length] == I[KNOWN[38]])
        )
        last = np.flatnonzero(raw[78 : 78 + length] == I[KNOWN[78]])

        def track(area, start, raw=raw):
            seq = 0
            for k in BLANKS[area]:
                seq = seq * 26 + raw[start + k]
            return seq

        ki, kb = track("io", io), track("last", last)
        for tag, pool in (
            ("io", io),
            ("nonT", io[raw[io + 36] != I["T"]]),
            ("last", last),
        ):
            for i in rng.sample(pool.tolist(), 2):
                sample = artificial(body[i : i + len(CT)], rng)
                cases.append(
                    dict(book=pg, start=i + 1, tag=tag, group=rec["split"], **sample)
                )
        st = (raw[io + 42] == I[KNOWN[42]]) & (raw[io + 43] == I[KNOWN[43]])
        lead = st & (raw[io + 46] == I[KNOWN[46]])
        for i in io[lead]:
            t = body[i + 34 : i + 47]
            rare.append(
                {
                    "book": pg,
                    "group": rec["split"],
                    "start": int(i) + 1,
                    "token": t,
                    "parity": fit(t),
                }
            )
        for g in (rec["split"], "total"):
            group = groups[g]
            b = group["counts"]
            b["windows"] += length
            b["io"] += len(io)
            b["io_st"] += int(st.sum())
            b["io_st_l"] += int(lead.sum())
            b["io_st_l_79l"] += int((lead & (raw[io + 78] == I[KNOWN[78]])).sum())
            b["io_st_l_parity"] += sum(fit(body[i + 34 : i + 47]) for i in io[lead])
            for name, rows in (
                ("io", io),
                ("nonT", io[raw[io + 36] != I["T"]]),
                ("nonTS", io[~np.isin(raw[io + 36], [I["T"], I["S"]])]),
                ("io_parity", io[io_q[ki]]),
                ("io_single", io[io_ok[ki]]),
                ("io_st", io[st]),
                ("io_st_l", io[lead]),
                ("last", last),
                ("last_parity", last[last_q[kb]]),
                ("last_single", last[last_ok[kb]]),
            ):
                b[name + "_count"] += len(rows)
                for j in (74, 77) if name.startswith("last") else (36, 39):
                    nb = np.bincount(raw[rows + j], minlength=26)
                    group[f"{name}_{j + 1}"].update(
                        {x: int(n) for x, n in zip(AZ, nb, strict=True) if n}
                    )
    return {"groups": groups, "rare": rare}, cases


def score(cases):
    records = []
    model = Model(list(read_books().values())[:6])
    for j, e in enumerate(cases):
        text = e["pt"]
        pins = {i: text[i] for i in KNOWN}
        area = "last" if e["tag"] == "last" else "io"
        slots = BLANKS[area]
        initial = joint(model, area, pins)
        actual = encode(text, area)
        scores = []
        for name, key in (
            ("english", None),
            ("parity", "cipher"),
            ("shuffle", "shuffle"),
        ):
            v = initial if key is None else initial * mask(e[key], pins, slots)
            if key == "cipher":
                assert v[actual] > 0
            v = v / v.sum()
            for k, i in enumerate(slots):
                u = v.reshape(26**k, 26, -1).sum(axis=(0, 2))
                answer = text[i]
                prob = float(u[I[answer]])
                rank = int(1 + (u > prob).sum()) if prob else None
                first = int(np.argmax(u))
                scores.append(
                    [name, i + 1, answer, AZ[first], float(u[first]), prob, rank]
                )
        records.append(scores)
        if (j + 1) % 48 == 0:
            print("windows", j + 1, flush=True)
    return records


def summaries(cases, records):
    grouped = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for e, res in zip(cases, records, strict=True):
        for name, pos, truth, first, w, prob, rank in res:
            for label in ("all", e["group"]):
                grouped[e["tag"] + "_" + label][pos][name].append(
                    (truth, first, w, prob, rank)
                )
    out = {}
    for tag, z in grouped.items():
        out[tag] = {}
        for pos, t in z.items():
            out[tag][pos] = {}
            for mode, rows in t.items():
                out[tag][pos][mode] = {
                    "n": len(rows),
                    "hit": sum(a == b for a, b, *_ in rows),
                    "support": sum(int(y > 0) for _, _, _, y, _ in rows),
                    "top3": sum(int(r is not None and r <= 3) for *_, r in rows),
                    "mean_max": sum(x for _, _, x, _, _ in rows) / len(rows),
                    "over_half": sum(x >= 0.5 for _, _, x, _, _ in rows),
                    "right_half": sum(x >= 0.5 and a == b for a, b, x, _, _ in rows),
                    "mean_truth": sum(y for _, _, _, y, _ in rows) / len(rows),
                    "first": Counter(b for _, b, *_ in rows),
                }
    return out


def main():
    from .latin import Latin

    allowed = Latin(CT).singles
    summary, cases = census(allowed)
    print(summary["groups"]["total"]["counts"], flush=True)
    summary["singles"] = {k + 1: v for k, v in allowed.items()}
    records = score(cases)
    summary["calibration"] = summaries(cases, records)
    summary["seed"] = SEED + 100
    data = {
        "alphabet": AZ,
        "direction": "forward",
        "first": 1,
        "window": len(CT),
        "trials": cases,
        "scores": records,
    }
    (HERE / "held.json.gz").write_bytes(
        gzip.compress(json.dumps(data, separators=(",", ":")).encode(), mtime=0)
    )
    (HERE / "corpus.json").write_text(json.dumps(summary, indent=1) + "\n", "utf8")


if __name__ == "__main__":
    main()
