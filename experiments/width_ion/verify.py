"""H242　英字の重みと分割の別計算、原文位置、全長の再暗号化。"""

import gc
import gzip
import json
from collections import Counter, defaultdict
from itertools import combinations, pairwise

from experiments.anchors_breaks.run import Model, read_books
from experiments.anchors_new_books.run import material
from experiments.anchors_replication.restore import ITEMS
from experiments.width_double_add.verify import reencrypt as additive
from experiments.width_linked_digraph.verify import infer, reencrypt
from k4.data import check_cribs

from .common import AREAS, AZ, BLANKS, CT, HERE, KNOWN, PUBLIC, I, P, np
from .language import joint
from .material import reduced, words


def parse(raw):
    return {int(i) - 1: x for i, x in raw.items()}


def tag(c, i):
    return (ord(c[i]) - ord("A") + i + 1) & 1


def check_raw(s):
    saved = json.loads((HERE / "corpus.json").read_text("utf8"))
    held = json.loads(gzip.decompress((HERE / "held.json.gz").read_bytes()))
    docs = defaultdict(list)
    for e, scores in zip(held["trials"], held["scores"], strict=True):
        docs[e["book"]].append(e)
        pt, c, secret = e["pt"], e["cipher"], e["alphabet"]
        assert sorted(secret) == list(AZ) and len(pt) == len(c) == len(e["shift"]) == 97
        for i, x in enumerate(pt):
            val = I[c[i]]
            assert tag(c, i) == int(x in secret[13:])
            assert (val // 2 - I[e["shift"][i]]) % 13 == secret.index(x) % 13
        assert Counter(e["shuffle"]) == Counter(c) and all(
            e["shuffle"][i] == c[i] for i in KNOWN
        )
        for method, k, truth, first, w, y, rank in scores:
            assert truth == pt[k - 1] and 0 <= y <= w <= 1
            assert bool(rank) == bool(y) and (method != "parity" or rank)
            assert (rank == 1) == (first == truth)
    assert len(docs) == 48
    stats = defaultdict(Counter)
    seen = {}
    for rec in ITEMS:
        seq = "".join(words(rec))
        for test in docs[rec["pg_id"]]:
            offset = test["start"] - 1
            assert test["pt"] == seq[offset : offset + 97]
        counts = stats[rec["split"]]
        counts["windows"] += len(seq) - 96
        pos = 36
        while (pos := seq.find(KNOWN[37] + KNOWN[38], pos + 1)) >= 0:
            if pos + 60 > len(seq):
                break
            counts["io"] += 1
            if seq[pos + 5 : pos + 7] == KNOWN[42] + KNOWN[43]:
                counts["io_st"] += 1
                if seq[pos + 9] == KNOWN[46]:
                    counts["io_st_l"] += 1
                    counts["io_st_l_79l"] += int(seq[pos + 41] == KNOWN[78])
                    start = pos - 37
                    seen[(rec["pg_id"], start + 1)] = seq[start + 34 : start + 47]
        counts["last_count"] += seq[78 : len(seq) - 18].count(KNOWN[78])
    for group, counts in stats.items():
        for key, n in counts.items():
            assert n == saved["groups"][group]["counts"][key]
    assert seen == {(e["book"], e["start"]): e["token"] for e in saved["rare"]}
    bits = partition(CT)
    for e in saved["rare"]:
        assert bool(fraction(bits, CT, 34, e["token"])) == e["parity"]
    s["checked_windows"] = sum(v["windows"] for v in stats.values())
    s["held"] = len(held["trials"])


def partition(c):
    ones = {x for i, x in KNOWN.items() if tag(c, i) == 1}
    rest = sorted(set(AZ) - set(KNOWN.values()))
    return np.array(
        [
            [int(z in ones or z in extra) for z in AZ]
            for extra in combinations(rest, 13 - len(ones))
        ]
    )


def fraction(bits, c, start, text):
    actual = np.array([tag(c, i) for i in range(start, start + len(text))])
    return np.mean(np.all(bits[:, [I[z] for z in text]] == actual, axis=1))


def weighted(bits, c, area, eng, observed):
    # 分割を明示し、各分割で前2文字・後2文字のマスクを作って足す。
    x, y, z, w = [bits == tag(c, i) for i in BLANKS[area]]
    n = len(bits)
    left = (x[:, :, None] & y[:, None, :]).reshape(n, -1).astype(float)
    right = (z[:, :, None] & w[:, None, :]).reshape(n, -1).astype(float)
    v = eng.reshape(676, 676)
    first = ((right @ v.T) * left).mean(axis=0).reshape(26, 26)
    last = ((left @ v) * right).mean(axis=0).reshape(26, 26)
    for group in (first, last):
        assert np.isclose(group.sum(), observed["total"], rtol=1e-11, atol=0)
    for index, value in zip(
        BLANKS[area],
        (first.sum(axis=1), first.sum(axis=0), last.sum(axis=1), last.sum(axis=0)),
        strict=True,
    ):
        expected = observed["positions"][str(index + 1)]
        assert np.allclose(
            value / value.sum(), [expected[k] for k in AZ], rtol=1e-10, atol=1e-13
        )


def advance(model, weights, x):
    m = defaultdict(float)
    for h, prob in weights.items():
        for symbols in (x, " " + x):
            k, q = h, prob
            for letter in symbols:
                j = (AZ + " ").index(letter)
                q = q * model.p[k, j]
                k = model.next[k, j]
            m[k] += q
    return m


def likelihood(model, area, seq):
    a, _, p = AREAS[area]
    prefix = "".join(KNOWN[i] for i in range(p, a))
    ws = {model.next[0, I[prefix[0]]]: 1.0}
    for x in prefix[1:]:
        ws = advance(model, ws, x)
    initial = sum(ws.values())
    for x in seq:
        ws = advance(model, ws, x)
    return sum(ws.values()) / initial


def number(s, x, y):
    err = abs(x - y) / abs(y)
    s["max_relative"] = max(float(err), s["max_relative"])
    assert err < 1e-10
    s["scores"] += 1


def examine_scores(result, bank, model, lang, s):
    local = {a: joint(model, a, KNOWN) for a in ("io", "last")}
    for name, t in result["models"][lang]["trials"].items():
        c = result["cases"][name]["cipher"]
        split = partition(c)
        rows = bank[name]["bank"]
        for area, tab in t["local"].items():
            a, b, _ = AREAS[area]
            weighted(split, c, area, local[area], tab["parity"])
            s["marginals"] += 4
            for how in ("english", "parity"):
                for text, p in tab[how]["top"]:
                    raw = likelihood(model, area, text)
                    if how == "parity":
                        raw *= fraction(split, c, a, text)
                    number(s, raw, tab[how]["total"] * p)
            for rec in tab["latin"]["top"]:
                number(s, likelihood(model, area, rec["text"]), rec["english"])
                assert rows[rec["witness"]]["pt"][a:b] == rec["text"]
        for how, task in t["long"].items():
            best = task["top"]
            if not best:
                assert task["reason"] == "impossible"
                continue
            assert task["finished"] and task["unseen_bound"] <= best[-1]["score"]
            assert all(x["score"] >= y["score"] for x, y in pairwise(best))
            s["tested"] += 1
            for rec in best:
                text = rec["text"]
                w = likelihood(model, "long", text)
                number(s, w, rec["english"])
                if how == "parity":
                    w *= fraction(split, c, 34, text)
                if how in ("latin", "combined"):
                    assert rows[rec["witness"]]["pt"][34:47] == text
                    more = rec["extension"]["top"] if how == "latin" else [rec["tail"]]
                    for ext in more:
                        pt = rows[ext["witness"]]["pt"]
                        assert pt[34:47] == text and pt[74:79] == ext["text"]
                        number(
                            s, likelihood(model, "last", ext["text"]), ext["english"]
                        )
                        if how == "combined":
                            w *= ext["english"]
                number(s, w, rec["score"])


def verify_keys(result, bank, s):
    for name, meta in result["cases"].items():
        c = meta["cipher"]
        if "shuffle" in name:
            orig = name.split("_")[0] if "_" in name else "actual"
            source = result["cases"][orig]["cipher"]
            assert Counter(c) == Counter(source) and all(
                c[i] == source[i] for i in KNOWN
            )
        table = bank[name]
        if table["secret"]:
            reencrypt(table, table["secret"], c, P, KNOWN, True)
            s["positive"] += 1
        assert bool(infer(c, P, "latin_q", "both", KNOWN)) == meta["base"]
        assert not meta["pending"]
        for given, reason in table["rejected"]:
            assert reason != "pending"
            assert infer(c, P, "latin_q", "both", KNOWN | parse(given)) is None
            s["excluded"] += 1
        for w in table["bank"]:
            assert check_cribs(w["pt"]) == (24, 24)
            reencrypt(table, w, c, P, KNOWN | parse(w["given"]))
            s["latin"] += 1
    assert result["cases"]["actual"]["cipher"] == CT
    assert parse(result["new"]) | PUBLIC == KNOWN
    labels = infer(CT, P, "latin_q", "both", PUBLIC)
    assert KNOWN == {i: x for i, x in enumerate(labels) if isinstance(x, str)}
    assert labels[36] == labels[74] and labels[45] == labels[77]


def main():
    s = Counter()
    check_raw(s)
    for prefix in ("", "reduced_"):
        result = json.loads((HERE / f"{prefix}results.json").read_text("utf8"))
        bank = json.loads(
            gzip.decompress((HERE / f"{prefix}keys.json.gz").read_bytes())
        )
        verify_keys(result, bank, s)
        for name in result["models"]:
            if prefix:
                model, _ = reduced(name)
            elif name == "original":
                model = Model(list(read_books().values())[:6])
            else:
                model, _ = material(name)
            examine_scores(result, bank, model, name, s)
            print(prefix + name, dict(s), flush=True)
            del model
            gc.collect()
    checks = json.loads((HERE / "additive.json").read_text("utf8"))
    for name, test in checks.items():
        assert test["cipher"] == result["cases"][name]["cipher"]
        for item in test["items"].values():
            assert item["status"] == "yes"
            for idx in item["refs"]:
                additive(
                    test["cipher"],
                    KNOWN | parse(item["positions"]),
                    test["save"][idx - 1],
                )
                s["additive"] += 1
    (HERE / "verification.json").write_text(
        json.dumps(dict(s), indent=1) + "\n", "utf8"
    )
    print(s, flush=True)


if __name__ == "__main__":
    main()
