"""別の行統合・逆向き連鎖・原文照合で H248 を検算する。"""

import gc
import gzip
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import accumulate, combinations, product
from math import comb
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from experiments.anchors_breaks.run import Model, read_books
from experiments.anchors_new_books.run import material as english
from experiments.anchors_replication.restore import GROUPS, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)
from experiments.width_linked_digraph.verify import infer, reencrypt, tables
from experiments.width_markov.constraints import material
from experiments.width_markov.verify import synthetic
from k4.data import CRIB_CHARS as PUBLIC
from k4.data import CRIBS, check_cribs
from k4.data import K4_CIPHERTEXT as CT
from k4.data import STD_ALPHABET as AZ

HERE = Path(__file__).resolve().parent
SLOTS = (39, 40, 42)
KNOWN = PUBLIC.copy()
BASE = infer(CT, 16, "latin_q", "second", PUBLIC)
for ix in (35, 41, 43):
    assert isinstance(BASE[ix], str)
    KNOWN[ix] = BASE[ix]
ANCHOR = min(CRIBS.items())[1]
TOTALS = Counter()
MAX_ERROR = defaultdict(float)


def compare(field, value, observed, relative=False):
    err = abs(value - observed)
    if relative and value:
        err /= abs(value)
    MAX_ERROR[field] = max(MAX_ERROR[field], float(err))
    assert err < 1e-10, (field, value, observed)


def shapes(text):
    return tuple(x if x in PUBLIC.values() else text.index(x) for x in text)


def decode_examples(inputs, trials, data):
    assert inputs["actual"] == [CT, None]
    assert set(inputs) == set(trials) == set(data)
    for name, (c, secret) in inputs.items():
        trial, proof = trials[name], data[name]
        if secret:
            synthetic(secret)
            assert len(secret["key"]) == 16 and secret["cipher"] == c
            assert all(secret["plain"][i] == x for i, x in KNOWN.items())
            assert all(
                (secret["alphabet"].index(x) - i - 1 - AZ.index(c[i])) % 2 == 0
                for i, x in enumerate(secret["plain"])
            )
            TOTALS["synthetic"] += 1
        elif name != "actual":
            original = inputs[name.split("_")[0]][0]
            assert sorted(c) == sorted(original)
            assert all(
                c[i] == y
                for i, y in enumerate(original)
                if i in KNOWN or not 34 <= i < 46
            )
            if "_bit" in name:
                assert all(
                    (AZ.index(x) - AZ.index(y)) % 2 == 0
                    for x, y in zip(c, original, strict=True)
                )
            TOTALS["negative"] += 1
        possible = infer(c, 16, "latin_q", "second", KNOWN) is not None
        assert possible == (trial["reason"] is None)
        if not possible:
            TOTALS["initial_contradiction"] += 1
            continue
        for j in range(34, 46):
            opts = "".join(
                x
                for x in KNOWN.get(j, AZ)
                if infer(c, 16, "latin_q", "second", KNOWN | {j: x}) is not None
            )
            assert trial["opts"][str(j + 1)] == opts
        for s, status in proof["checks"].items():
            assert len(s) in (5, 12)
            given = dict(enumerate(s, 39 if len(s) == 5 else 34))
            assert all(KNOWN.get(i, x) == x for i, x in given.items())
            check = KNOWN | given
            if status == "ok":
                w = proof["witness"][s]
                assert 1 in w["starts"] and check_cribs(w["pt"]) == (24, 24)
                reencrypt(proof, w, c, 16, check)
                TOTALS["witness"] += 1
                TOTALS["actual_witness"] += name == "actual"
            else:
                assert status != "pending"
                assert infer(c, 16, "latin_q", "second", check) is None
                TOTALS["contradictions"] += 1
        assert set(proof["witness"]) == {
            k for k, v in proof["checks"].items() if v == "ok"
        }


def rename(w, key, text, table):
    # 代表例の列を実物の全成立綴りに移し、97字の刻字と組対応を再計算。
    order, rows = table
    fixed = set(PUBLIC.values())
    mapping = dict(zip(key, text, strict=True)) | {x: x for x in fixed}
    mapping.update(
        zip(
            sorted(set(AZ) - mapping.keys()),
            sorted(set(AZ) - set(mapping.values())),
            strict=True,
        )
    )
    inv = {b: a for a, b in mapping.items()}
    assert len(inv) == 26
    full = w["pt"].translate(str.maketrans(mapping))
    assert full[39:44] == text
    assert "".join(rows[order[i % 16]][inv[x]] for i, x in enumerate(full)) == CT
    pairs = {full[i : i + 2]: CT[i : i + 2] for i in range(1, 96, 2)}
    assert len(pairs) == len(set(pairs.values()))
    assert CT[0] + "".join(pairs[full[i : i + 2]] for i in range(1, 96, 2)) == CT
    TOTALS["actual_renamed"] += 1


def masks(c):
    # H244の局所条件を、同じ行の推移閉包から別に計算。
    eq = np.eye(16, dtype=bool)
    for i, j in combinations(PUBLIC, 2):
        if PUBLIC[i] == PUBLIC[j] and c[i] == c[j]:
            eq[i % 16, j % 16] = eq[j % 16, i % 16] = True
    for i, j in combinations(range(1, 96, 2), 2):
        if c[i : i + 2] == c[j : j + 2]:
            for k in (0, 1):
                a, b = (i + k) % 16, (j + k) % 16
                eq[a, b] = eq[b, a] = True
    for j in range(16):
        eq |= eq[:, j, None] & eq[j]
    tag = {x: (i + 1 + AZ.index(c[i])) % 2 for i, x in PUBLIC.items()}
    free = sorted(set(AZ) - tag.keys())
    parts = np.array(
        [
            [tag.get(x, int(x not in zeros)) for x in AZ]
            for zeros in combinations(free, 13 - sum(v == 0 for v in tag.values()))
        ]
    )
    out = {}
    for i in range(97):
        if i in PUBLIC:
            continue
        keep = set(KNOWN.get(i, AZ))
        for j, x in PUBLIC.items():
            if not eq[i % 16, j % 16]:
                continue
            if c[i] == c[j]:
                keep.intersection_update(x)
            else:
                keep.discard(x)
        out[i] = (parts == (i + 1 + AZ.index(c[i])) % 2) & np.array(
            [x in keep for x in AZ]
        )
    return out


def local_mass(c, model):
    use = masks(c)
    t, pi = model[:-1], model[-1]
    rev = (t.T * pi) / pi[:, None]
    assert np.allclose(rev.sum(axis=1), 1)

    def walk(seq, mat):
        v = pi
        for i in seq:
            v = (v * use[i]) @ mat
        return v

    other = walk(range(20, -1, -1), rev).sum(1) * walk(range(74, 97), t).sum(1)
    # 40側も44側もその地点から遠方への条件付確率にする。
    before = walk(range(34, 39), t) * use[39] / pi
    after = walk(range(62, 43, -1), rev) * use[43] / pi
    n, z = AZ.index(KNOWN[41]), AZ.index(KNOWN[43])
    ext = before * (other * after[:, z] * use[41][:, n])[:, None]
    mass = np.zeros((26,) * 3)
    for b in range(26):
        left = ext * use[40][:, b, None]
        factors = left.T @ use[42]
        # 42から左右にそれぞれ逆向き・順向きに2歩。
        mass[:, b, :] = (
            factors * (pi[n] * rev[n, b] * rev[b])[:, None] * (t[n] * t[:, z])
        )
    return mass / mass.sum()


def check_local(c, trial, proof, model, actual):
    original = local_mass(c, model)
    results = trial["local"]
    permitted = np.zeros_like(original)
    completed = np.zeros_like(original)
    keymap = {shapes(s): s for s in proof["checks"] if len(s) == 5}
    expanded = {}
    counts = Counter()
    for x, y, z in product(*(trial["opts"][str(i + 1)] for i in SLOTS)):
        seq = x + y + KNOWN[41] + z + KNOWN[43]
        representative = keymap[shapes(seq)]
        status = proof["checks"][representative]
        counts[status] += 1
        k = tuple(map(AZ.index, (x, y, z)))
        permitted[k] = original[k]
        if status == "ok":
            completed[k] = original[k]
            if actual:
                w = proof["witness"][representative]
                if representative not in expanded:
                    expanded[representative] = tables(w, 16)
                rename(w, representative, seq, expanded[representative])
        if actual and original[k] > 0:
            assert (status != "ok") == (seq[:2] == PUBLIC[69] + PUBLIC[70])
    assert counts == results["outcomes"]
    for name, v in (
        ("raw", original),
        ("individual", permitted),
        ("complete", completed),
    ):
        row = results[name]
        assert int((v > 0).sum()) == row["count"]
        compare("markov", v.sum(), row["mass"])
        for j, i in enumerate(SLOTS):
            a = v.sum(tuple(k for k in range(3) if k != j)) / v.sum()
            for x, b in zip(AZ, a, strict=True):
                compare("markov", b, row["prob"][str(i + 1)][x])
        for text, p in row["best"]:
            k = tuple(AZ.index(text[i]) for i in (0, 1, 3))
            compare("markov", v[k] / v.sum(), p)
    TOTALS["checked_local"] += 26**3


def fraction(c, t):
    pinned = {x: (i + 1 + AZ.index(c[i])) % 2 for i, x in PUBLIC.items()}
    den = comb(26 - len(pinned), 13 - sum(pinned.values()))
    for j, x in enumerate(t, 35):
        tag = (j + AZ.index(c[j - 1])) % 2
        if pinned.setdefault(x, tag) != tag:
            return 0
    need = 13 - sum(pinned.values())
    return comb(26 - len(pinned), need) / den if need >= 0 else 0


def books(inputs, trials, data):
    targets = {(row[1], row[2]) for row in trials["actual"]["printed"]["examples"]}
    snippets = []
    origins = {tuple(info["origin"]): info for _, info in inputs.values() if info}
    records = []
    for item in ITEMS:
        group, book = item["split"], item["pg_id"]
        raw = strip_gutenberg_boilerplate(
            path(item).read_bytes().decode("utf8", errors="replace")
        )
        norm = (
            unicodedata.normalize("NFKD", raw).upper().replace("'", "").replace("’", "")
        )
        words = re.findall("[A-Z]+", norm)
        body = "".join(words)
        assert sha256(body.encode()).hexdigest() == item["alpha_sha256"]
        arr = np.frombuffer(body.encode(), dtype=np.uint8)
        qualify = np.ones(len(body) - 96, dtype=bool)
        for i in (35, 41, 43):
            qualify &= arr[i : i + len(qualify)] == ord(KNOWN[i])
        TOTALS["book_windows"] += len(qualify)
        boundaries = set(accumulate(map(len, words)))
        for j in np.flatnonzero(qualify).tolist():
            t = body[j + 34 : j + 46]
            records.append((group, book, j + 1, t))
            if (book, j + 1) in targets:
                shown = "".join(
                    (" " if i in boundaries else "") + body[i]
                    for i in range(j + 34, j + 46)
                )
                if j + 46 in boundaries:
                    shown += " "
                snippets.append(
                    {"book": book, "start": j + 1, "spaced": shown, "letter43": t[8]}
                )
            if (group, book, j + 1) in origins:
                secret = origins.pop((group, book, j + 1))
                plain = "".join(
                    PUBLIC.get(i, x) for i, x in enumerate(body[j : j + 97])
                )
                assert j >= 100000 and plain == secret["plain"]
    assert not origins and len(snippets) == len(targets)
    TOTALS["exposed_windows"] = len(records)
    breakdown = {}
    for name, trial in trials.items():
        if trial["reason"]:
            continue
        c = inputs[name][0]
        counts = defaultdict(Counter)
        visible = {i: a.any(axis=0) for i, a in masks(c).items()}
        stage = {k: Counter() for k in ("known", "parity", "H244", "H248", "full")}

        def include(k, letter, p, stage=stage):
            r = stage[k]
            r["count"] += 1
            r["A"] += int(letter == AZ[0])
            r["weight"] += p
            r["weight_A"] += p * int(letter == AZ[0])

        found = []
        for group, book, j, t in records:
            stat = counts[group]
            stat["all"] += 1
            include("known", t[6], 1)
            p = fraction(c, t)
            if p:
                include("parity", t[6], p)
                if all(visible[i][AZ.index(x)] for i, x in enumerate(t, 34)):
                    include("H244", t[6], p)
            if not all(x in trial["opts"][str(i)] for i, x in enumerate(t, 35)):
                continue
            stat["single"] += 1
            if not p:
                continue
            include("H248", t[6], p)
            stat["parity"] += 1
            status = data[name]["checks"][t]
            found.append((group, book, j, t, status))
            if status == "ok":
                include("full", t[6], p)
                stat["ok"] += 1
                stat["mass"] += p
                if t[6] == AZ[0]:
                    stat["count_A"] += 1
                    stat["mass_A"] += p
        rows = trial["printed"]["examples"]
        assert found == [(g, b, j, s, v) for g, b, j, s, _, v in rows]
        for g, b, j, s, f, v in rows:
            compare("partitions", fraction(c, s), f)
        for g in GROUPS:
            original = trial["printed"]["by_group"][g]
            assert counts[g].keys() == original.keys()
            for k, v in original.items():
                compare("window_mass", counts[g][k], v)
        breakdown[name] = stage
    (HERE / "stages.json").write_text(
        json.dumps(breakdown, indent=2) + "\n", encoding="utf8"
    )
    return snippets


def histories(m):
    # 公開語内の空白は、取り得る全配置を列挙して末尾別にまとめる。
    h, w = enumerate_spaces(
        m, ANCHOR[1:], np.array([m.next[0, AZ.index(ANCHOR[0])]]), np.ones(1)
    )
    summed = np.bincount(h.ravel(), weights=w.ravel())
    live = np.flatnonzero(summed)
    return live, summed[live] / summed.sum()


def enumerate_spaces(m, text, start, wt):
    gaps = np.arange(2 ** len(text))[:, None]
    h, w = start, wt
    for j, x in enumerate(text):
        take = (gaps & (1 << j)) > 0
        w = w * np.where(take, m.p[h, 26], 1.0)
        h = np.where(take, m.next[h, 26], h)
        w = w * m.p[h, AZ.index(x)]
        h = m.next[h, AZ.index(x)]
    return h, w


def confirm_scores(inputs, trials, data):
    for group in ("six", *GROUPS):
        model = (
            Model(list(read_books().values())[:6])
            if group == "six"
            else english(group)[0]
        )
        h, wt = histories(model)
        cache = {}
        for name, trial in trials.items():
            if trial["reason"]:
                continue
            c = inputs[name][0]
            for side, res in trial["search"][group].items():
                assert res["finished"] and res["certified"] == len(res["top"])
                if not res["top"]:
                    assert res["impossible_by_single"] and not any(
                        (x == AZ[0]) == (side == "A") for x in trial["opts"]["41"]
                    )
                    continue
                assert (
                    res["top"][-1]["score"] > res["unseen_bound"] and not res["pending"]
                )
                for item in res["top"]:
                    text = item["text"]
                    assert text in data[name]["witness"]
                    assert (text[6] == AZ[0]) == (side == "A")
                    if text not in cache:
                        _, weights = enumerate_spaces(model, text, h, wt)
                        v = weights.sum(axis=1)
                        k = int(v.argmax())
                        phrase = "".join(
                            (" " if (k >> j) & 1 else "") + x
                            for j, x in enumerate(text)
                        )
                        cache[text] = (float(v.sum()), float(v[k] / v.sum()), phrase)
                    total, share, spelling = cache[text]
                    compare("english_relative", total, item["english"], True)
                    compare("best_spacing", share, item["space_share"])
                    compare(
                        "score_relative", total * fraction(c, text), item["score"], True
                    )
                    assert spelling == item["spaced"]
                    TOTALS["scored"] += 1
        del model
        gc.collect()
        print(group, TOTALS["scored"], flush=True)


def main():
    inputs = json.loads((HERE / "inputs.json").read_text())
    trials = json.loads((HERE / "results.json").read_text())["trials"]
    data = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    decode_examples(inputs, trials, data)
    print(TOTALS, flush=True)
    model, _ = material()
    for name, (c, _) in inputs.items():
        if not trials[name]["reason"]:
            check_local(c, trials[name], data[name], model, name == "actual")
    print(TOTALS, flush=True)
    snippets = books(inputs, trials, data)
    print(TOTALS, flush=True)
    confirm_scores(inputs, trials, data)
    output = {"counts": TOTALS, "max_error": dict(MAX_ERROR), "source": snippets}
    (HERE / "verification.json").write_text(
        json.dumps(output, indent=2) + "\n", encoding="utf8"
    )
    print(output)


if __name__ == "__main__":
    main()
