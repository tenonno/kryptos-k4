"""H219　前回の資料に含まれない2群に分けて、35〜43からの綴りを照合する。"""

import gzip
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from random import Random

from experiments.anchors_passages.run import (
    AZ,
    CT,
    MATCH,
    PUBLIC,
    Grid,
    Mode,
    check,
    plant,
)
from experiments.anchors_replication.restore import GROUPS, HERE, ITEMS, path
from experiments.running_key_followup.audit.fetch_corpora import (
    strip_gutenberg_boilerplate,
)

SEED = 21936
MODES = [Mode(True, pairs, limit) for pairs in (True, False) for limit in (3, 13)]
REGIONS = [(35, 43), (35, 44), (35, 45), (35, 46), (35, 63), (1, 97)]


def windows():
    meta = {}
    found = []
    old = json.loads((HERE.parent / "running_key_followup/clue_blind/corpus_manifest.json").read_text())[
        "books"
    ]
    for rec in ITEMS:
        book = rec["pg_id"]
        assert not any(rec["author"] == p["author"] or book == p["pg_id"] for p in old)
        if not path(rec).is_file():
            continue
        data = path(rec).read_bytes()
        body = strip_gutenberg_boilerplate(data.decode("utf8", errors="replace"))
        norm = unicodedata.normalize("NFKD", body).upper()
        text = re.sub("[^A-Z]", "", norm)
        assert hashlib.sha256(text.encode()).hexdigest() == rec["alpha_sha256"]
        assert len(text) == rec["alpha_len"]
        positions = [i for i, ch in enumerate(norm) if ch in AZ]
        stats = {
            "group": rec["split"],
            "characters": len(text),
            "alpha_hash": rec["alpha_sha256"],
            "raw_hash": hashlib.sha256(data).hexdigest(),
            "windows": 0,
        }
        meta[book] = stats
        pattern = "".join(MATCH.get(i, ".") for i in range(min(MATCH), max(MATCH) + 1))
        for match in re.finditer("(?=" + pattern + ")", text):
            start = match.start() - min(MATCH)
            if start < 0 or start + 97 > len(text):
                continue
            chars = list(text[start : start + 97])
            for i, x in PUBLIC.items():
                chars[i] = x
            gap = norm[positions[start + 33] + 1 : positions[start + 34]]
            boundary = any(not unicodedata.combining(a) and a not in "'’" for a in gap)
            found.append((rec["split"], book, start + 1, boundary, "".join(chars)))
            stats["windows"] += 1
    return meta, found


def cases(texts):
    rng = Random(SEED)

    def shuffle(ct):
        out = list(ct)
        for q in (0, 1):
            slots = [
                i
                for i, x in enumerate(ct)
                if i not in PUBLIC and i not in MATCH and AZ.index(x) % 2 == q
            ]
            for i, j in zip(slots, rng.sample(slots, len(slots)), strict=True):
                out[i] = ct[j]
        return "".join(out)

    yield "actual", CT, None
    for _ in range(3):
        yield "actual_shuffle", shuffle(CT), None
    for name in GROUPS:
        eligible = [i for i, t in enumerate(texts) if t[0] == name]
        for k, n in enumerate(rng.sample(eligible, 2)):
            code = plant(texts[n][-1], k, SEED + n + 10000 * k)
            ct = "".join(AZ[y] for y in code)
            assert all(ct[i] == CT[i] for i in MATCH)
            yield ("small" if k == 0 else "full"), ct, n
            yield "shuffle", shuffle(ct), None


def describe(texts, accepted, group):
    which = [texts[i] for i in sorted(accepted) if texts[i][0] == group]
    triples = Counter(t[-1][36:39] for t in which)
    support = Counter(t[1] for t in which if t[-1][36:39] == "URP")
    heads = Counter(t[-1][36:39] for t in which if t[3])
    return {
        "n": len(which),
        "triples": dict(triples.most_common()),
        "urp": triples["URP"],
        "volumes": support,
        "boundary": dict(heads.most_common()),
        "rank": 1 + sum(n > triples["URP"] for n in triples.values()) if triples["URP"] else None,
    }


def main():
    books, texts = windows()
    print("input", len(books), len(texts), flush=True)
    assert texts and all(any(t[0] == g for t in texts) for g in GROUPS)
    partitions = {}
    for a, b in REGIONS:
        stage = defaultdict(list)
        for i, t in enumerate(texts):
            stage[t[-1][a - 1 : b]].append(i)
        partitions[a, b] = stage
    trials = []
    bank = []
    for k, (origin, ct, truth) in enumerate(cases(texts)):
        grid = Grid(ct, 9)
        rng = Random(SEED + k)
        checks = {}
        for mode in MODES:
            result = {}
            possible = set(range(len(texts)))
            for a, b in REGIONS:
                eligible = {}
                passed = set()
                pending = []
                for s, ids in partitions[a, b].items():
                    if possible.isdisjoint(ids):
                        continue
                    pins = PUBLIC | dict(enumerate(s, a - 1))
                    answer = grid.solve(mode, pins, rng, [])
                    if answer is None:
                        pending.extend(ids)
                    elif answer:
                        check(answer, ct, pins, mode)
                        eligible[ids[0]] = len(bank)
                        bank.append(answer)
                        passed.update(ids)
                record = {
                    "n": len(passed),
                    "keys": eligible,
                    "pending": pending,
                    "truth": truth in passed if truth is not None else None,
                }
                if k == 0:
                    record["groups"] = {g: describe(texts, passed, g) for g in GROUPS}
                result[f"{a}-{b}"] = record
                possible = passed | set(pending)
            checks[mode.label] = result
            if not k:
                print(
                    mode.label,
                    [[[s["n"], s["urp"]] for s in row["groups"].values()] for row in result.values()],
                    flush=True,
                )
        print(k, origin, len(bank), grid.sat[:4], flush=True)
        trials.append({"origin": origin, "cipher": ct, "truth": truth, "checks": checks})
    meta = {
        "seed": SEED,
        "source": books,
        "positions": [t[:4] for t in texts],
        "trials": trials,
        "alphabet": AZ,
        "orientation": "forward",
        "width": 9,
        "first_position": 1,
        "initial_row": 0,
    }
    (HERE / "results.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf8")
    (HERE / "witnesses.json.gz").write_bytes(
        gzip.compress(json.dumps(bank, separators=(",", ":")).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
