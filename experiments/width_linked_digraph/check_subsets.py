"""H234の等号の補足検査。全部分集合をビット列で覆い、小さい反例と成立例を照合。"""

import gzip
import json
from collections import Counter
from functools import cache

from .verify import FRONT, HELD, HERE, PUBLIC, STATS, infer, questions, reencrypt


@cache
def bits(n):
    # bit k は等号の指定そのものを表す。位置 j を含む指定を全てまとめて作る。
    rows = 1 << n
    return (1 << rows) - 1, [
        int(("1" * (1 << j) + "0" * (1 << j)) * (rows >> (j + 1)), 2) for j in range(n)
    ]


def check_border(name, record, pairs, c, p, family, fetch):
    all_codes, contains = bits(len(pairs))
    carry = name == "carry"
    known = FRONT if carry else PUBLIC
    bad = good = 0
    view = []
    for code, idx in record["minimal"].items():
        mask = int(code)
        active = [v for i, v in enumerate(pairs) if (mask >> i) & 1]
        labels = infer(c, p, family, "none", known, active)
        if idx == 0:
            assert labels is None
            cause = "reject"
        else:
            assert carry and labels and labels[27] == labels[65]
            t = fetch(idx, "none", known)
            assert t[27] == t[65] and all(t[i - 1] == t[j - 1] for i, j in active)
            cause = "66"
        view.append({"effect": cause, "terms": [f"{i}={j}" for i, j in active]})
        items = all_codes
        for j, set_of_codes in enumerate(contains):
            if (mask >> j) & 1:
                items &= set_of_codes
        bad |= items
    for code, idx in record["examples"].items():
        mask = int(code)
        t = fetch(idx, "none", known)
        assert not carry or t[27] != t[65]
        items = all_codes
        for j, (a, b) in enumerate(pairs):
            assert (t[a - 1] == t[b - 1]) == bool((mask >> j) & 1)
            if not (mask >> j) & 1:
                items &= ~contains[j]
        good |= items
    assert (good | bad) == all_codes and not good & bad
    for code in record["minimal"]:
        mask = int(code)
        assert all((good >> (mask ^ (1 << i))) & 1 for i in range(len(pairs)) if (mask >> i) & 1)
    return sorted(view, key=lambda d: (len(d["terms"]), d["terms"]))


def check_probes(c, p, family, records, fetch, tests, questions):
    assert set(records) == {s for s, x in tests.items() if "proof" in x[str(p)]["full"]}
    out = {}
    for style, row in records.items():
        result = out[style] = {}
        names = infer(c, p, family, style, PUBLIC)
        for key, value in row.items():
            edges = questions[key]
            forced = all(names[a - 1] == names[b - 1] for a, b in edges)
            if forced:
                assert value == "!"
            elif value == "-":
                assert infer(c, p, family, style, PUBLIC, edges) is None
            else:
                pt = fetch(value, style, PUBLIC)
                assert all(pt[a - 1] == pt[b - 1] for a, b in edges)
            result[key] = "+" if isinstance(value, int) else value
    return out


def main():
    primary = json.loads(gzip.decompress((HERE / "details.json.gz").read_bytes()))
    keys = json.loads(gzip.decompress((HERE / "witnesses.json.gz").read_bytes()))
    supplement = json.loads(gzip.decompress((HERE / "certificates.json.gz").read_bytes()))
    summary = json.loads((HERE / "subsets.json").read_text(encoding="utf8"))
    links = primary["queries"]
    assert supplement["links"] == {
        "joint": links["repeat1"] + links["repeat2"],
        "nine1": links["links1"],
        "nine2": links["links2"],
        "carry": links["repeat1"] + links["repeat2"],
    }
    asks = questions() | {"4=24": [(4, 24)]}
    tally = Counter()
    for name, case in primary["cases"].items():
        c = case["cipher"]
        saved = keys["cases"][name]
        item = supplement["cases"][name]
        info = summary[name]
        assert len(item["extra"]) == info["new_examples"]
        visited = {}
        for family, tests in case["tests"].items():
            for mode, records in tests.items():
                first = min(int(k) for k, v in records.items() if "proof" in v["front"])
                row = records[str(first)]
                held = row["front"]["held"]
                assert info["first_from_front"][family][mode] == {
                    "first": first,
                    "held": held,
                    "hits": sum(HELD[int(k) - 1] == x for k, x in held.items()),
                    "also_full": "proof" in row["full"],
                }
            if family not in ("latin_q", "free_q"):
                continue
            target = item["periods"][family]
            for sid, record in tests["none"].items():
                p = int(sid)
                present = target.get(sid, {})
                jobs = set()
                if "proof" in record["full"]:
                    jobs |= {"joint", "nine1", "nine2"}
                if "proof" in record["front"] and family == "latin_q":
                    jobs.add("carry")
                if p == 16:
                    jobs.add("probes")
                assert set(present) == jobs
                if not jobs:
                    continue

                def fetch(
                    idx,
                    style,
                    known,
                    tests=tests,
                    visited=visited,
                    sid=sid,
                    item=item,
                    c=c,
                    p=p,
                    saved=saved,
                    family=family,
                ):
                    stage = "front" if known == FRONT else "full"
                    if idx > 0:
                        assert idx in tests[style][sid][stage]["proof"]
                        return saved["examples"][idx - 1]["pt"]
                    assert idx < 0
                    ex = item["extra"][-idx - 1]
                    if idx not in visited:
                        reencrypt(saved, ex, c, p, known)
                        visited[idx] = stage, p
                    assert visited[idx] == (stage, p)
                    assert (family == "free_q" or "key" in ex) and ex["odd"] is not None
                    assert all(
                        v in ex["starts"]
                        for v in {"both": [0, 1], "first": [0], "second": [1], "none": []}[style]
                    )
                    return ex["pt"]

                reduced = {}
                for plan, row in present.items():
                    if plan == "probes":
                        reduced[plan] = check_probes(c, p, family, row, fetch, tests, asks)
                    else:
                        candidates = supplement["links"][plan]
                        cores = check_border(plan, row, candidates, c, p, family, fetch)
                        if cores:
                            reduced[plan] = cores
                        tally["powersets"] += 1
                        tally["combinations"] += 1 << len(candidates)
                        tally["minimal"] += len(cores)
                assert reduced == info["cores"][family].get(sid, {})
        assert set(visited) == set(range(-len(item["extra"]), 0))
        print(name, dict(tally), dict(STATS), flush=True)
    (HERE / "checked_subsets.json").write_text(
        json.dumps(dict(tally | STATS), indent=1) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
