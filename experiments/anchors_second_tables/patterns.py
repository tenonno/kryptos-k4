"""全列の割当の除外結果を、同じ表に置けない列集合と残りに分ける。"""

import json
from itertools import combinations, product
from pathlib import Path

HERE = Path(__file__).resolve().parent
UNIVERSE = {"0" + "".join(s) for s in product("01", repeat=8)}


def summarize(accepted):
    if not accepted:
        return {"none": True}
    bad = []
    for n in range(2, 10):
        for subset in combinations(range(9), n):
            if any(group <= set(subset) for group in bad):
                continue
            if not any(len({k[j] for j in subset}) == 1 for k in accepted):
                bad.append(set(subset))
    remains = []
    for mask in sorted(UNIVERSE - accepted):
        if not any(len({mask[i] for i in g}) == 1 for g in bad):
            remains.append(mask)
    return {"forbidden": ["".join(str(i + 1) for i in sorted(g)) for g in bad], "other": remains}


def check(result, accepted):
    if result.get("none"):
        assert not accepted
        return
    forbidden = [{int(ch) - 1 for ch in key} for key in result["forbidden"]]
    decoded = set()
    for i in range(256):
        mask = format(i, "09b")
        nodes = {k for k, x in enumerate(mask) if x == "0"}
        if (
            not any(group <= nodes or group.isdisjoint(nodes) for group in forbidden)
            and mask not in result["other"]
        ):
            decoded.add(mask)
    assert decoded == accepted
    for group in forbidden:
        for i in group:
            assert any(len({mask[j] for j in group - {i}}) == 1 for mask in decoded)


def main():
    data = json.loads((HERE / "results.json").read_text(encoding="utf8"))
    out = {}
    for name, case in data["cases"].items():
        out[name] = {}
        for mode in ("small", "all"):
            row = case[mode]["records"]["main"]
            assert not row["pending"]
            accepted = set(row["ok"])
            info = summarize(accepted)
            check(info, accepted)
            out[name][mode] = info
    print(out["actual"])
    (HERE / "patterns.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
