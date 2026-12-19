"""H239　H234の位置グラフと照合。合成の秘密鍵でも97字を再暗号化する。"""

import gzip
import json

from experiments.width_linked_digraph.verify import infer, reencrypt
from experiments.width_transfer.run import (
    HERE,
    KINDS,
    SOURCE,
    SOURCES,
    F,
    H,
    P,
    calculate,
    generate,
)


def direct(code, p):
    both = infer(code, p, "latin_q", "both", F)
    if both is None:
        return [255, 0]
    correct = {i for i, x in H.items() if both[i] == x}
    mistakes = sum(isinstance(both[i], str) and both[i] != x for i, x in H.items())
    extra = correct.copy()
    if extra:
        for mode in ("first", "second"):
            pred = infer(code, p, "latin_q", mode, F)
            assert pred
            extra = {i for i in extra if pred[i] != H[i]}
    return [16 * mistakes + len(correct), len(extra)]


def main():
    suite = json.loads((SOURCE / "results.json").read_text())["cases"]
    keys = json.loads(gzip.decompress((SOURCE / "witnesses.json.gz").read_bytes()))["cases"]
    raw = json.loads((HERE / "results.json").read_text())
    comparisons = 0
    plants = 0
    for name in SOURCES:
        code = suite[name]["cipher"]
        saved = keys[name]
        if saved["secret"]:
            w = saved["secret"]
            reencrypt(saved, w, code, len(w["key"]), P, True)
            plants += 1
        trials = [code]
        for kind in KINDS:
            trials.extend(generate(code, kind, raw[name][kind]["seed"], count=8))
        predicted = calculate(trials)
        for seq, group in zip(trials, predicted, strict=True):
            assert sorted(seq) == sorted(code)
            for p, a in enumerate(group.tolist(), 1):
                other = direct(seq, p)
                assert other == a, (name, seq, p, a, other)
                comparisons += 1
        actual = suite[name]["tests"]["latin_q"]["both"]
        assert next(map(int, raw[name]["periods"])) == min(map(int, raw[name]["periods"]))
        if name == "actual":
            assert set(actual["held"]) == {
                p for p, z in raw[name]["periods"].items() if z["hits"] + z["errors"]
            }
            assert 24 in actual["periods"] and 16 not in actual["periods"]
            assert raw[name]["periods"]["24"] == {"hits": 1, "errors": 0, "extra": 1}
            assert min(map(int, raw[name]["periods"])) == 16
    item = {"periods_checked": comparisons, "secret_keys": plants}
    (HERE / "verification.json").write_text(json.dumps(item, indent=2) + "\n", encoding="utf8")
    print(item)


if __name__ == "__main__":
    main()
