"""H233　合成の主検査を完了してから、実物53刻字、最後に残りの刻字と公開対応を開く。"""

import argparse
import tempfile
from pathlib import Path

from .dataset import (
    CORE,
    CT,
    DESIGNS,
    EXTRA,
    FOCUS,
    LIMIT,
    REPS,
    SEED,
    dump,
    generate,
    load,
)
from .predictions import after_reveal, blind_record, planted
from .scores import batch, compile_engine, consolidate, summarize


def synthetic(exe, rows, opened=False):
    records = []
    by_group = {}
    for start in range(0, len(rows), 128):
        cases = rows[start : start + 128]
        tag = cases[0]["tag"]
        assert all(e["tag"] == tag for e in cases)
        scores = batch(exe, [e["cipher"] for e in cases], start + 1, REPS, opened)
        aligned = []
        for n, (values, case) in enumerate(zip(scores, cases, strict=True), start + 1):
            w = len(case["shifts"])
            aligned.append(
                {"index": n, "tag": tag, "width": w, "planted": planted(case)} | summarize(values, w)
            )
        by_group[tag] = consolidate(aligned)
        records.extend(aligned)
        print(tag, "埋込幅の集計", by_group[tag]["tests"]["blind"], flush=True)
    assert tuple(by_group) == DESIGNS
    return records, by_group


def real(exe, opened):
    scores = batch(exe, [CT], 0, EXTRA, opened)[0]
    result = summarize(scores, 9)
    result["first99"] = summarize(scores[: REPS + 1], 9)
    print("実物53刻字", result["tests"]["blind"], flush=True)
    return result


def check_fixed(before, after):
    assert before["blind_digest"] == after["blind_digest"]
    assert all(after["tests"][k] == v for k, v in before["tests"].items())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["power", "blind", "reveal"])
    stage = parser.parse_args().stage
    with tempfile.TemporaryDirectory(prefix="width233_") as temp:
        exe = Path(temp) / "engine.exe"
        compile_engine(exe)
        if stage == "power":
            rows = generate()
            records, summary = synthetic(exe, rows)
            dump(
                "power.json",
                {
                    "seed": SEED,
                    "shuffles": REPS,
                    "width_max": LIMIT,
                    "conditions": summary,
                    "blind_hashes": [r["blind_digest"] for r in records],
                },
            )
            return
        power = load("power.json")
        assert len(power["blind_hashes"]) == 1024
        if stage == "blind":
            before = real(exe, False)
            dump("blind.json", before | blind_record())
            return
        before = load("blind.json")
        records, summary = synthetic(exe, load("examples.json.gz")["rows"], True)
        assert power["blind_hashes"] == [r["blind_digest"] for r in records]
        for tag in DESIGNS:
            for view in ("blind", "small"):
                assert power["conditions"][tag]["tests"][view] == summary[tag]["tests"][view]
        actual = real(exe, True)
        check_fixed(before, actual)
        check_fixed(before["first99"], actual["first99"])
        details = after_reveal(before)
        dump("scores.json.gz", records)
        out = {
            "seed": SEED,
            "shuffles": REPS,
            "extra": EXTRA,
            "width_max": LIMIT,
            "core": [i + 1 for i in CORE],
            "focus": [i + 1 for i in FOCUS],
            "conditions": summary,
            "actual": actual,
            "predictions": details,
        }
        dump("results.json", out)


if __name__ == "__main__":
    main()
