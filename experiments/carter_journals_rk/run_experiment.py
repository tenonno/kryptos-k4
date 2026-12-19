"""Scan the Carter/Mace journal and diary transcripts as running keys with the symbolic_routes solver
(any shared alphabet and offset, 92 position maps, Vigenere/Beaufort/Variant), as in carter_vol23_rk.
Per text: 2 planted positive controls, the K4 scan, and 50 ciphertext shuffles. Writes results.json.
"""

from __future__ import annotations

import json
import random
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "carter_vol23_rk"))
import run_experiment as base  # noqa: E402  (scan, load_maps, planted_ct)

CACHE = Path(tempfile.gettempdir()) / "carter_journals_cache"
SEED = 2026120831
N_SHUFFLES = 50


def main() -> None:
    base.SOLVER = base.SOLVER.resolve()
    base.MAPS = base.MAPS.resolve()
    manifest = json.loads((HERE / "corpus_manifest.json").read_text(encoding="utf-8"))
    names = list(manifest["pages"])
    allpath = CACHE / "all_pages.alpha"
    allpath.write_text("".join((CACHE / f"{n}.alpha").read_text(encoding="ascii") for n in names), encoding="ascii")
    rng = random.Random(SEED)
    maps = base.load_maps()
    results: dict = {"seed": SEED, "texts": {}}
    for name in names + ["all_pages"]:
        path = CACHE / f"{name}.alpha"
        text = path.read_text(encoding="ascii")
        entry: dict = {"chars": len(text), "positive_controls": []}
        if name != "all_pages":
            for _ in range(2):
                m = rng.choice(maps)
                mode = rng.choice(["vig", "beau", "var"])
                ct, truth = base.planted_ct(rng, text, m, mode)
                res = base.scan(path, ct=ct, witnesses=1000000)
                found = any(j["map_id"] == truth["map_id"] and j["mode"] == truth["mode"]
                            and any(h["offset"] == truth["start"] for h in j["hits"]) for j in res["sat_jobs"])
                entry["positive_controls"].append({"truth": truth, "recovered": found, "total_sat": res["total_sat"]})
        res = base.scan(path)
        entry["k4"] = res
        if name != "all_pages":
            counts = [base.scan(path, shuffle_seed=SEED + s)["total_sat"] for s in range(N_SHUFFLES)]
            entry["shuffles"] = {"n": N_SHUFFLES, "with_sat": sum(c > 0 for c in counts), "total_sat": sum(counts)}
        results["texts"][name] = entry
        print(name, len(text), "k4_sat", res["total_sat"], "unknown", res["total_unknown"],
              "pos", [p["recovered"] for p in entry["positive_controls"]], entry.get("shuffles"), flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
