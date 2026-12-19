"""Scan Carter Vol. II / III with the existing symbolic_routes solver (SPEC.md).

1. Positive controls: plant a window of each volume as the key under a random shared alphabet, offset d,
   map and mode, give the 24 crib-carrying ciphertext letters via --ct-override, require SAT at that window.
2. K4: every scan, clean and raw text.
3. Negative controls: 20 ciphertext shuffles per clean text.
Writes results.json.
"""

from __future__ import annotations

import json
import random
import string
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SR = HERE.parent / "running_key_followup" / "symbolic_routes"
SOLVER = SR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe"
MAPS = SR / "maps_92.tsv"
CACHE = Path(tempfile.gettempdir()) / "carter_vol23_cache"
CRIB_PT = "EASTNORTHEASTBERLINCLOCK"
SCANS = ["vol2_doran_1927", "vol2_cassell_1927", "vol3_cassell_1933_ignca", "vol3_cassell_1933_dli106169",
         "vol3_cassell_1933_dli77360"]
SEED = 2026120811
N_SHUFFLES = 20


def scan(text: Path, ct: str | None = None, shuffle_seed: int | None = None, witnesses: int = 5) -> dict:
    cmd = [str(SOLVER), "scan-maps", "--text", str(text), "--maps", str(MAPS), "--modes", "vig,beau,var",
           "--max-nodes", "2000000", "--max-witnesses", str(witnesses), "--threads", "2"]
    if ct:
        cmd += ["--ct-override", ct]
    if shuffle_seed is not None:
        cmd += ["--shuffle-seed", str(shuffle_seed)]
    out = json.loads(subprocess.run(cmd, capture_output=True, text=True, check=True).stdout)
    hits = [{"map_id": j["map_id"], "label": j["label"], "mode": j["mode"], "hits": j["sat_hits"]}
            for j in out["jobs"] if j["sat"]]
    return {k: out[k] for k in ["windows_per_map", "total_elapsed_sec", "total_sat", "total_unsat",
                                "total_unknown", "total_nodes"]} | {"sat_jobs": hits}


def load_maps() -> list[dict]:
    maps = []
    for line in MAPS.read_text(encoding="utf-8").splitlines():
        if line.startswith("#") or not line.strip():
            continue
        mid, label, c24, k24 = line.split("\t")
        maps.append({"id": int(mid), "label": label, "c": [int(x) for x in c24.split(",")],
                     "k": [int(x) for x in k24.split(",")]})
    return maps


def planted_ct(rng: random.Random, text: str, m: dict, mode: str) -> tuple[str, dict]:
    alpha = list(string.ascii_uppercase)
    rng.shuffle(alpha)
    r = {ch: i for i, ch in enumerate(alpha)}
    d = rng.randrange(26)
    start = rng.randrange(len(text) - 97)
    ct = [rng.choice(string.ascii_uppercase) for _ in range(97)]
    for idx, p in enumerate(CRIB_PT):
        k = text[start + m["k"][idx]]
        if mode == "vig":
            v = r[p] + r[k] + d
        elif mode == "beau":
            v = r[k] - r[p] - d
        else:
            v = r[p] - r[k] - d
        ct[m["c"][idx]] = alpha[v % 26]
    return "".join(ct), {"start": start, "map_id": m["id"], "mode": mode, "d": d, "alphabet": "".join(alpha)}


def main() -> None:
    rng = random.Random(SEED)
    maps = load_maps()
    results: dict = {"seed": SEED, "positive_controls": [], "k4": {}, "shuffles": {}}

    for name in [SCANS[0], SCANS[2]]:  # one scan per volume
        text = (CACHE / f"{name}.clean.alpha").read_text(encoding="ascii")
        for _ in range(4):
            m = rng.choice(maps)
            mode = rng.choice(["vig", "beau", "var"])
            ct, truth = planted_ct(rng, text, m, mode)
            res = scan(CACHE / f"{name}.clean.alpha", ct=ct, witnesses=1000000)
            found = any(j["map_id"] == truth["map_id"] and j["mode"] == truth["mode"]
                        and any(h["offset"] == truth["start"] for h in j["hits"])
                        for j in res["sat_jobs"])
            results["positive_controls"].append({"text": name, "truth": truth, "recovered": found,
                                                 "total_sat": res["total_sat"], "sat_jobs": res["sat_jobs"][:3]})
            print("positive", name, truth["map_id"], truth["mode"], found, res["total_sat"], flush=True)

    for name in SCANS:
        for kind in ["clean", "raw"]:
            res = scan(CACHE / f"{name}.{kind}.alpha")
            results["k4"][f"{name}.{kind}"] = res
            print("k4", name, kind, res["total_sat"], res["total_unknown"], res["total_elapsed_sec"], flush=True)

    for name in SCANS:
        counts = []
        for s in range(N_SHUFFLES):
            res = scan(CACHE / f"{name}.clean.alpha", shuffle_seed=SEED + s)
            counts.append({"seed": SEED + s, "sat": res["total_sat"], "unknown": res["total_unknown"]})
        results["shuffles"][name] = counts
        print("shuffles", name, [c["sat"] for c in counts], flush=True)

    (HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
