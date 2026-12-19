"""Running keys taken from the sculpture itself (SPEC.md).

Builds the seven key streams into streams/, then runs the symbolic_routes solver (any shared alphabet,
92 maps, 3 modes) on every 97-letter window: planted positive controls, K4, and 200 ciphertext shuffles
per stream. Writes streams/*.alpha and results.json.
"""

from __future__ import annotations

import json
import random
import string
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from k4.k123 import K2_CIPHERTEXT_RAW, K2_KEY, decrypt_k1, decrypt_k2, decrypt_k3_steps  # noqa: E402
from k4.ciphers import quagmire3_decrypt  # noqa: E402
from k4.data import KRYPTOS_ALPHABET  # noqa: E402
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402

SR = HERE.parent / "running_key_followup" / "symbolic_routes"
SOLVER = SR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe"
MAPS = SR / "maps_92.tsv"
CRIB_PT = "EASTNORTHEASTBERLINCLOCK"
SEED = 2026120821
N_SHUFFLES = 200

# Right-hand (tableau) panel, row by row, from https://www.elonka.com/kryptos/transcript.html
# (fetched 2026-12-08). Row 1 and row 28 start with a blank cell, which is not a letter.
# Row 15 (label N) carries the extra L at its end.
TABLEAU_ROWS = [
    " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
    "AKRYPTOSABCDEFGHIJLMNQUVWXZKRYP",
    "BRYPTOSABCDEFGHIJLMNQUVWXZKRYPT",
    "CYPTOSABCDEFGHIJLMNQUVWXZKRYPTO",
    "DPTOSABCDEFGHIJLMNQUVWXZKRYPTOS",
    "ETOSABCDEFGHIJLMNQUVWXZKRYPTOSA",
    "FOSABCDEFGHIJLMNQUVWXZKRYPTOSAB",
    "GSABCDEFGHIJLMNQUVWXZKRYPTOSABC",
    "HABCDEFGHIJLMNQUVWXZKRYPTOSABCD",
    "IBCDEFGHIJLMNQUVWXZKRYPTOSABCDE",
    "JCDEFGHIJLMNQUVWXZKRYPTOSABCDEF",
    "KDEFGHIJLMNQUVWXZKRYPTOSABCDEFG",
    "LEFGHIJLMNQUVWXZKRYPTOSABCDEFGH",
    "MFGHIJLMNQUVWXZKRYPTOSABCDEFGHI",
    "NGHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",
    "OHIJLMNQUVWXZKRYPTOSABCDEFGHIJL",
    "PIJLMNQUVWXZKRYPTOSABCDEFGHIJLM",
    "QJLMNQUVWXZKRYPTOSABCDEFGHIJLMN",
    "RLMNQUVWXZKRYPTOSABCDEFGHIJLMNQ",
    "SMNQUVWXZKRYPTOSABCDEFGHIJLMNQU",
    "TNQUVWXZKRYPTOSABCDEFGHIJLMNQUV",
    "UQUVWXZKRYPTOSABCDEFGHIJLMNQUVW",
    "VUVWXZKRYPTOSABCDEFGHIJLMNQUVWX",
    "WVWXZKRYPTOSABCDEFGHIJLMNQUVWXZ",
    "XWXZKRYPTOSABCDEFGHIJLMNQUVWXZK",
    "YXZKRYPTOSABCDEFGHIJLMNQUVWXZKR",
    "ZZKRYPTOSABCDEFGHIJLMNQUVWXZKRY",
    " ABCDEFGHIJKLMNOPQRSTUVWXYZABCD",
]


def letters(s: str) -> str:
    return "".join(ch for ch in s if "A" <= ch <= "Z")


def by_columns(rows: list[str]) -> str:
    width = max(len(r) for r in rows)
    return "".join(r[c] for c in range(width) for r in rows if c < len(r))


def k2_intended() -> str:
    ct = K2_CIPHERTEXT_RAW.replace("?", "")
    fixed = ct[:-8] + "S" + ct[-8:]  # the S restored 9th from the end (Sanborn-confirmed, 2006)
    pt = quagmire3_decrypt(fixed, K2_KEY, KRYPTOS_ALPHABET)
    assert pt.endswith("XLAYERTWO"), pt[-12:]
    return pt


def build_streams() -> dict[str, str]:
    assert len(TABLEAU_ROWS) == 28 and len(TABLEAU_ROWS[14]) == 32 and TABLEAU_ROWS[14].endswith("IJL")
    k1, k2, k3 = decrypt_k1(), decrypt_k2(), decrypt_k3_steps()["plaintext"]
    assert k2.endswith("IDBYROWS")
    streams = {
        "left_rows": letters("".join(CIPHER_PANEL_ROWS)),
        "left_cols": letters(by_columns(CIPHER_PANEL_ROWS)),
        "right_rows": letters("".join(TABLEAU_ROWS)),
        "right_cols": letters(by_columns(TABLEAU_ROWS)),
        "screen_rows": letters("".join(l + r for l, r in zip(CIPHER_PANEL_ROWS, TABLEAU_ROWS))),
        "k123_pt_carved": k1 + k2 + k3,
        "k123_pt_intended": k1 + k2_intended() + k3,
    }
    out = HERE / "streams"
    out.mkdir(exist_ok=True)
    for name, s in streams.items():
        (out / f"{name}.alpha").write_text(s, encoding="ascii")
    return streams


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
    start = rng.randrange(len(text) - 97 + 1)
    ct = [rng.choice(string.ascii_uppercase) for _ in range(97)]
    for idx, p in enumerate(CRIB_PT):
        k = text[start + m["k"][idx]]
        v = {"vig": r[p] + r[k] + d, "beau": r[k] - r[p] - d, "var": r[p] - r[k] - d}[mode]
        ct[m["c"][idx]] = alpha[v % 26]
    return "".join(ct), {"start": start, "map_id": m["id"], "mode": mode}


def main() -> None:
    streams = build_streams()
    rng = random.Random(SEED)
    maps = load_maps()
    results: dict = {"seed": SEED, "streams": {k: len(v) for k, v in streams.items()},
                     "positive_controls": [], "k4": {}, "shuffles": {}}
    for name, text in streams.items():
        path = HERE / "streams" / f"{name}.alpha"
        for _ in range(2):
            m = rng.choice(maps)
            mode = rng.choice(["vig", "beau", "var"])
            ct, truth = planted_ct(rng, text, m, mode)
            res = scan(path, ct=ct, witnesses=1000000)
            found = any(j["map_id"] == truth["map_id"] and j["mode"] == truth["mode"]
                        and any(h["offset"] == truth["start"] for h in j["hits"]) for j in res["sat_jobs"])
            results["positive_controls"].append({"stream": name, "truth": truth, "recovered": found,
                                                 "total_sat": res["total_sat"]})
        res = scan(path)
        results["k4"][name] = res
        counts = [scan(path, shuffle_seed=SEED + s)["total_sat"] for s in range(N_SHUFFLES)]
        results["shuffles"][name] = {"n": N_SHUFFLES, "shuffles_with_sat": sum(c > 0 for c in counts),
                                     "total_sat": sum(counts)}
        pcs = [p for p in results["positive_controls"] if p["stream"] == name]
        print(name, len(text), "k4_sat", res["total_sat"], "unknown", res["total_unknown"],
              "pos", [p["recovered"] for p in pcs], "shuffle_sat", results["shuffles"][name], flush=True)
    (HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
