"""Planted positive controls for the fixed-alphabet scanner (SPEC.md).

Takes a book (default: Carter vol. I, already cached by carter_volume_rk), plants a random window as the key
under a random map, alphabet (STD/KRY), sign mode and period p (1..12, one constant per k_pos residue),
writes the 24 crib-carrying ciphertext letters (other 73 random), runs the scanner with ct=..., and requires the
planted (offset, map, alphabet, mode) among the hits with reported p <= planted p. Each reported hit is
re-checked by an independent Python test of the 24 equations. Writes positive_controls_results.json.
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
SCANNER = (HERE / "scanner_rs" / "target" / "release" / "gutenberg_rk_scan.exe").resolve()
MAPS_TSV = HERE / "maps_92_full.tsv"
STD = string.ascii_uppercase
KRY = "KRYPTOSABCDEFGHIJLMNQUVWXZ"
CRIB = [(21, "EASTNORTHEAST"), (63, "BERLINCLOCK")]
CRIB_POS = [s + i for s, w in CRIB for i in range(len(w))]
CRIB_PT = "".join(w for _, w in CRIB)
SEED = 2026120851


def load_maps() -> list[dict]:
    out = []
    for line in MAPS_TSV.read_text().splitlines():
        if line.startswith("#"):
            continue
        mid, label, c, k = line.split("\t")
        out.append({"id": int(mid), "label": label, "c": [int(x) for x in c.split(",")],
                    "k": [int(x) for x in k.split(",")]})
    return out


def crib_values(ct: str, key_window: str, m: dict, alph: str, mode: str) -> list[int]:
    a = STD if alph == "STD" else KRY
    vals = []
    for j, pos in enumerate(CRIB_POS):
        c, p, k = a.index(ct[m["c"][pos]]), a.index(CRIB_PT[j]), a.index(key_window[m["k"][pos]])
        vals.append({"vig": c - p - k, "beau": k - c - p, "var": p - c - k}[mode] % 26)
    return vals


def holds(ct: str, key_window: str, m: dict, alph: str, mode: str, p: int) -> bool:
    vals = crib_values(ct, key_window, m, alph, mode)
    seen: dict[int, int] = {}
    for j, pos in enumerate(CRIB_POS):
        r = m["k"][pos] % p
        if seen.setdefault(r, vals[j]) != vals[j]:
            return False
    return True


def plant(rng: random.Random, text: str, maps: list[dict]) -> tuple[str, dict]:
    m = rng.choice(maps)
    alph = rng.choice(["STD", "KRY"])
    mode = rng.choice(["vig", "beau", "var"])
    p = rng.randint(1, 12)
    key = [rng.randrange(26) for _ in range(p)]
    s = rng.randrange(len(text) - 97 + 1)
    win = text[s:s + 97]
    a = STD if alph == "STD" else KRY
    ct = [rng.choice(STD) for _ in range(97)]
    for j, pos in enumerate(CRIB_POS):
        pi, ki = a.index(CRIB_PT[j]), a.index(win[m["k"][pos]])
        kv = key[m["k"][pos] % p]
        ci = {"vig": pi + ki + kv, "beau": ki - pi - kv, "var": pi - ki - kv}[mode] % 26
        ct[m["c"][pos]] = a[ci]
    ct = "".join(ct)
    assert holds(ct, win, m, alph, mode, p)
    return ct, {"offset": s, "map_id": m["id"], "alphabet": alph, "mode": mode, "p": p}


def main() -> None:
    book = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.gettempdir()) / "carter_volume_rk_cache" / "carter_vol1_clean.alpha"
    n_cases = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    text = book.read_text(encoding="ascii")
    work = Path(tempfile.mkdtemp())
    books = work / "books.txt"
    books.write_text(f"control\t{text}\n", encoding="ascii")
    maps = load_maps()
    by_id = {m["id"]: m for m in maps}
    rng = random.Random(SEED)
    results = []
    for i in range(n_cases):
        ct, truth = plant(rng, text, maps)
        out = work / f"hits_{i}.jsonl"
        subprocess.run([str(SCANNER), f"books={books}", f"maps={MAPS_TSV}", f"ct={ct}", "threads=4", f"out={out}"],
                       check=True, capture_output=True)
        hits = [json.loads(l) for l in out.read_text().splitlines()]
        recovered = any(h["offset"] == truth["offset"] and h["map_id"] == truth["map_id"]
                        and h["alphabet"] == truth["alphabet"] and h["mode"] == truth["mode"]
                        and h["p"] <= truth["p"] for h in hits)
        bad = [h for h in hits if not holds(ct, text[h["offset"]:h["offset"] + 97], by_id[h["map_id"]],
                                            h["alphabet"], h["mode"], h["p"])]
        results.append({"truth": truth, "recovered": recovered, "hits": len(hits), "reference_failures": len(bad)})
        print(results[-1], flush=True)
    passed = sum(r["recovered"] and r["reference_failures"] == 0 for r in results)
    name = "positive_controls_results.json" if len(sys.argv) <= 3 else sys.argv[3]
    (HERE / name).write_text(
        json.dumps({"seed": SEED, "book": book.name, "passed": passed, "cases": results}, indent=1), encoding="utf-8")
    print(f"passed {passed}/{len(results)}")


if __name__ == "__main__":
    main()
