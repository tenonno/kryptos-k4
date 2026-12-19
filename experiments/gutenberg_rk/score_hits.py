"""Decrypt every stage-2 hit with its witness alphabet and score the 73 non-crib letters.

Usage: python score_hits.py <hits_with_windows.json> <out.json> [ct]
Each hit is decrypted with decrypt_whole_message (symbolic_routes/verify_and_freeze.py, same conventions as the
solver), d = 0 (the witness alphabet absorbs the offset). The 24 crib letters are re-checked. Score = mean
log P(b|a) of the English bigram model over adjacent pairs inside the three non-crib stretches (1-21, 35-63,
75-97). Letters of the witness alphabet that the 24 equations leave free are arbitrary, so the score is only
comparable between hits scored the same way (K4 vs shuffled-K4 controls).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from experiments.running_key_followup.symbolic_routes.verify_and_freeze import decrypt_whole_message  # noqa: E402
from k4.data import CRIB_CHARS, K4_CIPHERTEXT  # noqa: E402

LOG_T = np.load(ROOT / "experiments" / "running_key_followup" / "identification" / "lm_bigram.npz")["log_T"]
SEGMENTS = [(0, 21), (34, 63), (74, 97)]


def load_maps() -> dict[int, list[int]]:
    out = {}
    for line in (HERE / "maps_92_full.tsv").read_text().splitlines():
        if line.startswith("#"):
            continue
        mid, _, c, _ = line.split("\t")
        out[int(mid)] = [int(x) for x in c.split(",")]
    return out


def score(pt: str) -> float:
    vals = [LOG_T[ord(a) - 65, ord(b) - 65] for s, e in SEGMENTS for a, b in zip(pt[s:e], pt[s + 1:e])]
    return float(np.mean(vals))


def main() -> None:
    hits = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    ct = sys.argv[3] if len(sys.argv) > 3 else K4_CIPHERTEXT
    maps = load_maps()
    out = []
    for h in hits:
        order, orient = h["label"].split("|")[1:3]
        pt = decrypt_whole_message(ct, h["window"], maps[h["map_id"]], order, orient, h["alphabet"], 0, h["mode"])
        crib_ok = all(pt[i] == ch for i, ch in CRIB_CHARS.items())
        out.append({**{k: h[k] for k in ("book", "offset", "map_id", "label", "mode", "alphabet", "nullity_p")},
                    "window": h["window"], "plaintext": pt, "crib_ok": crib_ok, "score": score(pt)})
    out.sort(key=lambda x: -x["score"])
    Path(sys.argv[2]).write_text(json.dumps(out, indent=1), encoding="utf-8")
    s = np.array([o["score"] for o in out])
    print(f"hits {len(out)}, crib_ok {sum(o['crib_ok'] for o in out)}, score max {s.max():.3f} "
          f"median {np.median(s):.3f}")


if __name__ == "__main__":
    main()
