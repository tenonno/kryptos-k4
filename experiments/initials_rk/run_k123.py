"""K1-K3 word-initial (and word-final) streams as running keys (SPEC.md, target 1).

Usage: python run_k123.py
Runs the fixed-alphabet scanner (gutenberg_rk) and the arbitrary-alphabet symbolic solver
(running_key_followup/symbolic_routes) on the three streams of k123_words.json; writes k123_results.json.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
SCANNER = (EXP / "gutenberg_rk" / "scanner_rs" / "target" / "release" / "gutenberg_rk_scan.exe").resolve()
SOLVER = (EXP / "running_key_followup" / "symbolic_routes" / "solver_rs" / "target" / "release"
          / "symbolic_routes_solver.exe").resolve()
MAPS_FIXED = (EXP / "gutenberg_rk" / "maps_92_full.tsv").resolve()
MAPS_SYM = (EXP / "running_key_followup" / "symbolic_routes" / "maps_92.tsv").resolve()


def main() -> None:
    streams = json.loads((HERE / "k123_words.json").read_text(encoding="utf-8"))["streams"]
    work = Path(tempfile.mkdtemp())
    books = work / "books.txt"
    books.write_text("".join(f"{k}\t{v}\n" for k, v in streams.items()), encoding="ascii")
    hits = work / "fixed_hits.jsonl"
    stats = work / "fixed_stats.json"
    subprocess.run([str(SCANNER), f"books={books}", f"maps={MAPS_FIXED}", "threads=4", f"out={hits}",
                    f"stats={stats}"], check=True, capture_output=True)
    out = {"streams": {k: len(v) for k, v in streams.items()},
           "fixed": {"stats": json.loads(stats.read_text()), "hits": hits.read_text().splitlines()},
           "symbolic": {}}
    for k, v in streams.items():
        alpha = work / f"{k}.alpha"
        alpha.write_text(v, encoding="ascii")
        r = subprocess.run([str(SOLVER), "scan-maps", "--text", str(alpha), "--maps", str(MAPS_SYM),
                            "--modes", "vig,beau,var", "--max-nodes", "2000000", "--max-witnesses", "5",
                            "--threads", "4"], check=True, capture_output=True, text=True)
        d = json.loads(r.stdout)
        out["symbolic"][k] = {kk: vv for kk, vv in d.items() if not isinstance(vv, (list, dict))}
    (HERE / "k123_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps({"fixed": out["fixed"]["stats"], "symbolic": out["symbolic"]}, indent=1))


if __name__ == "__main__":
    main()
