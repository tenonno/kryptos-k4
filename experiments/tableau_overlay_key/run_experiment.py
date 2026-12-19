"""Key = tableau letter at the same (row, column) as each K4 letter (Scheidt 2003: keys concealed at the sculpture).

K4 occupies cipher-panel row 25 cols 28-31 and rows 26-28. The key letter is taken from the tableau panel at the
same row and column ("same"), or at the mirrored column 32-c ("mirror"). The tableau footer row starts with a blank
cell; every letter A-Z is tried there. Each 97-letter key is scanned with the symbolic_routes solver (any shared
alphabet and offset, 92 position maps incl. identity, Vigenere/Beaufort/Variant). Writes results.json.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "sculpture_text_rk"))
sys.path.insert(0, str(HERE.parents[1]))
from run_experiment import TABLEAU_ROWS  # noqa: E402  (verified Dunin transcript)
from k4.data import K4_CIPHERTEXT  # noqa: E402
from k4.sculpture_layout import CIPHER_PANEL_ROWS  # noqa: E402

SR = HERE.parent / "running_key_followup" / "symbolic_routes"
SOLVER = (SR / "solver_rs" / "target" / "release" / "symbolic_routes_solver.exe").resolve()
MAPS = (SR / "maps_92.tsv").resolve()
CELLS = [(25, c) for c in range(28, 32)] + [(r, c) for r in (26, 27, 28) for c in range(1, 32)]


def key(mirror: bool) -> str:
    out = []
    for r, c in CELLS:
        row = TABLEAU_ROWS[r - 1]
        cc = 32 - c if mirror else c
        out.append(row[cc - 1] if cc - 1 < len(row) else " ")
    return "".join(out)


def main() -> None:
    assert "".join(CIPHER_PANEL_ROWS[r - 1][c - 1] for r, c in CELLS) == K4_CIPHERTEXT
    tmp = Path(tempfile.mkdtemp())
    results = {}
    for mirror in (False, True):
        base = key(mirror)
        rows = []
        for letter in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            path = tmp / "key.alpha"
            path.write_text(base.replace(" ", letter), encoding="ascii")
            out = json.loads(subprocess.run(
                [str(SOLVER), "scan-maps", "--text", str(path), "--maps", str(MAPS), "--modes", "vig,beau,var",
                 "--max-nodes", "2000000", "--max-witnesses", "5", "--threads", "2"],
                capture_output=True, text=True, check=True).stdout)
            rows.append({"blank_letter": letter, "sat": out["total_sat"], "unsat": out["total_unsat"],
                         "unknown": out["total_unknown"]})
        name = "mirror" if mirror else "same"
        results[name] = {"key": base, "blank_k4_index_0based": base.index(" "), "runs": rows,
                         "total_sat": sum(r["sat"] for r in rows), "total_unknown": sum(r["unknown"] for r in rows)}
        print(name, base, results[name]["total_sat"], results[name]["total_unknown"])
    (HERE / "results.json").write_text(json.dumps(results, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
