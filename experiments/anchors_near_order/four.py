"""H194　任意交換4回だけを条件ごとに全数検査する。"""

import json
import subprocess
import tempfile
from pathlib import Path

from k4.data import CRIB_MASK
from k4.data import KRYPTOS_ALPHABET as KP
from k4.data import STD_ALPHABET as AZ

from .run import HERE, recover
from .sensitivity import layers


def main():
    inputs = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    out = {"first_column": 1, "first_row": 0, "first_pair": 1, "direction": "forward", "cases": {}}
    mask = list(CRIB_MASK)
    mask[39:42] = "LAN"
    mask[44:46] = mask[92:94] = "IN"
    with tempfile.TemporaryDirectory(prefix="k4_194_four_") as work:
        exe = Path(work) / "orders.exe"
        subprocess.run(
            ["rustc", "--edition=2021", "-O", str(HERE / "engine.rs"), "-o", str(exe)], check=True
        )
        for name, case in inputs["cases"].items():
            out["cases"][name] = {}
            for mode, base, known in (("kryptos", KP, CRIB_MASK), ("joint", AZ, "".join(mask))):
                ct = case["cipher"]
                ((row, vals),) = layers(exe, ct, base, "four", known, 333_685_495)
                print(name, mode, row, flush=True)
                row["examples"] = [recover(ct, order, key) for order, key in vals]
                out["cases"][name][mode] = row
    (HERE / "four.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
